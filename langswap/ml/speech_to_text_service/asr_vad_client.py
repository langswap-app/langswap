"""Local recognition with faster-whisper, Silero VAD and optional diarization."""

import logging
import os
import unicodedata
from bisect import bisect_right
from pathlib import Path

from langswap.ml.speech_to_text_service.asr_types import Output
from langswap.ml.speech_to_text_service.segmentation import (
    PAUSE_THRESHOLD_SECONDS,
    segment_words,
)
from langswap.model_config import MODEL_WEIGHTS_DIR
from langswap.utils.ml_processing.lang2code_mapper import map_language_to_code

logger = logging.getLogger(__name__)

_VAD_MODEL = None

# A whole-clip beam search can skip a brief response between two fluent phrases.
# Revisit only internal gaps with speech and keep the first pass as the authority.
_SAMPLE_RATE = 16000
_ANCHOR_TOLERANCE_SECONDS = 0.25
_CONTEXT_SECONDS = 4.0
_WINDOW_SECONDS = 30.0  # One Whisper window, including both anchors.


def _overlap_ms(start, end, region):
    # Compare durations in milliseconds, independent of file position.
    return round(1000 * (min(end, region[1]) - max(start, region[0])))


def _retry_windows(words, regions):
    """Batch nearby speech gaps into bounded, context-padded windows."""
    ends = [end for _, end in regions]
    window_start = window_end = 0.0
    pending = []
    for i in range(1, len(words)):
        left, right = words[i - 1]["end"], words[i]["start"]
        if not 500 <= round(1000 * (right - left)) <= 3000:
            continue
        # Require more than just the padded edge of a neighbouring VAD region.
        speech = []
        for j in range(bisect_right(ends, left), len(regions)):
            if regions[j][0] >= right:
                break
            if _overlap_ms(left, right, regions[j]) >= 200:
                speech.append(regions[j])
        if not speech:
            continue
        if pending and right + _CONTEXT_SECONDS > window_start + _WINDOW_SECONDS:
            yield window_start, window_end, pending
            pending = []
        if not pending:
            window_start = max(0.0, left - _CONTEXT_SECONDS)
        window_end = right + _CONTEXT_SECONDS
        pending.append((i, speech))
    if pending:
        yield window_start, window_end, pending


def _word_key(text):
    # Ignore punctuation, but keep vowel signs and other combining marks.
    text = unicodedata.normalize("NFC", text.casefold())
    if not any(c.isalnum() for c in text):
        return ""
    return "".join(
        c for c in text if c.isalnum() or unicodedata.category(c).startswith("M")
    )


def _match_insertion(retry, offset, left, right, speech):
    """Accept one new word only when its two neighbours agree in text and time."""
    before, after = _word_key(left["word"]), _word_key(right["word"])
    if not before or not after:
        return None
    for a, word, b in zip(retry, retry[1:], retry[2:]):
        if (
            abs(offset + a.end - left["end"]) > _ANCHOR_TOLERANCE_SECONDS
            or abs(offset + b.start - right["start"]) > _ANCHOR_TOLERANCE_SECONDS
        ):
            continue
        if _word_key(a.word) != before or _word_key(b.word) != after:
            continue
        key = _word_key(word.word)
        if not key or key in (before, after) or word.probability < 0.4:
            continue
        # The inserted word must fit inside the old gap and overlap speech itself.
        start = max(left["end"], offset + word.start)
        end = min(right["start"], offset + word.end)
        if not 100 <= round(1000 * (end - start)) <= 1000:
            continue
        if any(_overlap_ms(start, end, r) >= 100 for r in speech):
            return {
                "word": word.word.strip(),
                "start": float(start),
                "end": float(end),
            }
    return None


def _retry_voiced_gaps(model, audio, language, words, regions):
    """Try greedy decoding with context. Never replace existing words or timings."""
    insertions = {}
    for start, end, gaps in _retry_windows(words, regions):
        offset = round(start * _SAMPLE_RATE)
        samples = audio[offset : round(end * _SAMPLE_RATE)]
        try:
            segments, _ = model.transcribe(
                samples,
                language=language,
                word_timestamps=True,
                condition_on_previous_text=False,
                beam_size=1,
                temperature=0.0,
            )
            retry = [w for seg in segments for w in seg.words or []]
        except Exception:
            # The optional pass must not invalidate a successful transcription.
            logger.warning(
                "Whisper retry failed, keeping the original words for the remaining windows",
                exc_info=True,
            )
            break
        for i, speech in gaps:
            candidate = _match_insertion(
                retry, offset / _SAMPLE_RATE, words[i - 1], words[i], speech
            )
            if candidate is not None:
                insertions[i] = candidate
    if not insertions:
        return words
    logger.info("Recovered %d short words in speech gaps", len(insertions))
    result = []
    for i, word in enumerate(words):
        if i in insertions:
            result.append(insertions[i])
        result.append(word)
    return result


def _get_vad_model():
    """Module-level cached Silero VAD (matches video_dubbing_manager)."""
    global _VAD_MODEL
    if _VAD_MODEL is None:
        from silero_vad import load_silero_vad

        _VAD_MODEL = load_silero_vad()
    return _VAD_MODEL


class VADWhisperASR:
    """faster-whisper transcription + Silero VAD segmentation (no forced aligner)."""

    def __init__(
        self,
        device: str,
        language: str,
        skip_diarization: bool = False,
        whisper_model_id: str | None = None,
    ) -> None:
        self.device = device
        self.skip_diarization = skip_diarization
        self.whisper_model_id = whisper_model_id or "large-v3"

        if language is not None:
            self.language = map_language_to_code(language, system="whisper")
        else:
            self.language = None

        self.asr_model = None
        self.vad_model = None
        self.diarize_model = None

        models_base_dir = Path(MODEL_WEIGHTS_DIR)
        diarize_config = models_base_dir / "pyannote/pyannote_diarization_config.yaml"
        self.model_path_diarization = str(diarize_config.resolve())
        if not skip_diarization and not os.path.exists(self.model_path_diarization):
            raise FileNotFoundError(
                f"Diarization model not found at: {self.model_path_diarization}\n"
                "Please set HF_TOKEN to download the diarization model on first use."
            )

        self.load_models()

    def __enter__(self):
        self.load_models()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # warm reuse is always on; keep models resident across jobs
        return False

    def load_models(self):
        if getattr(self, "asr_model", None) is not None:
            return
        self._load_asr_model()
        self.vad_model = _get_vad_model()
        if not self.skip_diarization:
            self._load_diarize_model()

    def _load_asr_model(self):
        import faster_whisper

        # faster-whisper's CTranslate2 backend needs the CUDA 12 libs (libcublas.so.12,
        # cuDNN 9).  Where those are present (cu12 libs on LD_LIBRARY_PATH) the GPU is
        # used; otherwise ASR runs on CPU (int8).
        device = "cuda" if str(self.device).startswith("cuda") else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        self.asr_model = faster_whisper.WhisperModel(
            str(self.whisper_model_id),
            device=device,
            compute_type=compute_type,
            download_root=MODEL_WEIGHTS_DIR,
        )
        logger.info(
            "faster-whisper loaded (%s, device=%s, %s)",
            self.whisper_model_id,
            device,
            compute_type,
        )

    def _load_diarize_model(self):
        # Diarization uses whisperx's pyannote wrapper.  The lean image does not
        # ship whisperx (it would drag in an older transformers pin and break the
        # transformers==5.9 that vllm-omni needs), so this degrades gracefully: if
        # whisperx is unavailable, run single-speaker (SPEAKER_00) instead of
        # crashing.  Install whisperx to enable real diarization.
        try:
            try:
                from whisperx.diarize import DiarizationPipeline
            except ImportError:
                import whisperx

                DiarizationPipeline = whisperx.DiarizationPipeline  # type: ignore[attr-defined]
        except Exception:
            logger.warning(
                "WhisperX unavailable, using a single speaker", exc_info=True
            )
            self.diarize_model = None
            return
        cwd = Path.cwd().resolve()
        os.chdir(Path(self.model_path_diarization).parent.parent.resolve())
        self.diarize_model = DiarizationPipeline(
            self.model_path_diarization, device=self.device
        )
        os.chdir(cwd)

    @staticmethod
    def _load_audio_16k(source_file: str):
        """Load an audio file as 16 kHz mono float32 (via torchaudio, no whisperx)."""
        import numpy as np
        import torchaudio

        wav, sr = torchaudio.load(source_file)  # (channels, samples)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        return wav.squeeze(0).contiguous().numpy().astype(np.float32)

    def transcribe(self, source_file: str, num_speakers=None) -> Output:
        import torch
        from silero_vad import get_speech_timestamps

        audio = self._load_audio_16k(source_file)
        speech = (
            get_speech_timestamps(
                torch.from_numpy(audio),
                self.vad_model,
                sampling_rate=_SAMPLE_RATE,
                min_silence_duration_ms=round(PAUSE_THRESHOLD_SECONDS * 1000),
                min_speech_duration_ms=100,
            )
            if len(audio)
            else []
        )
        regions = [(s["start"] / _SAMPLE_RATE, s["end"] / _SAMPLE_RATE) for s in speech]

        language = self.language or "en"
        words = []
        if regions:
            segments, info = self.asr_model.transcribe(
                audio,
                language=self.language,
                word_timestamps=True,
                condition_on_previous_text=False,
            )
            language = self.language or info.language
            words = [
                {"word": w.word.strip(), "start": float(w.start), "end": float(w.end)}
                for segment in segments
                for w in segment.words or []
            ]
            words = _retry_voiced_gaps(self.asr_model, audio, language, words, regions)
            if words and not self.skip_diarization and self.diarize_model is not None:
                words = self._assign_speakers(audio, words, num_speakers)

        for word in words:
            word.setdefault("speaker", "SPEAKER_00")
        return Output(
            detected_language=language,
            device="cuda" if str(self.device).startswith("cuda") else self.device,
            model="vad-whisper",
            transcription=" ".join(w["word"] for w in words),
            translation="",
            segments=segment_words(words, regions),
        )

    def _assign_speakers(self, audio, words, num_speakers):
        transcript = {
            "segments": [
                {
                    "text": " ".join(w["word"] for w in words),
                    "start": 0.0,
                    "end": words[-1]["end"],
                    "words": words,
                }
            ]
        }
        try:
            import whisperx

            turns = self.diarize_model(audio, num_speakers=num_speakers)
            result = whisperx.assign_word_speakers(turns, transcript)
            return result["segments"][0]["words"]
        except Exception:
            logger.warning("Diarization failed, using a single speaker", exc_info=True)
            return words
