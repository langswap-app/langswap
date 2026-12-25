import json
import os
from concurrent.futures import ThreadPoolExecutor
from logging import getLogger
from pathlib import Path

from langswap.file_repository import FileRepository
from langswap.ml.ffmpeg import FFmpegClient
from langswap.pipeline_models.models import RemoteFile, TextedSegment, VideoTranslation

logger = getLogger(__name__)


class SpeechToTextManager:
    def __init__(
        self,
        language,
        public_id: str,
        file_repository: FileRepository,
        device,
        logger,
        skip_diarization: bool = False,
        backend: str = "vad",
    ):
        """
        Initializes the SpeechToTextManager.

        Args:
            skip_diarization: If True, skips speaker diarization.
            backend: ASR backend to use.  "vad" (default) uses faster-whisper +
                     Silero VAD segmentation (no forced aligner, no per-language
                     model — local, lightest and fastest).  "openai" uses the
                     hosted OpenAI ASR API.
        """
        self.public_id = public_id

        from langswap.model_pool import get_or_create

        if backend == "vad":
            # faster-whisper + Silero VAD segmentation. No forced aligner, no
            # per-language model — the lightweight default.
            from langswap.ml.speech_to_text_service.asr_vad_client import VADWhisperASR

            self._asr_client = get_or_create(
                ("asr", "vad", device, language, skip_diarization),
                lambda: VADWhisperASR(
                    device=device, language=language, skip_diarization=skip_diarization
                ),
            )
        elif backend == "openai":
            from langswap.ml.speech_to_text_service.asr_openai_client import (
                OpenAIASRClient,
            )

            self._asr_client = OpenAIASRClient(
                device=device, language=language, skip_diarization=skip_diarization
            )
        else:
            raise ValueError(
                f"Unknown ASR backend: {backend!r}. Use 'vad' or 'openai'."
            )
        self._file_repository = file_repository
        self.logger = logger

        self.audio_extensions = ["mp3", "wav", "MP3"]

    def _get_audio_file(self, video_translation: VideoTranslation) -> str:
        """Gets the audio file path, extracting it from video if necessary."""
        _, extension = os.path.splitext(video_translation.source_file.file_path)
        if (
            extension.lower().lstrip(".") in self.audio_extensions
        ):  # Ensure comparison is case-insensitive and handles extensions like .MP3
            return video_translation.source_file.file_path
        else:
            audio_remote_file = self._extract_audio(
                video_translation.source_file.file_path
            )
            # Assuming _extract_audio returns a RemoteFile and its path needs to be saved/retrieved
            # If _extract_audio already saves and returns the path, this might simplify
            return self._file_repository.save_file(audio_remote_file).file_path

    def _separate_vocals_and_background(self, audio_file_path: str) -> dict[str, str]:
        """Separates vocals from background audio using Demucs."""
        self.logger.file_logger.info("Step: Demucs separation")
        from langswap.ml.text_to_speech_service.demucs_client import DemucsClient
        from langswap.model_pool import get_or_create

        demucs_client = get_or_create("demucs", lambda: DemucsClient())
        background_paths = demucs_client.separate(
            audio_file_path, self._file_repository.subdir("background_files")
        )
        self._file_repository.save_dir(self._file_repository.subdir("background_files"))
        return {name: path for path, name in background_paths}

    def _load_or_transcribe_audio(
        self, audio_path: str, num_speakers: int | None = None
    ) -> tuple[list[TextedSegment], str]:
        """ASR owns segmentation. Preserve the editor's finalized rows on resume."""
        directory = Path(self._file_repository.directory)
        raw = directory / "raw_transcribed_info.json"
        final = directory / "splitted_sentences_pauses.json"
        language = directory / "lang_detect_info.json"

        cached = final if final.exists() else raw
        if final.exists() and not language.exists():
            raise ValueError("Missing language metadata for the saved transcript.")
        from_cache = cached.exists() and language.exists()
        if from_cache:
            rows = json.loads(cached.read_text(encoding="utf-8"))
            detected = json.loads(language.read_text(encoding="utf-8"))[
                "detected_language"
            ]
        else:
            with self._asr_client as client:
                result = client.transcribe(audio_path, num_speakers=num_speakers)
            rows = [
                {"text": s.text, "start": s.start, "end": s.end, "speaker": s.speaker}
                for s in result.segments
            ]
            detected = result.detected_language

        if not rows:
            raise ValueError("No speech detected in the input audio.")
        if not final.exists():
            translations = directory / "translations.json"
            if translations.exists():
                saved = json.loads(translations.read_text(encoding="utf-8"))
                if [s["text"] for s in saved] != [s["text"] for s in rows]:
                    raise ValueError(
                        "Saved translations do not match the transcript. Start a new job."
                    )
            if not from_cache:
                self._save_json(language.name, {"detected_language": detected})
                self._save_json(raw.name, rows)
            self._save_json(final.name, rows)
        return [TextedSegment(**row) for row in rows], detected

    def _save_json(self, name: str, data) -> None:
        self.logger.log_json(file_name=name, data=data)
        self._file_repository.save_file(self._file_repository.get_file(name))

    def extract_and_transcribe(
        self, video_translation: VideoTranslation, num_speakers: int | None = None
    ) -> VideoTranslation:
        audio_path = self._get_audio_file(video_translation)
        if num_speakers is not None:
            num_speakers = int(num_speakers)

        # Decode the original mix while Demucs prepares the voice references.
        # Join the worker on every exit, including empty recognition and errors.
        with ThreadPoolExecutor(max_workers=1) as pool:
            stems = pool.submit(self._separate_vocals_and_background, audio_path)
            segments, language = self._load_or_transcribe_audio(
                audio_path, num_speakers
            )
            background_files = stems.result()

        source = video_translation.source_file
        extracted = (
            source
            if audio_path == source.file_path
            else self._file_repository.get_file(os.path.basename(audio_path))
        )
        return VideoTranslation(
            source_lang_code=language,
            public_id=video_translation.public_id,
            source_file=source,
            extracted_audio=extracted,
            background_audio=background_files,
            recognized_texts=segments,
            processed_video=video_translation.processed_video,
        )

    def _extract_audio(
        self, video_file_path, audio_file_name="extracted_audio.wav"
    ) -> RemoteFile:
        """
        Extracts the audio track from a video file using FFmpeg.

        Saves the extracted audio to a new file managed by the file repository.
        """
        ffmpeg_client = FFmpegClient()
        output_file = self._file_repository.get_file(audio_file_name)
        # extract_audio raises if ffmpeg produced no output, so reaching here means
        # success; only surface ffmpeg's stderr when it actually wrote something.
        _out, err = ffmpeg_client.extract_audio(
            video_file_path, output_file.file_path, time_limit=60
        )
        if err:
            logger.debug("ffmpeg extract_audio stderr: %s", err)

        return output_file
