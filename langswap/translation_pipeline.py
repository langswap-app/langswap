import hashlib
import json
import os
import torch
import torchaudio

from langswap.pipeline_models.models import RemoteFile
from langswap.pipeline_models.models import VideoTranslation
from langswap.pipeline_models.models import TranslationPipelineConfig, save_config_to_json
from langswap.pipeline_models.models import TraslationUpdate
from langswap.ml.speech_to_text_service import SpeechToTextManager
from langswap.ml.text_to_speech_service import TextToSpeechManager
from langswap.ml.translation_service import TranslationManager
from langswap.utils.logging import Logger
from langswap.ml.video_dubbing_manager import VideoDubbingManager
from langswap.ml.ffmpeg import FFmpegClient
from langswap.utils.ml_processing.lang2code_mapper import map_language_to_code

from pathlib import Path
from typing import List


def _language_mismatch(directory, source_lang, target_lang):
    # The local CLI and Gradio key jobs by input path. Never combine a previous
    # dub and captions with labels translated to a different target language.
    path = directory / "config.json"
    if not path.exists():
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    detected = directory / "lang_detect_info.json"
    if not saved.get("source_lang") and detected.exists():
        saved["source_lang"] = json.loads(detected.read_text(encoding="utf-8")).get("detected_language")

    def canonical(name):
        name = name.strip().casefold().replace("_", "-")
        if len(name) <= 3:
            try:
                return map_language_to_code(name, system="reverse_from_whisper")
            except FileNotFoundError:
                # Older installations resolve the map relative to the working directory.
                pass
        return name

    for key, new in (("target_lang", target_lang), ("source_lang", source_lang)):
        old = saved.get(key)
        if old and new and canonical(old) != canonical(new):
            return (
                f"Cached job {directory} uses {key}={old!r}, requested {new!r}. "
                "Choose a new job ID or a different data directory to keep both dubs."
            )


def local_job_id(video_path, base_dir, source_lang, target_lang):
    """Keep legacy jobs accessible and isolate other language pairs for this video."""
    original = hashlib.md5(str(video_path).encode("utf-8")).hexdigest()[:12]
    if not _language_mismatch(Path(base_dir) / original, source_lang, target_lang):
        return original
    key = json.dumps([str(video_path), source_lang, target_lang])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


class VideoTranslationPipeline:
    def __init__(self, config: TranslationPipelineConfig, file_repository, *, persist_config=True):
        self.config = config
        # ASR normalizes e.g. zh-Hant to zh. OCR needs the original script choice.
        self._screen_source_language = config.source_lang
        self._file_repository = file_repository
        if persist_config:
            directory = Path(file_repository.directory)
            conflict = _language_mismatch(directory, config.source_lang, config.target_lang)
            if conflict:
                raise ValueError(conflict)
            save_config_to_json(config, directory / "config.json")
            file_repository.save_file(file_repository.get_file("config.json"))

        file = RemoteFile(
            file_path=self.config.source_video_path,
            name=self.config.public_id
        )

        self.logger = Logger(directory=self._file_repository.directory)

        self.video_translation = VideoTranslation(source_file=file, public_id=self.config.public_id)
        
        self.audio_extensions = ["mp3", "wav"]
   
    def _generate_asr(self):
        stt_manager = SpeechToTextManager(
            language=self.config.source_lang,
            public_id=self.config.public_id,
            file_repository=self._file_repository,
            device=self.config.device,
            logger=self.logger,
            skip_diarization=getattr(self.config, 'skip_diarization', False),
            backend=getattr(self.config, 'asr_backend', 'vad'),
        )
        self.video_translation = stt_manager.extract_and_transcribe(self.video_translation, num_speakers=self.config.num_speakers)
        if self.config.source_lang is not None and self.video_translation.source_lang_code:
            self.config.source_lang = map_language_to_code(self.video_translation.source_lang_code, system="reverse_from_whisper")
        

    def _generate_translation(self):
        torch.cuda.empty_cache()
        translate_manager = TranslationManager(self.config.public_id,
                                               self._file_repository,
                                               device=self.config.device,
                                               logger=self.logger,
                                               backend=getattr(self.config, 'translation_backend', 'llamacpp'))
        self.video_translation = translate_manager.translate(self.video_translation, source_lang=self.config.source_lang, target_lang=self.config.target_lang)

    def _generate_speech(self):
        torch.cuda.empty_cache()
        tts_manager = TextToSpeechManager(self.config.public_id,
                                          self._file_repository,
                                          device=self.config.device,
                                          tts_name = self.config.tts_model,
                                          logger=self.logger,
                                          tts_sample_rate=44100)
        self.video_translation = tts_manager.synthesize(self.video_translation,
                                                        source_lang=self.config.source_lang,
                                                        target_lang=self.config.target_lang)
    
    def apply_screen_text(self, original, destination, mode, *, ocr_language=None, device=None):
        from langswap.screen_text import process

        manager = None

        def translate_label(text, context, source, target):
            nonlocal manager
            if manager is None:
                manager = TranslationManager(
                    self.config.public_id, self._file_repository,
                    device=device or self.config.device, logger=self.logger,
                    backend=self.config.translation_backend,
                )
            return manager.translate_label(text, context, source, target)

        return process(
            original, destination, self.video_translation.translated_texts,
            mode=mode, source_language=self._screen_source_language or self.video_translation.source_lang_code,
            target_language=self.config.target_lang, translate_label=translate_label,
            ocr_language=ocr_language or self.config.ocr_language,
        )

    def _merge(self, merge_pipeline="stretch_whole"):
        video_dubbing_manager = VideoDubbingManager(self._file_repository, self.logger)
        vocals_audio = self.video_translation.background_audio["vocals.wav"]
        
        if merge_pipeline == "pause_based":
            generated_audio, generated_sr = video_dubbing_manager.merge_timestamps_pause_based(
                self.video_translation,
                vocals_audio
            )
        elif merge_pipeline == "stretch_whole":
            generated_audio, generated_sr = video_dubbing_manager.merge_timestamps_stretch_whole(
                self.video_translation,
                vocals_audio
            ) 
        elif merge_pipeline == "speedup":
            generated_audio, generated_sr = video_dubbing_manager.merge_timestamps_speedup(
                self.video_translation,
                vocals_audio
            )
        else:
            raise ValueError(f"Invalid merge pipeline: {merge_pipeline}. Please use one of the following: pause_based, stretch_whole, speedup.")

        # TODO: save correctly if need on the s3
        styled_audio = self._file_repository.get_file("styled_full_audio.wav")

        generated_audio = generated_audio.float()

        torchaudio.save(styled_audio.file_path, generated_audio, generated_sr)
        self._file_repository.save_file(styled_audio)

        audio_backgrounds = {
            name: remote_file
            for name, remote_file in
            self.video_translation.background_audio.items()
        }

        self.logger.file_logger.info("Step: merge backgrounds back")
        from langswap.ml.text_to_speech_service.demucs_client import DemucsClient
        # merge_background only mixes already-separated stems; it never runs the
        # separator, so skip loading the (multi-second) Demucs model here.
        merged_background_audio, save_sr = DemucsClient(load_separator=False).merge_background(
                    styled_audio.file_path,
                    audio_backgrounds,
        )

        self.logger.file_logger.info("Step: merge the video with audio")
        result_audio = self._file_repository.get_file("merged_background_audio.wav")
        torchaudio.save(result_audio.file_path, merged_background_audio, save_sr)
        self._file_repository.save_file(result_audio)

        resulted_video = self._file_repository.get_file("resulted_video.mp4")
        source_video = self.video_translation.source_file.file_path

        base, extension = os.path.splitext(self.video_translation.source_file.file_path)

        if extension.lower() not in self.audio_extensions:
            mode = self.config.screen_text
            clean_dub = resulted_video.file_path
            if mode != "off":
                clean_dub = str(Path(clean_dub).with_name("dub_without_text.mp4"))
            FFmpegClient().replace_audio(source_video, result_audio.file_path, clean_dub)
            if mode != "off":
                self.apply_screen_text(clean_dub, resulted_video.file_path, mode)
                report = self._file_repository.get_file("resulted_video.screen.json")
                self._file_repository.save_file(report, force=True)
            # When a watermark follows, it rewrites this file and re-uploads it
            # below, so uploading here would push the same (large) MP4 to S3
            # twice.  Upload once: now if there's no watermark, after it if there is.
            if not self.config.watermark:
                self._file_repository.save_file(resulted_video, force=True)

        if self.config.watermark:
            self.logger.file_logger.info("Step: add watermark to the video")
            FFmpegClient().add_watermark(resulted_video.file_path,
                                          resulted_video.file_path)
            self._file_repository.save_file(resulted_video, force=True)
            self.logger.file_logger.info("Step: watermark added to the video")
            

        new_video_translation = VideoTranslation(
            public_id=self.video_translation.public_id,
            source_lang_code=self.video_translation.source_lang_code,
            source_file=self.video_translation.source_file,
            extracted_audio=self.video_translation.extracted_audio,
            background_audio=self.video_translation.background_audio,
            vad_filtered_audio=self.video_translation.vad_filtered_audio,
            recognized_texts=self.video_translation.recognized_texts,
            translated_texts=self.video_translation.translated_texts,
            processed_video=resulted_video
        )

        return new_video_translation
    
    def translate_video(self):
        self._generate_asr()
        self._generate_translation()
        self._generate_speech()
        self.video_translation = self._merge(self.config.dubbing_algo)
        torch.cuda.empty_cache()

        return self.video_translation

    def generate_srt_files(self):
        """
        Generate SRT files for both the original transcript and the translation.
        Returns the RemoteFile objects for both files.
        """
        # Function to convert timestamp to SRT format (HH:MM:SS,mmm)
        def format_time(seconds):
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            seconds = seconds % 60
            milliseconds = int((seconds - int(seconds)) * 1000)
            return f"{hours:02}:{minutes:02}:{int(seconds):02},{milliseconds:03}"
        
        # Generate SRT for original transcript
        source_srt_content = ""
        for i, segment in enumerate(self.video_translation.recognized_texts):
            source_srt_content += f"{i+1}\n"
            source_srt_content += f"{format_time(segment.start)} --> {format_time(segment.end)}\n"
            source_srt_content += f"{segment.text}\n\n"
        
        # Generate SRT for translated transcript
        translated_srt_content = ""
        for i, segment in enumerate(self.video_translation.translated_texts):
            translated_srt_content += f"{i+1}\n"
            translated_srt_content += f"{format_time(segment.start)} --> {format_time(segment.end)}\n"
            translated_srt_content += f"{segment.translation}\n\n"
        
        # Save source SRT file
        source_srt_file = self._file_repository.get_file("source_transcript.srt")
        with open(source_srt_file.file_path, 'w', encoding='utf-8') as f:
            f.write(source_srt_content)
        
        # Save translated SRT file
        translated_srt_file = self._file_repository.get_file("translated_transcript.srt")
        with open(translated_srt_file.file_path, 'w', encoding='utf-8') as f:
            f.write(translated_srt_content)
        
        # Upload the files to S3
        source_srt_file = self._file_repository.save_file(source_srt_file)
        translated_srt_file = self._file_repository.save_file(translated_srt_file)
        
        return source_srt_file, translated_srt_file


class ChangeManager:
    def __init__(self, video_translation_pipeline: VideoTranslationPipeline, video_translation: VideoTranslation):
        self.video_translation_pipeline = video_translation_pipeline
        self.video_translation = video_translation

    
    def compare_translations(self, new_text_transltaions : List[str]):
        updates = []
        for i, new_text in enumerate(new_text_transltaions):
            if new_text != self.video_translation.translated_texts[i].translation:
                updates.append(TraslationUpdate(index=i, text=new_text))
        return updates
    
    def apply_update_translations(self, updates: List[TraslationUpdate]):
        pipeline = self.video_translation_pipeline
        repo = pipeline._file_repository
        config = pipeline.config
        tts_manager = TextToSpeechManager(
            config.public_id, repo, device=config.device, logger=pipeline.logger,
            tts_sample_rate=24000, tts_name=config.tts_model,
        )
        vocals_path = self.video_translation.background_audio["vocals.wav"]
        segments = self.video_translation.translated_texts
        for update in updates:
            segment = segments[update.index]
            segment.translation = update.text
            tts_manager.synthesize_segment(
                segment, target_lang=config.target_lang, vocals_path=vocals_path,
            )

        self.video_translation = pipeline._merge(config.dubbing_algo)
        # Future updates can land on a different worker. Persist the words and
        # regenerated audio together, after the edited render has succeeded.
        pipeline.logger.log_json(
            file_name="translations.json",
            data=[{"translation": s.translation, "text": s.text} for s in segments],
        )
        for update in updates:
            path = os.path.relpath(segments[update.index].generated_file, repo.directory)
            repo.save_file(repo.get_file(path), force=True)
        repo.save_file(repo.get_file("translations.json"), force=True)
        return self.video_translation
