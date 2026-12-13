"""Screen integration with saved dubs and edits, without models or live services."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("pyrubberband")
pytest.importorskip("silero_vad")

from langswap import api, editor, screen_text
from langswap import translation_pipeline as pipeline
from langswap.file_repository import LocalOnlyFileRepository
from langswap.ml.text_to_speech_service import tts_manager
from langswap.pipeline_models.models import (
    TextedSegment,
    TranslationPipelineConfig,
    save_config_to_json,
)


@pytest.fixture
def job(tmp_path):
    repo = LocalOnlyFileRepository("dub", str(tmp_path))
    folder = Path(repo.directory)
    config = TranslationPipelineConfig(
        None,
        "russian",
        "source.mp4",
        str(tmp_path),
        "dub",
        screen_text="all",
        translation_backend="openai",
    )
    save_config_to_json(config, folder / "config.json")
    (folder / "lang_detect_info.json").write_text('{"detected_language": "en"}')
    (folder / "translations.json").write_text(
        '[{"translation":"Привет"}]', encoding="utf-8"
    )
    (folder / "splitted_sentences_pauses.json").write_text(
        '[{"start":0,"end":1,"text":"Hello"}]'
    )
    (folder / "background_files").mkdir()
    (folder / "background_files/vocals.wav").touch()
    (folder / "resulted_video.mp4").write_bytes(b"previous")
    (folder / "dub_without_text.mp4").write_bytes(b"clean")
    return repo, folder, config


def test_load_and_switch_mode_do_not_rewrite_legacy_job(job, monkeypatch):
    _, folder, config = job
    path = folder / "config.json"
    raw = json.loads(path.read_text())
    del raw["screen_text"]
    raw["legacy"] = True
    path.write_text(json.dumps(raw))
    before = path.read_bytes()
    session = editor.load_job(config.base_dir, config.public_id)
    render = Mock()
    monkeypatch.setattr(screen_text, "process", render)
    screen_text.render_saved(session, "hide")
    assert render.call_args.args[0] == folder / "resulted_video.mp4"
    assert render.call_args.kwargs["source_language"] == "en"
    assert path.read_bytes() == before


def test_reject_mixed_job_languages_before_overwriting_config(job):
    repo, folder, config = job
    path = folder / "config.json"
    before = path.read_bytes()
    config.target_lang = "french"
    with pytest.raises(ValueError, match="target_lang"):
        pipeline.VideoTranslationPipeline(config, repo)
    config.target_lang = "ru"
    config.source_lang = "japanese"
    with pytest.raises(ValueError, match="source_lang"):
        pipeline.VideoTranslationPipeline(config, repo)
    assert path.read_bytes() == before
    config.source_lang = "English"
    pipeline.VideoTranslationPipeline(config, repo)


@pytest.fixture
def fake_models(monkeypatch):
    def transcribe(video, num_speakers):
        video.recognized_texts = [TextedSegment("Hello", 0, 1, "S")]
        video.source_lang_code = "en"
        video.background_audio = {"vocals.wav": "vocals.wav"}
        return video

    asr = Mock()
    asr.return_value.extract_and_transcribe.side_effect = transcribe
    monkeypatch.setattr(pipeline, "SpeechToTextManager", asr)

    def load_tts(self, *args):
        self._tts_client = Mock(sample_rate=24000)
        self._tts_client.tts_pipeline.side_effect = lambda video, *a, **kw: video
        self._tts_client.generate_audio.side_effect = lambda **kw: Path(
            kw["save_path"]
        ).touch()

    monkeypatch.setattr(tts_manager.TextToSpeechManager, "choose_tts_client", load_tts)
    audio = Mock()
    audio.return_value.split_audio_seconds.side_effect = lambda video, *a, **kw: video
    monkeypatch.setattr(tts_manager, "AudioDubbingManager", audio)
    mixer = Mock()
    mixer.return_value.merge_timestamps_speedup.return_value = (Mock(), 24000)
    monkeypatch.setattr(pipeline, "VideoDubbingManager", mixer)
    monkeypatch.setattr(pipeline.torchaudio, "save", Mock())
    demucs = Mock()
    demucs.DemucsClient.return_value.merge_background.return_value = (Mock(), 24000)
    monkeypatch.setitem(
        sys.modules, "langswap.ml.text_to_speech_service.demucs_client", demucs
    )
    ffmpeg = Mock()
    monkeypatch.setattr(pipeline, "FFmpegClient", ffmpeg)
    render = Mock()
    monkeypatch.setattr(screen_text, "process", render)
    return ffmpeg.return_value.replace_audio, render


def test_editor_keeps_detected_language_after_redub(job, fake_models):
    _, _, config = job
    _, render = fake_models
    session = editor.load_job(config.base_dir, config.public_id)
    editor.apply_edits(session, [[1, 0, 1, "S", "Hello", "Здравствуйте"]])
    screen_text.render_saved(session, "all")
    assert render.call_count == 2
    for call in render.call_args_list:
        assert call.kwargs["source_language"] == "en"
        assert call.args[2][0].translation == "Здравствуйте"


@pytest.mark.parametrize("mode", ["all", "off"])
def test_runpod_returns_one_edited_video_and_matching_artifacts(
    job, fake_models, monkeypatch, mode
):
    repo, folder, config = job
    config.screen_text = mode
    save_config_to_json(config, folder / "config.json")
    mux, render = fake_models
    save = Mock(wraps=repo.save_file)
    monkeypatch.setattr(repo, "save_file", save)
    monkeypatch.setattr(api, "RemoteFileRepository", Mock(return_value=repo))
    for name in (
        "init_s3_client",
        "get_file",
        "download_s3_directory",
        "process_translation",
    ):
        monkeypatch.setattr(api, name, Mock())
    monkeypatch.setitem(sys.modules, "runpod", SimpleNamespace())
    monkeypatch.setattr("subprocess.run", Mock())
    handler = runpy.run_path(str(Path(__file__).parents[1] / "serverless.py"))[
        "handler"
    ]
    result = handler(
        {
            "input": {
                "update_request": True,
                "public_id": "dub",
                "update_translation": [[0, "Добрый день"]],
            }
        }
    )
    api.process_translation.assert_not_called()
    mux.assert_called_once()
    assert result["s3_result_video_url"].endswith("/resulted_video.mp4")
    forced = {c.args[0].name for c in save.call_args_list if c.kwargs.get("force")}
    assert {
        "resulted_video.mp4",
        "translations.json",
        "generated_audio/0_1.wav",
    } <= forced
    assert "Добрый день" in (folder / "translated_transcript.srt").read_text(
        encoding="utf-8"
    )
    if mode == "all":
        render.assert_called_once()
        assert render.call_args.kwargs["source_language"] == "en"
        assert render.call_args.args[2][0].translation == "Добрый день"
        assert result["s3_screen_report_url"].endswith("/resulted_video.screen.json")
    else:
        render.assert_not_called()
        assert "s3_screen_report_url" not in result


def test_fresh_job_retains_explicit_ocr_script_after_asr(job, fake_models, monkeypatch):
    repo, _, config = job
    _, render = fake_models
    config.source_lang = "zh-Hant"
    # ASR may only expose the primary language code.
    asr = Mock()
    asr.return_value.extract_and_transcribe.return_value = SimpleNamespace(
        source_lang_code="zh", translated_texts=[]
    )
    monkeypatch.setattr(pipeline, "SpeechToTextManager", asr)
    instance = pipeline.VideoTranslationPipeline(config, repo, persist_config=False)
    instance._generate_asr()
    instance.apply_screen_text("input.mp4", "result.mp4", "all")
    assert render.call_args.kwargs["source_language"] == "zh-Hant"


def test_local_ids_reuse_compatible_jobs_and_separate_other_dubs(tmp_path):
    path = "source.mp4"
    legacy = pipeline.local_job_id(path, tmp_path, "english", "russian")
    folder = tmp_path / legacy
    folder.mkdir()
    (folder / "config.json").write_text(
        '{"source_lang":"english", "target_lang":"russian"}'
    )
    assert pipeline.local_job_id(path, tmp_path, "en", "ru") == legacy
    second = pipeline.local_job_id(path, tmp_path, "english", "german")
    assert second != legacy
    assert second == pipeline.local_job_id(path, tmp_path, "english", "german")
