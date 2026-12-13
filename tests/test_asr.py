"""ASR data structures and persisted job state."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from langswap.ml.speech_to_text_service.asr_types import (
    Output,
    Segment,
    TranscriptionData,
)
from langswap.ml.speech_to_text_service.speech_to_text_manager import (
    SpeechToTextManager,
)
from langswap.pipeline_models.models import TextedSegment


def _word(text, start, end, speaker="SPEAKER_00"):
    return {"word": text, "start": start, "end": end, "speaker": speaker}


class TestSegment:
    """Test Segment data class."""

    def test_segment_creation(self):
        """Test basic segment creation."""
        segment = Segment(
            start=0.0, end=1.0, text="test text", words=[], speaker="SPEAKER_00"
        )
        assert segment.start == 0.0
        assert segment.end == 1.0
        assert segment.text == "test text"
        assert segment.speaker == "SPEAKER_00"

    @pytest.mark.parametrize(
        "start,end,text",
        [
            (0.0, 1.0, "short"),
            (1.5, 3.2, "longer test sentence"),
            (10.0, 15.5, ""),
        ],
    )
    def test_segment_parametrized(self, start, end, text):
        """Test segment creation with different parameters."""
        segment = Segment(start=start, end=end, text=text, words=[])
        assert segment.start == start
        assert segment.end == end
        assert segment.text == text


class TestOutput:
    """Test Output data class."""

    def test_output_creation(self):
        """Test basic output creation."""
        segments = [Segment(start=0.0, end=1.0, text="test", words=[])]
        output = Output(
            detected_language="en",
            device="cpu",
            model="whisper",
            transcription="test transcription",
            segments=segments,
        )
        assert output.detected_language == "en"
        assert output.device == "cpu"
        assert len(output.segments) == 1


class TestTranscriptionDataStructures:
    """Test transcription data structures and conversions."""

    def test_transcription_data_creation(self):
        """Test TranscriptionData creation."""
        output = Output(
            detected_language="en",
            device="cpu",
            model="whisper",
            transcription="test",
            segments=[],
        )
        data = TranscriptionData(output=output)
        assert data.output == output

    def test_segment_with_speaker_assignment(self):
        """Test segment creation with speaker assignment."""
        words = [
            {"word": "hello", "start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"},
            {"word": "world", "start": 0.5, "end": 1.0, "speaker": "SPEAKER_00"},
        ]
        segment = Segment(
            start=0.0, end=1.0, text="hello world", words=words, speaker="SPEAKER_00"
        )
        assert segment.speaker == "SPEAKER_00"
        assert len(segment.words) == 2
        assert all(word["speaker"] == "SPEAKER_00" for word in segment.words)


def cached_manager(tmp_path):
    manager = SpeechToTextManager.__new__(SpeechToTextManager)
    manager._file_repository = Mock(directory=str(tmp_path))
    manager.logger = Mock()
    return manager


def test_resume_preserves_edited_turns(tmp_path):
    manager = cached_manager(tmp_path)
    rows = [
        {"text": "42", "start": 0, "end": 1, "speaker": "A"},
        {"text": "Yes.", "start": 1.1, "end": 1.3, "speaker": "B"},
    ]
    (tmp_path / "lang_detect_info.json").write_text('{"detected_language": "en"}')
    (tmp_path / "raw_transcribed_info.json").write_text("[]")
    (tmp_path / "splitted_sentences_pauses.json").write_text(json.dumps(rows))
    turns, lang = manager._load_or_transcribe_audio("cached.wav")
    assert turns == [TextedSegment(**r) for r in rows]
    assert lang == "en"
    manager.logger.log_json.assert_not_called()


def test_empty_result_never_writes_an_empty_job(tmp_path):
    manager = cached_manager(tmp_path)
    manager._asr_client = MagicMock()
    manager._asr_client.__enter__.return_value = manager._asr_client
    manager._asr_client.transcribe.return_value = SimpleNamespace(
        detected_language="en", segments=[]
    )
    with pytest.raises(ValueError, match="No speech detected"):
        manager._load_or_transcribe_audio("silent.wav")
    manager.logger.log_json.assert_not_called()


def test_partial_cache_cannot_reassign_translations(tmp_path):
    manager = cached_manager(tmp_path)
    (tmp_path / "lang_detect_info.json").write_text('{"detected_language":"en"}')
    (tmp_path / "raw_transcribed_info.json").write_text('[{"text":"Changed."}]')
    (tmp_path / "translations.json").write_text('[{"text":"Old."}]')
    with pytest.raises(ValueError, match="translations do not match"):
        manager._load_or_transcribe_audio("cached.wav")
    manager.logger.log_json.assert_not_called()


def test_hosted_asr_preserves_a_short_numeric_answer(tmp_path):
    from langswap.ml.speech_to_text_service.asr_openai_client import OpenAIASRClient

    path = tmp_path / "api.wav"
    path.touch()
    client = OpenAIASRClient.__new__(OpenAIASRClient)
    client.language, client.model, client.skip_diarization = "en", "whisper-1", True
    client._client = Mock()
    client._client.audio.transcriptions.create.return_value = SimpleNamespace(
        language="english",
        text="How many? 42.",
        words=[
            SimpleNamespace(word="How many?", start=0, end=1),
            SimpleNamespace(word="42.", start=1.5, end=2),
        ],
    )
    output = client.transcribe(str(path))
    assert [s.text for s in output.segments] == ["How many?", "42."]
