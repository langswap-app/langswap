"""Short-reply regression tests with timestamped model outputs, no model downloads."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from langswap.ml.speech_to_text_service.asr_vad_client import (
    VADWhisperASR,
    _group_words_by_vad,
)
from langswap.ml.speech_to_text_service.short_replies import (
    _reply_windows,
    recover_short_replies,
)


def word(text, start, end, p=0.95):
    return SimpleNamespace(word=text, start=start, end=end, probability=p)


def segments(*words):
    return iter([SimpleNamespace(words=words)]), SimpleNamespace(language="en")


def test_transcribe_recovers_brief_turns_before_grouping(monkeypatch):
    # Two omissions, one retry. Neither ASR pass needs a prompt or an answer list.
    asr = VADWhisperASR.__new__(VADWhisperASR)
    asr.language, asr.device, asr.skip_diarization = None, "cpu", True
    asr.vad_model = object()
    asr._load_audio_16k = lambda _: np.zeros(6 * 16000, dtype=np.float32)
    silero = SimpleNamespace(
        get_speech_timestamps=lambda *a, **kw: [
            {"start": 0, "end": 1.0},
            {"start": 1.5, "end": 3.5},
            {"start": 4.1, "end": 5.5},
        ]
    )
    monkeypatch.setitem(sys.modules, "silero_vad", silero)
    asr.asr_model = Mock()
    asr.asr_model.transcribe.side_effect = [
        segments(
            word("Ready?", 0, 1),
            word(" Let's", 2, 2.5),
            word(" start.", 2.5, 3.5),
            word(" Stop.", 4.7, 5.3),
        ),
        segments(
            word("ready", 0, 1),
            word(" Yes!", 1.4, 1.92),
            word(" let's", 2.1, 2.5),
            word(" start", 2.5, 3.5),
            word(" Wait.", 4.0, 4.6),
            word(" Stop.", 4.8, 5.3),
        ),
    ]
    output = asr.transcribe("test.wav")
    assert output.transcription == "Ready? Yes! Let's start. Wait. Stop."
    assert [s.text for s in output.segments] == [
        "Ready?",
        "Yes! Let's start.",
        "Wait. Stop.",
    ]
    assert output.segments[1].start == 1.4
    assert output.segments[1].words[1]["start"] == 2
    first, retry = asr.asr_model.transcribe.call_args_list
    assert first.kwargs["language"] is None
    assert retry.kwargs["language"] == "en"
    assert retry.kwargs["beam_size"] == 1


def anchors(t=0):
    return [
        {"word": "Есть?", "start": t, "end": t + 1},
        {"word": "Точно.", "start": t + 2, "end": t + 2.5},
    ]


def test_retry_restores_absolute_time_and_clamps_to_original_gap():
    model = Mock()
    model.transcribe.return_value = segments(
        word("есть", 3, 4), word(" Да.", 4.5, 5.1), word("точно", 5.1, 5.5)
    )
    original = anchors(60)
    result = recover_short_replies(
        model, np.zeros(70 * 16000), "ru", original, [(61.6, 62.5)]
    )
    assert result == [
        original[0],
        {"word": "Да.", "start": 61.5, "end": 62, "recovered": True},
        original[1],
    ]


@pytest.mark.parametrize("regions", [[], [(0, 1), (2, 2.5)], [(0, 1.1), (1.9, 2.5)]])
def test_silence_and_vad_padding_do_not_trigger_retries(regions):
    original = anchors()
    model = Mock()
    assert recover_short_replies(model, [], "ru", original, regions) is original
    model.transcribe.assert_not_called()


@pytest.mark.parametrize(
    "extra",
    [
        word(" Точно!", 1.5, 1.8),  # duplicate neighbour
        word(" ...", 1.5, 1.8),
        word(" Да.", 1.1, 1.4),  # falls in silence
        word(" Да.", 1.6, 1.9, p=0.1),
        word(" Да.", 1.7, 1.7),
    ],
)
def test_reject_unsupported_insertion(extra):
    model = Mock()
    model.transcribe.return_value = segments(
        word("есть", 0, 1), extra, word("точно", 2, 2.5)
    )
    original = anchors()
    assert recover_short_replies(model, [], "ru", original, [(1.5, 2.5)]) is original
    model.transcribe.assert_called_once()


@pytest.mark.parametrize("other", [word("Другое", 2, 2.5), word("Точно", 3, 3.5)])
def test_both_text_and_time_must_match(other):
    model = Mock()
    model.transcribe.return_value = segments(
        word("есть", 0, 1), word(" Да.", 1.5, 1.8), other
    )
    original = anchors()
    assert recover_short_replies(model, [], "ru", original, [(1.5, 2.5)]) is original


def test_long_audio_bounds_the_amount_of_context():
    words = anchors() + anchors(10) + anchors(32)
    windows = list(_reply_windows(words, [(0, 40)]))
    assert [len(gaps) for _, _, gaps in windows] == [2, 1]
    assert all(0 <= end - start <= 30 for start, end, _ in windows)


def test_lazy_decoder_failure_keeps_the_initial_transcript():
    def fail():
        raise RuntimeError("retry failed")
        yield

    original = anchors()
    model = Mock()
    model.transcribe.return_value = fail(), None
    assert recover_short_replies(model, [], "ru", original, [(1.5, 2.5)]) is original


def test_reply_in_continuous_vad_region_starts_a_new_turn():
    left, right = anchors()
    reply = {"word": "Да.", "start": 1.5, "end": 1.9, "recovered": True}
    groups = _group_words_by_vad([left, reply, right], [(0, 2.6)])
    assert [(s["text"], s["start"], s["end"]) for s in groups] == [
        ("Есть?", 0, 1.25),
        ("Да. Точно.", 1.5, 2.6),
    ]
    # A regular word, or a reply without a pause, must leave the region intact.
    for w in (dict(reply, recovered=False), dict(reply, start=1.1)):
        assert len(_group_words_by_vad([left, w, right], [(0, 2.6)])) == 1


def test_recovered_onset_does_not_erase_the_previous_pause():
    left, right = anchors()
    reply = {"word": "Да.", "start": 1.3, "end": 1.9, "recovered": True}
    groups = _group_words_by_vad([left, reply, right], [(0, 1.2), (1.6, 2.6)])
    assert groups[0]["end"] == 1.2
    assert groups[1]["start"] == 1.45


def test_next_question_is_not_part_of_the_recovered_turn():
    left, right = anchors()
    reply = {"word": "Да.", "start": 1.5, "end": 1.9, "recovered": True}
    next_question = {"word": "Когда?", "start": 2.8, "end": 3.5}
    more = {"word": "Завтра.", "start": 4, "end": 4.5}
    groups = _group_words_by_vad(
        [left, reply, right, next_question, more], [(0, 4.6)]
    )
    assert [(s["text"], s["start"], s["end"]) for s in groups] == [
        ("Есть?", 0, 1.25),
        ("Да. Точно.", 1.5, 2.55),
        ("Когда? Завтра.", 2.8, 4.6),
    ]


def test_following_word_straddling_vad_boundary_joins_next_phrase():
    reply = {"word": "Yes.", "start": 0, "end": 0.5, "recovered": True}
    tail = {"word": "Correct.", "start": 0.6, "end": 1.2}
    next_word = {"word": "What", "start": 1.5, "end": 2.1}
    last = {"word": "else?", "start": 2.1, "end": 2.6}
    words = [reply, tail, next_word, last]
    groups = _group_words_by_vad(words, [(0, 1.8), (2, 2.7)])
    assert [(s["text"], s["start"], s["end"]) for s in groups] == [
        ("Yes. Correct.", 0, 1.75),
        ("What else?", 2, 2.7),
    ]
    assert [w for s in groups for w in s["words"]] == words
