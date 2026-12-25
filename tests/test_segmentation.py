"""Behavior shared by all ASR clients, independent of the decoder."""

from itertools import pairwise

import pytest

from langswap.ml.speech_to_text_service.segmentation import segment_words


def word(text, start, end, speaker="A"):
    return {"word": text, "start": start, "end": end, "speaker": speaker}


@pytest.mark.parametrize("regions", [[], [(0, 5)]])
def test_speaker_change_survives_even_at_the_end(regions):
    words = [word("Ready?", 0, 3), word("Yes.", 3, 3.5, "B")]
    turns = segment_words(words, regions)
    assert [(s.text, s.speaker) for s in turns] == [("Ready?", "A"), ("Yes.", "B")]
    assert turns[0].end == turns[1].start == 3


@pytest.mark.parametrize("pause,count", [(0.1, 1), (0.25, 2), (0.5, 2)])
def test_same_rule_applies_to_short_trailing_segments(pause, count):
    words = [word("one", 0, 3), word("two", 3 + pause, 4)]
    turns = segment_words(words)
    assert len(turns) == count
    assert " ".join(s.text for s in turns) == "one two"
    assert (turns[0].start, turns[-1].end) == (0, 4)


def test_standalone_number_and_punctuation():
    words = [
        word("How many?", 0, 1),
        word("42.", 1.6, 1.9, "B"),
        word("...", 2.3, 2.4),
        word("Exactly.", 3, 6.5),
    ]
    assert [s.text for s in segment_words(words)] == ["How many?", "42.", "Exactly."]


def test_vad_edges_refine_word_times():
    words = [word("hello", 0, 0.4), word("there", 0.5, 0.9), word("world", 2.1, 2.5)]
    turns = segment_words(words, [(0, 1), (2, 3)])
    assert [(s.text, s.start, s.end) for s in turns] == [
        ("hello there", 0, 1),
        ("world", 2, 3),
    ]


def test_words_in_vad_silence_are_kept_once_in_order():
    words = [word("hi", 0, 0.4), word("gap", 1.3, 1.5), word("bye", 2.1, 2.5)]
    turns = segment_words(words, [(0, 1), (2, 3)])
    assert [w for s in turns for w in s.words] == words
    assert all(s.start < s.end for s in turns)


def test_without_vad_use_word_edges():
    turns = segment_words([word("only", 0.5, 0.9), word("speech", 1, 1.4)])
    assert [(s.start, s.end, s.text) for s in turns] == [(0.5, 1.4, "only speech")]
    assert segment_words([]) == segment_words([], [(0, 1)]) == []


def test_recognition_history_cannot_change_turns():
    words = [
        word("Ready?", 0, 1),
        word("Yes.", 1.5, 1.9),
        word("Next.", 2, 2.5),
        word("When?", 2.8, 3.5),
        word("Tomorrow.", 4, 4.5),
    ]

    def turns():
        return [(s.text, s.start, s.end) for s in segment_words(words, [(0, 4.6)])]

    direct = turns()
    words[1]["recovered"] = True
    assert turns() == direct
    assert [text for text, _, _ in direct] == [
        "Ready?",
        "Yes. Next.",
        "When?",
        "Tomorrow.",
    ]
    assert direct[0][2] == 1.25


def test_acoustic_boundary_through_a_word_keeps_the_phrase_intact():
    words = [
        word("Yes.", 0, 0.5),
        word("Correct.", 0.6, 1.2),
        word("What", 1.5, 2.1),
        word("else?", 2.1, 2.6),
    ]
    turns = segment_words(words, [(0, 1.8), (2, 2.7)])
    assert [s.text for s in turns] == ["Yes. Correct.", "What else?"]
    assert [w for s in turns for w in s.words] == words


def test_pause_before_a_word_that_starts_before_vad():
    words = [word("Есть?", 0, 1), word("Да.", 1.3, 1.9), word("Точно.", 2, 2.5)]
    turns = segment_words(words, [(0, 1.2), (1.6, 2.6)])
    assert turns[0].end == 1.2
    assert turns[1].start == 1.45


def test_zero_length_word_at_speaker_change_has_a_positive_interval():
    words = [word("Now.", 0, 1), word("7", 1, 1, "B"), word("Done.", 1, 2)]
    turns = segment_words(words)
    assert [s.text for s in turns] == ["Now.", "7", "Done."]
    assert all(s.start < s.end for s in turns)
    assert all(a.end <= b.start for a, b in pairwise(turns))


def test_quiz_turns_keep_both_sides_of_each_pause():
    # Word timestamps can put an onset ahead of the corresponding VAD region.
    words = [
        word("Pilot?", 0, 2.16),
        word("No.", 2.86, 3.46),
        word("Engineer.", 3.54, 4.96),
        word("Being", 5.24, 5.82),
        word("one?", 5.82, 7.68),
        word("No.", 8.32, 8.92),
        word("Geologist.", 8.96, 11.24),
        word("Doctors?", 11.52, 13.56),
        word("Yes.", 14.0, 14.6),
        word("Physician.", 14.62, 16.76),
    ]
    speech = [(0.4, 2.8), (3.3, 5.5), (5.7, 11.4), (11.7, 13.9), (14.4, 17.37)]
    turns = segment_words(words, speech)
    assert [s.text for s in turns] == [
        "Pilot?",
        "No. Engineer.",
        "Being one?",
        "No. Geologist.",
        "Doctors?",
        "Yes. Physician.",
    ]
    assert 5.3 <= turns[1].end <= 5.5
    assert 8 <= turns[2].end <= 8.32
    assert [w for s in turns for w in s.words] == words


def test_unassigned_speech_does_not_expand_turns():
    words = [word("Hello", 10, 11)]
    regions = [(0, 1), (9.9, 11.1), (29, 30)]
    (turn,) = segment_words(words, regions)
    assert (turn.start, turn.end) == (9.9, 11.1)
    words = [word("Hello", 0.2, 0.6), word("world", 10.2, 10.6)]
    turns = segment_words(words, [(0, 1), (4, 5), (10, 11)])
    assert [(s.start, s.end) for s in turns] == [(0, 1), (10, 11)]


def test_contiguous_timestamps_use_acoustic_breaks():
    words = [word("What", 0, 0.5), word("else?", 0.5, 2), word("This.", 2, 3)]
    assert [s.text for s in segment_words(words, [(0, 1.5), (2, 3)])] == [
        "What else?",
        "This.",
    ]


def test_exact_pause_at_nonzero_offset():
    turns = segment_words([word("First.", 0, 0.9), word("Second.", 1.15, 2)])
    assert len(turns) == 2
