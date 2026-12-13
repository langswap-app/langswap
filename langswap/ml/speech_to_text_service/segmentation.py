"""Build dubbing turns from ordered, speaker-labelled ASR words."""

from collections.abc import Sequence
from itertools import pairwise

from langswap.ml.speech_to_text_service.asr_types import Segment

PAUSE_THRESHOLD_SECONDS = 0.25
# Whisper sometimes timestamps a word before its final syllable. Keep a
# little of the following speech in the voice sample when VAD sees no break.
_MAX_TAIL_SECONDS = 0.4
Region = tuple[float, float]


def _voiced_regions(words: list[dict], regions: Sequence[Region]) -> list[Region]:
    """Ignore detector hits that no transcribed word overlaps."""
    active = []
    i = 0
    for start, end in regions:
        while i < len(words) and words[i]["end"] <= start:
            i += 1
        if i < len(words) and words[i]["start"] < end:
            active.append((start, end))
    return active


def _acoustic_breaks(words: list[dict], regions: Sequence[Region]) -> dict[int, Region]:
    """Match each detected silence to a word boundary in one forward scan.

    A timestamp may straddle the silence. Keep that word on the side with
    the smaller inter-word gap, so a sentence opener stays with its phrase.
    """
    breaks = {}
    i = 0
    for (_, end), (start, _) in pairwise(regions):
        middle = (end + start) / 2
        while i < len(words) and words[i]["end"] <= middle:
            i += 1
        if not 0 < i < len(words):
            continue
        word = words[i]
        if word["start"] < middle and i + 1 < len(words):
            before = word["start"] - words[i - 1]["end"]
            after = words[i + 1]["start"] - word["end"]
            # Some recognizers set each end to the next onset. Break ties
            # by assigning the word to the side containing its midpoint.
            midpoint = (word["start"] + word["end"]) / 2
            if after > before or (after == before and midpoint < middle):
                i += 1
        # A word wholly inside VAD silence still has valid decoder times.
        # Never snap a cut past either of its adjacent words.
        if end > words[i - 1]["start"] and start < words[i]["end"]:
            breaks[i] = end, start
    return breaks


def segment_words(words: list[dict], regions: Sequence[Region] = ()) -> list[Segment]:
    """Split on speaker changes and pauses. VAD refines cuts, never word order."""
    if not words:
        return []

    regions = _voiced_regions(words, regions)
    breaks = _acoustic_breaks(words, regions)
    segments = []
    first = 0
    start = words[0]["start"]
    if regions and regions[0][0] < words[0]["end"]:
        start = regions[0][0]

    def emit(stop: int, end: float) -> None:
        group = words[first:stop]
        text = " ".join(w["word"] for w in group).strip()
        if any(c.isalnum() for c in text):
            # Some decoders give a word zero duration at a speaker change.
            # Keep the smallest representable subtitle interval in that case.
            end = max(end, start + 0.001)
            segments.append(
                Segment(
                    text=text,
                    words=group,
                    start=start,
                    end=end,
                    speaker=group[0].get("speaker", "SPEAKER_00"),
                )
            )

    for i, (left, right) in enumerate(pairwise(words), 1):
        last, onset = left["end"], right["start"]
        if i in breaks:
            end, following = breaks[i]
            # Include any early speech the detector missed without erasing a pause.
            following = min(following, max(onset, end + PAUSE_THRESHOLD_SECONDS))
        elif round(onset - last, 6) >= PAUSE_THRESHOLD_SECONDS:
            end = last
            if regions:
                end = min(last + _MAX_TAIL_SECONDS, onset - PAUSE_THRESHOLD_SECONDS)
            following = onset
        elif left.get("speaker", "SPEAKER_00") != right.get("speaker", "SPEAKER_00"):
            end, following = min(last, onset), onset
        else:
            continue
        emit(i, end)
        first = i
        start = max(following, segments[-1].end) if segments else following
    end = words[-1]["end"]
    if regions and regions[-1][1] > words[-1]["start"]:
        end = regions[-1][1]
    emit(len(words), end)
    return segments
