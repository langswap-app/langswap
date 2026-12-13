"""Conservative second pass for isolated words missed by beam search."""

import logging
from bisect import bisect_right

from langswap.ml.speech_to_text_service.asr_types import PAUSE_THRESHOLD_SECONDS

logger = logging.getLogger(__name__)

# A whole-clip beam search can skip a brief response between two fluent phrases.
# Revisit only internal gaps with speech and keep the first pass as the authority.
_SAMPLE_RATE = 16000
_CONTEXT_SECONDS = 4.0
_WINDOW_SECONDS = 30.0  # One Whisper window, including both anchors.


def _overlap_ms(start, end, region):
    # VAD times are rounded. Compare durations in ms, independent of file position.
    return round(1000 * (min(end, region[1]) - max(start, region[0])))


def _reply_windows(words, regions):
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
    return "".join(c for c in text.casefold() if c.isalnum())


def _match_reply(retry, offset, left, right, speech):
    """Accept one new word only when its two neighbours agree in text and time."""
    before, after = _word_key(left["word"]), _word_key(right["word"])
    if not before or not after:
        return None
    for a, word, b in zip(retry, retry[1:], retry[2:]):
        if (
            abs(offset + a.end - left["end"]) > PAUSE_THRESHOLD_SECONDS
            or abs(offset + b.start - right["start"]) > PAUSE_THRESHOLD_SECONDS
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
                "recovered": True,
            }
    return None


def recover_short_replies(model, audio, language, words, regions):
    """Try greedy decoding with context. Never replace existing words or timings."""
    insertions = {}
    for start, end, gaps in _reply_windows(words, regions):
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
                "Short reply check failed, keeping first pass", exc_info=True
            )
            break
        for i, speech in gaps:
            reply = _match_reply(
                retry, offset / _SAMPLE_RATE, words[i - 1], words[i], speech
            )
            if reply is not None:
                insertions[i] = reply
    if not insertions:
        return words
    logger.info("Recovered %d short words in speech gaps", len(insertions))
    result = []
    for i, word in enumerate(words):
        if i in insertions:
            result.append(insertions[i])
        result.append(word)
    return result


def split_at_replies(buckets, regions):
    """Preserve pauses around recovered turns in the temporary VAD buckets."""
    pause = PAUSE_THRESHOLD_SECONDS
    previous_end = -pause
    for j, ((start, end), bucket) in enumerate(zip(regions, buckets)):
        if not bucket:
            continue
        if bucket[0].get("recovered"):
            # VAD may miss the beginning of a very short word.
            start = min(start, max(bucket[0]["start"], previous_end + pause))
        first = 0
        for i in range(1, len(bucket)):
            word = bucket[i]
            if not (word.get("recovered") or bucket[first].get("recovered")):
                continue
            last, onset = bucket[i - 1]["end"], word["start"]
            if not (start < last and last + pause <= onset < end):
                continue

            # A word straddling the next VAD boundary after a pause belongs
            # with the next phrase. Preserve the actual speech edge here.
            if i == len(bucket) - 1 and j + 1 < len(regions):
                next_start = regions[j + 1][0]
                if word["end"] > next_start:
                    buckets[j + 1].insert(0, bucket.pop())
                    end = min(end, next_start - pause)
                    break

            # Whisper can timestamp word endings early. Leave up to 400 ms
            # for the final syllable in the voice sample, without eating the pause.
            cut = min(last + 0.4, onset - pause)
            yield start, cut, bucket[first:i]
            first, start = i, onset
        yield start, end, bucket[first:]
        previous_end = end
