"""Align visible words to the source transcript, then reuse final dubbed text."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        c for c in text if c.isalnum() or unicodedata.category(c).startswith("M")
    )


def _same_block(a, b):
    """Stack simultaneous lines, without merging adjacent columns or a title above a caption."""
    overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
    if overlap < 0.58 * max(a["end"] - a["start"], b["end"] - b["start"]):
        return False
    x, y, w, h = a["box"]
    left, top, width, height = b["box"]
    aligned = min(
        abs(x - left), abs(x + w / 2 - left - width / 2), abs(x + w - left - width)
    )
    return (
        aligned < 0.065
        and max(y, top) - min(y + h, top + height) <= 0.55 * min(h, height) + 0.006
        and min(h, height) >= 0.30 * max(h, height)
        and 0.52 * min(h, height) < abs(y - top) < 1.8 * max(h, height)
    )


def _block(rows):
    return {
        "id": rows[0]["id"],
        "start": min(t["start"] for t in rows),
        "end": max(t["end"] for t in rows),
        "source": "\n".join(t["text"] for t in rows),
        "confidence": min(t["confidence"] for t in rows),
        "boxes": [t["box"] for t in rows],
        "samples": rows[0]["samples"],
    }


def _blocks(tracks, review, segments):
    groups = []
    for track in sorted(tracks, key=lambda t: t["start"]):
        if not normalized(track["text"]) or track["confidence"] < 0.58:
            review.append({"id": track["id"], "reason": "Uncertain OCR"})
            continue
        neighbors = [
            group for group in groups if any(_same_block(line, track) for line in group)
        ]
        rows = [track]
        for neighbor in neighbors:
            groups.remove(neighbor)
            rows.extend(neighbor)
        groups.append(rows)
    for rows in groups:
        rows.sort(key=lambda t: t["box"][1])
        # A heading can be very close to the spoken text on a title card.
        # Keep it independent when the body already matches a complete sentence.
        if len(rows) >= 2:
            body = _block(rows[1:])
            if any(
                seg.end > body["start"]
                and seg.start < body["end"]
                and normalized(seg.text) == normalized(body["source"])
                for seg in segments
            ):
                yield _block(rows[:1])
                rows = rows[1:]
        yield _block(rows)


@dataclass
class _Sentence:
    index: int
    start: float
    end: float
    text: str
    translation: str
    midpoint: float


def _sentences(segments):
    """Split a multi-sentence ASR segment only when the translation preserves boundaries."""
    punctuation = re.compile(r"(?<=[.!?。！？؟।])(?=\s|[^\x00-\x7f])")
    for i, seg in enumerate(segments):
        source = punctuation.split(seg.text.strip())
        target = punctuation.split(seg.translation.strip())
        if len(source) != len(target) or not all(normalized(s) for s in source):
            source, target = [seg.text], [seg.translation]
        for j, (src, dst) in enumerate(zip(source, target)):
            midpoint = seg.start + (seg.end - seg.start) * (j + 0.5) / len(source)
            yield _Sentence(i, seg.start, seg.end, src.strip(), dst.strip(), midpoint)


def _align(block, segments):
    """Return character counts contributed by each simultaneous source segment."""
    text = normalized(block["source"])
    spans = []
    source = ""
    for i, seg in enumerate(segments):
        overlap = min(block["end"], seg.end) - max(block["start"], seg.start)
        if overlap <= 0:
            continue
        start = len(source)
        source += normalized(seg.text)
        spans.append((i, start, len(source)))
    # Repeated words can have different translations. Prefer the nearest exact
    # sentence instead of always taking the first occurrence in the ASR window.
    exact = [i for i, a, b in spans if source[a:b] == text]
    if exact:
        midpoint = (block["start"] + block["end"]) / 2
        best = min(exact, key=lambda i: abs(segments[i].midpoint - midpoint))
        return {best: len(text)}, 1.0
    match = SequenceMatcher(None, text, source, autojunk=False)
    hits = defaultdict(int)
    for _, offset, size in match.get_matching_blocks():
        for i, a, b in spans:
            shared = min(offset + size, b) - max(offset, a)
            if shared > 0:
                hits[i] += shared
    score = sum(hits.values()) / len(text)
    # Scattered shared characters alone do not establish that a sign is dialogue.
    longest = match.find_longest_match().size
    if score < 0.74 or longest < min(len(text), max(3, min(7, len(text) // 3))):
        return {}, longest / len(text)
    return {
        i: n
        for i, n in hits.items()
        if n >= min(3, len(normalized(segments[i].text)), len(text))
    }, score


def _distribute(text, weights):
    """Reflow one ASR segment across successive captions without retranslation."""
    if len(weights) == 1:
        return [text]
    import regex

    # Use word boundaries when available, grapheme boundaries for unspaced text.
    tokens = regex.findall(r"\S+\s*", text)
    if len(tokens) < len(weights):
        # Never slice a lone word or its punctuation into separate captions.
        if not regex.search(r"[\p{Line_Break=ID}\p{Line_Break=SA}]", text):
            return []
        tokens = regex.findall(r"\X", text)
    if len(tokens) < len(weights):
        return []
    ends = [0]
    for k in range(1, len(weights)):
        cut = round(len(tokens) * sum(weights[:k]) / sum(weights))
        start, stop = ends[-1] + 1, len(tokens) - len(weights) + k
        cut = max(start, min(cut, stop))
        # A nearby clause ending usually reads better than a proportional word split.
        boundaries = [
            i
            for i in range(max(start, cut - 2), min(stop, cut + 2) + 1)
            if tokens[i - 1].strip()
            and unicodedata.category(tokens[i - 1].rstrip()[-1]).startswith("P")
        ]
        ends.append(min(boundaries, key=lambda i: abs(cut - i), default=cut))
    ends.append(len(tokens))
    return ["".join(tokens[a:b]).strip() for a, b in pairwise(ends)]


def plan(tracks, segments, mode):
    """Produce caption masks and label translation requests. Preserve doubtful text."""
    segments = list(_sentences(segments))
    review = []
    blocks = list(_blocks(tracks, review, segments))
    matched = defaultdict(list)
    labels = []
    captions = {}
    for block in blocks:
        key = block["id"]
        hits, score = _align(block, segments)
        text = normalized(block["source"])
        x, _, width, _ = block["boxes"][0]
        centered = abs(x + width / 2 - 0.5) < 0.115
        clipped = any(b[0] < 0.003 or b[0] + b[2] > 0.997 for b in block["boxes"])
        full_match = any(
            n >= 0.72 * len(normalized(segments[i].text)) for i, n in hits.items()
        )
        if clipped:
            review.append({"id": key, "reason": "Text touches frame edge"})
        elif hits and (centered or full_match):
            captions[key] = block
            for i, weight in hits.items():
                matched[i].append((key, weight))
        elif (
            (centered and score > 0.48)
            or block["confidence"] < 0.8
            or len(text) < 2
            or block["end"] - block["start"] < 0.45
            or (len(text) <= 4 and width < 0.08)
        ):
            review.append({"id": key, "reason": "Uncertain text or dialogue match"})
        elif mode in ("labels", "all"):
            labels.append(block | {"kind": "label"})

    parts = defaultdict(list)
    incomplete = set()
    for i, matches in sorted(matched.items()):
        matches.sort(key=lambda pair: captions[pair[0]]["start"])
        segment = segments[i]
        weights = [n for _, n in matches]
        chunks = _distribute(segment.translation.strip(), weights)
        if (
            sum(weights) < 0.64 * len(normalized(segment.text))
            or not chunks
            or not all(normalized(c) for c in chunks)
            or len({normalized(captions[k]["source"]) for k, _ in matches})
            < len(matches)
        ):
            incomplete.update(k for k, _ in matches)
            continue
        for (key, _), chunk in zip(matches, chunks):
            parts[key].append((segment.index, chunk))
    overlays = []
    for key, block in captions.items():
        if key in incomplete:
            review.append({"id": key, "reason": "Partial dialogue match"})
            continue
        text = " ".join(chunk for _, chunk in parts[key]) if mode == "all" else ""
        overlays.append(
            block
            | {"kind": "subtitle", "text": text, "segments": [i for i, _ in parts[key]]}
        )
    return overlays, labels, review
