"""Stream local OCR and track text across frames.

The bounded frame reader and overlap/text tracker adapt HaiTiger23's Studio
implementation from LangSwap PR #17 (local_dub/screen_text.py).
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from itertools import islice
from pathlib import Path
from statistics import median

# Six observations per second bound the timing error to ~83 ms for steady text.
SCAN_FPS = 6


def language_tag(language: str) -> str:
    """Canonical BCP 47 tag, preserving a provider's unrecognized language name."""
    from langcodes import Language

    value = language.strip()
    try:
        lang = Language.get(value)
        if lang.is_valid():
            return str(lang)
    except ValueError:
        pass
    try:
        return str(Language.find(value))
    except (LookupError, ValueError):
        return value


def _model_names(source: str):
    """Prefer an installed exact name, then ISO 639 and script-specific variants."""
    from langcodes import Language

    yield source.strip()
    try:
        lang = Language.get(language_tag(source))
        code = lang.to_alpha3()
    except (LookupError, ValueError):
        return
    if code in ("zho", "cmn", "yue"):
        traditional = lang.script == "Hant" or (
            not lang.script and (lang.territory in ("TW", "HK", "MO") or code == "yue")
        )
        yield "chi_tra" if traditional else "chi_sim"
    if lang.script:
        yield f"{code}_{lang.script.lower()}"
    yield code


def resolve_language(source_language: str, ocr_language: str | None = None) -> str:
    """Discover installed packs, including custom models and combinations like rus+eng."""
    try:
        result = subprocess.run(
            ["tesseract", "--list-langs"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"OCR unavailable for {source_language!r}. Check Tesseract and its language data or keep the original text."
        ) from exc
    packs = {
        name.casefold(): name
        for name in result.stdout.splitlines()
        if name and not any(c.isspace() for c in name) and name not in ("osd", "equ")
    }
    if ocr_language:
        required = ocr_language.casefold().split("+")
        if all(name in packs for name in required):
            return "+".join(packs[name] for name in required)
    else:
        for model in _model_names(source_language):
            if model.casefold() in packs:
                return packs[model.casefold()]
    raise RuntimeError(
        f"OCR model unavailable for {source_language!r} (requested {ocr_language or 'auto'}). "
        "Install matching Tesseract data, select an installed model with 'tesseract --list-langs', or keep the original text."
    )


def _overlap(a, b):
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    area = max(0, width) * max(0, height)
    return area / max(1e-9, min(a[2] * a[3], b[2] * b[3]))


def _normalize(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


def _track(frames, fps):
    """Match one line per observation, keeping separate boxes for simultaneous rows."""
    tracks = []
    recent = []
    for index, lines in enumerate(frames):
        time = (index + 0.5) / fps
        recent = [tr for tr in recent if time - tr["samples"][-1]["time"] <= 2.1 / fps]
        used = set()
        for line in lines:
            box = line["box"]
            text = _normalize(line["text"])
            best, score = None, -1
            for track in recent:
                if track["id"] in used:
                    continue
                prev = track["samples"][-1]["box"]
                distance = math.hypot(
                    box[0] + box[2] / 2 - prev[0] - prev[2] / 2,
                    box[1] + box[3] / 2 - prev[1] - prev[3] / 2,
                )
                if distance >= 0.055 and _overlap(box, prev) <= 0.1:
                    continue
                similarity = SequenceMatcher(
                    None, text, _normalize(track["text"])
                ).ratio()
                if similarity >= 0.82 and similarity - distance > score:
                    best, score = track, similarity - distance
            if best is None:
                best = {"id": len(tracks), **line, "samples": []}
                tracks.append(best)
                recent.append(best)
            used.add(best["id"])
            best["samples"].append({"time": round(time, 4), "box": box})
            if line["confidence"] > best["confidence"]:
                best["text"] = line["text"]
                best["confidence"] = line["confidence"]

    results = []
    for tr in tracks:
        samples = tr["samples"]
        # A single noisy detection must never trigger a destructive edit.
        if len(samples) < 2 or tr["confidence"] < 0.80:
            continue
        chars = _normalize(tr["text"])
        if len(chars) <= 2 and tr["confidence"] < 0.9:
            continue
        if len(chars) == 1 and unicodedata.east_asian_width(chars) not in {"W", "F"}:
            continue
        tr["start"] = max(0.0, round(samples[0]["time"] - 0.5 / fps, 3))
        tr["end"] = round(samples[-1]["time"] + 0.5 / fps, 3)
        tr["box"] = [median(coords) for coords in zip(*(s["box"] for s in samples))]
        results.append(tr)
    return results


def _lines(tsv, width, height):
    """Read Tesseract TSV in word order and merge duplicate passes by location."""
    rows = {}
    for row in tsv.splitlines():
        fields = row.split("\t", 11)
        if len(fields) != 12 or fields[0] != "5" or not fields[11].strip():
            continue
        left, top, w, h = map(int, fields[6:10])
        rows.setdefault(tuple(fields[1:5]), []).append(
            (left, top, left + w, top + h, float(fields[10]), fields[11].strip())
        )
    lines = []
    for words in rows.values():
        x0, y0, x1, y1, scores, content = zip(*words)
        confidence = sum(scores) / len(scores) / 100
        text = " ".join(content)
        if confidence < 0.68 or not _normalize(text):
            continue
        x, y = min(x0), min(y0)
        w, h = max(x1) - x, max(y1) - y
        if not 0.01 <= h / height <= 0.25 or y // height != (max(y1) - 1) // height:
            continue
        box = [x / width, (y % height) / height, w / width, h / height]
        lines.append({"text": text, "confidence": round(confidence, 4), "box": box})
    selected = []
    # Prefer complete words when one pass sees only part of the same row.
    for line in sorted(
        lines, key=lambda item: item["confidence"] * len(item["text"]), reverse=True
    ):
        if not any(_overlap(line["box"], prev["box"]) > 0.65 for prev in selected):
            selected.append(line)
    # Sparse OCR can split one line at a wider word gap. Rejoin adjacent
    # fragments sharing a baseline, retaining logical order in RTL scripts.
    merged = []
    for line in sorted(selected, key=lambda line: line["box"][0]):
        x, y, w, h = line["box"]
        for prev in reversed(merged):
            a, b, c, d = prev["box"]
            gap = (x - a - c) * width
            if not (
                0 <= gap <= max(h, d) * height
                and abs(y + h / 2 - b - d / 2) < 0.4 * max(h, d)
            ):
                continue
            prev["box"] = [a, min(y, b), x + w - a, max(b + d, y + h) - min(y, b)]
            texts = [prev["text"], line["text"]]
            if any(unicodedata.bidirectional(c) in {"R", "AL"} for c in prev["text"]):
                texts.reverse()
            prev["text"] = " ".join(texts)
            prev["confidence"] = min(prev["confidence"], line["confidence"])
            break
        else:
            merged.append(line)
    return merged


def _glyphs(gray):
    """Separate high-contrast glyphs from large patches of busy background."""
    import cv2
    import numpy as np

    count, groups, stats, _ = cv2.connectedComponentsWithStats(
        (gray >= 166).astype(np.uint8)
    )
    _, _, width, height, area = stats.T
    keep = (
        (height > 2)
        & (height < gray.shape[0] * 0.13)
        & (width < gray.shape[1] * 0.23)
        & (area > 5)
    )
    contrast = cv2.subtract(gray, cv2.erode(gray, np.ones((7, 7), np.uint8)))
    high = np.bincount(groups[contrast > 112], minlength=count)
    keep &= high > 0.77 * area
    keep[0] = False
    return np.where(keep[groups], 0, 255).astype(np.uint8)


def _recognize(frame, model):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError("Failed to decode an OCR frame.")
    height, width = image.shape
    # On dark title cards, separate bright strokes and saturated colours.
    # Erode colour bleed before reading tightly kerned bold letters.
    if image.mean() < 60:
        color = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
        # A bright cutoff keeps overlaid white words separate from moving
        # faces and hands. Read colour when it is sparse on a neutral field.
        views = [np.where(image > 225, 0, 255).astype(np.uint8)]
        saturated = np.ptp(color, axis=2) > 30
        if 0 < saturated.mean() < 0.15:
            ink = np.where(saturated, 0, 255).astype(np.uint8)
            views.append(cv2.dilate(ink, np.ones((3, 3), np.uint8)))
    else:
        views = [_glyphs(image), _glyphs(255 - image)]
    data = cv2.imencode(".pgm", np.vstack(views))[1].tobytes()
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", model, "--psm", "11", "tsv"],
        input=data,
        capture_output=True,
        timeout=45,
        check=False,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    if result.returncode:
        raise RuntimeError(
            f"OCR failed for {model}: {result.stderr.decode(errors='replace')[-400:]}"
        )
    return _lines(result.stdout.decode(), width, height)


def _frames(stream):
    buffer = bytearray()
    while chunk := stream.read(64 * 1024):
        buffer.extend(chunk)
        while (end := buffer.find(b"\xff\xd9")) >= 0:
            yield bytes(buffer[: end + 2])
            del buffer[: end + 2]
    if buffer:
        raise RuntimeError("Incomplete video frame during OCR.")


def _join_dropouts(tracks, still):
    """Join a missed observation only if both sides of the gap stayed still."""
    # The two inspected edge windows together must cover the entire gap.
    max_gap = 2 / SCAN_FPS + 0.001
    previous = {}
    joined = []
    for i, track in enumerate(tracks):
        text = unicodedata.normalize("NFC", track["text"])
        key = (text, tuple(round(v, 2) for v in track["box"]))
        old = previous.get(key)
        if (
            old is not None
            and (old[0], "end") in still
            and (i, "start") in still
            and 0 < track["start"] - old[1]["end"] <= max_gap
        ):
            merged = old[1]
            merged["end"] = track["end"]
            merged["confidence"] = max(merged["confidence"], track["confidence"])
            merged["samples"].extend(track["samples"])
        else:
            merged = track
            joined.append(merged)
        previous[key] = (i, merged)
    tracks[:] = joined


def _refine_edges(video, tracks):
    """Snap coarse sightings to an actual cut within one sample of each edge.

    Only inspect crops at candidate boundaries. When there is a brief blank
    frame between two captions, the first cut clears the old caption and the
    second introduces the new one. Keep estimates on gradual fades or motion.
    """
    import cv2

    events = sorted(
        (t[key], key, i) for i, t in enumerate(tracks) for key in ("start", "end")
    )
    if not events:
        return
    changes = {event: [] for event in events}
    capture = cv2.VideoCapture(str(video))
    previous = None
    first = 0
    radius = 1 / SCAN_FPS + 0.001  # Include timestamps rounded to milliseconds.
    try:
        while capture.grab():
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            while first < len(events) and events[first][0] < now - radius:
                first += 1
            if first == len(events):
                break
            if events[first][0] > now + radius:
                previous = None
                continue
            ok, frame = capture.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                height, width = gray.shape
                for index in range(first, len(events)):
                    event = events[index]
                    if event[0] > now + radius:
                        break
                    x, y, w, h = tracks[event[2]]["box"]
                    crop = (
                        slice(round(y * height), round((y + h) * height)),
                        slice(round(x * width), round((x + w) * width)),
                    )
                    diff = cv2.absdiff(gray[crop], previous[crop])
                    changes[event].append((cv2.mean(diff)[0], now))
            previous = gray
    finally:
        capture.release()

    still = set()
    for (edge, key, i), pairs in changes.items():
        if len(pairs) < 3:
            continue
        scores = [s for s, _ in pairs]
        # Sum frame differences, so even a single blank frame or a gradual
        # fade can veto a join. Allow only slight compression noise.
        if pairs[0][1] < edge < pairs[-1][1] and sum(scores) < 2:
            still.add((i, key))
        threshold = max(15, 2 * median(scores), 0.7 * max(scores))
        cuts = [t for s, t in pairs if s >= threshold]
        if cuts:
            tracks[i][key] = round(cuts[-1] if key == "start" else cuts[0], 6)
    if still:
        _join_dropouts(tracks, still)


def detect(
    video: Path, source_language: str, *, ocr_language: str | None = None
) -> list[dict]:
    """Scan local video with FFmpeg and Tesseract, keeping only a small batch of frames."""
    model = resolve_language(source_language, ocr_language)
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video),
        "-an",
        "-vf",
        f"fps={SCAN_FPS},scale='min(1280,iw)':-2",
        "-q:v",
        "2",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "pipe:1",
    ]
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as decoder,
        ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool,
    ):

        def observations():
            frames = _frames(decoder.stdout)
            while batch := list(islice(frames, 8)):
                yield from pool.map(lambda frame: _recognize(frame, model), batch)

        try:
            tracks = _track(observations(), SCAN_FPS)
            if decoder.wait():
                errors.seek(0)
                raise RuntimeError(
                    f"Video decoding failed during OCR: {errors.read().decode(errors='replace')[-400:]}"
                )
            _refine_edges(video, tracks)
            return tracks
        finally:
            if decoder.poll() is None:
                decoder.terminate()
