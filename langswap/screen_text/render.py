"""Burn translated overlays while keeping every packet of the finished dub.

Motion smoothing, glyph masks and local background repair are adapted from
HaiTiger23's Studio (LangSwap #17, local_dub/screen_style.py).
"""

from __future__ import annotations

import math
import shutil
import unicodedata
from functools import lru_cache
from pathlib import Path

import av
import cv2
import numpy as np
import skia


@lru_cache(maxsize=4096)
def _font_for(character, locale):
    """Skia uses Fontconfig on Linux and Core Text on macOS."""
    code = ord(character)
    face = skia.FontMgr.RefDefault().matchFamilyStyleCharacter(
        "sans-serif", skia.FontStyle.Bold(), [locale], code
    )
    if (
        face is None
        or face.getFamilyName().lower().endswith("lastresort")
        or not face.unicharToGlyph(code)
    ):
        raise ValueError(f"No installed font for U+{code:04X}")
    return face.getFamilyName()


def _layout(text, language, width, height, size, prefer_single):
    """Use ICU line breaking, bidi resolution and shaping, including fallback fonts."""
    locale = language.replace("_", "-").lower()
    if len(locale.split("-")[0]) not in (2, 3):
        locale = "und"
    families = []
    for char in dict.fromkeys(text):
        if (
            char.isspace()
            or unicodedata.category(char) == "Cf"
            or "\ufe00" <= char <= "\ufe0f"
        ):
            continue
        family = _font_for(char, locale)
        if family not in families:
            families.append(family)

    # SkParagraph defaults to an LTR paragraph. Embed RTL paragraphs so neutral
    # punctuation and isolated digits stay on the intended side of a sentence.
    first = next(
        (
            unicodedata.bidirectional(c)
            for c in text
            if unicodedata.bidirectional(c) in {"L", "R", "AL"}
        ),
        "L",
    )
    if first in {"R", "AL"}:
        text = "\n".join("\u202b" + row + "\u202c" for row in text.splitlines())
    fonts = skia.textlayout.FontCollection()
    fonts.setDefaultFontManager(skia.FontMgr.RefDefault())
    style = skia.textlayout.TextStyle()
    style.setFontFamilies(families)
    style.setFontStyle(skia.FontStyle.Bold())
    style.setColor(skia.ColorWHITE)
    style.setLocale(locale)
    para = skia.textlayout.ParagraphStyle()
    para.setTextAlign(skia.textlayout.TextAlign.kCenter)
    icu = skia.Unicode.ICU_Make()
    if icu is None:
        raise RuntimeError("Screen text requires Skia with ICU text shaping.")
    minimum = max(10, round(size * 0.68))
    for px in range(size, minimum - 1, -1):
        style.setFontSize(px)
        para.setTextStyle(style)
        builder = skia.textlayout.ParagraphBuilder.make(para, fonts, icu)
        builder.addText(text)
        layout = builder.Build()
        layout.layout(width)
        if (
            prefer_single
            and px > minimum
            and layout.MaxIntrinsicWidth > width
            and layout.MaxIntrinsicWidth * minimum <= width * px
        ):
            continue
        if layout.LongestLine <= width + 0.5 and layout.Height <= height:
            return layout, px
    raise ValueError("Translation does not fit the available screen area")


def _tile(text, language, width, height, line_height, subtitle, box_width=None):
    """Shape once per occurrence. A short line should not resize between frames."""
    size = max(
        12, round(min(height * (0.057 if subtitle else 0.105), line_height * 1.28))
    )
    width_limit = int(width * 0.9)
    if not subtitle and box_width:
        width_limit = min(width_limit, round(max(width * 0.2, box_width * 1.04)))
    layout, px = _layout(
        text, language, width_limit, int(height * 0.25), size, "\n" not in text
    )
    # Leave room for ink outside the font's reported advance and for accents.
    surface = skia.Surface(width_limit + 2 * px, math.ceil(layout.Height) + 2 * px)
    layout.paint(surface.getCanvas(), px, px)
    alpha = surface.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)[:, :, 3]
    x, y, w, h = cv2.boundingRect(np.ascontiguousarray(alpha))
    if not w or not h:
        raise ValueError("No visible glyphs in translation")
    pad = max(3, px // 4)
    if w + 2 * pad >= width or h + 2 * pad >= height:
        raise ValueError("Text would extend beyond the video frame")
    fill = cv2.copyMakeBorder(
        alpha[y : y + h, x : x + w], pad, pad, pad, pad, cv2.BORDER_CONSTANT
    )
    radius = max(1, round(px * 0.08))
    outline = cv2.dilate(
        fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    )
    # White ink, near-black stroke. Pixels outside of the strokes remain clear.
    return fill[:, :, None].astype(np.float32) / 255, outline[:, :, None].astype(
        np.float32
    ) / 255


def _mask(crop, line_height):
    """Keep the mask local to strokes and the edges of solid text outlines."""
    _, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV))
    radius = max(2, min(7, round(line_height * 0.14)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    white = ((saturation < 85) & (value > 188)).astype(np.uint8)
    near_dark = cv2.dilate((value < 155).astype(np.uint8), disk)
    if white.mean() < 0.52 and (white & near_dark).mean() > 0.025:
        return cv2.dilate(white * 255, disk)
    # Dark, colored or low-contrast lettering on a light background.
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    span = min(41, max(5, round(line_height * 0.52))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (span, span))
    edges = cv2.max(
        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel),
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel),
    )
    return cv2.dilate((edges > 20).astype(np.uint8) * 255, disk)


def _repair(frame, box):
    """Inpaint the lettering using a border of unmasked pixels around it."""
    height, width = frame.shape[:2]
    x, y, w, h = np.asarray(box) * (width, height, width, height)
    margin = max(4, round(h * 0.25))
    left, top = max(0, round(x) - margin), max(0, round(y) - margin)
    right = min(width, round(x + w) + margin)
    bottom = min(height, round(y + h) + margin)
    if right <= left or bottom <= top:
        return
    pad = max(6, margin)
    roi = frame[max(0, top - pad) : bottom + pad, max(0, left - pad) : right + pad]
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    i, j = min(top, pad), min(left, pad)
    mask[i : i + bottom - top, j : j + right - left] = _mask(
        frame[top:bottom, left:right], h
    )
    if not np.any(mask):
        return
    clean = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA)
    alpha = cv2.GaussianBlur(mask, (0, 0), 0.9)[:, :, None].astype(np.float32) / 255
    roi[:] = roi * (1 - alpha) + clean * alpha


def _motion(samples):
    """Suppress OCR jitter but allow an intentionally moving label to travel."""
    if len(samples) < 2:
        return None
    samples = sorted(samples, key=lambda s: s["time"])
    times = np.array([s["time"] for s in samples])
    boxes = np.array([s["box"] for s in samples])
    centers = boxes[:, :2] + boxes[:, 2:] * 0.5
    if np.max(np.ptp(centers, axis=0)) < 0.035:
        return None
    filtered = np.stack(
        [np.median(centers[max(0, i - 1) : i + 2], axis=0) for i in range(len(times))]
    )
    filtered[[0, -1]] = centers[[0, -1]]
    return times, filtered - np.median(centers, axis=0)


def _reflow(text, boxes):
    """Respect two visible rows, including short second lines on a backing plate."""
    if len(boxes) != 2 or "\n" in text or len(text.split()) < 4:
        return text
    first, second = sorted(boxes, key=lambda box: box[1])
    if second[1] - first[1] < first[3] * 0.7:
        return text
    ideal = len(text) * min(0.73, max(0.27, first[2] / (first[2] + second[2])))
    cut = min(
        (i for i, c in enumerate(text) if c.isspace()),
        key=lambda i: abs(i - ideal) - (3 if text[i - 1] in ",.?!:;—" else 0),
    )
    return text[:cut] + "\n" + text[cut + 1 :]


def _prepare(overlays, language, width, height):
    planned, review = [], []
    for entry in sorted(overlays, key=lambda r: r["start"]):
        boxes = np.array(entry["boxes"], dtype=float)
        subtitle = entry["kind"] == "subtitle"
        motion = None if subtitle else _motion(entry.get("samples", []))
        tile = None
        if entry["text"]:
            try:
                tile = _tile(
                    _reflow(entry["text"], boxes) if subtitle else entry["text"],
                    language,
                    width,
                    height,
                    np.median(boxes[:, 3]) * height,
                    subtitle,
                    max(boxes[:, 2]) * width,
                )
            except ValueError as exc:
                review.append(
                    {"id": entry["id"], "reason": f"Rendering {language}: {exc}"}
                )
                continue
        anchor = (
            boxes[:, :2].min(axis=0) + (boxes[:, :2] + boxes[:, 2:]).max(axis=0)
        ) / 2
        planned.append((entry, boxes, motion, tile, anchor))
    return planned, review


def _panel(frame, boxes, tile, anchor):
    """Replace a flat backing plate as a whole instead of inpainting its edges."""
    height, width = frame.shape[:2]
    lo = boxes[:, :2].min(axis=0)
    hi = (boxes[:, :2] + boxes[:, 2:]).max(axis=0)
    x, y = np.rint(lo * (width, height)).astype(int)
    right, bottom = np.rint(hi * (width, height)).astype(int)
    crop = frame[max(y, 0) : bottom, max(x, 0) : right]
    if not crop.size:
        return False
    # A flat area with contrasting white letters. Busy backgrounds use the
    # stroke-local mask instead to avoid painting over unrelated scenery.
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    peak = np.bincount((gray // 16).ravel())
    if (
        peak.max() < 0.44 * gray.size
        or peak.argmax() > 6
        or (gray > 185).mean() < 0.035
    ):
        return False
    color = tuple(int(c) for c in np.median(crop[gray // 16 == peak.argmax()], axis=0))
    if tile is None:
        # Hide the lettering, retaining the original plate. Inpainting a small
        # OCR crop can pull the bright edge of a glyph back into its interior.
        for bx, by, bw, bh in boxes:
            margin = max(4, round(bh * height * 0.38))
            left = max(0, round(bx * width) - 7)
            top = max(0, round(by * height) - margin)
            right = round((bx + bw) * width) + 7
            bottom = round((by + bh) * height) + margin
            patch = frame[top:bottom, left:right]
            light = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) > 155
            mask = cv2.dilate(light.astype(np.uint8), np.ones((5, 5), np.uint8))
            # Restrict edits to the plate. A loose OCR box can include bright
            # objects above and below the caption, especially on two-line cues.
            delta = cv2.absdiff(patch, color)
            plate = (delta.max(axis=2) <= 14).astype(np.uint8)
            plate = cv2.morphologyEx(plate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(
                plate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(plate, contours, -1, 1, cv2.FILLED)
            mask[plate == 0] = 0
            patch[mask > 0] = color
        return True
    cx, cy = np.rint(anchor * (width, height)).astype(int)
    th, tw = tile[0].shape[:2]
    half_width = round(max((right - x) / 2 + width * 0.027, tw / 2 + width * 0.01))
    half_height = round(max((bottom - y) / 2 + height * 0.024, th / 2 + height * 0.005))
    radius = max(3, round(height * 0.012))
    x0, x1 = cx - half_width, cx + half_width
    y0, y1 = cy - half_height, cy + half_height
    cv2.rectangle(frame, (x0 + radius, y0), (x1 - radius, y1), color, -1)
    cv2.rectangle(frame, (x0, y0 + radius), (x1, y1 - radius), color, -1)
    for x in (x0 + radius, x1 - radius):
        for y in (y0 + radius, y1 - radius):
            cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)
    return True


def _composite(frame, now, active):
    height, width = frame.shape[:2]
    draw = []
    for entry, boxes, motion, tile, anchor in active:
        if motion is not None:
            times, offsets = motion
            shift = np.array(
                [np.interp(now, times, offsets[:, axis]) for axis in range(2)]
            )
            boxes = boxes + [*shift, 0, 0]
            anchor = anchor + shift
        if not (entry["kind"] == "subtitle" and _panel(frame, boxes, tile, anchor)):
            for box in boxes:
                _repair(frame, box)
        if tile is not None:
            draw.append((tile, anchor))
    # All masks first so overlapping boxes cannot erase an already painted line.
    for (ink, outline), (cx, cy) in draw:
        h, w = ink.shape[:2]
        x = min(max(0, round(cx * width - w / 2)), width - w)
        y = min(max(0, round(cy * height - h / 2)), height - h)
        region = frame[y : y + h, x : x + w]
        region[:] = (region * (1 - outline) + 15 * outline) * (1 - ink) + 255 * ink


def render_video(
    source: Path, destination: Path, overlays: list[dict], *, target_language: str
) -> list[dict]:
    """Process by presentation time. Keep the dub's audio compressed and untouched."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError(
            "Screen text needs a separate output to preserve the original dub."
        )
    if not overlays:
        shutil.copyfile(source, destination)
        return []
    with av.open(str(source)) as probe:
        first = next(probe.decode(video=0))
        turns = first.rotation // 90
        width, height = first.width, first.height
        if turns % 2:
            width, height = height, width
    planned, review = _prepare(overlays, target_language, width, height)
    if not planned:
        shutil.copyfile(source, destination)
        return review

    with (
        av.open(str(source)) as original,
        av.open(
            str(destination), "w", format="mp4", options={"movflags": "+faststart"}
        ) as result,
    ):
        video = original.streams.video[0]
        output = result.add_stream(
            "libx264",
            rate=video.guessed_rate or video.average_rate,
            options={"crf": "17", "preset": "veryfast"},
        )
        output.width, output.height = width, height
        output.pix_fmt = "yuv420p" if (width | height) % 2 == 0 else "yuv444p"
        output.codec_context.time_base = video.time_base
        audio = {
            a.index: result.add_stream_from_template(a) for a in original.streams.audio
        }
        timeline = iter(planned)
        pending = next(timeline)
        active = []
        for packet in original.demux(video, *original.streams.audio):
            if packet.stream.type == "audio":
                if packet.dts is not None:
                    packet.stream = audio[packet.stream.index]
                    result.mux(packet)
                continue
            for frame in packet.decode():
                now = float((frame.pts - (video.start_time or 0)) * frame.time_base)
                while pending is not None and pending[0]["start"] <= now:
                    active.append(pending)
                    pending = next(timeline, None)
                active = [event for event in active if event[0]["end"] > now]
                if active or turns:
                    rgb = np.ascontiguousarray(
                        np.rot90(frame.to_ndarray(format="rgb24"), turns)
                    )
                    _composite(rgb, now, active)
                    processed = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    processed.pts, processed.time_base = frame.pts, frame.time_base
                    frame = processed
                result.mux(output.encode(frame))
        result.mux(output.encode())
    return review
