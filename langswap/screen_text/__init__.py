"""Optional on-screen text processing for both fresh and previously dubbed jobs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from time import perf_counter

from .matching import plan

MODES = {
    "off": "Keep original text",
    "hide": "Hide dialogue subtitles",
    "labels": "Translate labels and hide dialogue subtitles",
    "all": "Translate labels and subtitles",
}


def _tracks(video, language, model):
    """Reuse source observations when switching modes, never old translations."""
    from .ocr import detect, resolve_language

    pack = resolve_language(language, model)
    digest = hashlib.sha256()
    with video.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    key = [digest.hexdigest(), pack, 2]
    cache = video.with_name("screen_ocr.json")
    if cache.is_file():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data["key"] == key:
            return data["tracks"], pack, True
    tracks = detect(video, language, ocr_language=pack)
    _save(cache, {"key": key, "tracks": tracks})
    return tracks, pack, False


def _save(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)


def _translate_labels(labels, segments, translate, source, target):
    cache = {}
    for item in labels:
        # Only pass surrounding dialogue to the configured text model. No frames.
        context = [
            [s.text, s.translation]
            for s in segments
            if s.start < item["end"] + 1 and s.end > item["start"] - 1
        ][:3]
        try:
            key = item["source"], tuple(map(tuple, context))
            if key not in cache:
                cache[key] = translate(item["source"], context, source, target)
            translated = cache[key]
        except Exception as exc:
            raise RuntimeError(
                f"Label translation failed for {source} → {target}. "
                "Check your translation backend, or choose Keep original text."
            ) from exc
        if (
            not isinstance(translated, str)
            or not any(c.isalnum() for c in translated)
            or translated.lstrip().startswith(("{", "[{", "```"))
            or not translated.strip()
            or len(translated) > max(120, 5 * len(item["source"]))
        ):
            yield {"id": item["id"], "reason": "Invalid or oversized label translation"}
        elif translated.strip().casefold() == item["source"].strip().casefold():
            yield {"id": item["id"], "reason": "Unchanged label, kept the original"}
        else:
            item["text"] = translated.strip()


def process(
    original,
    destination,
    segments,
    *,
    mode,
    source_language,
    target_language,
    translate_label,
    ocr_language=None,
):
    """Render a separate file and publish only a complete result."""
    original, destination = Path(original), Path(destination)
    if mode not in MODES:
        raise ValueError(
            f"Unknown screen text mode {mode!r}. Choose one of {list(MODES)}."
        )
    if mode == "off":
        return original
    if original.resolve() == destination.resolve():
        raise ValueError("A screen render must not overwrite the clean dub.")
    if not source_language and not ocr_language:
        raise ValueError(
            "OCR needs the source language. Set it explicitly or keep the original text."
        )
    started = perf_counter()
    try:
        from .ocr import language_tag
        from .render import render_video

        tracks, pack, reused = _tracks(
            original, source_language or ocr_language, ocr_language
        )
    except ImportError as exc:
        raise RuntimeError(
            f"Screen text dependencies missing for {source_language} → {target_language}. "
            f"Install the screen extra and system libraries or keep the original text. {exc}"
        ) from exc
    scanned = perf_counter()
    overlays, labels, review = plan(tracks, segments, mode)
    review.extend(
        _translate_labels(
            labels, segments, translate_label, source_language or pack, target_language
        )
    )
    overlays.extend(item for item in labels if "text" in item)
    translated = perf_counter()
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        tmp = Path(directory) / "render.mp4"
        skipped = render_video(
            original, tmp, overlays, target_language=language_tag(target_language)
        )
        review.extend(skipped)
        skipped_ids = {r["id"] for r in skipped}
        os.replace(tmp, destination)
    by_id = {track["id"]: track for track in tracks}
    for issue in review:
        track = by_id[issue["id"]]
        issue.update({key: track[key] for key in ("start", "end", "text", "box")})
    report = {
        "mode": mode,
        "source": source_language,
        "target": target_language,
        "ocr": pack,
        "cached_ocr": reused,
        "tracks": len(tracks),
        "overlays": [
            {k: v for k, v in entry.items() if k != "samples"}
            for entry in overlays
            if entry["id"] not in skipped_ids
        ],
        "review": review,
        "seconds": {
            "ocr": scanned - started,
            "translation": translated - scanned,
            "render": perf_counter() - translated,
        },
    }
    report_path = destination.with_suffix(".screen.json")
    _save(report_path, report)
    logging.getLogger(__name__).info(
        "Screen text report %s (%s regions for review)", report_path, len(review)
    )
    return destination


def render_saved(session, mode, *, ocr_language=None, device=None):
    """The screen-only path never runs ASR, speech translation, TTS or mixing."""
    directory = Path(session.job_dir)
    rendered = session.config.screen_text != "off"
    source = directory / ("dub_without_text.mp4" if rendered else "resulted_video.mp4")
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing original dub at {source}. Complete the dubbing job first."
        )
    if mode == "off" and not (rendered and session.config.watermark):
        return source
    output = directory / f"screen-{mode}.mp4"
    if mode == "off":
        import shutil

        shutil.copyfile(source, output)
    else:
        session.pipeline.apply_screen_text(
            source, output, mode, ocr_language=ocr_language, device=device
        )
    if rendered and session.config.watermark:
        from langswap.ml.ffmpeg import FFmpegClient

        FFmpegClient().add_watermark(str(output), str(output))
    return output
