"""langswap command-line entrypoint.

Three subcommands:

    # Run the full pipeline on a LOCAL video file (no S3/AWS) — for dev/testing.
    python main.py local in.mp4 english russian
    python main.py local in.mp4 english --tts omnivoice --stop-after asr

    # Render on-screen text using a finished job's dub.
    python main.py screen data/<id> --screen-text all

    # Run the S3/RunPod-style pipeline from a JSON job file (needs AWS creds).
    python main.py runpod --input-file tests/fixtures/test_input.json

The actual pipeline logic lives in ``langswap.api`` (the importable library used
by ``serverless.py`` and the batch scripts); this file is only the CLI surface.
"""

from __future__ import annotations

import argparse
import logging
import os
import traceback
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("langswap.main")


def _pick_device(want: str) -> str:
    want = (want or "auto").lower()
    if want != "auto":
        return want
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def run_local(
    video: str,
    target_lang: str,
    source_lang: str | None,
    device: str,
    tts_engine: str,
    asr_backend: str,
    translation_backend: str,
    dubbing_algo: str,
    skip_diarization: bool,
    stop_after: str | None,
    screen_text: str = "off",
    ocr_language: str | None = None,
) -> int:
    """Run the pipeline against a local file, one stage at a time, with verbose
    logging.  Intermediate JSON outputs are cached under ``data/<id>/`` so reruns
    skip stages that already succeeded.  Returns a process exit code."""
    from langswap.file_repository import LocalOnlyFileRepository
    from langswap.pipeline_models.models import TranslationPipelineConfig
    from langswap.translation_pipeline import VideoTranslationPipeline, local_job_id

    video_path = Path(video).expanduser().resolve()
    if not video_path.exists():
        log.error("Video not found: %s", video_path)
        return 2

    base_dir = os.environ.get("LANGSWAP_DATA_DIR", "data")
    public_id = local_job_id(video_path, base_dir, source_lang, target_lang)
    repo = LocalOnlyFileRepository(public_id, base_dir)

    resolved_device = _pick_device(device)
    log.info("video=%s id=%s device=%s data_dir=%s",
             video_path, public_id, resolved_device, repo.directory)

    config = TranslationPipelineConfig(
        source_lang=source_lang,
        target_lang=target_lang,
        name=public_id,
        public_id=public_id,
        num_speakers=None,
        source_video_path=str(video_path),
        base_dir=base_dir,
        device=resolved_device,
        tts_model=tts_engine,
        dubbing_algo=dubbing_algo,
        watermark=False,
        skip_diarization=skip_diarization,
        asr_backend=asr_backend,
        translation_backend=translation_backend,
        screen_text=screen_text,
        ocr_language=ocr_language,
    )

    pipeline = VideoTranslationPipeline(config=config, file_repository=repo)
    stages = [
        ("asr", pipeline._generate_asr),
        ("translation", pipeline._generate_translation),
        ("tts", pipeline._generate_speech),
        ("merge", lambda: setattr(pipeline, "video_translation",
                                  pipeline._merge(pipeline.config.dubbing_algo))),
        ("srt", pipeline.generate_srt_files),
    ]

    for name, fn in stages:
        log.info("===== stage start: %s =====", name)
        try:
            fn()
        except Exception:
            log.exception("Stage %s failed", name)
            return 1
        log.info("===== stage done:  %s =====", name)
        if stop_after == name:
            log.info("Stopping after %s as requested.", name)
            break

    out = pipeline.video_translation.processed_video
    if out and out.file_path:
        log.info("OUTPUT VIDEO: %s", out.file_path)
    log.info("OUTPUT DIR:   %s", repo.directory)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langswap", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # local --------------------------------------------------------------
    p_local = sub.add_parser("local", help="Run the pipeline on a local video file (no S3).")
    p_local.add_argument("video", help="Path to the source video.")
    p_local.add_argument("target_lang", nargs="?", default="english")
    p_local.add_argument("source_lang", nargs="?", default=None,
                         help="optional; pipeline auto-detects if omitted")
    p_local.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p_local.add_argument("--tts", default="omnivoice")
    p_local.add_argument("--asr", default="vad")
    p_local.add_argument("--translation", default="llamacpp")
    p_local.add_argument("--dubbing", default="speedup",
                         choices=["speedup", "stretch_whole", "pause_based"])
    p_local.add_argument("--with-diarization", action="store_true",
                         help="enable speaker diarization (off by default for speed)")
    p_local.add_argument("--stop-after", default=None,
                         choices=["asr", "translation", "tts", "merge", "srt"])

    from langswap.screen_text import MODES
    p_screen = sub.add_parser("screen", help="Change on-screen text using an existing dub.")
    p_screen.add_argument("job_dir", type=Path, help="Completed local job directory")
    p_screen.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p_screen.add_argument("--translation", choices=["llamacpp", "openai"],
                          help="Override the saved backend for labels in this export only")
    for command in (p_local, p_screen):
        command.add_argument("--screen-text", choices=MODES, default="off",
                             required=command is p_screen, help="On-screen text processing mode")
        command.add_argument("--ocr-language", help="Tesseract language pack override, e.g. rus+eng")

    # runpod -------------------------------------------------------------
    p_runpod = sub.add_parser("runpod", help="Run the S3/RunPod pipeline from a JSON job file.")
    p_runpod.add_argument("--input-file", default="tests/fixtures/test_input.json",
                          help="JSON file with a top-level 'input' key.")

    return parser


def main() -> int:
    args = _build_parser().parse_args()

    if args.command == "local":
        try:
            return run_local(
                video=args.video,
                target_lang=args.target_lang,
                source_lang=args.source_lang,
                device=args.device,
                tts_engine=args.tts,
                asr_backend=args.asr,
                translation_backend=args.translation,
                dubbing_algo=args.dubbing,
                skip_diarization=not args.with_diarization,
                stop_after=args.stop_after,
                screen_text=args.screen_text,
                ocr_language=args.ocr_language,
            )
        except Exception:
            log.exception("Fatal error")
            traceback.print_exc()
            return 1

    if args.command == "screen":
        from langswap import editor
        from langswap.screen_text import render_saved
        folder = args.job_dir.expanduser().resolve()
        session = editor.load_job(str(folder.parent), folder.name)
        if args.translation:
            session.config.translation_backend = args.translation
        result = render_saved(session, args.screen_text, ocr_language=args.ocr_language,
                              device=_pick_device(args.device))
        log.info("OUTPUT VIDEO: %s", result)
        return 0

    if args.command == "runpod":
        from langswap.api import test_video_translation_local
        test_video_translation_local(args.input_file)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
