"""Command-line runner (no dashboard).

Examples
--------
    python -m scripts.run_cli --source 0 --profile webcam
    python -m scripts.run_cli --source sample --max-frames 300 --save
    python -m scripts.run_cli --source data/drone.mp4 --profile aerial --no-display --output out/drone.mp4
    python -m scripts.run_cli --list-samples
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.config import device_label, load_config, resolve_path  # noqa: E402
from src.storage import StorageSink, storage_backend_name  # noqa: E402
from src.tracker import VisionPipeline  # noqa: E402
from src.video_source import SAMPLE_FILES, open_source  # noqa: E402
from src.viz import draw_overlay  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SkySight AI CLI - detect, track, re-identify and store.")
    p.add_argument("--source", default="0", help="webcam index (0), video file, stream URL, or 'sample'")
    p.add_argument("--profile", default="webcam", help="camera profile from config.yaml (webcam | aerial)")
    p.add_argument("--config", default=None, help="path to config.yaml (default: project config.yaml)")
    p.add_argument("--model", default=None, help="override YOLO model path (default: yolo11n.pt)")
    p.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:0 | mps")
    p.add_argument("--conf", type=float, default=None, help="detection confidence threshold")
    p.add_argument("--imgsz", type=int, default=None, help="inference image size")
    p.add_argument("--reid-threshold", type=float, default=None, help="cosine similarity threshold for Re-ID")
    p.add_argument("--no-reid", action="store_true", help="disable person re-identification")
    p.add_argument("--save", action=argparse.BooleanOptionalAction, default=None,
                   help="store the session in the database (default: from config)")
    p.add_argument("--output", default=None, help="write the annotated video to this path (e.g. out/demo.mp4)")
    p.add_argument("--show-speed", action="store_true", help="include px/s speed in box labels")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until source ends)")
    p.add_argument("--no-display", action="store_true", help="do not open a preview window")
    p.add_argument("--list-samples", action="store_true", help="list bundled sample clips and exit")
    p.add_argument("--verbose", action="store_true", help="enable debug logging")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.list_samples:
        for name, desc in SAMPLE_FILES.items():
            print(f"  {name:36s} {desc}")
        return 0

    overrides: dict = {}
    if args.model:
        overrides["model_path"] = args.model
    if args.device:
        overrides["device"] = args.device
    if args.conf is not None:
        overrides["conf"] = args.conf
    if args.imgsz:
        overrides["imgsz"] = args.imgsz
    reid_over = {}
    if args.no_reid:
        reid_over["enabled"] = False
    if args.reid_threshold is not None:
        reid_over["threshold"] = args.reid_threshold
    if reid_over:
        overrides["reid"] = reid_over
    if args.save is not None:
        overrides["storage"] = {"enabled": args.save}

    cfg = load_config(args.profile, path=args.config, overrides=overrides)

    pipeline = VisionPipeline(cfg)
    pipeline.load()

    source = open_source(args.source, cfg)
    print(f"Source  : {source.label}  ({source.width}x{source.height} @ {source.fps:.1f} fps, {'live' if source.is_live else 'file'})")
    print(f"Profile : {cfg.profile} | Device: {device_label(pipeline.device)} | ReID: {pipeline.embedder.describe() if pipeline.embedder else 'off'}")

    sink = None
    started_unix = time.time()
    if cfg.storage.enabled:
        sink = StorageSink(cfg.storage)
        sink.start_session(pipeline.session_id, pipeline.session_meta(source.label), started_unix=started_unix)
        pipeline.attach_sink(sink)
        print(f"Storage : {storage_backend_name()} (session {pipeline.session_id})")

    writer = None
    out_path = None
    display = not args.no_display

    started = time.perf_counter()
    try:
        while True:
            ok, frame, ts = source.read()
            if not ok:
                break
            result = pipeline.process_frame(frame, ts)

            annotated = draw_overlay(frame, result, show_trails=True, show_hud=True, show_speed=args.show_speed)

            if args.output:
                if writer is None:
                    out_path = resolve_path(args.output)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    fps = source.fps if not source.is_live else 20.0
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(annotated)

            if display:
                cv2.imshow("SkySight AI (press q to quit)", annotated)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            if result.frame_idx % 30 == 0 or result.frame_idx == 1:
                print(
                    f"frame {result.frame_idx:5d} | {result.fps:5.1f} fps | active {result.active_objects:2d} | "
                    f"IDs {result.total_identities:3d} | REID {result.reid_matches:3d} | {result.latency_ms:5.1f} ms",
                    flush=True,
                )
            if args.max_frames and result.frame_idx >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\nInterrupted - finishing up...")
    finally:
        source.close()
        if display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        if writer is not None:
            writer.release()
        summary = pipeline.summary()
        if sink is not None:
            sink.end_session(
                pipeline.session_id,
                pipeline.session_meta(source.label),
                started_unix,
                summary,
                pipeline.gallery.identities,
                pipeline.trajectories,
            )
            sink.close()
            if sink.errors:
                print(f"Storage warnings: {sink.errors} failed writes (last: {sink.last_error})")

    elapsed = time.perf_counter() - started
    print("\n=== Session summary ===")
    print(f"  Session ID        : {summary['session_id']}")
    print(f"  Frames processed  : {summary['frames_processed']}  in {elapsed:.1f}s  ({summary['fps_avg']} fps)")
    print(f"  Unique identities : {summary['total_identities']}")
    print(f"  Re-ID matches     : {summary['reid_matches']}")
    print(f"  Embedder          : {summary['embedder']}")
    if out_path is not None:
        print(f"  Annotated video   : {out_path}")
    if sink is not None:
        print(f"  Stored rows       : {sink.rows_written} -> {sink.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
