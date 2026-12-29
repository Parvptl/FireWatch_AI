#!/usr/bin/env python
r"""FireWatch-AI inference: fire and smoke alarms for a video, sequentially and offline.

    python infer.py --source INPUT.mp4 --config config.yaml --output-dir results \
        --device cuda:0 --no-display

--source      a video file, a directory of videos (each processed with fresh temporal state),
              an RTSP/HTTP stream URL, or a camera index (e.g. 0)
--device      cpu | cuda | cuda:N | N | auto | mps   (CUDA unavailable -> CPU, with a warning)
--no-display  accepted for compatibility; no window is ever opened

Writes predictions.jsonl, alarms.jsonl, events.jsonl and run_summary.json to --output-dir.
Exit code 0 when the run completed (also with per-frame warnings), 1 when it failed,
130 when interrupted. No network access is needed or attempted.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
# Never let Ultralytics download, auto-install or phone home.
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_VERBOSE", "false")
os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "firewatch_yolo_cfg")
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--source", required=True, help="video file, directory, stream URL or camera index"
    )
    p.add_argument(
        "--config",
        default=str(ROOT / "config.yaml"),
        help="config.yaml (default: next to infer.py)",
    )
    p.add_argument("--output-dir", required=True, help="directory for the output files")
    p.add_argument(
        "--device", default="auto", help="cpu, cuda, cuda:N, N, auto or mps (default auto)"
    )
    p.add_argument(
        "--source-id",
        default=None,
        help="source_id to write (default: file name without extension)",
    )
    p.add_argument(
        "--no-display", action="store_true", help="no-op: inference never opens a window"
    )
    a = p.parse_args(argv)

    from firewatch.infer import run

    s = run(a.source, a.config, a.output_dir, device=a.device, source_id=a.source_id)
    print(
        f"[firewatch] status={s['status']} videos={len(s['videos'])} "
        f"frames read/processed/skipped="
        f"{s['frames_read']}/{s['frames_processed']}/{s['frames_skipped']} "
        f"alarms={s['alarms_raised']} {s['alarms_by_label']} runtime={s['total_runtime_s']}s "
        f"device={s['device_used']} -> {s['output_dir']}",
        file=sys.stderr,
    )
    for e in s["errors"]:
        print(f"[firewatch] ERROR: {e}", file=sys.stderr)
    for w in s["warnings"]:
        print(f"[firewatch] warning: {w}", file=sys.stderr)
    return {"completed": 0, "completed_with_errors": 0, "interrupted": 130}.get(s["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
