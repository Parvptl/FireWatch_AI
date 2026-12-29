#!/usr/bin/env python
"""Inventory evaluation videos and cache sampled frames for overlap screening (read-only).

For every video under --videos (recursive): SHA-256, readability, fps, frame count,
duration and resolution go to videos.csv, and frames sampled at --fps (default 1 per
second, longest side <= --max-side) are written as JPEG to <out>/frames/<video-id>/.
The cache exists only to check that no evaluation-video frame appears in a training pool
(scripts/check_overlap.py); frames are never used for training.

Example:
    python scripts/extract_video_frames.py --source firesense \
        --videos ~/datasets/external/firesense/raw --out ~/firewatch_runs/analysis/x/firesense
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from firewatch.utils.paths import ensure_outside_repo, expand_path

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".flv",
    ".webm",
    ".3gp",
}


def video_id(path: Path, root: Path) -> str:
    rel = path.relative_to(root).as_posix()
    return hashlib.sha1(rel.encode()).hexdigest()[:12] + "_" + path.stem[:40].replace(" ", "_")


def open_video(path: Path):
    """(metadata, frames(stride)) for one video.

    Uncompressed DIB AVIs are read with firewatch.data.avi_raw (OpenCV 5.0 segfaults on
    them); everything else goes through OpenCV. ``frames(stride)`` yields (index, BGR image)
    for every ``stride``-th frame; ``meta["decoded"]()`` returns the frames decoded so far.
    """
    import cv2

    from firewatch.data.avi_raw import AviError, iter_frames, probe

    state = {"n": 0}
    if path.suffix.lower() == ".avi":
        try:
            info = probe(path)
        except (AviError, OSError, ValueError):
            info = {"raw": False}
        if info["raw"]:
            meta = {
                "decoder": "avi_raw",
                "fps": info["fps"] or 0.0,
                "frame_count": info["frames"],
                "width": info["width"],
                "height": abs(info["height"]),
                "readable": True,
                "decoded": lambda: state["n"],
            }

            def raw_frames(stride):
                for i, img in enumerate(iter_frames(path, info)):
                    state["n"] = i + 1
                    if i % stride == 0:
                        yield i, img

            return meta, raw_frames
    cap = cv2.VideoCapture(str(path))
    meta = {
        "decoder": "opencv",
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "readable": cap.isOpened(),
        "decoded": lambda: state["n"],
    }

    def cv_frames(stride):
        idx = 0
        try:
            while cap.isOpened():
                if idx % stride == 0:
                    ok, img = cap.read()
                    if not ok or img is None:
                        break
                    state["n"] = idx + 1
                    yield idx, img
                elif not cap.grab():
                    break
                else:
                    state["n"] = idx + 1
                idx += 1
        finally:
            cap.release()

    return meta, cv_frames


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True)
    p.add_argument("--videos", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--max-side", type=int, default=640)
    p.add_argument("--max-frames-per-video", type=int, default=0, help="0 = no limit")
    a = p.parse_args(argv)
    import cv2

    root, out = expand_path(a.videos), a.out.expanduser()
    try:
        ensure_outside_repo(out, "frame cache")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        return 2
    videos = sorted(
        q for q in root.rglob("*") if q.is_file() and q.suffix.lower() in VIDEO_EXTENSIONS
    )
    (out / "frames").mkdir(parents=True)
    rows, total = [], 0
    for v in videos:
        vid = video_id(v, root)
        h = hashlib.sha256()
        with v.open("rb") as fh:
            while block := fh.read(1 << 20):
                h.update(block)
        meta, frames = open_video(v)
        fps = meta["fps"]
        row = {
            "source": a.source,
            "video_id": vid,
            "path": str(v),
            "relative_path": v.relative_to(root).as_posix(),
            "sha256": h.hexdigest(),
            "bytes": v.stat().st_size,
            "decoder": meta["decoder"],
            "fps": round(fps, 3),
            "frame_count": meta["frame_count"],
            "width": meta["width"],
            "height": meta["height"],
            "decoded_frames": 0,
            "cached_frames": 0,
            "duration_s": None,
            "readable": meta["readable"],
        }
        stride = max(1, round(fps / a.fps)) if fps > 0 and a.fps > 0 else 1
        fdir = out / "frames" / vid
        fdir.mkdir()
        idx = 0
        for idx, img in frames(stride):
            s = a.max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(
                    img,
                    (int(img.shape[1] * s), int(img.shape[0] * s)),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imwrite(str(fdir / f"{vid}_f{idx:07d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            row["cached_frames"] += 1
            if a.max_frames_per_video and row["cached_frames"] >= a.max_frames_per_video:
                break
        idx = meta["decoded"]()
        row["decoded_frames"] = idx
        row["duration_s"] = round(idx / fps, 2) if fps > 0 else None
        total += row["cached_frames"]
        rows.append(row)
    with (out / "videos.csv").open("x", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["source"])
        wr.writeheader()
        wr.writerows(rows)
    summary = {
        "source": a.source,
        "videos": len(rows),
        "unreadable": sum(not r["readable"] or r["decoded_frames"] == 0 for r in rows),
        "hours": round(sum(r["duration_s"] or 0 for r in rows) / 3600, 3),
        "cached_frames": total,
        "fps": a.fps,
        "max_side": a.max_side,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
