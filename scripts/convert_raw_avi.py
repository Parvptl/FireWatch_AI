#!/usr/bin/env python
"""Write OpenCV-readable copies of uncompressed (DIB) AVI evaluation videos.

OpenCV 5.0 on the cluster segfaults on raw DIB AVIs, so the application's own video reader
(and the record/replay evaluation built on it) cannot open them. This script decodes such
files with firewatch.data.avi_raw and writes MJPG AVI copies (JPEG quality --quality, same
frame rate and size) to a new directory, with conversions.json recording, per video, the
original and copy SHA-256, frame counts and settings. Originals are never modified; other
videos are skipped (listed as "not_raw").

Example:
    python scripts/convert_raw_avi.py --videos ~/datasets/external/firesense/raw \
        --out ~/datasets/eval_videos/firesense_converted
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from firewatch.data.avi_raw import AviError, iter_frames, probe
from firewatch.utils.paths import ensure_outside_repo, expand_path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--videos", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quality", type=int, default=95)
    a = p.parse_args(argv)
    import cv2

    root, out = expand_path(a.videos), a.out.expanduser()
    try:
        ensure_outside_repo(out, "converted video directory")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        return 2
    records, skipped = [], []
    for v in sorted(root.rglob("*.avi")):
        try:
            info = probe(v)
        except (AviError, OSError):
            info = {"raw": False}
        if not info["raw"]:
            skipped.append(v.relative_to(root).as_posix())
            continue
        rel = v.relative_to(root)
        dst = out / rel.with_name(rel.stem + "_mjpg.avi")
        dst.parent.mkdir(parents=True, exist_ok=True)
        size = (info["width"], abs(info["height"]))
        w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"MJPG"), info["fps"], size)
        w.set(cv2.VIDEOWRITER_PROP_QUALITY, a.quality)
        if not w.isOpened():
            print(f"error: cannot write {dst}", file=sys.stderr)
            return 1
        n = 0
        for img in iter_frames(v, info):
            w.write(img)
            n += 1
        w.release()
        check = cv2.VideoCapture(str(dst))
        m = 0
        while check.read()[0]:
            m += 1
        check.release()
        records.append(
            {
                "original": str(v),
                "original_sha256": sha256(v),
                "copy": str(dst),
                "copy_sha256": sha256(dst),
                "fps": info["fps"],
                "width": size[0],
                "height": size[1],
                "frames_declared": info["frames"],
                "frames_written": n,
                "frames_readable_in_copy": m,
                "codec": "MJPG",
                "jpeg_quality": a.quality,
            }
        )
        print(f"{rel}: {n} frames -> {dst.name} ({m} readable)")
    (out / "conversions.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_root": str(root),
                "converted": records,
                "not_raw": skipped,
                "note": "lossy MJPG copies for evaluation only; originals unchanged",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    bad = [r for r in records if r["frames_readable_in_copy"] != r["frames_written"]]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
