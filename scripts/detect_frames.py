#!/usr/bin/env python
"""Run a YOLO checkpoint over a list of images and write detections.jsonl (E3 screen P1/P2).

Read-only for images and model. One JSON line per image, in input order:

    {"path", "width", "height", "dets": [{"class_name", "confidence", "bbox" (xyxy px),
     "stats" (firewatch.data.image_stats.box_cues, boxes >= --stats-min)}],
     "top_box_stats", "light_blobs" (with --light-blobs)}

The format is a superset of scripts/mine_hard_negatives.py's detections.jsonl, so the miner
can reuse it with --detections (no second inference). A sidecar ``<out>.meta.json`` records
the weights SHA-256, class names and settings.

--expect-classes guards against the wrong checkpoint (e.g. "smoke fire" for the deployed
fire model). --keep-classes drops every other class (e.g. the COCO explainer's vehicles and
traffic lights).

Examples (each needs approval before it runs on project data):
    python scripts/detect_frames.py --images fire_frames.txt --expect-classes smoke fire \
        --weights ~/firewatch_runs/baseline_imgsz960/weights/best.pt --device 0 \
        --out ~/firewatch_runs/analysis/e3b_screen_r1/p1_fire.jsonl
    python scripts/detect_frames.py --images fire_frames.txt \
        --weights ~/firewatch_weights/yolo26s.pt \
        --conf 0.25 --keep-classes car bus truck motorcycle bicycle person "traffic light" \
        --light-blobs --device 0 --out ~/firewatch_runs/analysis/e3b_screen_r1/p2_explainer.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from firewatch.data.image_stats import box_cues, light_blobs
from firewatch.utils.paths import ensure_outside_repo, expand_path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def load_yolo_class():
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    return YOLO


def describe(path: str, result, names: dict, keep: set | None, a) -> dict:
    import cv2

    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"error: cannot read {path}")
    dets = []
    if result.boxes is not None and len(result.boxes):
        for b, p, k in zip(
            result.boxes.xyxy.cpu().tolist(),
            result.boxes.conf.cpu().tolist(),
            result.boxes.cls.cpu().tolist(),
            strict=True,
        ):
            name = names[int(k)]
            if keep is not None and name not in keep:
                continue
            d = {"class_name": name, "confidence": round(p, 4), "bbox": [round(v, 1) for v in b]}
            if p >= a.stats_min:
                d["stats"] = box_cues(img, d["bbox"])
            dets.append(d)
    rec = {"path": path, "height": img.shape[0], "width": img.shape[1], "dets": dets}
    if dets:
        top = max(dets, key=lambda d: d["confidence"])
        rec["top_box_stats"] = top.get("stats") or box_cues(img, top["bbox"])
    if a.light_blobs:
        rec["light_blobs"] = light_blobs(img)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--images", type=Path, required=True, help="text file, one image path per line")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--expect-classes", nargs="+", help="refuse a checkpoint with other classes")
    p.add_argument("--keep-classes", nargs="+", help="keep only these classes")
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--stats-min", type=float, default=0.05, help="box statistics from this conf")
    p.add_argument("--light-blobs", action="store_true", help="record saturated light blobs")
    p.add_argument("--out", type=Path, required=True, help="detections.jsonl (must not exist)")
    a = p.parse_args(argv)

    out = expand_path(a.out)
    try:
        ensure_outside_repo(out, "detections output")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    meta_path = out.with_name(out.name + ".meta.json")
    if out.exists() or meta_path.exists():
        print(f"error: output already exists: {out}", file=sys.stderr)
        return 2
    paths = [x.strip() for x in expand_path(a.images).read_text().splitlines() if x.strip()]
    if not paths or len(set(paths)) != len(paths):
        print("error: the image list is empty or has duplicates", file=sys.stderr)
        return 2
    missing = [x for x in paths if not Path(x).is_file()]
    if missing:
        print(f"error: {len(missing)} images missing (e.g. {missing[0]})", file=sys.stderr)
        return 2
    weights = expand_path(a.weights)
    model = load_yolo_class()(str(weights))
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    ordered = [names[i] for i in sorted(names)]
    if a.expect_classes and ordered != a.expect_classes:
        print(f"error: checkpoint classes {ordered} != {a.expect_classes}", file=sys.stderr)
        return 2
    keep = set(a.keep_classes) if a.keep_classes else None
    if keep and keep - set(ordered):
        print(
            f"error: --keep-classes not in the checkpoint: {sorted(keep - set(ordered))}",
            file=sys.stderr,
        )
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fh:
        for i in range(0, len(paths), a.batch):
            chunk = paths[i : i + a.batch]
            res = model.predict(
                chunk,
                imgsz=a.imgsz,
                conf=a.conf,
                iou=0.7,
                max_det=300,
                device=a.device,
                verbose=False,
            )
            for path, r in zip(chunk, res, strict=True):
                fh.write(json.dumps(describe(path, r, names, keep, a)) + "\n")
            print(f"  scored {min(i + a.batch, len(paths))}/{len(paths)}", flush=True)
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "images": len(paths),
        "images_list": str(a.images),
        "images_list_sha256": sha256(expand_path(a.images)),
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "class_names": ordered,
        "keep_classes": sorted(keep) if keep else None,
        "conf": a.conf,
        "imgsz": a.imgsz,
        "nms_iou": 0.7,
        "stats_min": a.stats_min,
        "light_blobs": a.light_blobs,
        "detections_sha256": sha256(out),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(paths), "out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
