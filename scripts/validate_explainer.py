#!/usr/bin/env python
"""Gate Q1 of the E3 screen: does the COCO explainer find the source's annotated vehicles?

Compares the explainer's detections (scripts/detect_frames.py output on the annotated frames)
with the source's own road-user annotations (COCO JSON, e.g. AAU RainSnow
aauRainSnow-rgb.json). Vehicles are car, bus, truck, motorcycle (AAU: motorbike) and bicycle,
matched class-agnostically (greedy, IoU >= 0.5); only annotated boxes >= 16 px tall count.
Recall is reported per lighting (--sequence-light CSV: sequence, light; only the listed
sequences are used). The vehicle rule (E-veh) stays on only for lightings with recall >= 0.80;
a lighting that fails switches it off there and the screen gets stricter, never looser.

No model is run here. Writes the verdict JSON that scripts/screen_negatives.py requires.

Example:
    python scripts/validate_explainer.py \
        --coco ~/datasets/external/aau_rainsnow/raw/aau-rainsnow_archive/aauRainSnow-rgb.json \
        --image-root ~/datasets/external/aau_rainsnow/raw/aau-rainsnow_archive \
        --explainer ~/firewatch_runs/analysis/e3b_screen_r1/q1_explainer.jsonl \
        --sequence-light ~/firewatch_runs/analysis/e3b_screen_r1/sequence_light.csv \
        --out ~/firewatch_runs/analysis/e3b_screen_r1/q1.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from firewatch.data.screening import (
    Q1_MIN_HEIGHT,
    VEHICLE_CLASSES,
    canonical_class,
    q1_verdict,
    vehicle_recall,
)
from firewatch.utils.paths import ensure_outside_repo, expand_path


def read_jsonl(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[os.path.realpath(r["path"])] = r
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--explainer", type=Path, required=True)
    p.add_argument("--sequence-light", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    out = expand_path(a.out)
    try:
        ensure_outside_repo(out, "Q1 verdict")
        if out.exists():
            raise ValueError(f"output already exists: {out}")
        with expand_path(a.sequence_light).open(newline="", encoding="utf-8") as fh:
            light = {r["sequence"]: r["light"] for r in csv.DictReader(fh)}
        coco = json.loads(expand_path(a.coco).read_text(encoding="utf-8"))
        preds = read_jsonl(expand_path(a.explainer))
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cats = {c["id"]: canonical_class(c["name"]) for c in coco["categories"]}
    gts = defaultdict(list)
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        if cats[ann["category_id"]] in VEHICLE_CLASSES and h >= Q1_MIN_HEIGHT:
            gts[ann["image_id"]].append((x, y, x + w, y + h))
    root = expand_path(a.image_root)
    pairs, images, missing = defaultdict(list), defaultdict(int), []
    for im in coco["images"]:
        seq = Path(im["file_name"]).parent.name
        if seq not in light:
            continue
        path = os.path.realpath(root / im["file_name"])
        rec = preds.get(path)
        if rec is None:
            missing.append(path)
            continue
        boxes = [
            tuple(d["bbox"])
            for d in rec["dets"]
            if canonical_class(d["class_name"]) in VEHICLE_CLASSES
        ]
        pairs[light[seq]].append((gts.get(im["id"], []), boxes))
        images[light[seq]] += 1
    if missing:
        print(
            f"error: {len(missing)} annotated images lack explainer output (e.g. {missing[0]})",
            file=sys.stderr,
        )
        return 2
    if not pairs:
        print("error: no annotated images of the listed sequences", file=sys.stderr)
        return 2
    by_light = {k: {**vehicle_recall(v), "images": images[k]} for k, v in sorted(pairs.items())}
    verdict = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gate": "Q1",
        "coco": str(a.coco),
        "explainer": str(a.explainer),
        "sequences": sorted(light),
        **q1_verdict(by_light),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps({"vehicle_rule": verdict["vehicle_rule"], "by_light": by_light}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
