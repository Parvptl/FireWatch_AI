#!/usr/bin/env python
"""Gate Q2 of the E3 screen: how often would the explanation rules explain away real fire?

Runs the P3/P5 explanation rules (firewatch.data.screening.explain_still; E-static is off on
still images) on D-Fire **train** positives with known fire/smoke boxes, using the fire
detector's and the COCO explainer's detections.jsonl for those images (scripts/
detect_frames.py; the explainer run with --light-blobs). Two subsets:

    vehicle_overlap  every positive image where an explainer vehicle box overlaps a
                     ground-truth fire/smoke box (the burning-vehicle case)
    random           a seeded random --random-n (500) of the other positives

A ground-truth box is "explained away" when the detection matching it (same class, IoU >= 0.5,
conf >= 0.10) gets an explanation, i.e. the image could pass the screen as a negative.
Q2 passes with <= 2 % on random and <= 5 % on vehicle_overlap (gated only with >= 50 boxes).
If it fails, the rules may be tightened once before any AAU output and re-tested with
--seed 1 (pre-registration P7); a second failure stops E3-B.

Only images under a ``train/images`` directory are accepted (D-Fire val/test, FIRESENSE and
the professor video are protected and never used). No model is run here.

Example:
    python scripts/canary_screen.py --images dfire_train_positives.txt \
        --fire q2_fire.jsonl --explainer q2_explainer.jsonl --seed 0 \
        --out ~/firewatch_runs/analysis/e3b_screen_r1/q2_seed0.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from firewatch.data.screening import (
    HARD_CONF,
    TRAFFIC_LIGHT,
    VEHICLE_CLASSES,
    canonical_class,
    explain_still,
    explained_away,
    q2_verdict,
)
from firewatch.evaluation.fixed_conf import read_yolo_label
from firewatch.utils.paths import ensure_outside_repo, expand_path


def read_jsonl(path: Path) -> dict[str, dict]:
    out = {}
    with expand_path(path).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[os.path.realpath(r["path"])] = r
    return out


def label_path(image: Path) -> Path:
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def canary_image(path: str, fire: dict, expl: dict, names: list[str]) -> dict:
    w, h = fire["width"], fire["height"]
    gts = [
        (names[c], (b[0] * w, b[1] * h, b[2] * w, b[3] * h))
        for c, b in read_yolo_label(label_path(Path(path)))
    ]
    vehicles = [
        tuple(d["bbox"])
        for d in expl["dets"]
        if canonical_class(d["class_name"]) in VEHICLE_CLASSES
    ]
    if "light_blobs" not in expl:
        raise ValueError(f"{path}: explainer output lacks light_blobs (run with --light-blobs)")
    return {
        "path": path,
        "gts": gts,
        "boxes": fire["dets"],
        "vehicles": vehicles,
        "traffic_lights": [
            tuple(d["bbox"]) for d in expl["dets"] if d["class_name"] == TRAFFIC_LIGHT
        ],
        "light_blobs": [tuple(b) for b in expl["light_blobs"]],
        "width": w,
        "height": h,
    }


def overlaps_vehicle(img: dict) -> bool:
    return any(
        min(g[2], v[2]) > max(g[0], v[0]) and min(g[3], v[3]) > max(g[1], v[1])
        for _, g in img["gts"]
        for v in img["vehicles"]
    )


def image_admitted(img: dict) -> bool:
    """Informational: every hard box of the image explained (it would reach the visual screen)."""
    return all(
        explain_still(d, img)[0] is not None for d in img["boxes"] if d["confidence"] >= HARD_CONF
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--images", type=Path, required=True, help="D-Fire train images, one per line")
    p.add_argument("--fire", type=Path, required=True)
    p.add_argument("--explainer", type=Path, required=True)
    p.add_argument("--class-names", nargs="+", default=["smoke", "fire"])
    p.add_argument("--random-n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    out = expand_path(a.out)
    try:
        ensure_outside_repo(out, "Q2 verdict")
        if out.exists():
            raise ValueError(f"output already exists: {out}")
        paths = [x.strip() for x in expand_path(a.images).read_text().splitlines() if x.strip()]
        bad = [
            x
            for x in paths
            if Path(x).parent.name != "images" or Path(x).parent.parent.name != "train"
        ]
        if bad:
            raise ValueError(f"only train/images paths are allowed (e.g. {bad[0]})")
        fire, expl = read_jsonl(a.fire), read_jsonl(a.explainer)
        images = []
        for x in sorted(set(paths)):
            key = os.path.realpath(x)
            if key not in fire or key not in expl:
                raise ValueError(f"{x}: missing in the fire or explainer detections")
            img = canary_image(x, fire[key], expl[key], a.class_names)
            if img["gts"]:
                images.append(img)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    vehicle = [im for im in images if overlaps_vehicle(im)]
    rest = [im for im in images if not overlaps_vehicle(im)]
    rnd = random.Random(a.seed).sample(rest, min(a.random_n, len(rest)))
    flags = {"vehicle_overlap": [], "random": []}
    rows = []
    for subset, items in (("vehicle_overlap", vehicle), ("random", rnd)):
        for im in items:
            f = explained_away(im)
            flags[subset] += f
            rows.append(
                {
                    "subset": subset,
                    "path": im["path"],
                    "gt_boxes": len(f),
                    "explained_away": sum(f),
                    "image_admitted": image_admitted(im),
                }
            )
    verdict = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gate": "Q2",
        "seed": a.seed,
        "images": {"positives": len(images), "vehicle_overlap": len(vehicle), "random": len(rnd)},
        "fire_detections": str(a.fire),
        "explainer_detections": str(a.explainer),
        "image_admitted_rate": {
            s: round(sum(r["image_admitted"] for r in rows if r["subset"] == s) / n, 4)
            if n
            else None
            for s, n in (("vehicle_overlap", len(vehicle)), ("random", len(rnd)))
        },
        "note": "E-static is off on still images; P4 cannot be tested here",
        **q2_verdict(flags["random"], flags["vehicle_overlap"]),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    with out.with_suffix(".images.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["subset", "path"])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: verdict[k] for k in ("passed", "random", "vehicle_overlap")}))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
