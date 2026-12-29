#!/usr/bin/env python
"""Verify that two training runs are a controlled pair, from their actual records and logs.

Read-only. For each run directory (with its training log, e.g. the SLURM .out file) it
reads args.yaml, firewatch_run.json, results.csv and the log, and checks that the runs are
identical in everything except the training data:

- seed, imgsz, batch, nbs, momentum/lr settings, augmentation and schedule arguments;
- start weights (SHA-256 from firewatch_run.json) and Ultralytics version;
- the optimizer Ultralytics *actually* chose (the "optimizer: ..." log line, including the
  parameter groups), not just ``optimizer: auto`` in args.yaml;
- the optimizer-update budget (batches per epoch x max epochs) within --budget-tolerance;
- the validation split (identical image names digest in both composite views).

Differences in data/epochs/name/project/save_dir are expected and listed, not failed.

Example:
    python scripts/compare_runs.py \
        --run ~/firewatch_runs/e0p_c1v2-s42 --log $LOGS/firewatch-train-1.out \
        --run ~/firewatch_runs/e1_hardneg-s42 --log $LOGS/firewatch-train-2.out
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import yaml

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
OPT = re.compile(r"optimizer:\s+(\w+)\(lr=([0-9.eE-]+), momentum=([0-9.]+)\)(.*)")
SCAN = re.compile(r"train: Scanning .*?(\d+) images, (\d+) backgrounds, (\d+) corrupt")
EXPECTED_DIFFERENT = {"data", "epochs", "name", "project", "save_dir"}


def read_run(run: Path, log: Path) -> dict:
    args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    rec = json.loads((run / "firewatch_run.json").read_text(encoding="utf-8"))
    text = ANSI.sub("", log.read_text(encoding="utf-8", errors="replace"))
    opt = OPT.findall(text)
    scan = SCAN.findall(text)
    epochs_run = 0
    if (run / "results.csv").is_file():
        with (run / "results.csv").open(newline="") as fh:
            epochs_run = sum(1 for _ in csv.DictReader(fh))
    images = int(scan[0][0]) if scan else None
    return {
        "run": str(run),
        "args": args,
        "record": rec,
        "optimizer_lines": [" ".join(x).strip() for x in opt],
        "optimizer": opt[0][:3] if opt else None,
        "train_images_from_log": images,
        "train_backgrounds_from_log": int(scan[0][1]) if scan else None,
        "epochs_run": epochs_run,
        "batches_per_epoch": math.ceil(images / args["batch"]) if images else None,
    }


def compare(a: dict, b: dict, tolerance: float) -> dict:
    fails, notes = [], []
    keys = sorted(set(a["args"]) | set(b["args"]))
    for k in keys:
        va, vb = a["args"].get(k), b["args"].get(k)
        if va != vb:
            (notes if k in EXPECTED_DIFFERENT else fails).append(f"args.{k}: {va!r} != {vb!r}")
    for k in ("start_weights_sha256",):
        if a["record"].get(k) != b["record"].get(k):
            fails.append(f"{k} differs")
    va = a["record"].get("environment", {}).get("packages", {}).get("ultralytics")
    vb = b["record"].get("environment", {}).get("packages", {}).get("ultralytics")
    if va != vb:
        fails.append(f"ultralytics {va} != {vb}")
    if not a["optimizer_lines"] or not b["optimizer_lines"]:
        fails.append("optimizer line not found in a log (cannot verify the actual choice)")
    elif a["optimizer_lines"][-1] != b["optimizer_lines"][-1]:
        fails.append(f"optimizer: {a['optimizer_lines'][-1]!r} != {b['optimizer_lines'][-1]!r}")
    budget = {}
    if a["batches_per_epoch"] and b["batches_per_epoch"]:
        ba = a["batches_per_epoch"] * a["args"]["epochs"]
        bb = b["batches_per_epoch"] * b["args"]["epochs"]
        diff = abs(ba - bb) / max(ba, bb)
        budget = {"a": ba, "b": bb, "relative_difference": round(diff, 5)}
        if diff > tolerance:
            fails.append(f"update budget differs by {diff:.2%} (> {tolerance:.2%})")
    else:
        fails.append("train image count not found in a log (cannot verify the budget)")
    va = (a["record"].get("dataset_view") or {}).get("splits", {}).get("val")
    vb = (b["record"].get("dataset_view") or {}).get("splits", {}).get("val")
    dva, dvb = a["record"].get("dataset_view") or {}, b["record"].get("dataset_view") or {}
    lva = (dva.get("split_lists") or {}).get("val", {}).get("sha256")
    lvb = (dvb.get("split_lists") or {}).get("val", {}).get("sha256")
    if lva is None or lva != lvb:
        fails.append("validation split lists differ or are not recorded")
    if va and vb and va.get("images") != vb.get("images"):
        fails.append("validation image counts differ")
    return {
        "controlled_pair": not fails,
        "failures": fails,
        "expected_differences": notes,
        "update_budget_batches": budget,
        "optimizer_actual": {"a": a["optimizer_lines"][-1:], "b": b["optimizer_lines"][-1:]},
        "train_images": {"a": a["train_images_from_log"], "b": b["train_images_from_log"]},
        "epochs_run": {"a": a["epochs_run"], "b": b["epochs_run"]},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, action="append", required=True)
    p.add_argument("--log", type=Path, action="append", required=True)
    p.add_argument("--budget-tolerance", type=float, default=0.01)
    a = p.parse_args(argv)
    if len(a.run) != 2 or len(a.log) != 2:
        print("error: give exactly two --run and two --log", file=sys.stderr)
        return 2
    runs = [read_run(r.expanduser(), lg.expanduser()) for r, lg in zip(a.run, a.log, strict=True)]
    result = compare(*runs, a.budget_tolerance)
    result["runs"] = [r["run"] for r in runs]
    print(json.dumps(result, indent=2))
    return 0 if result["controlled_pair"] else 1


if __name__ == "__main__":
    sys.exit(main())
