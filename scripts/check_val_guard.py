#!/usr/bin/env python
"""E3 per-run validation guard: compare each seed's val metrics with the deployed checkpoint's.

Inputs are metrics.json files written by scripts/evaluate.py on the val split with
``--fixed-conf 0.35`` (same data YAML, imgsz, NMS IoU and match IoU for every file):

    --reference  the deployed checkpoint's evaluation
    --candidate  one per seed of the arm (repeatable)

A run passes only if mAP50-95 >= reference - 0.010 and fire recall at conf 0.35 (IoU 0.5) >=
reference - 0.02. The arm fails if ANY seed fails; seed means are never used. The guard is a
check, not a model selector: the checkpoint is fixed in advance (last.pt).

Example:
    python scripts/check_val_guard.py \
        --reference ~/firewatch_runs/analysis/e3_guard/deployed/metrics.json \
        --candidate ~/firewatch_runs/e3b-s42/eval/val-last-.../metrics.json \
        --candidate ... --out ~/firewatch_runs/analysis/e3_guard/e3b.json

Exit codes: 0 = every seed passed, 1 = at least one seed failed, 2 = invalid input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from firewatch.evaluation.fixed_conf import (
    GUARD_CONF,
    GUARD_MAX_FIRE_RECALL_DROP,
    GUARD_MAX_MAP_DROP,
    check_guard,
)
from firewatch.training.metadata import utc_now
from firewatch.utils.paths import ensure_outside_repo


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, help="write the verdict as JSON (outside the repository)")
    a = p.parse_args(argv)
    try:
        if a.out:
            ensure_outside_repo(a.out.expanduser(), "guard output")
            if a.out.expanduser().exists():
                raise ValueError(f"output already exists: {a.out}")
        reference = json.loads(a.reference.expanduser().read_text(encoding="utf-8"))
        runs = []
        for c in a.candidate:
            res = check_guard(json.loads(c.expanduser().read_text(encoding="utf-8")), reference)
            runs.append({"metrics": str(c), **res})
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    verdict = {
        "created_utc": utc_now(),
        "reference": str(a.reference),
        "thresholds": {
            "max_map50_95_drop": GUARD_MAX_MAP_DROP,
            "max_fire_recall_drop": GUARD_MAX_FIRE_RECALL_DROP,
            "conf": GUARD_CONF,
        },
        "arm_passed": all(r["passed"] for r in runs),
        "rule": "the arm fails if any seed fails; seed means are not used",
        "runs": runs,
    }
    if a.out:
        a.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
        a.out.expanduser().write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "arm_passed": verdict["arm_passed"],
                "runs": [{"metrics": r["metrics"], "passed": r["passed"]} for r in runs],
            }
        )
    )
    return 0 if verdict["arm_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
