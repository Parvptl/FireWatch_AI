#!/usr/bin/env python
"""Compare an inference output directory with the expected one (verification example).

    python scripts/compare_outputs.py EXPECTED_DIR ACTUAL_DIR [--conf-tol 0.02]

Exact: alarm labels, event ids and decision/onset times; processed frame indices and timestamps;
frame counts and status in run_summary.json. Tolerant: confidences (GPU vs CPU numerics), and
detections near the 0.25 output threshold. Exit code 0 = match, 1 = mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("expected")
    p.add_argument("actual")
    p.add_argument("--conf-tol", type=float, default=0.02)
    a = p.parse_args()
    e, r = Path(a.expected), Path(a.actual)
    bad: list[str] = []

    se, sr = (json.loads((d / "run_summary.json").read_text()) for d in (e, r))
    for k in (
        "status",
        "frames_read",
        "frames_processed",
        "frames_skipped",
        "alarms_raised",
        "alarms_by_label",
    ):
        if se[k] != sr[k]:
            bad.append(f"run_summary.{k}: expected {se[k]!r}, got {sr[k]!r}")

    ae, ar = jl(e / "alarms.jsonl"), jl(r / "alarms.jsonl")
    if len(ae) != len(ar):
        bad.append(f"alarms: expected {len(ae)}, got {len(ar)}")
    for x, y in zip(ae, ar, strict=False):
        for k in ("source_id", "event_id", "label", "decision_timestamp_s", "estimated_onset_s"):
            if x.get(k) != y.get(k):
                bad.append(f"alarm {x['event_id']}: {k} expected {x.get(k)!r}, got {y.get(k)!r}")
        if abs(x["confidence"] - y["confidence"]) > a.conf_tol:
            bad.append(f"alarm {x['event_id']}: confidence {x['confidence']} vs {y['confidence']}")

    pe, pr = jl(e / "predictions.jsonl"), jl(r / "predictions.jsonl")
    if [(x["frame_index"], x["timestamp_s"]) for x in pe] != [
        (x["frame_index"], x["timestamp_s"]) for x in pr
    ]:
        bad.append("predictions: processed frame indices/timestamps differ")
    else:
        drift = 0
        for x, y in zip(pe, pr, strict=True):
            cx = sorted((d["label"], d["confidence"]) for d in x["predictions"])
            cy = sorted((d["label"], d["confidence"]) for d in y["predictions"])
            same = len(cx) == len(cy) and all(
                lx == ly and abs(px - py) <= a.conf_tol
                for (lx, px), (ly, py) in zip(cx, cy, strict=True)
            )
            if not same:
                # tolerate boxes that cross the output threshold by numerical noise
                near = [
                    d
                    for d in x["predictions"] + y["predictions"]
                    if d["confidence"] < 0.25 + a.conf_tol
                ]
                if not near:
                    drift += 1
        if drift:
            bad.append(f"predictions: {drift} frame(s) differ beyond --conf-tol")

    for b in bad:
        print("MISMATCH", b)
    print(f"{'OK' if not bad else 'FAIL'}: {len(pe)} frames, {len(ae)} alarm(s) expected")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
