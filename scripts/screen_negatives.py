#!/usr/bin/env python
"""E3 automated negative screen, steps P3-P5 (firewatch.data.screening); no model is run.

Inputs:
    --frames CSV        every frame of the screened sequences, 1 frame/s: path, sequence,
                        light, t_s, role (candidate = selectable even-second frame; context =
                        temporal context only, never selectable)
    --mining DIR        scripts/mine_hard_negatives.py output for the candidates
                        (candidates.csv: selection hard / coverage / not_selected, group, round)
    --fire JSONL        P1 detections (scripts/detect_frames.py, deployed checkpoint) for every
                        frame; repeatable
    --explainer JSONL   P2 detections (COCO explainer with --light-blobs) for every frame;
                        repeatable
    --q1 JSON           scripts/validate_explainer.py verdict: the vehicle rule per lighting
    --q2 JSON           scripts/canary_screen.py verdict; refused unless it passed

Writes a new directory:
    screen.csv          one row per candidate: status (pending_visual, ambiguous_excluded,
                        rejected_possible_fire_smoke, unscreened), reason, rule category and
                        per-box explanations
    sequences.json      per sequence: persistent unexplained tracks, rejection reason
    summary.json        counts by status / reason / sequence, gate files and thresholds

Only hard and coverage candidates can reach ``pending_visual`` (the visual screen, scripts/
visual_screen.py, then decides). Nothing here makes a frame a training negative.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from firewatch.data import screening as S
from firewatch.utils.paths import ensure_outside_repo, expand_path

COLUMNS = [
    "path",
    "sequence",
    "light",
    "t_s",
    "round",
    "group",
    "source",
    "selection",
    "max_fire",
    "max_smoke",
    "category",
    "explanations",
    "status",
    "reason",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with expand_path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_jsonl(paths: list[Path]) -> dict[str, dict]:
    out = {}
    for path in paths:
        with expand_path(path).open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                key = os.path.realpath(r["path"])
                if key in out:
                    raise ValueError(f"{path}: {r['path']} appears twice")
                out[key] = r
    return out


def build_frames(rows: list[dict], fire: dict, expl: dict) -> dict[str, list[dict]]:
    seqs = defaultdict(list)
    for r in rows:
        if r["role"] not in ("candidate", "context"):
            raise ValueError(f"{r['path']}: role must be candidate or context")
        key = os.path.realpath(r["path"])
        f, e = fire.get(key), expl.get(key)
        if e is not None and "light_blobs" not in e:
            raise ValueError(f"{r['path']}: explainer output lacks light_blobs (--light-blobs)")
        seqs[r["sequence"]].append(
            {
                "path": r["path"],
                "t_s": float(r["t_s"]),
                "light": r["light"],
                "candidate": r["role"] == "candidate",
                "width": (f or e or {}).get("width", 0),
                "height": (f or e or {}).get("height", 0),
                "boxes": None if f is None else f["dets"],
                "vehicles": None
                if e is None
                else [
                    tuple(d["bbox"])
                    for d in e["dets"]
                    if S.canonical_class(d["class_name"]) in S.VEHICLE_CLASSES
                ],
                "traffic_lights": []
                if e is None
                else [tuple(d["bbox"]) for d in e["dets"] if d["class_name"] == S.TRAFFIC_LIGHT],
                "light_blobs": [] if e is None else [tuple(b) for b in e["light_blobs"]],
            }
        )
    for frames in seqs.values():
        frames.sort(key=lambda f: f["t_s"])
        if len({f["light"] for f in frames}) != 1:
            raise ValueError(f"{frames[0]['path']}: one lighting per sequence")
    return seqs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--mining", type=Path, required=True)
    p.add_argument("--fire", type=Path, action="append", required=True)
    p.add_argument("--explainer", type=Path, action="append", required=True)
    p.add_argument("--q1", type=Path, required=True)
    p.add_argument("--q2", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    out = expand_path(a.out)
    try:
        ensure_outside_repo(out, "screen output directory")
        if out.exists():
            raise ValueError(f"output directory already exists: {out}")
        q1 = json.loads(expand_path(a.q1).read_text(encoding="utf-8"))
        q2 = json.loads(expand_path(a.q2).read_text(encoding="utf-8"))
        if q1.get("gate") != "Q1" or q2.get("gate") != "Q2":
            raise ValueError("--q1/--q2 must be the gate verdicts")
        if q2.get("passed") is not True:
            raise ValueError("gate Q2 (canary) did not pass: the screen may not run")
        rows = read_csv(a.frames)
        mining = read_csv(expand_path(a.mining) / "candidates.csv")
        report = json.loads((expand_path(a.mining) / "mining_report.json").read_text())
        seqs = build_frames(rows, read_jsonl(a.fire), read_jsonl(a.explainer))
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cand_paths = {os.path.realpath(r["path"]) for r in rows if r["role"] == "candidate"}
    mined = {os.path.realpath(m["path"]): m for m in mining}
    if set(mined) != cand_paths:
        print(
            f"error: mining candidates ({len(mined)}) and candidate frames ({len(cand_paths)}) "
            "differ",
            file=sys.stderr,
        )
        return 2

    results, seq_info = [], {}
    for seq, frames in sorted(seqs.items()):
        light = frames[0]["light"]
        veh = bool(q1["vehicle_rule"].get(light, False))
        res = S.screen_sequence(frames, vehicle_rule=veh)
        seq_info[seq] = {
            "light": light,
            "vehicle_rule": veh,
            "frames": len(frames),
            "candidates": sum(f["candidate"] for f in frames),
            "rejected": res["rejected"],
            "persistent_unexplained_tracks": res["tracks"],
        }
        for f in frames:
            if not f["candidate"]:
                continue
            m = mined[os.path.realpath(f["path"])]
            r = res["frames"][f["path"]]
            status, reason = r["status"], r["reason"]
            if status != "rejected_possible_fire_smoke" and m["selection"] not in (
                "hard",
                "coverage",
            ):
                status, reason = "unscreened", "not selected by mining (neither hard nor coverage)"
            results.append(
                {
                    "path": f["path"],
                    "sequence": seq,
                    "light": light,
                    "t_s": f["t_s"],
                    "round": m["round"],
                    "group": m["group"],
                    "source": m["source"],
                    "selection": m["selection"],
                    "max_fire": m["max_fire"],
                    "max_smoke": m["max_smoke"],
                    "category": r["category"] if status == S.PENDING_VISUAL else "",
                    "explanations": json.dumps(r["explanations"]),
                    "status": status,
                    "reason": reason,
                }
            )

    out.mkdir(parents=True)
    with (out / "screen.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(results)
    (out / "sequences.json").write_text(json.dumps(seq_info, indent=2), encoding="utf-8")
    per_seq = defaultdict(Counter)
    for r in results:
        per_seq[r["sequence"]][r["status"]] += 1
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidates": len(results),
        "by_status": dict(Counter(r["status"] for r in results)),
        "by_reason": dict(Counter(r["reason"] for r in results)),
        "pending_visual_by_category": dict(
            Counter(r["category"] for r in results if r["status"] == S.PENDING_VISUAL)
        ),
        "per_sequence": {k: dict(v) for k, v in sorted(per_seq.items())},
        "rejected_sequences": sorted(s for s, v in seq_info.items() if v["rejected"]),
        "vehicle_rule": q1["vehicle_rule"],
        "inputs": {
            "frames": str(a.frames),
            "frames_sha256": sha256(expand_path(a.frames)),
            "mining_weights_sha256": report.get("weights_sha256"),
            "fire": [str(x) for x in a.fire],
            "explainer": [str(x) for x in a.explainer],
            "q1": str(a.q1),
            "q1_sha256": sha256(expand_path(a.q1)),
            "q2": str(a.q2),
            "q2_sha256": sha256(expand_path(a.q2)),
        },
        "thresholds": {
            k: getattr(S, k)
            for k in dir(S)
            if k.isupper() and isinstance(getattr(S, k), (int, float))
        },
        "note": "pending_visual is not a negative: scripts/visual_screen.py decides; even then "
        "the status is provisional_machine, never verified",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("candidates", "by_status", "rejected_sequences")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
