#!/usr/bin/env python
"""E3 screen step P6: a blind visual screen with sentinel positives (AI screener, not human).

build  Takes every ``pending_visual`` candidate of scripts/screen_negatives.py and mixes in
       sentinel positives (D-Fire **train** images with fire/smoke labels; 10 % of the mixed
       set, seeded). Each item becomes one tile: the clean frame resized to 640x480 plus 2x
       crops of its boxes (candidates: fire/smoke detections >= 0.10; sentinels: ground-truth
       boxes), with an opaque id and no scores, classes or sources. Writes
         handout/   sheets, README.md, verdicts.csv (the only things the screener may see)
         key/       key.csv (id -> path, candidate or sentinel); never given to the screener
         build.json counts, seed, input hashes
merge  Joins the screener's verdicts.csv with the key (firewatch.data.screening.merge_visual):
       only ``no_fire_smoke`` passes and gives ``provisional_machine``; ``unsure`` gives
       ``ambiguous_excluded``; ``possible_fire_smoke`` rejects the candidate's whole sequence.
       **One sentinel answered ``no_fire_smoke`` invalidates the whole screen** (gate Q3):
       nothing is admitted and the exit code is 1. Writes screen_final.csv (screen.csv plus
       visual columns and final statuses) and visual_summary.json (with P3/P6 category
       agreement).

The screener is a fresh assistant subagent given only ``handout/`` (pre-registration P6). It is
recorded as ``visual_screen=assistant``; no status here is ever ``verified``.

Examples:
    python scripts/visual_screen.py build --screen <screen dir> --fire p1_fire.jsonl \
        --sentinels sentinel_pool.txt --seed 0 --out <visual dir>
    python scripts/visual_screen.py merge --build <visual dir> \
        --verdicts <visual dir>/handout/verdicts.csv --screen <screen dir> --out <final dir>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from firewatch.data import screening as S
from firewatch.data.mining import CATEGORIES
from firewatch.evaluation.fixed_conf import read_yolo_label
from firewatch.utils.paths import ensure_outside_repo, expand_path

TILE_W, TILE_H, CROP, MAX_CROPS, LABEL_H = 640, 480, 160, 4, 24
README = """# Visual screen (E3, step P6)

You see {n} items, {per} per sheet. Each item shows one camera frame (top) and up to
{crops} enlarged crops of regions in it (bottom row). Judge the **whole frame** and the crops.

For every item id, fill in `verdicts.csv`:

- `verdict`:
  - `no_fire_smoke` only if you are certain there is no flame and no visible smoke anywhere,
    however small or faint;
  - `possible_fire_smoke` if anything could be flame or smoke;
  - `unsure` otherwise.

  When in doubt, do not answer `no_fire_smoke`.
- `category`: what in the frame most resembles fire or smoke, one of:
  {categories}.
- `notes`: optional.

Work only from these sheets. Do not open any other file or directory.
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with expand_path(path).open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def read_jsonl(paths: list[Path]) -> dict[str, dict]:
    out = {}
    for path in paths:
        with expand_path(path).open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out[os.path.realpath(r["path"])] = r
    return out


def tile(path: str, boxes: list, label: str):
    """One item: the frame at 640x480 and up to 4 crops (2x, square around each box)."""
    from PIL import Image, ImageDraw

    with Image.open(path) as im:
        im = im.convert("RGB")
        sx, sy = TILE_W / im.width, TILE_H / im.height
        t = Image.new("RGB", (TILE_W, LABEL_H + TILE_H + CROP), (15, 15, 15))
        t.paste(im.resize((TILE_W, TILE_H)), (0, LABEL_H))
        for i, b in enumerate(boxes[:MAX_CROPS]):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            # padded square around the box; never magnified more than 2x the frame tile
            r = max(0.75 * max(b[2] - b[0], b[3] - b[1]), CROP / (4 * min(sx, sy)))
            crop = im.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r)))
            t.paste(crop.resize((CROP, CROP)), (i * CROP, LABEL_H + TILE_H))
    ImageDraw.Draw(t).text((6, 5), label, fill=(255, 255, 255))
    return t


def build(a) -> int:
    from PIL import Image

    out = expand_path(a.out)
    try:
        ensure_outside_repo(out, "visual screen directory")
        if out.exists():
            raise ValueError(f"output directory already exists: {out}")
        screen = read_csv(expand_path(a.screen) / "screen.csv")
        fire = read_jsonl(a.fire)
        pool = sorted(
            {x.strip() for x in expand_path(a.sentinels).read_text().splitlines() if x.strip()}
        )
        bad = [
            x
            for x in pool
            if Path(x).parent.name != "images" or Path(x).parent.parent.name != "train"
        ]
        if bad:
            raise ValueError(f"sentinels must be train/images paths (e.g. {bad[0]})")
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    items = [r for r in screen if r["status"] == S.PENDING_VISUAL]
    if not items:
        print("error: no pending_visual candidates", file=sys.stderr)
        return 2
    rng = random.Random(a.seed)
    n_sent = S.sentinel_count(len(items))
    positives = []
    for x in pool:
        lab = Path(x).parent.parent / "labels" / f"{Path(x).stem}.txt"
        if read_yolo_label(lab):
            positives.append(x)
    if len(positives) < n_sent:
        print(
            f"error: {n_sent} sentinels needed, {len(positives)} positives given", file=sys.stderr
        )
        return 2
    sentinels = rng.sample(positives, n_sent)
    entries = []
    for r in items:
        rec = fire.get(os.path.realpath(r["path"]))
        if rec is None:
            print(f"error: no fire detections for {r['path']}", file=sys.stderr)
            return 2
        boxes = [
            d["bbox"]
            for d in sorted(rec["dets"], key=lambda d: -d["confidence"])
            if d["confidence"] >= S.HARD_CONF
        ]
        entries.append(
            {"kind": "candidate", "path": r["path"], "sequence": r["sequence"], "boxes": boxes}
        )
    for x in sentinels:
        with Image.open(x) as im:
            w, h = im.size
        gts = read_yolo_label(Path(x).parent.parent / "labels" / f"{Path(x).stem}.txt")
        boxes = [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for _, b in gts]
        entries.append({"kind": "sentinel", "path": x, "sequence": "", "boxes": boxes})
    ids = S.assign_visual_ids(len(entries), a.seed)
    for e, i in zip(entries, ids, strict=True):
        e["visual_id"] = i
    entries.sort(key=lambda e: e["visual_id"])

    staging = out.with_name(f".{out.name}.partial")
    (staging / "handout" / "sheets").mkdir(parents=True)
    (staging / "key").mkdir()
    per, cols = a.items_per_sheet, 2
    for s in range(0, len(entries), per):
        chunk = entries[s : s + per]
        rows = (len(chunk) + cols - 1) // cols
        th = LABEL_H + TILE_H + CROP
        sheet = Image.new("RGB", (cols * TILE_W, rows * th), (0, 0, 0))
        for k, e in enumerate(chunk):
            sheet.paste(
                tile(e["path"], e["boxes"], e["visual_id"]), ((k % cols) * TILE_W, (k // cols) * th)
            )
        sheet.save(staging / "handout" / "sheets" / f"sheet_{s // per + 1:04d}.jpg", quality=90)
    with (staging / "handout" / "verdicts.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["visual_id", "verdict", "category", "notes"])
        w.writerows([[e["visual_id"], "", "", ""] for e in entries])
    (staging / "handout" / "README.md").write_text(
        README.format(n=len(entries), per=per, crops=MAX_CROPS, categories=", ".join(CATEGORIES)),
        encoding="utf-8",
    )
    with (staging / "key" / "key.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["visual_id", "kind", "path", "sequence"], extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(entries)
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidates": len(items),
        "sentinels": n_sent,
        "sentinel_fraction": S.SENTINEL_FRACTION,
        "seed": a.seed,
        "sheets": (len(entries) + per - 1) // per,
        "screen_csv_sha256": sha256(expand_path(a.screen) / "screen.csv"),
        "sentinel_pool": str(a.sentinels),
        "sentinel_pool_sha256": sha256(expand_path(a.sentinels)),
        "key_sha256": sha256(staging / "key" / "key.csv"),
        "screener": "assistant (fresh subagent, handout/ only); not human review",
    }
    (staging / "build.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    staging.rename(out)
    print(json.dumps({k: meta[k] for k in ("candidates", "sentinels", "sheets")}))
    return 0


def merge(a) -> int:
    out = expand_path(a.out)
    try:
        ensure_outside_repo(out, "visual merge directory")
        if out.exists():
            raise ValueError(f"output directory already exists: {out}")
        bdir = expand_path(a.build)
        meta = json.loads((bdir / "build.json").read_text(encoding="utf-8"))
        if sha256(bdir / "key" / "key.csv") != meta["key_sha256"]:
            raise ValueError("key.csv changed since build")
        screen_csv = expand_path(a.screen) / "screen.csv"
        if sha256(screen_csv) != meta["screen_csv_sha256"]:
            raise ValueError("screen.csv is not the one the sheets were built from")
        key = read_csv(bdir / "key" / "key.csv")
        verdicts = {}
        for r in read_csv(a.verdicts):
            if r["visual_id"] in verdicts:
                raise ValueError(f"{r['visual_id']}: two verdicts")
            if r.get("category") and r["category"] not in CATEGORIES:
                raise ValueError(f"{r['visual_id']}: invalid category {r['category']!r}")
            verdicts[r["visual_id"]] = {
                "verdict": r["verdict"].strip(),
                "category": (r.get("category") or "").strip(),
            }
        res = S.merge_visual(key, verdicts)
        screen = read_csv(screen_csv)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    by_path = {k["path"]: k for k in key if k["kind"] == "candidate"}
    agree = Counter()
    for r in screen:
        k = by_path.get(r["path"])
        r["visual_id"] = k["visual_id"] if k else ""
        r["visual_verdict"] = verdicts[k["visual_id"]]["verdict"] if k else ""
        r["visual_category"] = verdicts[k["visual_id"]]["category"] if k else ""
        r["visual_screen"] = "assistant" if k else ""
        if k:
            r["status"], r["reason"], _ = res["per_path"][r["path"]]
            if r["visual_category"]:
                agree[r["category"] == r["visual_category"]] += 1
        elif r["sequence"] in res["rejected_sequences"]:
            r["status"] = "rejected_possible_fire_smoke"
            r["reason"] = "visual screen saw possible fire/smoke in this sequence"
    out.mkdir(parents=True)
    cols = list(screen[0]) if screen else []
    with (out / "screen_final.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(screen)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "valid": res["valid"],
        "sentinels": res["sentinels"],
        "missed_sentinels": res["missed_sentinels"],
        "sentinel_verdicts": res["sentinel_verdicts"],
        "rejected_sequences": res["rejected_sequences"],
        "by_status": dict(Counter(r["status"] for r in screen)),
        "provisional_by_category": dict(
            Counter(r["category"] for r in screen if r["status"] == "provisional_machine")
        ),
        "category_agreement_p3_p6": {
            "compared": sum(agree.values()),
            "agree": agree[True],
            "rate": round(agree[True] / sum(agree.values()), 4) if agree else None,
        },
        "build": str(a.build),
        "verdicts": str(a.verdicts),
        "verdicts_sha256": sha256(expand_path(a.verdicts)),
        "note": "provisional_machine = passed P1-P6 with no human review; never 'verified'",
    }
    (out / "visual_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("valid", "missed_sentinels", "by_status")}))
    if not res["valid"]:
        print(
            "note: a sentinel was marked no_fire_smoke; the visual screen is invalid",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--screen", type=Path, required=True)
    b.add_argument("--fire", type=Path, action="append", required=True)
    b.add_argument("--sentinels", type=Path, required=True)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--items-per-sheet", type=int, default=4)
    b.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--build", type=Path, required=True)
    m.add_argument("--verdicts", type=Path, required=True)
    m.add_argument("--screen", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    return build(a) if a.cmd == "build" else merge(a)


if __name__ == "__main__":
    sys.exit(main())
