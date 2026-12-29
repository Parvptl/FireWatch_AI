#!/usr/bin/env python
"""Two-reviewer review of uncertain overlap cases from a provenance manifest (Stage 3).

package   builds a reviewer-ready package from a manifest directory (scripts/build_manifest.py
          output) for every source image whose own overlap status is uncertain or disputed:

              sheets/A_NNN.jpg, sheets/B_NNN.jpg  contact sheets, one row per review item:
                                  the candidate (C, an unaugmented copy when one exists) and up
                                  to --max-refs matched reference images (R1..). No distances,
                                  reference-set names, file names or model outputs are shown.
              review_<name>.csv   one template per reviewer (review_id, batch, sheet, verdict,
                                  notes)
              key.csv             review_id -> source image, group, statuses, evidence (for the
                                  coordinator only; do not give it to reviewers)
              README.md           verdict definitions and procedure

          Batch A: the source group holds no confirmed overlap, so the verdict decides whether
          the group can be released. Batch B: the group is already excluded by a confirmed
          match; the verdict only matters if groups are split later.

merge     combines the two completed reviewer CSVs into an --overlap-resolutions file for
          build_manifest.py. Both "different" -> distinct; both same_image/same_video ->
          duplicate; anything else (disagreement, uncertain, blank) stays unresolved and the
          group stays excluded. Writes resolutions.csv, unresolved.csv and merge_report.json.

Verdicts: same_image (exact or transformed copy: crop, flip, rotation, resize, re-encoding,
colour change), same_video (a different frame of the same source video or the same scene
moments apart), different (different images that only look similar), uncertain.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from firewatch.data.mining import cohen_kappa
from firewatch.data.provenance import classify_overlap, row_evidence
from firewatch.utils.paths import ensure_outside_repo, expand_path

VERDICTS = ("same_image", "same_video", "different", "uncertain")
REVIEW_STATUSES = ("uncertain", "disputed")
TILE = 260

README = """# Overlap review package

You are checking whether a candidate image from an external dataset is the same as, or comes
from the same video as, a protected image (a benchmark validation/test image or a frame of an
evaluation video). Images that are the same must never be used for training.

Each row of a sheet is one review item: **C** is the candidate, **R1, R2, ...** are the closest
protected images an automatic screen found. The screen is often wrong: sunsets, fog, bright
lights and dark frames look alike to it. Judge only what you see. Compare C with every R.

Write one verdict per review_id in your own CSV (`review_<your name>.csv`):

- `same_image` - C is a copy of one of the R images, possibly cropped, flipped, rotated,
  stretched, resized, re-encoded or colour-shifted.
- `same_video` - C is a different frame of the same video as an R image, or the same scene
  moments apart (same camera position and same objects, slightly changed).
- `different` - C and every R are different photographs or videos that only look similar
  (for example two different sunsets, or two different dark streets).
- `uncertain` - you cannot decide. Uncertain items stay excluded from training.

Rules: work independently and do not discuss items with the other reviewer until both CSVs
are handed in. Do not use model predictions. Use the notes column for anything unusual.
Batch A items decide whether a group can be released; do them first. Batch B items are
already excluded by another confirmed match in their group.
"""


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def build_items(manifest_dir: Path, max_refs: int) -> list[dict]:
    summary = json.loads((manifest_dir / "summary.json").read_text())
    threshold = summary["threshold"]
    rows = read_csv(manifest_dir / "manifest.csv")
    result = classify_overlap(rows, threshold)
    by_si = defaultdict(list)
    for r in rows:
        by_si[r["source_image"]].append(r)
    items = []
    for si, rs in sorted(by_si.items()):
        own = result.own[si]
        if own not in REVIEW_STATUSES:
            continue
        ev = set().union(*(row_evidence(r, threshold) for r in rs))
        best: dict[str, tuple] = {}
        for role, ref, method, d, path in ev:
            if path and (path not in best or (d, method) < best[path][:2]):
                best[path] = (d, method, ref, role)
        refs = sorted(best.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))[:max_refs]
        copies = sorted(rs, key=lambda r: (r["source_split"] == "train", r["original_path"]))
        row_status = rs[0]["overlap_status"]
        items.append(
            {
                "source_image": si,
                "dataset": rs[0]["dataset"],
                "source_group": rs[0]["source_group"],
                "own_status": own,
                "row_status": row_status,
                "batch": "B" if row_status == "group_confirmed" else "A",
                "categories": "|".join(sorted({r["category_in_source"] for r in rs})),
                "copies": len(rs),
                "candidate_path": copies[0]["original_path"],
                "references": json.dumps(
                    [
                        {"path": p, "reference": ref, "role": role, "method": m, "distance": d}
                        for p, (d, m, ref, role) in refs
                    ]
                ),
                "evidence_items": len(ev),
                "disputed": rs[0].get("overlap_dispute", ""),
            }
        )
    return items


def draw_sheet(items: list[dict], path: Path, max_refs: int) -> None:
    label_h = 22
    sheet = Image.new("RGB", ((1 + max_refs) * TILE, len(items) * (TILE + label_h)), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    for i, it in enumerate(items):
        y = i * (TILE + label_h)
        tiles = [(it["candidate_path"], f"{it['review_id']}  C")]
        tiles += [(r["path"], f"R{k + 1}") for k, r in enumerate(json.loads(it["references"]))]
        for c, (p, label) in enumerate(tiles):
            try:
                with Image.open(p) as im:
                    im = ImageOps.contain(im.convert("RGB"), (TILE - 6, TILE - 6))
                sheet.paste(im, (c * TILE + 3, y + 3))
            except OSError:
                draw.text((c * TILE + 6, y + 6), "unreadable", fill=(255, 80, 80))
            draw.text((c * TILE + 4, y + TILE + 4), label, fill=(255, 255, 255))
    sheet.save(path, quality=90)


def package(a) -> int:
    out = a.out.expanduser()
    ensure_outside_repo(out, "review package")
    if out.exists():
        print(f"error: {out} already exists", file=sys.stderr)
        return 2
    if len(set(a.reviewers)) != 2:
        print("error: --reviewers needs two different names", file=sys.stderr)
        return 2
    items = build_items(a.manifest.expanduser(), a.max_refs)
    if not items:
        print("error: no uncertain or disputed source images in the manifest", file=sys.stderr)
        return 2
    rng = random.Random(a.seed)
    rng.shuffle(items)
    items.sort(key=lambda it: it["batch"])  # stable: shuffled within each batch
    for n, it in enumerate(items, 1):
        it["review_id"] = f"OV{n:04d}"
    (out / "sheets").mkdir(parents=True)
    for batch in ("A", "B"):
        bi = [it for it in items if it["batch"] == batch]
        for k in range(0, len(bi), a.per_sheet):
            name = f"{batch}_{k // a.per_sheet + 1:03d}.jpg"
            for it in bi[k : k + a.per_sheet]:
                it["sheet"] = name
            draw_sheet(bi[k : k + a.per_sheet], out / "sheets" / name, a.max_refs)
    key_cols = [
        "review_id",
        "batch",
        "sheet",
        *[k for k in items[0] if k not in ("review_id", "batch", "sheet")],
    ]
    with (out / "key.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=key_cols)
        w.writeheader()
        w.writerows(items)
    for name in a.reviewers:
        with (out / f"review_{name}.csv").open("x", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["review_id", "batch", "sheet", "reviewer", "verdict", "notes"])
            w.writerows([it["review_id"], it["batch"], it["sheet"], name, "", ""] for it in items)
    (out / "README.md").write_text(README, encoding="utf-8")
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": str(a.manifest),
        "manifest_sha256": json.loads((a.manifest.expanduser() / "summary.json").read_text())[
            "manifest_sha256"
        ],
        "items": len(items),
        "by_batch": dict(Counter(it["batch"] for it in items)),
        "by_dataset_and_status": dict(
            Counter(f"{it['dataset']}:{it['own_status']}" for it in items)
        ),
        "reviewers": a.reviewers,
        "seed": a.seed,
        "verdicts": VERDICTS,
    }
    (out / "package.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("items", "by_batch")}))
    return 0


def merge(a) -> int:
    pkg = a.package.expanduser()
    key = {r["review_id"]: r for r in read_csv(pkg / "key.csv")}
    reviews = []
    for path in a.review:
        rows = read_csv(path.expanduser())
        names = {r["reviewer"].strip() for r in rows}
        if len(names) != 1 or "" in names:
            print(
                f"error: {path}: expected one reviewer name, got {sorted(names)}", file=sys.stderr
            )
            return 2
        got = {r["review_id"]: r for r in rows}
        if set(got) != set(key):
            print(f"error: {path}: review ids differ from the package key", file=sys.stderr)
            return 2
        bad = [r["review_id"] for r in rows if r["verdict"].strip() not in (*VERDICTS, "")]
        if bad:
            print(f"error: {path}: unknown verdicts for {bad[:5]}", file=sys.stderr)
            return 2
        reviews.append((names.pop(), got))
    (n1, r1), (n2, r2) = reviews
    if n1 == n2:
        print("error: the two reviews come from the same reviewer", file=sys.stderr)
        return 2
    out = a.out.expanduser()
    ensure_outside_repo(out, "merge output")
    if out.exists():
        print(f"error: {out} already exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    same = {"same_image", "same_video"}
    resolutions, unresolved = [], []
    for rid, k in sorted(key.items()):
        v1, v2 = r1[rid]["verdict"].strip(), r2[rid]["verdict"].strip()
        note = f"{rid} {n1}={v1 or 'blank'} {n2}={v2 or 'blank'}"
        extra = "; ".join(x for x in (r1[rid]["notes"].strip(), r2[rid]["notes"].strip()) if x)
        if extra:
            note += f"; notes: {extra}"
        verdict = (
            "distinct" if v1 == v2 == "different" else "duplicate" if {v1, v2} <= same else None
        )
        rec = {"source_image": k["source_image"], "review_id": rid, "batch": k["batch"]}
        if verdict:
            resolutions.append(
                {
                    "source_image": k["source_image"],
                    "verdict": verdict,
                    "reviewer_1": n1,
                    "reviewer_2": n2,
                    "note": note,
                }
            )
        else:
            unresolved.append({**rec, n1: v1, n2: v2, "note": note})
    with (out / "resolutions.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["source_image", "verdict", "reviewer_1", "reviewer_2", "note"]
        )
        w.writeheader()
        w.writerows(resolutions)
    with (out / "unresolved.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source_image", "review_id", "batch", n1, n2, "note"])
        w.writeheader()
        w.writerows(unresolved)
    ids = sorted(key)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package": str(pkg),
        "reviewers": [n1, n2],
        "items": len(ids),
        "resolved": dict(Counter(r["verdict"] for r in resolutions)),
        "unresolved": len(unresolved),
        "agreement": round(sum(r1[i]["verdict"] == r2[i]["verdict"] for i in ids) / len(ids), 4),
        "kappa": cohen_kappa([r1[i]["verdict"] for i in ids], [r2[i]["verdict"] for i in ids]),
    }
    (out / "merge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("resolved", "unresolved", "kappa")}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("package")
    pk.add_argument("--manifest", type=expand_path, required=True, help="build_manifest.py output")
    pk.add_argument("--reviewers", nargs=2, required=True)
    pk.add_argument("--out", type=Path, required=True)
    pk.add_argument("--per-sheet", type=int, default=6)
    pk.add_argument("--max-refs", type=int, default=3)
    pk.add_argument("--seed", type=int, default=0)
    mg = sub.add_parser("merge")
    mg.add_argument("--package", type=Path, required=True)
    mg.add_argument("--review", type=Path, nargs=2, required=True)
    mg.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        return package(a) if a.cmd == "package" else merge(a)
    except ValueError as exc:  # e.g. output inside the repository
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
