#!/usr/bin/env python
"""Screen query images for exact/near duplicates in protected reference sets (read-only).

Typical use: before external images may enter training, find for every candidate the
closest image in D-Fire val, D-Fire test (image content only; no model is involved) and
the frame caches of the evaluation videos. dHash is a *screening* signal: the review
sheets of nearest pairs (one sheet per distance) must be inspected before a "no overlap"
result is trusted, and source/video grouping is applied downstream in the manifest.

Inputs (repeatable):
    --query NAME=SPEC        images to screen
    --reference NAME=SPEC    protected images
SPEC is a directory (searched recursively for images), a .txt file with one image path
per line, or an inventory.csv written by scripts/audit_duplicates.py / this script
(columns path, sha256, dhash). ``--restrict NAME=LIST.txt`` keeps only reference rows
whose resolved path appears (after resolving symlinks) in LIST.txt, e.g. to select the
C1 v2 validation images from the full D-Fire inventory.

``--rotation-search`` adds the rotation-aware screen (firewatch.data.dedup): every query is
de-rotated -20..20 degrees, with and without a mirror, and compared with centre-crop hashes
of the references. Use it for exports with rotation augmentation (Roboflow FireAndSmoke),
where plain dHash misses most rotated copies. Image files are re-read for this screen, also
when a spec is an inventory CSV.

Outputs (a new directory outside the repository):
    query_inventory.csv  path, sha256, dhash, dhash_mirror, width, height for each query
    nearest.csv          per query and reference: best distance, matched path, mirrored,
                         same_bytes (empty when nothing within --max-distance)
    summary.json         per reference: share of queries with a match at each distance
    rotation_nearest.csv with --rotation-search: per query and reference, best distance,
                         matched path, de-rotation angle and mirror flag
    review/              nearest-pair sheets sampled per (reference, distance); rotation
                         sheets are named rotation_<ref>_dNN.png

Example:
    python scripts/check_overlap.py \
        --query fas=~/datasets/external/fireandsmoke/raw \
        --reference dfire_test=$DEDUP/inventory.csv \
        --restrict dfire_test=lists/dfire_test.txt --mirror --out ~/firewatch_runs/analysis/x
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from PIL import Image, ImageDraw

from firewatch.data.dedup import (
    dhash,
    mirror_dhash,
    nearest_matches,
    rotation_alternative,
    rotation_query_hashes,
    rotation_reference_hash,
    sha256_file,
)
from firewatch.data.dfire import DEFAULT_IMAGE_EXTENSIONS
from firewatch.utils.paths import ensure_outside_repo, expand_path


def parse_named(text: str) -> tuple[str, Path]:
    name, sep, spec = text.partition("=")
    if not sep or not name or not spec:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text!r}")
    return name, expand_path(spec)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--query", type=parse_named, action="append", required=True)
    p.add_argument("--reference", type=parse_named, action="append", required=True)
    p.add_argument("--restrict", type=parse_named, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-distance", type=int, default=8)
    p.add_argument("--mirror", action="store_true", help="also match mirrored queries")
    p.add_argument(
        "--rotation-search", action="store_true", help="also run the rotation-aware screen"
    )
    p.add_argument("--rotation-max-distance", type=int, default=6)
    p.add_argument("--review-per-distance", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    return p.parse_args(argv)


def list_spec(spec: Path) -> list[str] | Path:
    """Image paths for a directory or list file; the Path itself for an inventory CSV."""
    if spec.is_dir():
        return sorted(
            str(p)
            for p in spec.rglob("*")
            if p.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS and p.is_file()
        )
    if spec.suffix == ".txt":
        return [ln.strip() for ln in spec.read_text().splitlines() if ln.strip()]
    if spec.suffix == ".csv":
        return spec
    raise ValueError(f"unsupported input {spec} (directory, .txt list or inventory .csv)")


def _hash(path: str) -> dict:
    try:
        with Image.open(path) as im:
            w, h = im.size
            dh, dm = dhash(im), mirror_dhash(im)
        return {
            "path": path,
            "sha256": sha256_file(path),
            "dhash": dh,
            "dhash_mirror": dm,
            "width": w,
            "height": h,
        }
    except Exception as exc:  # unreadable: reported, never silently dropped
        return {"path": path, "error": repr(exc)}


def _rotation(path: str, query: bool) -> dict:
    try:
        with Image.open(path) as im:
            h = rotation_query_hashes(im) if query else rotation_reference_hash(im)
        return {"path": path, "rotation": h}
    except Exception as exc:  # unreadable: reported, never silently dropped
        return {"path": path, "error": repr(exc)}


def add_rotation_hashes(rows: list[dict], query: bool, workers: int) -> list[dict]:
    """Add 'rotation' hashes to rows (in place); returns the rows that could not be read."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        found = pool.map(partial(_rotation, query=query), [r["path"] for r in rows], chunksize=32)
        bad = []
        for r, f in zip(rows, found, strict=True):
            if "error" in f:
                bad.append({**r, "error": f["error"]})
            else:
                r["rotation"] = f["rotation"]
    return bad


def load_inventory(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            {"path": r["path"], "sha256": r["sha256"], "dhash": int(r["dhash"], 16)}
            for r in csv.DictReader(fh)
        ]


def hash_many(paths: list[str], workers: int) -> list[dict]:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_hash, paths, chunksize=64))


def review_sheets(pairs_by_key, out: Path, per: int, seed: int, prefix="nearest") -> list[str]:
    rng, tile, written = random.Random(seed), 220, []
    for (ref, d), pairs in sorted(pairs_by_key.items()):
        sample = rng.sample(pairs, min(per, len(pairs)))
        sheet = Image.new("RGB", (2 * tile, len(sample) * (tile + 16)), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for row, (qp, rp, note) in enumerate(sample):
            for col, path in enumerate((qp, rp)):
                try:
                    with Image.open(path) as im:
                        im = im.convert("RGB")
                        im.thumbnail((tile, tile))
                        sheet.paste(im, (col * tile, row * (tile + 16)))
                except OSError:
                    pass
                tag = Path(path).name + (note if col == 0 else "")
                draw.text(
                    (col * tile + 2, row * (tile + 16) + tile + 2), tag[:34], fill=(255, 255, 255)
                )
        name = f"{prefix}_{ref}_d{d:02d}.png"
        sheet.save(out / "review" / name)
        written.append(name)
    return written


def rotation_screen(queries, references, out: Path, a) -> tuple[dict, dict]:
    """Rotation-aware nearest match per query and reference; writes rotation_nearest.csv."""
    bad = add_rotation_hashes(queries, True, a.workers)
    for rows in references.values():
        bad += add_rotation_hashes(rows, False, a.workers)
    if bad:  # the plain hashes of these files were readable; do not continue half-screened
        raise RuntimeError(f"{len(bad)} images unreadable for the rotation screen: {bad[:3]}")
    pairs_by_key, results, summary = defaultdict(list), {}, {}
    hashes = [q["rotation"] for q in queries]
    for name, rows in references.items():
        found = nearest_matches(hashes, [r["rotation"] for r in rows], a.rotation_max_distance)
        per_query = []
        for q, f in zip(queries, found, strict=True):
            if f is None:
                per_query.append(None)
                continue
            d, j, k = f
            angle, mirrored = rotation_alternative(k)
            per_query.append((d, rows[j]["path"], angle, mirrored))
            note = f" ({angle:+d} deg{', mirrored' if mirrored else ''})"
            pairs_by_key[(name, d)].append((q["path"], rows[j]["path"], note))
        results[name] = per_query
        summary[name] = {
            "reference_images": len(rows),
            "queries_with_match": sum(x is not None for x in per_query),
        }
    with (out / "rotation_nearest.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["query_set", "path", "reference", "distance", "matched_path", "derot_deg", "mirrored"]
        )
        for qi, q in enumerate(queries):
            for name in references:
                x = results[name][qi]
                tail = ["", "", "", ""] if x is None else list(x)
                w.writerow([q["query_set"], q["path"], name, *tail])
    return {
        "max_distance": a.rotation_max_distance,
        "method": "centre-crop dHash, queries de-rotated -20..20 deg (1 deg steps) +- mirror",
        "per_reference": summary,
    }, pairs_by_key


def main(argv=None) -> int:
    a = parse_args(argv)
    out = a.out.expanduser()
    try:
        ensure_outside_repo(out, "overlap output directory")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        return 2
    restrict = {}
    for name, lst in a.restrict:
        restrict[name] = {
            os.path.realpath(x.strip()) for x in lst.read_text().splitlines() if x.strip()
        }

    queries: list[dict] = []
    unreadable: list[dict] = []
    for name, spec in a.query:
        items = list_spec(spec)
        rows = load_inventory(items) if isinstance(items, Path) else hash_many(items, a.workers)
        for r in rows:
            r["query_set"] = name
            (unreadable if "error" in r else queries).append(r)
    references: dict[str, list[dict]] = {}
    for name, spec in a.reference:
        items = list_spec(spec)
        rows = load_inventory(items) if isinstance(items, Path) else hash_many(items, a.workers)
        bad = [r for r in rows if "error" in r]
        unreadable += [{**r, "query_set": f"reference:{name}"} for r in bad]
        rows = [r for r in rows if "error" not in r]
        if name in restrict:
            rows = [r for r in rows if os.path.realpath(r["path"]) in restrict[name]]
        references[name] = rows
    out.mkdir(parents=True)

    with (out / "query_inventory.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["query_set", "path", "sha256", "dhash", "dhash_mirror", "width", "height"])
        for r in queries:
            w.writerow(
                [
                    r["query_set"],
                    r["path"],
                    r["sha256"],
                    f"{r['dhash']:016x}",
                    "" if r.get("dhash_mirror") is None else f"{r['dhash_mirror']:016x}",
                    r.get("width", ""),
                    r.get("height", ""),
                ]
            )
    with (out / "unreadable.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "path", "error"])
        w.writerows([[r["query_set"], r["path"], r["error"]] for r in unreadable])

    q_hashes = [
        (r["dhash"], r["dhash_mirror"])
        if a.mirror and r.get("dhash_mirror") is not None
        else (r["dhash"],)
        for r in queries
    ]
    summary_refs, pairs_by_key = {}, defaultdict(list)
    results = {}
    for name, rows in references.items():
        ref_sha = defaultdict(list)
        for j, r in enumerate(rows):
            ref_sha[r["sha256"]].append(j)
        found = nearest_matches(q_hashes, [r["dhash"] for r in rows], a.max_distance)
        per_query = []
        for q, f in zip(queries, found, strict=True):
            same = q["sha256"] in ref_sha
            if f is None and not same:
                per_query.append(None)
                continue
            if same:
                j, d, mirrored = ref_sha[q["sha256"]][0], 0, False
            else:
                d, j, k = f
                mirrored = k == 1
            per_query.append((d, rows[j]["path"], mirrored, same))
            note = " (mirrored)" if mirrored else ""
            pairs_by_key[(name, d)].append((q["path"], rows[j]["path"], note))
        results[name] = per_query
        n = len(queries)
        summary_refs[name] = {
            "reference_images": len(rows),
            "queries_with_match": sum(x is not None for x in per_query),
            "same_bytes": sum(1 for x in per_query if x and x[3]),
            "share_with_match_at_or_below": {
                str(k): round(sum(1 for x in per_query if x and x[0] <= k) / n, 5) if n else 0.0
                for k in range(a.max_distance + 1)
            },
        }
    with (out / "nearest.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["query_set", "path", "reference", "distance", "matched_path", "mirrored", "same_bytes"]
        )
        for qi, q in enumerate(queries):
            for name in references:
                x = results[name][qi]
                w.writerow(
                    [q["query_set"], q["path"], name]
                    + (["", "", "", ""] if x is None else [x[0], x[1], x[2], x[3]])
                )
    rotation_summary = None
    (out / "review").mkdir()
    sheets = review_sheets(pairs_by_key, out, a.review_per_distance, a.seed)
    if a.rotation_search:
        try:
            rotation_summary, rot_pairs = rotation_screen(queries, references, out, a)
        except RuntimeError as exc:
            print(f"error: {exc} (output incomplete: {out})", file=sys.stderr)
            return 2
        sheets += review_sheets(rot_pairs, out, a.review_per_distance, a.seed, "rotation")
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "queries": {name: str(spec) for name, spec in a.query},
        "references": {name: str(spec) for name, spec in a.reference},
        "restricted": sorted(restrict),
        "query_images": len(queries),
        "unreadable": len(unreadable),
        "max_distance": a.max_distance,
        "mirror": a.mirror,
        "per_reference": summary_refs,
        "rotation": rotation_summary,
        "review_sheets": sheets,
        "method": "sha256 + 64-bit dHash nearest neighbour (band search); screening only",
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: summary[k] for k in ("query_images", "unreadable")}
            | {"matches": {k: v["queries_with_match"] for k, v in summary_refs.items()}}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
