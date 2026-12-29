#!/usr/bin/env python
"""Audit exact and near-duplicate images within and across datasets and splits (read-only).

Each ``--images COLLECTION:SPLIT=DIR`` adds one image directory (non-recursive). Every
image is hashed (SHA-256 of the bytes and a 64-bit dHash of the content), then all pairs
within ``--max-distance`` dHash bits are reported with their scope: within one split,
across splits of one collection (possible train/val/test leakage), or across collections.
Nothing is modified, moved or deleted; borderline matches are left for human review.

Outputs (a new directory outside the repository):
    inventory.csv        one row per image: collection, split, path, sha256, dhash, size
    unreadable.csv       files that could not be decoded
    near_pairs.csv       all pairs with dHash distance <= --max-distance (+ same_bytes flag)
    summary.json         counts, distance histograms per scope, and for each ordered
                         (query split, reference split) the share of query images with at
                         least one match in the reference at each distance
    review/              optional side-by-side sheets of sampled pairs per distance

Example:
    python scripts/audit_duplicates.py \
        --images dfire:train=~/datasets/dfire/train/images \
        --images dfire:val=~/datasets/dfire/val/images \
        --images dfire:test=~/datasets/dfire/test/images \
        --max-distance 10 --review-pairs 12 --out ~/firewatch_runs/analysis/dedup_dfire
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from firewatch.data.dedup import (
    ImageRecord,
    connected_groups,
    hash_image,
    near_duplicate_pairs,
    pair_scope,
    sha256_file,
)
from firewatch.data.dfire import DEFAULT_IMAGE_EXTENSIONS
from firewatch.utils.paths import ensure_outside_repo, expand_path


def parse_source(text: str) -> tuple[str, str, Path]:
    try:
        label, directory = text.split("=", 1)
        collection, split = label.split(":", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected COLLECTION:SPLIT=DIR, got {text!r}") from None
    if not collection or not directory:
        raise argparse.ArgumentTypeError(f"expected COLLECTION:SPLIT=DIR, got {text!r}")
    return collection, split, expand_path(directory)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--images",
        type=parse_source,
        action="append",
        required=True,
        metavar="COLLECTION:SPLIT=DIR",
        help="image directory to include (repeatable)",
    )
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument(
        "--max-distance",
        type=int,
        default=10,
        help="largest dHash Hamming distance reported (default 10 of 64 bits)",
    )
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument(
        "--review-pairs",
        type=int,
        default=0,
        help="sample this many pairs per distance into review sheets (0 = none)",
    )
    p.add_argument("--seed", type=int, default=0, help="seed for review sampling")
    return p.parse_args(argv)


def _hash_one(task: tuple[str, str, str]) -> ImageRecord | tuple[str, str, str, str]:
    path, collection, split = task
    try:
        return hash_image(path, collection, split)
    except Exception as exc:  # unreadable or corrupt file: report, do not stop
        return (collection, split, path, repr(exc))


def list_images(directory: Path) -> list[Path]:
    return sorted(
        p
        for p in directory.iterdir()
        if p.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS and p.is_file()
    )


def coverage(records, pairs, max_distance):
    """Share of query-split images with >= 1 match in each reference split, per distance."""
    best: dict[tuple[int, str], int] = {}  # (image index, other label) -> smallest distance
    labels = [f"{r.collection}:{r.split}" for r in records]
    for i, j, d in pairs:
        for a, b in ((i, j), (j, i)):
            key = (a, labels[b])
            if d < best.get(key, max_distance + 1):
                best[key] = d
    totals = Counter(labels)
    out: dict[str, dict] = {}
    for q in sorted(totals):
        for ref in sorted(totals):
            dists = [d for (a, lab), d in best.items() if lab == ref and labels[a] == q]
            if not dists:
                continue
            out[f"{q} -> {ref}"] = {
                "query_images": totals[q],
                "share_with_match_at_or_below": {
                    str(k): round(sum(d <= k for d in dists) / totals[q], 4)
                    for k in range(max_distance + 1)
                },
            }
    return out


def review_sheets(records, pairs, out: Path, per_distance: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    by_d = defaultdict(list)
    for p in pairs:
        by_d[p[2]].append(p)
    written = []
    tile = 220
    for d in sorted(by_d):
        sample = rng.sample(by_d[d], min(per_distance, len(by_d[d])))
        sheet = Image.new("RGB", (2 * tile, len(sample) * (tile + 16)), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for row, (i, j, _) in enumerate(sample):
            for col, k in enumerate((i, j)):
                with Image.open(records[k].path) as im:
                    im = im.convert("RGB")
                    im.thumbnail((tile, tile))
                    sheet.paste(im, (col * tile, row * (tile + 16)))
                draw.text(
                    (col * tile + 2, row * (tile + 16) + tile + 2),
                    f"{records[k].split}/{Path(records[k].path).name}",
                    fill=(255, 255, 255),
                )
        name = f"review_distance_{d:02d}.png"
        sheet.save(out / "review" / name)
        written.append(name)
    return written


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = args.out.expanduser()
    try:
        ensure_outside_repo(out, "audit output directory")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        return 2
    tasks = []
    for collection, split, directory in args.images:
        if not directory.is_dir():
            print(f"error: not a directory: {directory}", file=sys.stderr)
            return 2
        tasks += [(str(p), collection, split) for p in list_images(directory)]
    out.mkdir(parents=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_hash_one, tasks, chunksize=64))
    records = [r for r in results if isinstance(r, ImageRecord)]
    unreadable = [r for r in results if not isinstance(r, ImageRecord)]
    pairs = near_duplicate_pairs(records, args.max_distance)

    with (out / "inventory.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["collection", "split", "path", "sha256", "dhash", "width", "height", "bytes"])
        for r in records:
            w.writerow(
                [
                    r.collection,
                    r.split,
                    r.path,
                    r.sha256,
                    f"{r.dhash:016x}",
                    r.width,
                    r.height,
                    r.size_bytes,
                ]
            )
    with (out / "unreadable.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["collection", "split", "path", "error"])
        w.writerows(unreadable)
    with (out / "near_pairs.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["distance", "scope", "same_bytes", "path_a", "split_a", "path_b", "split_b"])
        for i, j, d in pairs:
            a, b = records[i], records[j]
            w.writerow(
                [
                    d,
                    pair_scope(a, b),
                    a.sha256 == b.sha256,
                    a.path,
                    f"{a.collection}:{a.split}",
                    b.path,
                    f"{b.collection}:{b.split}",
                ]
            )

    hist: dict[str, Counter] = defaultdict(Counter)
    for i, j, d in pairs:
        hist[pair_scope(records[i], records[j])][d] += 1
    groups = connected_groups(len(records), [p for p in pairs if p[2] <= args.max_distance])
    review = []
    if args.review_pairs:
        (out / "review").mkdir()
        review = review_sheets(records, pairs, out, args.review_pairs, args.seed)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": [{"collection": c, "split": s, "dir": str(d)} for c, s, d in args.images],
        "images_hashed": len(records),
        "images_per_source": dict(Counter(f"{r.collection}:{r.split}" for r in records)),
        "unreadable": len(unreadable),
        "max_distance": args.max_distance,
        "exact_duplicate_pairs": sum(
            1 for i, j, _ in pairs if records[i].sha256 == records[j].sha256
        ),
        "pairs_by_scope_and_distance": {
            k: dict(sorted(v.items())) for k, v in sorted(hist.items())
        },
        "near_duplicate_groups": len(groups),
        "largest_group_size": max((len(g) for g in groups), default=0),
        "coverage": coverage(records, pairs, args.max_distance),
        "review_sheets": review,
        "method": "sha256 of file bytes; 64-bit dHash (EXIF-transposed, greyscale, 9x8 Lanczos)",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "python": platform.python_version(),
    }
    with (out / "summary.json").open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "images_hashed",
                    "unreadable",
                    "exact_duplicate_pairs",
                    "near_duplicate_groups",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
