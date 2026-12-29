#!/usr/bin/env python
"""Audit one external image dataset: counts, formats, classes, sizes, groups, contact sheets.

Read-only. Reads the source through ``firewatch.data.sources`` (YOLO / VOC / COCO) using the
class map from the source registry (configs/sources.yaml), and writes to a new directory:

    records.csv      one row per image: split, path, size, category, boxes per mapped class,
                     dropped boxes, original stem, group hint, mean luma (day/night proxy)
    report.json      totals, per split and category, class/box statistics, dimension and
                     luma histograms, group statistics, label errors
    report.md        the same as readable tables
    sheets/          seeded contact sheets per category (and per luma band for other_only)

Categories: positive / other_only / empty / unlabelled (see sources.py). other_only and empty
images are only *candidates* for negatives; they are not negatives until reviewed.

Example:
    python scripts/audit_source.py --source fireandsmoke --out ~/firewatch_runs/analysis/x
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageStat

from firewatch.data.sources import (
    DROP,
    SourceError,
    categorize,
    map_boxes,
    normalise_class_map,
    read_source,
)
from firewatch.utils.paths import ensure_outside_repo, expand_path

REGISTRY = Path(__file__).resolve().parents[1] / "configs" / "sources.yaml"
DARK_LUMA = 60.0  # mean luma below this -> "dark" (night proxy; verify on the sheets)
COLOURS = {0: (80, 160, 255), 1: (255, 60, 40), DROP: (255, 220, 0)}


def load_registry(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("sources", {})


def luma_and_size(path: Path) -> tuple[float | None, int | None, int | None, str | None]:
    try:
        with Image.open(path) as im:
            w, h = im.size
            im.draft("L", (64, 64))
            small = im.convert("L").resize((32, 32))
            return ImageStat.Stat(small).mean[0], w, h, None
    except Exception as exc:
        return None, None, None, repr(exc)


def sheet(rows: list[dict], path: Path, title: str, tile: int = 200, cols: int = 8) -> None:
    n = len(rows)
    if not n:
        return
    grid = Image.new("RGB", (cols * tile, ((n + cols - 1) // cols) * tile + 24), (15, 15, 15))
    d = ImageDraw.Draw(grid)
    d.text((4, 4), title[:160], fill=(255, 255, 255))
    for i, r in enumerate(rows):
        try:
            with Image.open(r["path"]) as im:
                im = im.convert("RGB")
                w, h = im.size
                scale = tile / max(w, h)
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        except OSError:
            continue
        dr = ImageDraw.Draw(im)
        for cls, xc, yc, bw, bh in r["_boxes"]:
            x1, y1 = (xc - bw / 2) * im.width, (yc - bh / 2) * im.height
            x2, y2 = (xc + bw / 2) * im.width, (yc + bh / 2) * im.height
            dr.rectangle([x1, y1, x2, y2], outline=COLOURS.get(cls, (0, 255, 0)), width=2)
        x0, y0 = (i % cols) * tile, (i // cols) * tile + 24
        grid.paste(im, (x0, y0))
        d.text((x0 + 2, y0 + 2), str(i), fill=(255, 255, 255))
    grid.save(path, quality=85)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True)
    p.add_argument("--root", help="override the registry root")
    p.add_argument("--format", choices=("yolo", "voc", "coco", "none"))
    p.add_argument("--registry", type=Path, default=REGISTRY)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sheet-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    reg = load_registry(a.registry).get(a.source)
    if reg is None:
        print(f"error: {a.source!r} not in {a.registry}", file=sys.stderr)
        return 2
    root = expand_path(a.root or reg["root"])
    out = a.out.expanduser()
    try:
        ensure_outside_repo(out, "audit output directory")
        class_map = normalise_class_map(reg.get("class_map") or {})
    except (ValueError, SourceError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"error: source root not found: {root}", file=sys.stderr)
        return 2
    fmt = a.format or reg.get("format")

    rows, errors, unknown = [], [], Counter()
    try:
        for rec in read_source(root, a.source, fmt):
            luma, w, h, err = luma_and_size(rec.image)
            row = {
                "split": rec.split,
                "path": str(rec.image),
                "label": str(rec.label) if rec.label else "",
                "width": w or rec.width,
                "height": h or rec.height,
                "luma_mean": None if luma is None else round(luma, 1),
                "original_stem": rec.original_stem,
                "group_hint": rec.group_hint,
                "readable": err is None,
            }
            if err:
                errors.append({"path": str(rec.image), "error": err})
            try:
                kept, dropped = map_boxes(rec, class_map)
                row["category"] = categorize(rec, class_map)
            except SourceError as exc:
                for name, *_ in rec.boxes:
                    if name.strip().lower() not in class_map:
                        unknown[name] += 1
                errors.append({"path": str(rec.image), "error": str(exc)})
                kept, dropped, row["category"] = [], [], "error"
            row["boxes_smoke"] = sum(1 for b in kept if b[0] == 0)
            row["boxes_fire"] = sum(1 for b in kept if b[0] == 1)
            row["boxes_dropped"] = len(dropped)
            row["source_classes"] = ";".join(sorted({n for n, *_ in rec.boxes}))
            row["_boxes"] = kept + [(DROP, *b[1:]) for b in dropped]
            row["_areas"] = [(b[0], b[3] * b[4]) for b in kept]
            rows.append(row)
    except SourceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    out.mkdir(parents=True)
    (out / "sheets").mkdir()
    keys = [
        "split",
        "path",
        "label",
        "width",
        "height",
        "category",
        "boxes_smoke",
        "boxes_fire",
        "boxes_dropped",
        "source_classes",
        "original_stem",
        "group_hint",
        "luma_mean",
        "readable",
    ]
    with (out / "records.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    cat = Counter(r["category"] for r in rows)
    by_split = defaultdict(Counter)
    for r in rows:
        by_split[r["split"] or "(none)"][r["category"]] += 1
    areas = defaultdict(list)
    for r in rows:
        for c, ar in r["_areas"]:
            areas[c].append(ar)

    def q(v):
        if not v:
            return None
        s = sorted(v)
        return {
            k: round(s[int(f * (len(s) - 1))], 6)
            for k, f in (("p10", 0.1), ("median", 0.5), ("p90", 0.9))
        }

    dims = Counter(f"{r['width']}x{r['height']}" for r in rows if r["width"])
    groups = Counter(r["group_hint"] for r in rows)
    lumas = [r["luma_mean"] for r in rows if r["luma_mean"] is not None]
    other_only = [r for r in rows if r["category"] == "other_only"]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": a.source,
        "root": str(root),
        "format": fmt or "auto",
        "class_map": class_map,
        "images": len(rows),
        "unreadable": sum(not r["readable"] for r in rows),
        "label_errors": sum(r["category"] == "error" for r in rows),
        "unmapped_source_classes": dict(unknown),
        "by_category": dict(cat),
        "by_split_and_category": {k: dict(v) for k, v in sorted(by_split.items())},
        "source_class_box_counts": dict(
            Counter(n for r in rows for n in r["source_classes"].split(";") if n)
        ),
        "boxes": {
            "smoke": sum(r["boxes_smoke"] for r in rows),
            "fire": sum(r["boxes_fire"] for r in rows),
            "dropped": sum(r["boxes_dropped"] for r in rows),
        },
        "box_area_fraction": {"smoke": q(areas[0]), "fire": q(areas[1])},
        "images_with": {
            "smoke": sum(r["boxes_smoke"] > 0 for r in rows),
            "fire": sum(r["boxes_fire"] > 0 for r in rows),
        },
        "dimensions_top": dims.most_common(10),
        "distinct_dimensions": len(dims),
        "luma": {
            "median": statistics.median(lumas) if lumas else None,
            "dark_share": round(sum(x < DARK_LUMA for x in lumas) / len(lumas), 4)
            if lumas
            else None,
            "dark_threshold": DARK_LUMA,
        },
        "other_only_dark_vs_bright": {
            "dark": sum(1 for r in other_only if (r["luma_mean"] or 255) < DARK_LUMA),
            "bright": sum(1 for r in other_only if (r["luma_mean"] or 0) >= DARK_LUMA),
        },
        "group_hints": {
            "groups": len(groups),
            "largest": groups.most_common(5),
            "singletons": sum(1 for v in groups.values() if v == 1),
            "note": "file-name heuristic; combine with dHash components",
        },
        "errors_sample": errors[:20],
    }
    rng = random.Random(a.seed)
    sheets = []
    strata = {c: [r for r in rows if r["category"] == c] for c in cat}
    strata["other_only_dark"] = [r for r in other_only if (r["luma_mean"] or 255) < DARK_LUMA]
    strata["other_only_bright"] = [r for r in other_only if (r["luma_mean"] or 0) >= DARK_LUMA]
    for name, pool in strata.items():
        sample = rng.sample(pool, min(a.sheet_size, len(pool)))
        fn = f"{a.source}_{name}.jpg"
        sheet(
            sample,
            out / "sheets" / fn,
            f"{a.source} | {name} | {len(sample)} of {len(pool)} | seed {a.seed} | "
            "red=fire blue=smoke yellow=dropped(other)",
        )
        sheets.append(fn)
    report["sheets"] = sheets
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# Audit: {a.source}",
        "",
        f"Root `{root}`, format {report['format']}, "
        f"{len(rows)} images, {report['unreadable']} unreadable, "
        f"{report['label_errors']} label errors.",
        "",
        "| Category | Images |",
        "| --- | --- |",
    ]
    md += [f"| {k} | {v} |" for k, v in sorted(cat.items())]
    md += ["", "| Split | " + " | ".join(sorted(cat)) + " |", "| --- |" + " --- |" * len(cat)]
    md += [
        f"| {s} | " + " | ".join(str(by_split[s][c]) for c in sorted(cat)) + " |"
        for s in sorted(by_split)
    ]
    md += [
        "",
        f"Boxes: {report['boxes']}; source classes: "
        f"{report['source_class_box_counts']}; unmapped: {dict(unknown)}",
        f"Box area fraction: {report['box_area_fraction']}",
        f"Top dimensions: {report['dimensions_top'][:5]} ({len(dims)} distinct)",
        f"Luma: {report['luma']}; other_only dark/bright: {report['other_only_dark_vs_bright']}",
        f"Group hints: {report['group_hints']['groups']} groups, largest "
        f"{report['group_hints']['largest'][:3]}",
        "",
        "Contact sheets: " + ", ".join(sheets),
    ]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"images": len(rows), "by_category": dict(cat), "errors": len(errors)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
