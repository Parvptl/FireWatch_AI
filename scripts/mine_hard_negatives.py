#!/usr/bin/env python
"""Mine hard-negative candidates with a trained detector and build a blind review package.

Read-only for data and model. Steps:

1. Pool: rows of one or more audit ``records.csv`` files (scripts/audit_source.py) whose
   category is in --categories (default other_only, empty), minus --exclude-list paths
   (e.g. images quarantined by the overlap screen). Positive images are never mined.
2. Inference (skipped with --detections): the checkpoint at --weights, conf --conf,
   imgsz --imgsz; every detection is kept in detections.jsonl with image statistics of the
   top box (saturated/red-orange share, position) and heuristic cues.
3. Selection (firewatch.data.mining.select_for_review): 'hard' = max fire/smoke conf >=
   --hard-threshold; plus a seeded --coverage-fraction random sample of the rest.
4. Review package (review/): shuffled opaque review ids; one clean image per id (no model
   boxes, so reviewers are not anchored), contact sheets, a CSV template per reviewer and
   an offline HTML page that exports the same CSV. Reviewer names are configurable.
   --no-review-package skips it (E3: candidates go to the automated screen instead, and
   --detections reuses the P1 output of scripts/detect_frames.py, which has the same format).
5. mining_report.json/md: hard rate per source / luma band / cue, and a sampling-bias table
   (pool vs selection) for source, luma band, size band and selection reason.

Example:
    python scripts/mine_hard_negatives.py --round r1 \
        --records lfdn=~/firewatch_runs/analysis/.../audit_lfdn/records.csv \
        --records fireandsmoke=.../audit_fireandsmoke/records.csv \
        --weights ~/firewatch_runs/baseline_imgsz960/weights/best.pt --device 0 \
        --out ~/firewatch_runs/analysis/stage3_mining_r1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from firewatch.data.image_stats import CUES, box_cues
from firewatch.data.mining import (
    CATEGORIES,
    DECISIONS,
    assign_review_ids,
    bias_report,
    select_for_review,
)
from firewatch.utils.paths import ensure_outside_repo, expand_path


def parse_named(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected SOURCE=records.csv, got {text!r}")
    return name, expand_path(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def run_inference(pool: list[dict], a, out: Path) -> None:
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(a.weights))
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    if [names[i] for i in sorted(names)] != ["smoke", "fire"]:
        raise SystemExit(f"error: checkpoint classes {names} are not [smoke, fire]")
    with (out / "detections.jsonl").open("x", encoding="utf-8") as fh:
        for i in range(0, len(pool), a.batch):
            chunk = pool[i : i + a.batch]
            res = model.predict(
                [c["path"] for c in chunk],
                imgsz=a.imgsz,
                conf=a.conf,
                iou=0.7,
                max_det=300,
                device=a.device,
                verbose=False,
            )
            for c, r in zip(chunk, res, strict=True):
                dets = []
                if r.boxes is not None and len(r.boxes):
                    for b, p, k in zip(
                        r.boxes.xyxy.cpu().tolist(),
                        r.boxes.conf.cpu().tolist(),
                        r.boxes.cls.cpu().tolist(),
                        strict=True,
                    ):
                        dets.append(
                            {
                                "class_name": names[int(k)],
                                "confidence": round(p, 4),
                                "bbox": [round(v, 1) for v in b],
                            }
                        )
                rec = {"path": c["path"], "dets": dets}
                if dets:
                    top = max(dets, key=lambda d: d["confidence"])
                    img = cv2.imread(c["path"])
                    if img is not None:
                        rec["top_box_stats"] = box_cues(img, top["bbox"])
                fh.write(json.dumps(rec) + "\n")
            print(f"  scored {min(i + a.batch, len(pool))}/{len(pool)}", flush=True)


def review_package(sel: list[dict], out: Path, reviewers: list[str], tile: int = 360) -> None:
    from PIL import Image, ImageDraw

    rv = out / "review"
    (rv / "images").mkdir(parents=True)
    for c in sel:
        ext = Path(c["path"]).suffix.lower()
        (rv / "images" / f"{c['review_id']}{ext}").symlink_to(c["path"])
    per, cols = 12, 4
    for s in range(0, len(sel), per):
        chunk = sel[s : s + per]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, rows * (tile + 22)), (15, 15, 15))
        d = ImageDraw.Draw(sheet)
        for i, c in enumerate(chunk):
            try:
                with Image.open(c["path"]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((tile, tile))
                    x0, y0 = (i % cols) * tile, (i // cols) * (tile + 22)
                    sheet.paste(im, (x0, y0 + 22))
                    d.text((x0 + 4, y0 + 4), c["review_id"], fill=(255, 255, 255))
            except OSError:
                pass
        sheet.save(rv / f"sheet_{s // per + 1:04d}.jpg", quality=88)
    for name in reviewers:
        with (rv / f"review_{name}.csv").open("x", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["review_id", "decision", "category", "notes"])
            w.writerows([[c["review_id"], "", "", ""] for c in sel])
    opts_d = "".join(f"<option>{x}</option>" for x in ("",) + DECISIONS)
    opts_c = "".join(f"<option>{x}</option>" for x in ("",) + CATEGORIES)

    def src(c):
        return f"images/{html.escape(c['review_id'])}{Path(c['path']).suffix.lower()}"

    items = "".join(
        f'<div class="it"><a href="{src(c)}" target="_blank">'
        f'<img loading="lazy" src="{src(c)}"></a><b>{c["review_id"]}</b>'
        f'<select data-id="{c["review_id"]}" class="d">{opts_d}</select>'
        f'<select data-id="{c["review_id"]}" class="c">{opts_c}</select></div>'
        for c in sel
    )
    (rv / "review.html").write_text(
        f"""<!doctype html><meta charset="utf-8">
<title>Hard-negative review</title><style>body{{font:14px sans-serif;background:#111;color:#eee}}
.it{{display:inline-block;width:380px;margin:6px;vertical-align:top}}img{{width:370px}}
select{{margin:2px}}</style>
<p>Look at the whole image (click to open full size). Decision: <b>no_fire_smoke</b> only if
there is certainly no flame and no visible smoke anywhere, however faint. Otherwise choose
contains_fire_or_smoke or unsure. Category = what most looks like fire/smoke. Reviewer name:
<input id="who" placeholder="your name"> <button onclick="exp()">Export CSV</button></p>
{items}
<script>
function exp(){{let rows=[["review_id","decision","category","notes"]];
document.querySelectorAll("select.d").forEach(d=>{{let c=document.querySelector(
'select.c[data-id="'+d.dataset.id+'"]');rows.push([d.dataset.id,d.value,c.value,""])}});
let b=new Blob([rows.map(r=>r.join(",")).join("\\n")],{{type:"text/csv"}});
let a=document.createElement("a");a.href=URL.createObjectURL(b);
a.download="review_"+(document.getElementById("who").value||"reviewer")+".csv";a.click()}}
</script>""",
        encoding="utf-8",
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--records", type=parse_named, action="append", required=True)
    p.add_argument("--categories", nargs="+", default=["other_only", "empty"])
    p.add_argument("--exclude-list", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--detections", type=Path, help="reuse detections.jsonl (no inference)")
    p.add_argument("--round", required=True, help="mining round id, e.g. r1")
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hard-threshold", type=float, default=0.10)
    p.add_argument("--coverage-fraction", type=float, default=0.20)
    p.add_argument("--reviewers", nargs="+", default=["reviewer_1", "reviewer_2"])
    p.add_argument(
        "--no-review-package",
        action="store_true",
        help="skip the human review package (E3 automated screen: scripts/screen_negatives.py)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    out = a.out.expanduser()
    try:
        ensure_outside_repo(out, "mining output directory")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        return 2
    if not a.no_review_package and len(set(a.reviewers)) != 2:
        print("error: exactly two distinct reviewer names", file=sys.stderr)
        return 2
    exclude = set()
    if a.exclude_list:
        exclude = {
            os.path.realpath(x.strip())
            for x in a.exclude_list.read_text().splitlines()
            if x.strip()
        }
    pool = []
    for source, path in a.records:
        with path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (
                    r["category"] in a.categories
                    and r["readable"] == "True"
                    and os.path.realpath(r["path"]) not in exclude
                ):
                    lum = float(r["luma_mean"]) if r["luma_mean"] else None
                    pool.append(
                        {
                            "source": source,
                            "path": r["path"],
                            "group": f"{source}:{r['group_hint']}",
                            "category_in_source": r["category"],
                            "luma_band": "dark" if lum is not None and lum < 60 else "bright",
                            "size_band": "<=640"
                            if max(int(r["width"] or 0), int(r["height"] or 0)) <= 640
                            else ">640",
                        }
                    )
    if not pool:
        print("error: empty pool", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    if a.detections:
        (out / "detections.jsonl").symlink_to(a.detections.expanduser().resolve())
    else:
        run_inference(pool, a, out)
    det = {}
    with (out / "detections.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            det[r["path"]] = r
    for c in pool:
        r = det.get(c["path"], {"dets": []})
        c["max_fire"] = max(
            (d["confidence"] for d in r["dets"] if d["class_name"] == "fire"), default=0.0
        )
        c["max_smoke"] = max(
            (d["confidence"] for d in r["dets"] if d["class_name"] == "smoke"), default=0.0
        )
        c["n_det"] = len(r["dets"])
        st = r.get("top_box_stats") or {}
        c["cues"] = st.get("cues", "")
        c["round"] = a.round
    select_for_review(pool, a.hard_threshold, a.coverage_fraction, a.seed)
    sel = assign_review_ids(pool, a.round, a.seed)
    keys = [
        "review_id",
        "round",
        "source",
        "path",
        "group",
        "category_in_source",
        "selection",
        "max_fire",
        "max_smoke",
        "n_det",
        "cues",
        "luma_band",
        "size_band",
    ]
    with (out / "candidates.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(pool, key=lambda c: c["path"]))
    if not a.no_review_package:
        review_package(sel, out, a.reviewers)

    def rate(rows, th):
        return (
            round(sum(max(c["max_fire"], c["max_smoke"]) >= th for c in rows) / len(rows), 4)
            if rows
            else None
        )

    strata = defaultdict(list)
    for c in pool:
        strata[f"source={c['source']}"].append(c)
        strata[f"luma={c['luma_band']}"].append(c)
        for cue in c["cues"].split():
            strata[f"cue={cue}"].append(c)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "round": a.round,
        "weights": str(a.weights),
        "weights_sha256": sha256(a.weights),
        "conf": a.conf,
        "imgsz": a.imgsz,
        "hard_threshold": a.hard_threshold,
        "coverage_fraction": a.coverage_fraction,
        "seed": a.seed,
        "reviewers": None if a.no_review_package else a.reviewers,
        "review_package": not a.no_review_package,
        "pool": len(pool),
        "selection": dict(Counter(c["selection"] for c in pool)),
        "hard_rate": {
            k: {
                "n": len(v),
                "ge_0.10": rate(v, 0.10),
                "ge_0.25": rate(v, 0.25),
                "ge_0.35": rate(v, 0.35),
            }
            for k, v in sorted(strata.items())
        },
        "sampling_bias": bias_report(
            pool, sel, ("source", "luma_band", "size_band", "category_in_source")
        ),
        "selection_reason_in_review": dict(Counter(c["selection"] for c in sel)),
        "cue_definitions": CUES,
        "note": "cues are image statistics of the top detection, not categories; reviewers "
        "assign categories blind to the selection reason",
    }
    (out / "mining_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"pool": len(pool), "selection": report["selection"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
