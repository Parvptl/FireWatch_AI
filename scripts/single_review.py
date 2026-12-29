#!/usr/bin/env python
"""E3′ single-reviewer review package: build, redo a void batch, merge.

Rules: firewatch.data.single_review.


build  Candidates of a mining round (candidates.csv; --select, default hard and coverage) plus
       sentinel positives (train/images paths with YOLO labels; never protected data) become
       blind batches:
         handout/README.md                 rules and schedule for the reviewer
         handout/<batch>/images/<id>.jpg   every item re-encoded to 640x480 JPEG (no format cue)
         handout/<batch>/review.html       offline page: decision + category, exports the CSV
         handout/<batch>/review_<batch>.csv
         key/key.csv                       id -> path, kind; never given to the reviewer
         build.json                        counts, seed, hashes
       Original batches b01.. (<= 200 real items each); the repeat batch R (10 % of items, new
       ids) must be done >= 24 h after the last original batch.
redo   A one-time redo of a void batch (new ids, sentinels and order): handout/<batch>r.
merge  Reads handout-format CSVs from --reviews and writes single_review.csv (one row per
       candidate: verified_single / excluded_* / rejected_fire_smoke, reviewer category) and
       review_summary.json (batch validity, repeat kappa). single_review.csv is the input of
       ``scripts/merge_reviews.py --screen``.

Examples:
    python scripts/single_review.py build --mining <mining dir> --sentinels sentinels.txt \
        --seed 0 --out <package dir>
    python scripts/single_review.py redo --build <package dir> --batch b03 --sentinels sentinels.txt
    python scripts/single_review.py merge --build <package dir> --reviews <returned csv dir> \
        --mining <mining dir> --out <merge dir>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from firewatch.data import single_review as SR
from firewatch.data.mining import CATEGORIES, DECISIONS
from firewatch.evaluation.fixed_conf import read_yolo_label
from firewatch.utils.paths import ensure_outside_repo, expand_path

KEY_FIELDS = ["review_id", "batch", "kind", "path", "repeat_of"]
CSV_FIELDS = ["review_id", "decision", "category", "notes", "completed_utc"]
README = """# FireWatch E3′: single-reviewer image review

You are the only reviewer. Work alone, without model outputs, and do not discuss items.

**For every image:**
- `decision`:
  - `no_fire_smoke` **only if you are certain** there is no flame and no visible smoke anywhere
    in the image, however small or faint;
  - `contains_fire_or_smoke` if you see any;
  - `unsure` otherwise. When in doubt, never answer `no_fire_smoke`.
- `category`: what in the image most resembles fire or smoke. Use one of: {categories}.
  Choose `other` if nothing does.

**How:**
1. Open `<batch>/review.html` in a browser.
2. Answer every image, then press **Export CSV** and return the file `review_<batch>.csv`.
3. Do one batch per sitting; take breaks between batches, not within one.

**Schedule:**
- Batches {originals} first, in any order.
- Batch **R** only **at least 24 hours after** you finish the last of them.

Some images are checks of the procedure. Answer every image the same way. The images stay
within the project: do not post or share them.
"""
PAGE = """<!doctype html><meta charset="utf-8"><title>Review {batch}</title>
<style>body{{font:15px sans-serif;background:#111;color:#eee;max-width:900px;margin:auto}}
.it{{margin:18px 0;padding:8px;border:1px solid #333}}img{{width:100%}}label{{margin-right:14px}}
.done{{border-color:#2a6}}</style>
<h2>Batch {batch}: {n} images</h2>
<p>Decision <b>no_fire_smoke</b> only if you are certain there is no flame and no visible smoke
anywhere, however faint. Otherwise choose contains_fire_or_smoke or unsure.
<span id="left"></span></p>
{items}
<p><button onclick="exp()">Export CSV</button> (only when every image is answered)</p>
<script>
const ids={ids};
function upd(){{let n=0;ids.forEach(i=>{{
const d=document.querySelector('input[name="'+i+'"]:checked');
document.getElementById("b-"+i).className="it"+(d?" done":"");if(!d)n++}});
document.getElementById("left").textContent=n+" left";return n}}
document.addEventListener("change",upd);upd();
function exp(){{if(upd()>0){{alert("Answer every image first.");return}}
const t=new Date().toISOString();
let rows=[["review_id","decision","category","notes","completed_utc"]];
ids.forEach(i=>{{const d=document.querySelector('input[name="'+i+'"]:checked').value;
const c=document.getElementById("c-"+i).value;rows.push([i,d,c,"",t])}});
const b=new Blob([rows.map(r=>r.join(",")).join("\\n")+"\\n"],{{type:"text/csv"}});
const a=document.createElement("a");a.href=URL.createObjectURL(b);
a.download="review_{batch}.csv";a.click()}}
</script>"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with expand_path(path).open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def read_list(path: Path) -> list[str]:
    return [x.strip() for x in expand_path(path).read_text().splitlines() if x.strip()]


def sentinel_pool(path: Path) -> list[str]:
    pool = read_list(path)
    for x in pool:
        p = Path(x)
        if p.parent.name != "images" or p.parent.parent.name != "train":
            raise SR.ReviewError(f"sentinels must be train/images paths (e.g. {x})")
        if not read_yolo_label(p.parent.parent / "labels" / f"{p.stem}.txt"):
            raise SR.ReviewError(f"sentinel without a fire/smoke label: {x}")
    return pool


def write_batch(out: Path, batch: str, rows: list[dict]) -> None:
    from PIL import Image

    d = out / "handout" / batch
    (d / "images").mkdir(parents=True)
    rows = sorted(rows, key=lambda k: k["review_id"])
    for k in rows:
        with Image.open(k["path"]) as im:
            im.convert("RGB").resize((640, 480)).save(
                d / "images" / f"{k['review_id']}.jpg", quality=92
            )
    opts = "".join(f"<option>{c}</option>" for c in ("",) + CATEGORIES)
    items = "".join(
        f'<div class="it" id="b-{k["review_id"]}"><b>{k["review_id"]}</b><br>'
        f'<img loading="lazy" src="images/{k["review_id"]}.jpg"><br>'
        + "".join(
            f'<label><input type="radio" name="{k["review_id"]}" value="{v}"> {v}</label>'
            for v in DECISIONS
        )
        + f'<select id="c-{k["review_id"]}">{opts}</select></div>'
        for k in rows
    )
    ids = json.dumps([k["review_id"] for k in rows])
    (d / "review.html").write_text(
        PAGE.format(batch=html.escape(batch), n=len(rows), items=items, ids=ids), encoding="utf-8"
    )
    with (d / f"review_{batch}.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_FIELDS)
        w.writerows([[k["review_id"], "", "", "", ""] for k in rows])


def write_key(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=KEY_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda k: k["review_id"]))


def load_key(build: Path) -> list[dict]:
    rows = []
    for p in sorted((build / "key").glob("key*.csv")):
        rows += read_csv(p)
    return rows


def candidates(mining: Path, select: list[str]) -> list[dict]:
    rows = read_csv(expand_path(mining) / "candidates.csv")
    return [r for r in rows if r["selection"] in select]


def build(a) -> int:
    out = expand_path(a.out)
    try:
        ensure_outside_repo(out, "review package")
        if out.exists():
            raise SR.ReviewError(f"output directory already exists: {out}")
        items = [r["path"] for r in candidates(a.mining, a.select)]
        key = SR.plan(items, sentinel_pool(a.sentinels), a.seed)
    except (OSError, SR.ReviewError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    staging = out.with_name(f".{out.name}.partial")
    (staging / "key").mkdir(parents=True)
    batches = sorted({k["batch"] for k in key})
    for b in batches:
        write_batch(staging, b, [k for k in key if k["batch"] == b])
    originals = [b for b in batches if b != SR.REPEAT_BATCH]
    (staging / "handout" / "README.md").write_text(
        README.format(categories=", ".join(CATEGORIES), originals=", ".join(originals)),
        encoding="utf-8",
    )
    write_key(staging / "key" / "key.csv", key)
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidates": len(items),
        "batches": {b: dict(Counter(k["kind"] for k in key if k["batch"] == b)) for b in batches},
        "seed": a.seed,
        "rules": {
            "batch_size": SR.BATCH_SIZE,
            "sentinel_fraction": SR.SENTINEL_FRACTION,
            "repeat_fraction": SR.REPEAT_FRACTION,
            "min_kappa": SR.MIN_KAPPA,
            "min_repeat_delay_h": SR.MIN_REPEAT_DELAY.total_seconds() / 3600,
        },
        "mining_candidates_sha256": sha256(expand_path(a.mining) / "candidates.csv"),
        "select": a.select,
        "sentinel_pool": str(a.sentinels),
        "sentinel_pool_sha256": sha256(expand_path(a.sentinels)),
        "key_sha256": sha256(staging / "key" / "key.csv"),
        "reviewer": "single project member (E3′ D1); status verified_single, never verified",
    }
    (staging / "build.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    staging.rename(out)
    print(json.dumps({"candidates": len(items), "batches": meta["batches"]}))
    return 0


def redo(a) -> int:
    bdir = expand_path(a.build)
    try:
        key = load_key(bdir)
        rows = SR.plan_redo(
            key,
            a.batch,
            sentinel_pool(a.sentinels),
            json.loads((bdir / "build.json").read_text())["seed"],
        )
    except (OSError, SR.ReviewError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    batch = rows[0]["batch"]
    write_batch(bdir, batch, rows)
    write_key(bdir / "key" / f"key_{batch}.csv", rows)
    print(json.dumps({"redo": batch, "items": dict(Counter(k["kind"] for k in rows))}))
    return 0


def merge(a) -> int:
    out = expand_path(a.out)
    try:
        ensure_outside_repo(out, "review merge directory")
        if out.exists():
            raise SR.ReviewError(f"output directory already exists: {out}")
        bdir = expand_path(a.build)
        meta = json.loads((bdir / "build.json").read_text())
        if sha256(bdir / "key" / "key.csv") != meta["key_sha256"]:
            raise SR.ReviewError("key.csv changed since build")
        if sha256(expand_path(a.mining) / "candidates.csv") != meta["mining_candidates_sha256"]:
            raise SR.ReviewError("candidates.csv is not the one the package was built from")
        key = load_key(bdir)
        answers = {}
        for p in sorted(expand_path(a.reviews).glob("review_*.csv")):
            for r in read_csv(p):
                if r["review_id"] in answers:
                    raise SR.ReviewError(f"{r['review_id']}: answered twice")
                answers[r["review_id"]] = {k: (r.get(k) or "").strip() for k in CSV_FIELDS[1:]}
        unknown = set(answers) - {k["review_id"] for k in key}
        if unknown:
            raise SR.ReviewError(f"answers for unknown ids (e.g. {sorted(unknown)[0]})")
        cands = candidates(a.mining, meta.get("select", ["hard", "coverage"]))
        light = {r["path"]: r["light"] for r in read_csv(a.frames)} if a.frames else {}
        res = SR.merge(key, answers, {c["path"]: c["group"] for c in cands})
    except (OSError, SR.ReviewError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    rows = []
    for c in cands:
        st, reason, cat = res["status"][c["path"]]
        rows.append(
            {
                "path": c["path"],
                "round": c["round"],
                "group": c["group"],
                "source": c["source"],
                "selection": c["selection"],
                "max_fire": c["max_fire"],
                "max_smoke": c["max_smoke"],
                "light": light.get(c["path"], ""),
                "category": cat if st == "verified_single" else "",
                "reviewer_category": cat,
                "status": st,
                "reason": reason,
            }
        )
    with (out / "single_review.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "valid": not res["round_void"],
        **{k: v for k, v in res.items() if k != "status"},
        "by_status": dict(Counter(r["status"] for r in rows)),
        "verified_by_category": dict(
            Counter(r["category"] for r in rows if r["status"] == "verified_single")
        ),
        "note": "verified_single = one reviewer; never 'verified' (two people)",
    }
    (out / "review_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("valid", "by_status", "kappa")}))
    return 0 if summary["valid"] else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--mining", type=Path, required=True)
    b.add_argument(
        "--select",
        nargs="+",
        default=["hard", "coverage"],
        help="candidates.csv selection values to review (default: hard coverage)",
    )
    b.add_argument("--sentinels", type=Path, required=True)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("redo")
    r.add_argument("--build", type=Path, required=True)
    r.add_argument("--batch", required=True)
    r.add_argument("--sentinels", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--build", type=Path, required=True)
    m.add_argument("--reviews", type=Path, required=True)
    m.add_argument("--mining", type=Path, required=True)
    m.add_argument("--frames", type=Path, help="CSV with path and light (day/night) for reports")
    m.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    return {"build": build, "redo": redo, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
