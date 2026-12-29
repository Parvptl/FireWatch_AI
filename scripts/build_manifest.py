#!/usr/bin/env python
"""Build and validate the provenance manifest for external images (Stage 3).

Joins, per image of a training-pool source:
    --records SOURCE=records.csv         audit rows (scripts/audit_source.py)
    --overlap DIR                        nearest.csv + query_inventory.csv, and
                                         rotation_nearest.csv when the screen ran with
                                         --rotation-search (scripts/check_overlap.py;
                                         repeatable)
    --val-refs/--test-refs/--eval-refs   which overlap reference names are protected
    --name-refs REF=LIST                 file-name screen: a source image whose original stem
                                         equals the stem of an image in LIST matches REF
    --overlap-resolutions CSV            two-reviewer verdicts on uncertain overlap cases
    --disputes CSV                       plain-dHash confirmations that a visual audit judged
                                         false: held for review instead of quarantined
    --extra-evidence CSV                 additional exclusion-only evidence from other checks
                                         (e.g. near misses, embeddings, copies of excluded
                                         images); it holds the image and its group like an
                                         uncertain match and can never confirm or release
    --candidates candidates.csv          mining rounds (repeatable) + mining_report.json
    --decisions decisions.csv            scripts/merge_reviews.py output
    --machine-policy CSV                 machine-policy approved negatives (no human review):
                                         path, source_image, selected_bucket,
                                         machine_policy_record (64-hex record id), optional
                                         machine_policy (machine_policy_approved_negative,
                                         default, or provisional_machine for the E3 screen);
                                         one
                                         canonical copy per source image; never combined with
                                         a human review of the same image
and writes a new directory with manifest.csv (columns: firewatch.data.provenance.COLUMNS),
manifest.sha256, summary.json, overlap_cases.csv, exclude_from_mining.txt (every image with
decision quarantine or overlap_review; pass it to mine_hard_negatives.py --exclude-list) and
problems.txt. Exit code 1 if validation
finds problems (the composite view builder refuses an invalid manifest too).

Only images from sources with role ``training_pool`` in configs/sources.yaml are accepted.
Every image of the source is a row, positives included: overlap is decided per source image
(all augmented copies) and applied to the whole source group, and a negative candidate must
not escape the exclusion of a positive in its group. Positives are never selected here.

A source whose registry entry lists ``screens`` is refused unless those screens were run:
``rotation`` needs rotation_nearest.csv for every image and protected reference, ``name``
needs --name-refs for the val and test references.

overlap_cases.csv lists every source image with confirmed or unresolved overlap evidence;
the unresolved (``uncertain``) rows are the overlap review queue. Resolutions CSV columns:
source_image, verdict (distinct | duplicate), reviewer_1, reviewer_2, note. Disputes CSV
columns: source_image, reference, matched_path, earlier_verdict, note; only plain-dHash
evidence can be disputed (never file-name or identical-byte matches), and a dispute never
releases an image by itself. Extra-evidence CSV columns: path, role, reference, method,
distance, matched_path, note; the method must not be one of the screen methods (name,
same_bytes, plain, rotation).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from firewatch.data.provenance import (
    COLUMNS,
    MACHINE_APPROVALS,
    MACHINE_POLICY_APPROVED,
    approval_basis,
    classify_overlap,
    decide,
    merge_groups,
    parse_dispute,
    parse_resolution,
    row_evidence,
    source_image_key,
    validate,
)
from firewatch.data.sources import original_stem
from firewatch.utils.paths import ensure_outside_repo, expand_path

REGISTRY = Path(__file__).resolve().parents[1] / "configs" / "sources.yaml"
KNOWN_SCREENS = {"plain", "rotation", "name"}


class InputError(ValueError):
    pass


def read_csv(path: Path) -> list[dict]:
    with path.expanduser().open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def named(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text!r}")
    return name, expand_path(path)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--records", type=named, action="append", required=True)
    p.add_argument("--overlap", type=Path, action="append", required=True)
    p.add_argument("--val-refs", nargs="+", required=True)
    p.add_argument("--test-refs", nargs="+", required=True)
    p.add_argument("--eval-refs", nargs="+", default=[])
    p.add_argument("--name-refs", type=named, action="append", default=[])
    p.add_argument("--overlap-resolutions", type=Path)
    p.add_argument("--disputes", type=Path)
    p.add_argument("--extra-evidence", type=Path, action="append", default=[])
    p.add_argument("--candidates", type=Path, action="append", default=[])
    p.add_argument("--decisions", type=Path)
    p.add_argument("--machine-policy", type=Path)
    p.add_argument("--threshold", type=int, default=4, help="plain dHash admission distance")
    p.add_argument(
        "--rotation-distance", type=int, default=4, help="rotation-aware admission distance"
    )
    p.add_argument("--group-distance", type=int, default=4)
    p.add_argument("--cap", type=int)
    p.add_argument("--registry", type=Path, default=REGISTRY)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def load_rows(records, registry, registry_path) -> tuple[list[dict], dict[str, dict]]:
    rows, by_path = [], {}
    for source, path in records:
        entry = registry.get(source, {})
        if entry.get("role") != "training_pool":
            raise InputError(f"{source} is not a training_pool source in {registry_path}")
        unknown = set(entry.get("screens", [])) - KNOWN_SCREENS
        if unknown:
            raise InputError(f"{source}: unknown screens {sorted(unknown)} in {registry_path}")
        for r in read_csv(path):
            stem = r.get("original_stem") or original_stem(Path(r["path"]).stem)
            row = {k: "" for k in COLUMNS}
            row.update(
                dataset=source,
                source_split=r["split"],
                original_path=r["path"],
                source_image=f"{source}:{stem}",
                width=r["width"],
                height=r["height"],
                category_in_source=r["category"],
                group_hint=r["group_hint"],
                label_kind="positive" if r["category"] == "positive" else "negative",
                boxes_smoke=r["boxes_smoke"],
                boxes_fire=r["boxes_fire"],
                boxes_dropped=r["boxes_dropped"],
                overlap_evidence=[],
            )
            if r["readable"] != "True":
                row["review_final"] = "excluded"
            if r["path"] in by_path:
                raise InputError(f"{r['path']}: listed twice in --records")
            rows.append(row)
            by_path[r["path"]] = row
    return rows, by_path


def keep_best(row: dict, col: str, dist: int, ref: str, matched: str) -> None:
    cur = row[f"{col}_d"]
    if cur == "" or dist < int(cur):
        row[f"{col}_d"] = dist
        row[f"{col}_ref"] = f"{ref}:{matched}"


def add_screens(a, rows, by_path, roles) -> dict:
    """Attach plain, rotation and name evidence; returns which screens covered which rows."""
    seen_refs = {"plain": set(), "rotation": set()}
    rotation_cover = defaultdict(set)  # path -> references screened with rotation
    for d in a.overlap:
        d = d.expanduser()
        for r in read_csv(d / "query_inventory.csv"):
            if r["path"] in by_path:
                by_path[r["path"]].update(sha256=r["sha256"], dhash=r["dhash"])
        for r in read_csv(d / "nearest.csv"):
            row, role = by_path.get(r["path"]), roles.get(r["reference"])
            seen_refs["plain"].add(r["reference"])
            if row is None or role is None or r["distance"] == "":
                continue
            dist = int(r["distance"])
            keep_best(row, f"nearest_{role}", dist, r["reference"], r["matched_path"])
            if dist <= a.threshold:
                method = "same_bytes" if r["same_bytes"] == "True" else "plain"
                row["overlap_evidence"].append(
                    [role, r["reference"], method, dist, r["matched_path"]]
                )
        rot = d / "rotation_nearest.csv"
        if not rot.exists():
            continue
        for r in read_csv(rot):
            row, role = by_path.get(r["path"]), roles.get(r["reference"])
            seen_refs["rotation"].add(r["reference"])
            if row is None or role is None:
                continue
            rotation_cover[r["path"]].add(r["reference"])
            if r["distance"] == "" or int(r["distance"]) > a.rotation_distance:
                continue
            dist = int(r["distance"])
            keep_best(row, f"rotation_{role}", dist, r["reference"], r["matched_path"])
            row["overlap_evidence"].append(
                [role, r["reference"], "rotation", dist, r["matched_path"]]
            )
    named_roles = set()
    for ref, lst in a.name_refs:
        if ref not in roles:
            raise InputError(f"--name-refs {ref}: not a --val/--test/--eval reference")
        named_roles.add(roles[ref])
        stems = {}
        for x in lst.read_text().splitlines():
            if x.strip():
                stems.setdefault(Path(x.strip()).stem, x.strip())
        for row in rows:
            stem = row["source_image"].split(":", 1)[1]
            if stem in stems:
                item = f"{roles[ref]}:{ref}:{stems[stem]}"
                row["name_match"] = ";".join(filter(None, [row["name_match"], item]))
                row["overlap_evidence"].append([roles[ref], ref, "name", 0, stems[stem]])
    return {"seen_refs": seen_refs, "rotation_cover": rotation_cover, "named_roles": named_roles}


def check_coverage(rows, roles, registry, cover) -> None:
    for kind in ("plain", "rotation"):
        if kind == "plain" or cover["seen_refs"]["rotation"]:
            missing = sorted(set(roles) - cover["seen_refs"][kind])
            if missing:
                raise InputError(f"protected references not in the {kind} screen: {missing}")
    no_hash = sum(1 for r in rows if not r["sha256"] and r["review_final"] != "excluded")
    if no_hash:
        raise InputError(f"{no_hash} images were not screened (missing in query_inventory.csv)")
    for source in sorted({r["dataset"] for r in rows}):
        screens = set(registry[source].get("screens", []))
        if "rotation" in screens:
            short = [
                r["original_path"]
                for r in rows
                if r["dataset"] == source
                and set(roles) - cover["rotation_cover"][r["original_path"]]
            ]
            if short:
                raise InputError(
                    f"{source} requires the rotation screen; {len(short)} images lack it for "
                    f"some protected reference (e.g. {short[0]})"
                )
        if "name" in screens and not {"val", "test"} <= cover["named_roles"]:
            raise InputError(f"{source} requires --name-refs for the val and test references")


SCREEN_METHODS = {"name", "same_bytes", "plain", "rotation"}


def add_extra_evidence(paths: list[Path], by_path: dict[str, dict]) -> int:
    n = 0
    for path in paths:
        for e in read_csv(path):
            row = by_path.get(e["path"])
            if row is None:
                raise InputError(f"{path}: unknown image {e['path']}")
            method = e["method"].strip()
            if not method or method in SCREEN_METHODS:
                raise InputError(f"{path}: method {method!r} is reserved for the overlap screens")
            row["overlap_evidence"].append(
                [
                    e["role"].strip(),
                    e["reference"].strip(),
                    method,
                    int(e["distance"] or 0),
                    e["matched_path"].strip(),
                ]
            )
            n += 1
    return n


def apply_machine_policy(path: Path, by_path: dict[str, dict]) -> int:
    seen_si = {}
    for m in read_csv(path):
        row = by_path.get(m["path"])
        if row is None:
            raise InputError(f"{path}: unknown image {m['path']}")
        if row["source_image"] != m["source_image"]:
            raise InputError(
                f"{path}: {m['path']} belongs to {row['source_image']}, not {m['source_image']}"
            )
        if row["source_image"] in seen_si:
            raise InputError(
                f"{path}: two copies of {row['source_image']} (one canonical copy only)"
            )
        seen_si[row["source_image"]] = m["path"]
        if row["label_kind"] != "negative" or row["review_final"] or row["selected_bucket"]:
            raise InputError(f"{path}: {m['path']} is not an unreviewed negative candidate")
        kind = (m.get("machine_policy") or MACHINE_POLICY_APPROVED).strip()
        if kind not in MACHINE_APPROVALS:
            raise InputError(f"{path}: {m['path']}: unknown machine_policy {kind!r}")
        row.update(
            machine_policy=kind,
            machine_policy_record=m["machine_policy_record"].strip(),
            selected_bucket=m["selected_bucket"].strip(),
        )
    return len(seen_si)


def apply_disputes(path: Path, rows: list[dict], threshold: int) -> int:
    by_si = defaultdict(list)
    for r in rows:
        by_si[r["source_image"]].append(r)
    n = 0
    for d in read_csv(path):
        si, ref, mp = d["source_image"], d["reference"].strip(), d["matched_path"].strip()
        if si not in by_si:
            raise InputError(f"{path}: unknown source image {si}")
        ev = set().union(*(row_evidence(r, threshold) for r in by_si[si]))
        if not any(e[1] == ref and e[2] == "plain" and e[4] == mp for e in ev):
            raise InputError(f"{path}: {si} has no plain-dHash evidence {ref}:{mp} to dispute")
        if not d.get("earlier_verdict", "").strip():
            raise InputError(f"{path}: {si}: a dispute needs the earlier visual verdict")
        for r in by_si[si]:
            items = sorted(parse_dispute(r["overlap_dispute"]) | {(ref, mp)})
            r["overlap_dispute"] = ";".join(f"{a}:{b}" for a, b in items)
        n += 1
    return n


def apply_resolutions(path: Path, rows: list[dict], threshold: int) -> int:
    by_si = defaultdict(list)
    for r in rows:
        by_si[r["source_image"]].append(r)
    own = classify_overlap(rows, threshold).own
    n = 0
    for res in read_csv(path):
        si, verdict = res["source_image"], res["verdict"].strip()
        text = f"{verdict}; reviewers={res['reviewer_1'].strip()},{res['reviewer_2'].strip()}"
        if parse_resolution(text) is None:
            raise InputError(f"{path}: {si}: needs verdict distinct|duplicate and two reviewers")
        if si not in by_si:
            raise InputError(f"{path}: unknown source image {si}")
        if verdict == "distinct" and own[si] == "confirmed":
            raise InputError(f"{path}: {si} has confirmed overlap; it cannot be resolved distinct")
        for r in by_si[si]:
            r["overlap_resolution"] = text
        n += 1
    return n


def overlap_cases(rows, threshold, result) -> list[dict]:
    """One row per (source image with own evidence, evidence item)."""
    by_si = defaultdict(list)
    for r in rows:
        by_si[source_image_key(r)].append(r)
    out = []
    for si, rs in sorted(by_si.items()):
        ev = set().union(*(row_evidence(r, threshold) for r in rs))
        if not ev:
            continue
        status = result.own[si]
        disputed = parse_dispute(rs[0]["overlap_dispute"])
        for role, ref, method, dist, path in sorted(ev):
            out.append(
                {
                    "dataset": rs[0]["dataset"],
                    "source_image": si,
                    "source_group": rs[0]["source_group"],
                    "status": status,
                    "row_status": rs[0]["overlap_status"],
                    "categories": "|".join(sorted({r["category_in_source"] for r in rs})),
                    "copies": len(rs),
                    "role": role,
                    "reference": ref,
                    "method": method,
                    "distance": dist,
                    "hub_reference": path in result.hubs,
                    "disputed": (ref, path) in disputed,
                    "matched_path": path,
                    "example_path": rs[0]["original_path"],
                    "resolution": rs[0]["overlap_resolution"],
                }
            )
    return out


def main(argv=None) -> int:
    a = parse_args(argv)
    out = a.out.expanduser()
    try:
        ensure_outside_repo(out, "manifest output directory")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        return 2
    registry = (yaml.safe_load(a.registry.read_text()) or {}).get("sources", {})
    roles = {
        **{n: "val" for n in a.val_refs},
        **{n: "test" for n in a.test_refs},
        **{n: "eval" for n in a.eval_refs},
    }
    try:
        rows, by_path = load_rows(a.records, registry, a.registry)
        cover = add_screens(a, rows, by_path, roles)
        check_coverage(rows, roles, registry, cover)
        extra = add_extra_evidence(a.extra_evidence, by_path)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for r in rows:
        r["overlap_evidence"] = (
            json.dumps(sorted(r["overlap_evidence"])) if r["overlap_evidence"] else ""
        )
    models = set()
    for c in a.candidates:
        rep = json.loads((c.expanduser().parent / "mining_report.json").read_text())
        models.add(rep["weights_sha256"])
        for r in read_csv(c):
            row = by_path.get(r["path"])
            if row is not None:
                row.update(
                    mining_round=r["round"],
                    mining_model_sha256=rep["weights_sha256"],
                    mining_max_conf=max(float(r["max_fire"]), float(r["max_smoke"])),
                )
    try:
        machine = apply_machine_policy(a.machine_policy, by_path) if a.machine_policy else 0
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if a.decisions:
        for r in read_csv(a.decisions):
            row = by_path.get(r["path"])
            if row is not None:
                if row["machine_policy"]:
                    print(
                        f"error: {r['path']} has both a machine-policy and a human decision",
                        file=sys.stderr,
                    )
                    return 2
                row.update(
                    review_final=r["final"],
                    review_category=r["category"],
                    use=r["use"],
                    selected_bucket=r["selected_bucket"],
                )
    merge_groups(rows, a.group_distance)
    try:
        disputes = apply_disputes(a.disputes, rows, a.threshold) if a.disputes else 0
        resolved = (
            apply_resolutions(a.overlap_resolutions, rows, a.threshold)
            if a.overlap_resolutions
            else 0
        )
        decide(rows, a.threshold)
    except ValueError as exc:  # InputError and ManifestError
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = classify_overlap(rows, a.threshold)
    hubs = result.hubs
    problems = validate(rows, a.threshold, a.cap)
    cases = overlap_cases(rows, a.threshold, result)

    out.mkdir(parents=True)
    with (out / "manifest.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["dataset"], r["original_path"])))
    digest = hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest()
    (out / "manifest.sha256").write_text(f"{digest}  manifest.csv\n")
    (out / "problems.txt").write_text("".join(x + "\n" for x in problems))
    excluded = [r for r in rows if r["decision"] in ("quarantine", "overlap_review")]
    (out / "exclude_from_mining.txt").write_text(
        "".join(
            r["original_path"] + "\n" for r in sorted(excluded, key=lambda r: r["original_path"])
        )
    )
    with (out / "overlap_cases.csv").open("x", newline="", encoding="utf-8") as fh:
        fields = list(cases[0]) if cases else ["source_image"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(cases)
    si_status = {}
    for r in rows:
        si_status[(r["dataset"], r["source_image"])] = r["overlap_status"]
    group_sizes = Counter(r["source_group"] for r in rows)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_sha256": digest,
        "rows": len(rows),
        "by_decision": dict(Counter(r["decision"] for r in rows)),
        "by_dataset_and_decision": {
            f"{k[0]}:{k[1]}": v
            for k, v in sorted(Counter((r["dataset"], r["decision"]) for r in rows).items())
        },
        "overlap_exclusions_by_reason": {
            f"{k[0]} | {k[1]} | {k[2]}": v
            for k, v in sorted(
                Counter((r["dataset"], r["label_kind"], r["reason"]) for r in excluded).items()
            )
        },
        "source_images_by_overlap_status": {
            f"{k[0]}:{k[1]}": v
            for k, v in sorted(Counter((ds, st) for (ds, _), st in si_status.items()).items())
        },
        "source_images_by_own_overlap_status": {
            f"{k[0]}:{k[1]}": v
            for k, v in sorted(
                Counter((si.split(":", 1)[0], st) for si, st in result.own.items()).items()
            )
        },
        "source_images_with_evidence": {
            f"{k[0]} | {k[1]} | {k[2]} | {k[3]}": v
            for k, v in sorted(
                Counter(
                    (c["dataset"], c["status"], c["reference"], c["method"])
                    for c in {
                        (c["source_image"], c["reference"], c["method"]): c for c in cases
                    }.values()
                ).items()
            )
        },
        "hub_references": len(hubs),
        "largest_excluded_groups": [
            {"source_group": g, "images": group_sizes[g], "decision": d}
            for g, d in sorted(
                {(r["source_group"], r["decision"]) for r in excluded},
                key=lambda x: -group_sizes[x[0]],
            )[:15]
        ],
        "quarantine_reasons": dict(
            Counter(r["reason"] for r in rows if r["decision"] == "quarantine")
        ),
        "train_by_category": dict(
            Counter(r["review_category"] for r in rows if r["decision"] == "train")
        ),
        "source_groups": len(group_sizes),
        "threshold": a.threshold,
        "rotation_distance": a.rotation_distance,
        "group_distance": a.group_distance,
        "protected_references": roles,
        "name_references": {ref: str(p) for ref, p in a.name_refs},
        "rotation_screen": bool(cover["seen_refs"]["rotation"]),
        "overlap_resolutions": resolved,
        "overlap_disputes": disputes,
        "machine_policy_approvals": machine,
        "train_by_approval_basis": dict(
            Counter(approval_basis(r) for r in rows if r["decision"] == "train")
        ),
        "extra_evidence_items": extra,
        "extra_evidence_files": [str(x) for x in a.extra_evidence],
        "mining_models": sorted(models),
        "problems": len(problems),
        "note": "dHash screening is not proof of independence; review the nearest-pair sheets",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "by_decision", "problems")}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
