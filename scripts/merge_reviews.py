#!/usr/bin/env python
"""Merge two independent reviews, apply the audit, hold out groups, select training negatives.

Inputs: one or more mining rounds (candidates.csv from scripts/mine_hard_negatives.py), the
two reviewers' CSVs per round, an optional third-person audit CSV, and a selection config
(e.g. configs/mining/e1_selection.yaml: cap 1,500, bucket quotas, coverage share, group cap,
holdout fraction, rounds). Writes to a new directory:

    decisions.csv     every reviewed image: both reviews, final decision
                      (accepted_negative / relabel_queue / excluded / pending), category,
                      use (train_pool / eval_holdout), selected (bucket) or not
    selection.txt     paths selected as training negatives (input to build_manifest.py)
    final_checks.json only with final-set rules in the config (min_shares, max_group_share,
                      supergroup cap, min_total): the checks on the final selection
    trimmed.csv       only with final-set rules: images removed by them, with the reason
    holdout.txt       accepted negatives held out (whole groups) for category-wise evaluation
    relabel_queue.txt images a reviewer marked as containing fire/smoke (never negatives)
    audit_sample.csv  seeded sample of accepted negatives for the third-person audit
    report.json/md    agreement (kappa), per-category acceptance and hard rates, bucket fill,
                      sampling-bias table (pool vs accepted vs selected), audit status

Training selection is refused (exit 1, nothing selected) until the audit has passed, unless
--allow-unaudited is given for a dry run. With final-set rules, a selection that ends below
``min_total`` selects nothing (exit 1).

E3 machine path (--screen, instead of --round; no human reviewers): the input is
screen_final.csv from ``scripts/visual_screen.py merge``, whose visual_summary.json must say the
visual screen is valid (no sentinel missed). Candidates with status ``provisional_machine``
take the place of accepted negatives, with the screen's rule category; the same quotas,
final-set rules and min_total apply. There is no third-person audit; an optional single-person
spot check (--audit) can only fail the batch. Instead of decisions.csv it writes
    screened.csv        every screened candidate with its status (never "verified")
    machine_policy.csv  the selection, for scripts/build_manifest.py --machine-policy
                        (machine_policy = provisional_machine; machine_policy_record = the
                        SHA-256 of screen_final.csv)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from firewatch.data.mining import (
    MiningError,
    SelectionConfig,
    audit_status,
    bias_report,
    bucket_of,
    finalize_selection,
    merge_decisions,
    select_training,
    split_holdout,
)
from firewatch.data.provenance import MACHINE_SCREEN_PROVISIONAL, SINGLE_REVIEW_VERIFIED
from firewatch.data.sources import original_stem
from firewatch.utils.paths import ensure_outside_repo


def read_csv(path: Path) -> list[dict]:
    with path.expanduser().open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def read_screen(path: Path) -> tuple[list[dict], list[dict]]:
    """E3: rows of screen_final.csv (visual_screen.py) or single_review.csv (E3′,
    single_review.py) as (pool, screened); only a valid screen or review round is read."""
    parent = path.expanduser().parent
    name = "review_summary.json"
    if not (parent / name).is_file():
        name = "visual_summary.json"
    summary = json.loads((parent / name).read_text())
    if summary.get("valid") is not True:
        raise MiningError(f"{name}: the screen or review round is invalid; nothing admitted")
    pool, screened = [], []
    for c in read_csv(path):
        c["score"] = max(float(c["max_fire"]), float(c["max_smoke"]))
        c["final"] = c["status"]
        c["review_id"] = c.get("visual_id", "")  # opaque id for the optional spot check
        c["luma_band"] = c.get("light", "")  # visual day/night label (luma fails on AAU)
        if c["status"] == "verified":
            raise MiningError(f"{c['path']}: a machine screen cannot produce 'verified'")
        pool.append(c)
        if c["selection"] in ("hard", "coverage") and c["status"] != "unscreened":
            screened.append(c)
    return pool, screened


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--round",
        nargs=3,
        action="append",
        metavar=("CANDIDATES", "REVIEW_A", "REVIEW_B"),
        help="candidates.csv and the two reviewer CSVs of one mining round",
    )
    p.add_argument("--screen", type=Path, help="E3: screen_final.csv (instead of --round)")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--audit", type=Path, help="third-person audit CSV (review_id, decision)")
    p.add_argument("--audit-size", type=int, default=100)
    p.add_argument("--allow-unaudited", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    out = a.out.expanduser()
    try:
        ensure_outside_repo(out, "review output directory")
        cfg = SelectionConfig.from_dict(
            (yaml.safe_load(a.config.read_text(encoding="utf-8")) or {}).get("selection", {})
        )
    except (ValueError, MiningError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        return 2
    if bool(a.round) == bool(a.screen):
        print("error: give either --round (human review) or --screen (E3)", file=sys.stderr)
        return 2

    pool, reviewed, kappas, reviewer_names = [], [], {}, set()
    try:
        if a.screen:
            pool, reviewed = read_screen(a.screen)
            reviewer_names = {"machine_screen"}
        for cand_path, ra, rb in a.round or []:
            cands = read_csv(Path(cand_path))
            sel = [c for c in cands if c["selection"] in ("hard", "coverage")]
            reviews = {}
            for rp in (ra, rb):
                name = Path(rp).stem.removeprefix("review_")
                reviews[name] = {r["review_id"]: r for r in read_csv(Path(rp))}
            merged = merge_decisions([c["review_id"] for c in sel], reviews)
            reviewer_names |= set(merged["reviewers"])
            kappas[cands[0]["round"] if cands else cand_path] = merged["kappa_decision"]
            for c in cands:
                c["score"] = max(float(c["max_fire"]), float(c["max_smoke"]))
                pool.append(c)
            for c in sel:
                c.update(merged["per_image"][c["review_id"]])
                reviewed.append(c)
    except (MiningError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    accepted = [
        c
        for c in reviewed
        if c["final"] in ("accepted_negative", MACHINE_SCREEN_PROVISIONAL, SINGLE_REVIEW_VERIFIED)
    ]
    split_holdout(accepted, cfg.holdout_fraction, cfg.seed)
    rng = random.Random(cfg.seed)
    audit_sample = rng.sample(accepted, min(a.audit_size, len(accepted)))
    status = audit_status(read_csv(a.audit)) if a.audit else "not_done"
    if a.screen and not a.audit:
        status = "not_applicable"  # machine path: no third-person audit exists
    selected, final_checks = [], None
    if status in ("passed", "not_applicable") or a.allow_unaudited:
        try:
            selected = select_training(accepted, cfg)
            if cfg.has_final_rules:
                final_checks = finalize_selection(selected, cfg)
                selected = final_checks["selected"]
        except MiningError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    out.mkdir(parents=True)
    sel_ids = {id(c) for c in selected}
    for c in reviewed:
        c.setdefault("use", "")
        c["selected_bucket"] = c.get("bucket", "") if id(c) in sel_ids else ""
    extra = sorted({k for c in reviewed for k in c if k.startswith(("decision_", "category_"))})
    keys = [
        "review_id",
        "round",
        "source",
        "path",
        "group",
        "selection",
        "max_fire",
        "max_smoke",
        "cues",
        "luma_band",
        "final",
        "reason",
        "category",
        "category_agreed",
        "use",
        "selected_bucket",
        *extra,
    ]
    if a.screen:
        keys += ["status", "visual_screen", "visual_verdict", "visual_category"]
    name = "screened.csv" if a.screen else "decisions.csv"
    with (out / name).open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(keys)), extrasaction="ignore")
        w.writeheader()
        w.writerows(reviewed)
    if a.screen:
        record = hashlib.sha256(a.screen.expanduser().read_bytes()).hexdigest()
        with (out / "machine_policy.csv").open("x", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "path",
                    "source_image",
                    "selected_bucket",
                    "machine_policy_record",
                    "machine_policy",
                ]
            )
            for c in selected:
                si = f"{c['source']}:{original_stem(Path(c['path']).stem)}"
                w.writerow([c["path"], si, c["bucket"], record, c["status"]])
    (out / "selection.txt").write_text("".join(c["path"] + "\n" for c in selected))
    (out / "holdout.txt").write_text(
        "".join(c["path"] + "\n" for c in accepted if c.get("use") == "eval_holdout")
    )
    (out / "relabel_queue.txt").write_text(
        "".join(c["path"] + "\n" for c in reviewed if c["final"] == "relabel_queue")
    )
    if final_checks is not None:
        with (out / "trimmed.csv").open("x", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["path", "group", "bucket", "selection", "reason"])
            w.writeheader()
            w.writerows(final_checks["trimmed"])
        (out / "final_checks.json").write_text(
            json.dumps(
                {k: v for k, v in final_checks.items() if k not in ("selected", "trimmed")}
                | {"trimmed": len(final_checks["trimmed"])},
                indent=2,
            ),
            encoding="utf-8",
        )
    with (out / "audit_sample.csv").open("x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["review_id", "decision", "notes"])
        w.writerows([[c["review_id"], "", ""] for c in audit_sample])

    per_cat = defaultdict(Counter)
    for c in reviewed:
        cat = c.get("category") or "unreviewed"
        per_cat[cat]["reviewed"] += 1
        per_cat[cat][c["final"]] += 1
        per_cat[cat]["hard"] += c["selection"] == "hard"
        per_cat[cat]["coverage"] += c["selection"] == "coverage"
        per_cat[cat]["model_conf_ge_0.35"] += c["score"] >= 0.35
    fill = Counter(c["bucket"] for c in selected)
    cov = [c for c in reviewed if c["selection"] == "coverage"]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": vars(cfg),
        "reviewers": sorted(reviewer_names),
        "kappa_decision_per_round": kappas,
        "pool": len(pool),
        "reviewed": len(reviewed),
        "final": dict(Counter(c["final"] for c in reviewed)),
        "accepted": len(accepted),
        "holdout": sum(c.get("use") == "eval_holdout" for c in accepted),
        "audit_status": status,
        "selected": len(selected),
        "final_checks_status": final_checks["status"] if final_checks else None,
        "bucket_fill": {
            b: {"quota": cfg.quotas.get(b, 0), "selected": fill.get(b, 0)} for b in cfg.priority
        },
        "per_category": {k: dict(v) for k, v in sorted(per_cat.items())},
        "negative_status": (
            dict(Counter(c["status"] for c in selected)) if a.screen else "two-person human review"
        ),
        "coverage_sample_share_contains_fire_or_smoke": (
            round(sum(c["final"] == "relabel_queue" for c in cov) / len(cov), 4) if cov else None
        ),
        "sampling_bias_pool_vs_accepted": bias_report(
            pool, accepted, ("source", "luma_band", "selection")
        ),
        "sampling_bias_accepted_vs_selected": bias_report(
            accepted, selected, ("source", "luma_band", "selection", "category")
        ),
        "bucket_of_category": {
            c: bucket_of(c, cfg.buckets) for b in cfg.buckets.values() for c in b
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    lines = [
        f"# Review merge ({', '.join(report['reviewers'])})",
        "",
        f"Reviewed {len(reviewed)}; final {report['final']}; kappa {kappas}; "
        f"audit {status}; selected {len(selected)} (cap {cfg.cap_total}).",
        "",
    ]
    cols = (
        ("provisional_machine", "ambiguous_excluded", "rejected_possible_fire_smoke")
        if a.screen
        else ("accepted_negative", "relabel_queue", "excluded")
    )
    lines += [
        f"| Category | screened or reviewed | {' | '.join(cols)} | hard | coverage |",
        "| --- " * (len(cols) + 4) + "|",
    ]
    for k, v in sorted(per_cat.items()):
        counts = " | ".join(str(v[x]) for x in cols)
        lines.append(f"| {k} | {v['reviewed']} | {counts} | {v['hard']} | {v['coverage']} |")
    lines += ["", "| Bucket | quota | selected |", "| --- | --- | --- |"]
    lines += [f"| {b} | {x['quota']} | {x['selected']} |" for b, x in report["bucket_fill"].items()]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("reviewed", "final", "audit_status", "selected")}))
    if status not in ("passed", "not_applicable") and not a.allow_unaudited:
        print("note: audit not passed; no training negatives selected", file=sys.stderr)
        return 1
    if final_checks is not None and final_checks["status"] != "ok":
        print(
            f"note: final selection {final_checks['n_after']} < min_total "
            f"{final_checks['min_total']}; no training negatives selected",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
