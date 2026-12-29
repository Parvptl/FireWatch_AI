"""Stage 3 hard-negative mining: selection, blind review package, merging, quotas, holdout."""

import csv
import json
import sys
from collections import Counter

import pytest

from conftest import REPO_ROOT
from firewatch.data.mining import (
    MiningError,
    SelectionConfig,
    assign_review_ids,
    audit_status,
    cohen_kappa,
    merge_decisions,
    select_for_review,
    select_training,
    split_holdout,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import merge_reviews  # noqa: E402
import mine_hard_negatives  # noqa: E402


def cands(n=100, hard_every=4):
    return [
        {
            "source": "s1" if i % 2 else "s2",
            "path": f"/d/{i:03d}.jpg",
            "group": f"g{i // 5}",
            "max_fire": 0.5 if i % hard_every == 0 else 0.01,
            "max_smoke": 0.0,
        }
        for i in range(n)
    ]


def test_select_for_review_keeps_all_hard_and_a_seeded_coverage_sample():
    c = select_for_review(cands(), 0.10, 0.2, seed=1)
    sel = Counter(x["selection"] for x in c)
    assert sel["hard"] == 25 and sel["coverage"] == 15 and sel["not_selected"] == 60
    again = select_for_review(cands(), 0.10, 0.2, seed=1)
    assert [x["selection"] for x in c] == [x["selection"] for x in again]


def test_review_ids_are_shuffled_and_opaque():
    c = select_for_review(cands(), 0.10, 0.2, seed=1)
    sel = assign_review_ids(c, "r1", seed=3)
    assert [x["review_id"] for x in sel] == [f"r1-{i:05d}" for i in range(1, 41)]
    reasons = [x["selection"] for x in sel[:10]]
    assert "hard" in reasons and "coverage" in reasons  # interleaved, not sorted by reason


def test_merge_requires_both_reviewers_to_clear_an_image():
    ids = ["a", "b", "c", "d", "e"]
    r1 = {
        "a": {"decision": "no_fire_smoke", "category": "street_lamp"},
        "b": {"decision": "no_fire_smoke", "category": "street_lamp"},
        "c": {"decision": "unsure"},
        "d": {"decision": "no_fire_smoke"},
    }
    r2 = {
        "a": {"decision": "no_fire_smoke", "category": "headlight_glare"},
        "b": {"decision": "contains_fire_or_smoke"},
        "c": {"decision": "no_fire_smoke"},
        "d": {"decision": "no_fire_smoke"},
        "e": {"decision": "no_fire_smoke"},
    }
    m = merge_decisions(ids, {"ann": r1, "bob": r2})["per_image"]
    assert m["a"]["final"] == "accepted_negative" and not m["a"]["category_agreed"]
    assert m["b"]["final"] == "relabel_queue"
    assert m["c"]["final"] == "excluded"
    assert m["e"]["final"] == "pending"
    with pytest.raises(MiningError):
        merge_decisions(ids, {"ann": r1})
    with pytest.raises(MiningError):
        merge_decisions(["a"], {"x": {"a": {"decision": "maybe"}}, "y": r2})


def test_kappa_and_audit_status():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    assert audit_status([]) == "not_done"
    assert audit_status([{"decision": "no_fire_smoke"}, {"decision": ""}]) == "incomplete"
    assert audit_status([{"decision": "contains_fire_or_smoke"}]) == "failed"
    assert audit_status([{"decision": "no_fire_smoke"}]) == "passed"


def accepted_pool(n=400):
    cats = ["vehicle_rear_light", "wet_road_reflection", "street_lamp", "sun_sunset", "fog_haze"]
    return [
        {
            "path": f"/d/{i:04d}.jpg",
            "group": f"g{i // 10}",
            "category": cats[(i // 10) % 5],
            "selection": "hard" if i % 3 else "coverage",
            "score": (i % 97) / 100,
            "round": "r1",
        }
        for i in range(n)
    ]


def test_holdout_keeps_whole_groups_and_every_category():
    pool = accepted_pool()
    split_holdout(pool, 0.2, seed=0)
    uses = {}
    for c in pool:
        uses.setdefault(c["group"], set()).add(c["use"])
    assert all(len(u) == 1 for u in uses.values())
    held = [c for c in pool if c["use"] == "eval_holdout"]
    assert 0.15 <= len(held) / len(pool) <= 0.3
    assert {c["category"] for c in held} == {c["category"] for c in pool}


def test_select_training_respects_cap_quotas_groups_and_coverage():
    pool = accepted_pool(2000)
    split_holdout(pool, 0.2, seed=0)
    cfg = SelectionConfig(
        cap_total=300,
        quotas={
            "vehicle_lights_reflections": 150,
            "lamps_signs": 80,
            "sun_cloud": 40,
            "fog_dust_flags": 30,
            "other": 0,
        },
        max_per_group=6,
        coverage_share=0.2,
    )
    chosen = select_training(pool, cfg)
    assert len(chosen) <= 300
    assert all(c["use"] == "train_pool" for c in chosen)
    assert max(Counter(c["group"] for c in chosen).values()) <= 6
    by_bucket = Counter(c["bucket"] for c in chosen)
    assert by_bucket["vehicle_lights_reflections"] == 150
    vl = [c for c in chosen if c["bucket"] == "vehicle_lights_reflections"]
    assert sum(c["selection"] == "coverage" for c in vl) >= 0.15 * len(vl)
    big = SelectionConfig.from_dict(
        {
            "cap_total": 3000,
            "quotas": {
                "vehicle_lights_reflections": 1400,
                "lamps_signs": 800,
                "sun_cloud": 400,
                "fog_dust_flags": 400,
                "other": 0,
            },
        }
    )
    assert big.cap_total == 3000
    with pytest.raises(MiningError):
        SelectionConfig.from_dict({"cap_totl": 5})


def test_unused_quota_passes_down_the_priority_list():
    pool = [c for c in accepted_pool(1000) if c["category"] != "street_lamp"]
    for c in pool:
        c["use"] = "train_pool"
    cfg = SelectionConfig(
        cap_total=200,
        quotas={
            "vehicle_lights_reflections": 50,
            "lamps_signs": 100,
            "sun_cloud": 30,
            "fog_dust_flags": 20,
            "other": 0,
        },
        max_per_group=100,
    )
    chosen = select_training(pool, cfg)
    by = Counter(c["bucket"] for c in chosen)
    assert by["lamps_signs"] == 0 and by["sun_cloud"] == 130  # lamps quota carried down


def test_e1_selection_config_is_valid():
    import yaml

    cfg = SelectionConfig.from_dict(
        yaml.safe_load((REPO_ROOT / "configs" / "mining" / "e1_selection.yaml").read_text())[
            "selection"
        ]
    )
    assert cfg.cap_total == 1500 and sum(cfg.quotas.values()) == 1500
    wide = SelectionConfig.from_dict(
        yaml.safe_load(
            (REPO_ROOT / "configs" / "mining" / "e1wide_selection_example.yaml").read_text()
        )["selection"]
    )
    assert wide.cap_total == 3000 and sum(wide.quotas.values()) == 3000


# ---------------------------------------------------------------- scripts end to end
def write_records(path, images):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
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
            ],
        )
        w.writeheader()
        for i, (p, cat) in enumerate(images):
            w.writerow(
                {
                    "split": "train",
                    "path": str(p),
                    "label": "",
                    "width": 64,
                    "height": 48,
                    "category": cat,
                    "boxes_smoke": 0,
                    "boxes_fire": 0,
                    "boxes_dropped": 1,
                    "source_classes": "other",
                    "original_stem": p.stem,
                    "group_hint": f"v{i // 3}",
                    "luma_mean": 40 if i % 2 else 120,
                    "readable": True,
                }
            )


def test_mining_and_review_pipeline(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    imgs = []
    for i in range(30):
        p = tmp_path / "src" / f"img{i:02d}.jpg"
        p.parent.mkdir(exist_ok=True)
        Image.new("RGB", (64, 48), (i * 8, 30, 30)).save(p)
        imgs.append((p, "positive" if i == 0 else "other_only"))
    rec = tmp_path / "records.csv"
    write_records(rec, imgs)
    det = tmp_path / "det.jsonl"
    det.write_text(
        "".join(
            json.dumps(
                {
                    "path": str(p),
                    "dets": [{"class_name": "fire", "confidence": 0.6, "bbox": [1, 1, 10, 10]}]
                    if i % 3 == 0
                    else [],
                }
            )
            + "\n"
            for i, (p, _) in enumerate(imgs)
        )
    )
    w = tmp_path / "w.pt"
    w.write_bytes(b"x")
    out = tmp_path / "mine"
    rc = mine_hard_negatives.main(
        [
            "--records",
            f"fas={rec}",
            "--weights",
            str(w),
            "--detections",
            str(det),
            "--round",
            "r1",
            "--coverage-fraction",
            "0.5",
            "--reviewers",
            "ann",
            "bob",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    rows = list(csv.DictReader((out / "candidates.csv").open()))
    assert len(rows) == 29  # the positive image is never mined
    rep = json.loads((out / "mining_report.json").read_text())
    assert rep["selection"]["hard"] == 9 and "sampling_bias" in rep
    sel = [r for r in rows if r["selection"] in ("hard", "coverage")]
    assert len(list((out / "review" / "images").iterdir())) == len(sel)
    assert (out / "review" / "review.html").is_file()
    # E3: the same mining without a human review package (the automated screen follows)
    args = ["--records", f"fas={rec}", "--weights", str(w), "--detections", str(det)]
    out2 = tmp_path / "mine_screen"
    assert (
        mine_hard_negatives.main(
            args + ["--round", "r1", "--no-review-package", "--out", str(out2)]
        )
        == 0
    )
    assert not (out2 / "review").exists()
    assert json.loads((out2 / "mining_report.json").read_text())["review_package"] is False
    # both reviewers clear everything except one image bob flags
    for name in ("ann", "bob"):
        with (out / "review" / f"review_{name}.csv").open() as fh:
            body = list(csv.DictReader(fh))
        with (out / "review" / f"review_{name}.csv").open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=["review_id", "decision", "category", "notes"])
            wr.writeheader()
            for i, r in enumerate(body):
                bad = name == "bob" and i == 0
                wr.writerow(
                    {
                        "review_id": r["review_id"],
                        "decision": "contains_fire_or_smoke" if bad else "no_fire_smoke",
                        "category": "wet_road_reflection",
                        "notes": "",
                    }
                )
    cfg = tmp_path / "sel.yaml"
    cfg.write_text((REPO_ROOT / "configs" / "mining" / "e1_selection.yaml").read_text())
    args = [
        "--round",
        str(out / "candidates.csv"),
        str(out / "review" / "review_ann.csv"),
        str(out / "review" / "review_bob.csv"),
        "--config",
        str(cfg),
    ]
    assert merge_reviews.main(args + ["--out", str(tmp_path / "m0")]) == 1  # no audit yet
    assert (tmp_path / "m0" / "selection.txt").read_text() == ""
    audit = tmp_path / "audit.csv"
    audit.write_text("review_id,decision\nx,no_fire_smoke\n")
    assert merge_reviews.main(args + ["--audit", str(audit), "--out", str(tmp_path / "m1")]) == 0
    rep = json.loads((tmp_path / "m1" / "report.json").read_text())
    assert rep["final"]["relabel_queue"] == 1 and rep["audit_status"] == "passed"
    selected = (tmp_path / "m1" / "selection.txt").read_text().split()
    relabel = (tmp_path / "m1" / "relabel_queue.txt").read_text().split()
    holdout = (tmp_path / "m1" / "holdout.txt").read_text().split()
    assert selected and not set(selected) & set(relabel) and not set(selected) & set(holdout)
    assert len(selected) + len(holdout) == rep["accepted"]
