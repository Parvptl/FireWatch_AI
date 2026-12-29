"""E3 selection rules: light_streak category, final-set minimums and caps, merge integration."""

import csv
import json
import sys
from collections import Counter

import pytest
import yaml

from conftest import REPO_ROOT
from firewatch.data.mining import (
    CATEGORIES,
    DEFAULT_BUCKETS,
    MiningError,
    SelectionConfig,
    finalize_selection,
    select_training,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import merge_reviews  # noqa: E402

E3B = REPO_ROOT / "configs" / "mining" / "e3b_aau_selection.yaml"
BUCKETS = ("taillight", "wet_road", "glare", "streak", "other_light")


def e3b_cfg(**over) -> SelectionConfig:
    d = yaml.safe_load(E3B.read_text())["selection"]
    d.update(over)
    return SelectionConfig.from_dict(d)


def item(i, bucket, group, selection="hard"):
    return {"path": f"/p/{i:05d}.png", "bucket": bucket, "group": group, "selection": selection}


def build(spec):
    """spec: list of (bucket, group, count[, selection]) -> selection items."""
    out = []
    for s in spec:
        bucket, group, n = s[:3]
        sel = s[3] if len(s) > 3 else "hard"
        out += [item(len(out) + k, bucket, group, sel) for k in range(n)]
    return out


def g(inter, k):
    return f"aau_rainsnow:{inter}-{k}_cam1"


def balanced_600():
    """600 items: 4 sequences x 150 in 4 intersections; minimums exactly met."""
    spec = []
    for k, inter in enumerate(("Aa", "Bb", "Cc", "Dd")):
        grp = g(inter, 1)
        spec += [
            ("taillight", grp, 45),
            ("wet_road", grp, 30),
            ("glare", grp, 15),
            ("streak", grp, 8 if k < 2 else 7),
            ("other_light", grp, 52 if k < 2 else 53),
        ]
    return build(spec)


def test_light_streak_is_a_review_category_in_a_bucket():
    assert "light_streak" in CATEGORIES
    assert "light_streak" in DEFAULT_BUCKETS["vehicle_lights_reflections"]
    SelectionConfig().validate()
    with pytest.raises(MiningError, match="in no bucket"):
        SelectionConfig.from_dict(
            {
                "buckets": {
                    b: [c for c in v if c != "light_streak"] for b, v in DEFAULT_BUCKETS.items()
                }
            }
        )


def test_e3b_config_matches_the_preregistration():
    cfg = e3b_cfg()
    assert cfg.cap_total == 600 and cfg.min_total == 300 and cfg.top_up
    assert cfg.min_shares == {"taillight": 0.3, "wet_road": 0.2, "glare": 0.1, "streak": 0.05}
    assert cfg.max_group_share == 0.25 and cfg.max_supergroup_share == 0.4
    assert cfg.holdout_fraction == 0.0 and cfg.rounds == ["e3b_r1"]
    assert sum(cfg.quotas.values()) == 600


@pytest.mark.parametrize(
    "over, message",
    [
        ({"min_shares": {"nope": 0.1}}, "min_shares must name"),
        ({"min_shares": {"taillight": 0.7, "wet_road": 0.4}}, "sum to at most 1"),
        ({"min_shares": {"taillight": 0.0}}, r"\(0, 1\]"),
        ({"max_group_share": 1.5}, "max_group_share"),
        ({"supergroup_pattern": None}, "go together"),
        ({"supergroup_pattern": "^(?P<x>.*)$"}, "named group"),
        ({"supergroup_pattern": "("}, "supergroup_pattern"),
        ({"min_total": 601}, "min_total"),
    ],
)
def test_invalid_final_rules_are_refused(over, message):
    with pytest.raises(MiningError, match=message):
        e3b_cfg(**over)


def test_rules_that_already_hold_change_nothing():
    sel = balanced_600()
    res = finalize_selection(sel, e3b_cfg())
    assert res["status"] == "ok" and res["n_after"] == 600 and not res["trimmed"]
    assert all(m["ok"] for m in res["minimums"].values())
    assert res["minimums"]["glare"]["count"] == 60  # 60 >= 0.1 * 600 despite float rounding
    assert res["groups"]["ok"] and res["groups"]["largest_share"] == 0.25
    assert res["supergroups"]["ok"]


def test_category_shortfall_shrinks_the_final_set_and_caps_follow_it():
    sel = [
        c for c in balanced_600() if not (c["bucket"] == "taillight" and c["group"] == g("Aa", 1))
    ]
    # 555 items, taillight 135 -> N <= 450. Aa keeps 105 images, so 105 + 3 * floor(N / 4) >= N
    # gives N = 420: the largest size meeting the minimums and the per-sequence cap together.
    res = finalize_selection(sel, e3b_cfg())
    n = res["n_after"]
    assert res["status"] == "ok" and n == 420
    counts = Counter(c["bucket"] for c in res["selected"])
    assert counts["taillight"] >= 0.3 * n and counts["wet_road"] >= 0.2 * n
    assert counts["glare"] >= 0.1 * n - 1e-9 and counts["streak"] >= 0.05 * n - 1e-9
    per_group = Counter(c["group"] for c in res["selected"])
    assert max(per_group.values()) <= n // 4  # the cap uses the final size, not 600
    assert {t["reason"] for t in res["trimmed"]} <= {"group_cap", "supergroup_cap", "final_size"}
    assert len(res["trimmed"]) == len(sel) - n


def test_below_min_total_selects_nothing():
    sel = [c for c in balanced_600() if c["bucket"] != "taillight"][:500]
    sel += build([("taillight", g("Aa", 2), 60)])
    res = finalize_selection(sel, e3b_cfg())
    assert res["status"] == "below_min_total" and res["selected"] == [] and res["n_after"] == 0


def test_sequence_and_intersection_caps_are_enforced():
    # one intersection has 4 full sequences (600 images); three others have 120 each
    spec = []
    for k in range(1, 5):
        grp = g("Hj", k)
        spec += [
            ("taillight", grp, 45),
            ("wet_road", grp, 30),
            ("glare", grp, 15),
            ("streak", grp, 8),
            ("other_light", grp, 52),
        ]
    for inter in ("Eg", "Ob", "Ho"):
        grp = g(inter, 1)
        spec += [
            ("taillight", grp, 36),
            ("wet_road", grp, 24),
            ("glare", grp, 12),
            ("streak", grp, 6),
            ("other_light", grp, 42),
        ]
    res = finalize_selection(build(spec), e3b_cfg())
    n = res["n_after"]
    sup = res["supergroups"]
    assert res["status"] == "ok" and n == 600 and sup["ok"] and sup["counts"]["Hj"] == 240
    assert all(m["ok"] for m in res["minimums"].values())
    assert res["groups"]["ok"]
    assert any(t["reason"] == "supergroup_cap" for t in res["trimmed"])


def test_trimming_drops_coverage_first_and_is_deterministic():
    spec = [("taillight", g("Aa", 1), 100, "coverage"), ("taillight", g("Aa", 1), 100, "hard")]
    spec += [("taillight", g(x, 1), 100) for x in ("Bb", "Cc", "Dd")]
    cfg = e3b_cfg(min_shares={}, max_supergroup_share=1.0, min_total=0)
    a = finalize_selection(build(spec), cfg)
    b = finalize_selection(build(spec), cfg)
    assert [c["path"] for c in a["selected"]] == [c["path"] for c in b["selected"]]
    dropped = [t for t in a["trimmed"] if t["group"] == g("Aa", 1)]
    assert dropped and all(t["selection"] == "coverage" for t in dropped)


def test_top_up_uses_capacity_left_by_short_buckets():
    pool = []
    for i in range(400):
        cat = "vehicle_rear_light" if i < 300 else "wet_road_reflection"
        pool.append(
            {
                "path": f"/p/{i:04d}",
                "category": cat,
                "group": g("Aa", i % 8),
                "selection": "hard",
                "score": 0.5,
                "round": "e3b_r1",
                "use": "train_pool",
            }
        )
    plain = select_training(pool, e3b_cfg(top_up=False, max_per_group=600))
    topped = select_training(pool, e3b_cfg(max_per_group=600))
    assert len(plain) == 180 + 100  # taillight quota, all wet-road; the rest unused
    assert len(topped) == 400 and Counter(c["bucket"] for c in topped)["taillight"] == 300


def write_review(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["review_id", "decision", "category", "notes"])
        w.writeheader()
        w.writerows(rows)


def test_merge_reviews_applies_final_rules(tmp_path):
    cats = (
        ["vehicle_rear_light"] * 4
        + ["wet_road_reflection"] * 3
        + ["headlight_glare", "light_streak", "street_lamp"]
    )
    cands, ra, rb = [], [], []
    for i in range(400):
        rid = f"e3b_r1-{i:05d}"
        cands.append(
            {
                "review_id": rid,
                "round": "e3b_r1",
                "source": "aau_rainsnow",
                "path": f"/p/{i:04d}.png",
                "group": g(("Aa", "Bb", "Cc")[i % 3], i % 5),
                "category_in_source": "unlabelled",
                "selection": "hard" if i % 2 else "coverage",
                "max_fire": "0.3",
                "max_smoke": "0.0",
                "n_det": "1",
                "cues": "",
                "luma_band": "bright",
                "size_band": "<=640",
            }
        )
        row = {"review_id": rid, "decision": "no_fire_smoke", "category": cats[i % 10], "notes": ""}
        ra.append(row)
        rb.append(dict(row))
    cpath = tmp_path / "candidates.csv"
    with cpath.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cands[0]))
        w.writeheader()
        w.writerows(cands)
    write_review(tmp_path / "review_ann.csv", ra)
    write_review(tmp_path / "review_bob.csv", rb)
    audit = tmp_path / "audit.csv"
    audit.write_text("review_id,decision\nx,no_fire_smoke\n")
    args = [
        "--round",
        str(cpath),
        str(tmp_path / "review_ann.csv"),
        str(tmp_path / "review_bob.csv"),
        "--config",
        str(E3B),
        "--audit",
        str(audit),
    ]
    assert merge_reviews.main([*args, "--out", str(tmp_path / "m")]) == 0
    chk = json.loads((tmp_path / "m" / "final_checks.json").read_text())
    sel = (tmp_path / "m" / "selection.txt").read_text().split()
    assert chk["status"] == "ok" and chk["n_after"] == len(sel) >= 300
    assert all(m["ok"] for m in chk["minimums"].values()) and chk["groups"]["ok"]
    assert chk["supergroups"]["ok"] and (tmp_path / "m" / "trimmed.csv").is_file()
    # too few images for min_total: nothing selected, exit 1
    small = tmp_path / "small.yaml"
    d = yaml.safe_load(E3B.read_text())
    d["selection"]["min_total"] = 600
    small.write_text(yaml.safe_dump(d))
    args[args.index(str(E3B))] = str(small)
    assert merge_reviews.main([*args, "--out", str(tmp_path / "m2")]) == 1
    assert (tmp_path / "m2" / "selection.txt").read_text() == ""


def test_random_selections_always_satisfy_every_rule():
    import random

    rng = random.Random(7)
    cfg = e3b_cfg(min_total=1)
    for _ in range(60):
        spec = []
        for inter in rng.sample(["Aa", "Bb", "Cc", "Dd", "Ee"], rng.randint(1, 5)):
            for k in range(1, rng.randint(1, 4) + 1):
                for b in BUCKETS:
                    spec.append(
                        (b, g(inter, k), rng.randint(0, 25), rng.choice(["hard", "coverage"]))
                    )
        sel = build(spec)
        res = finalize_selection(sel, cfg)
        again = finalize_selection(build(spec), cfg)
        assert [c["path"] for c in res["selected"]] == [c["path"] for c in again["selected"]]
        if res["status"] != "ok":
            assert res["selected"] == []
            continue
        n = res["n_after"]
        counts = Counter(c["bucket"] for c in res["selected"])
        for b, s in cfg.min_shares.items():
            assert counts[b] + 1e-9 >= s * n
        assert max(Counter(c["group"] for c in res["selected"]).values()) <= int(0.25 * n + 1e-9)
        sups = Counter(c["group"].split(":")[1].split("-")[0] for c in res["selected"])
        assert max(sups.values()) <= int(0.40 * n + 1e-9)
        assert n + len(res["trimmed"]) == len(sel)
