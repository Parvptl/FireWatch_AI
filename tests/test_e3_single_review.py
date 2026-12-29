"""E3′ single-reviewer protocol: batches, sentinels, delayed repeats, merge and selection."""

import csv
import json
import sys

import pytest

from conftest import REPO_ROOT
from firewatch.data import single_review as SR
from firewatch.data.mining import CATEGORIES

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import merge_reviews  # noqa: E402
import single_review  # noqa: E402

T0 = "2026-11-02T10:00:00+00:00"
T_LATE = "2026-11-03T11:00:00+00:00"  # > 24 h after T0
T_EARLY = "2026-11-02T20:00:00+00:00"


def items(n):
    return [f"/aau/S-{i % 3}/f{i:04d}.png" for i in range(n)]


def test_plan_batches_sentinels_and_repeats():
    pool = [f"/s/train/images/s{i}.jpg" for i in range(100)]
    key = SR.plan(items(450), pool, seed=0)
    by = {}
    for k in key:
        by.setdefault(k["batch"], []).append(k)
    assert sorted(by) == ["R", "b01", "b02", "b03"]
    real = {b: sum(k["kind"] != "sentinel" for k in v) for b, v in by.items()}
    assert real == {"b01": 150, "b02": 150, "b03": 150, "R": 45}
    assert all(sum(k["kind"] == "sentinel" for k in by[b]) == -(-real[b] // 10) for b in by)
    assert len({k["review_id"] for k in key}) == len(key)
    sent = [k["path"] for k in key if k["kind"] == "sentinel"]
    assert len(sent) == len(set(sent))  # never reused
    assert {k["repeat_of"] for k in by["R"] if k["kind"] == "repeat"} <= set(items(450))
    assert SR.plan(items(450), pool, seed=0) == key  # seeded
    with pytest.raises(SR.ReviewError, match="sentinels needed"):
        SR.plan(items(450), ["/s/1"], seed=0)
    with pytest.raises(SR.ReviewError, match="also a review item"):
        SR.plan(items(10), [items(10)[0]], seed=0)


def answer(key, overrides=None, times=None):
    """Everything clean, sentinels flagged; overrides: path or review_id -> decision."""
    overrides, times = overrides or {}, times or {}
    out = {}
    for k in key:
        d = "contains_fire_or_smoke" if k["kind"] == "sentinel" else "no_fire_smoke"
        d = overrides.get(k["review_id"], overrides.get(k["path"], d))
        t = times.get(k["batch"], T_LATE if k["batch"] == "R" else T0)
        out[k["review_id"]] = {"decision": d, "category": "wet_road_reflection", "completed_utc": t}
    return out


def setup(n=20):
    paths = items(n)
    key = SR.plan(paths, [f"/s/train/images/s{i}.jpg" for i in range(20)], seed=1)
    groups = {p: p.split("/")[2] for p in paths}
    return paths, key, groups


def test_merge_statuses_and_group_rejection():
    paths, key, groups = setup()
    res = SR.merge(
        key, answer(key, {paths[0]: "unsure", paths[1]: "contains_fire_or_smoke"}), groups
    )
    st = {p: s[0] for p, s in res["status"].items()}
    assert st[paths[0]] == "excluded_unsure" and st[paths[1]] == "rejected_fire_smoke"
    same_group = [p for p in paths[2:] if groups[p] == groups[paths[1]]]
    other = [p for p in paths[2:] if groups[p] != groups[paths[1]]]
    assert {st[p] for p in same_group} == {"rejected_fire_smoke"}
    assert {st[p] for p in other} == {"verified_single"}
    assert not res["round_void"] and res["kappa"] == 1.0
    assert res["status"][other[0]][2] == "wet_road_reflection"


def test_missed_sentinel_voids_the_batch_until_a_valid_redo():
    paths, key, groups = setup()
    sentinel = next(k for k in key if k["kind"] == "sentinel" and k["batch"] == "b01")
    res = SR.merge(key, answer(key, {sentinel["review_id"]: "no_fire_smoke"}), groups)
    assert res["batches"]["b01"]["void"]
    assert {s[0] for s in res["status"].values()} == {"excluded_void_batch"}
    redo = SR.plan_redo(key, "b01", [f"/s/train/images/x{i}.jpg" for i in range(5)], seed=1)
    assert {k["batch"] for k in redo} == {"b01r"} and len(redo) == 22
    full = key + redo
    ans = answer(full, {sentinel["review_id"]: "no_fire_smoke"})
    res2 = SR.merge(full, ans, groups)
    assert res2["effective_batch"]["b01"] == "b01r"
    assert {s[0] for s in res2["status"].values()} == {"verified_single"}
    with pytest.raises(SR.ReviewError, match="already redone"):
        SR.plan_redo(full, "b01", ["/s/train/images/y.jpg"], seed=1)


def test_repeat_timing_and_kappa_void_the_round():
    paths, key, groups = setup()
    early = SR.merge(key, answer(key, times={"R": T_EARLY}), groups)
    assert early["round_void"] and "24 h" in early["round_void_reason"]
    assert {s[0] for s in early["status"].values()} == {"excluded_round_void"}
    rep = [k for k in key if k["kind"] == "repeat"]
    flips = {k["review_id"]: "unsure" for k in rep}
    flips[paths[5]] = "unsure"  # some disagreement in both directions
    res = SR.merge(key, answer(key, flips), groups)
    assert res["round_void"] and "kappa" in res["round_void_reason"]
    ans = answer(key)
    ans.pop(rep[0]["review_id"])
    with pytest.raises(SR.ReviewError, match="without complete answers"):
        SR.merge(key, ans, groups)


def test_single_review_cli_end_to_end(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    mining = tmp_path / "mining"
    mining.mkdir()
    rows = []
    for i in range(12):
        p = tmp_path / "aau" / f"S-{i % 2}_cam1-{i:05d}.png"
        p.parent.mkdir(exist_ok=True)
        Image.new("RGB", (640, 480), (10 * i, 20, 30)).save(p)
        sel = "not_selected" if i == 11 else ("hard" if i % 2 else "coverage")
        rows.append(
            {
                "path": str(p),
                "round": "r1",
                "group": f"aau:S-{i % 2}_cam1",
                "source": "aau",
                "selection": sel,
                "max_fire": 0.3,
                "max_smoke": 0.0,
                "luma_band": "bright",
            }
        )
    with (mining / "candidates.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sdir = tmp_path / "dfire" / "train"
    (sdir / "images").mkdir(parents=True)
    (sdir / "labels").mkdir()
    for i in range(6):
        Image.new("RGB", (320, 240), (200, 80, 10)).save(sdir / "images" / f"s{i}.jpg")
        (sdir / "labels" / f"s{i}.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    (tmp_path / "sent.txt").write_text(
        "".join(f"{sdir / 'images' / f's{i}.jpg'}\n" for i in range(6))
    )
    pkg = tmp_path / "pkg"
    args = [
        "build",
        "--mining",
        str(mining),
        "--sentinels",
        str(tmp_path / "sent.txt"),
        "--out",
        str(pkg),
    ]
    assert single_review.main(args) == 0
    handout = [p for p in (pkg / "handout").rglob("*") if p.is_file()]
    assert not any(p.name.startswith("key") for p in handout)
    assert {p.suffix for p in handout if "images" in p.parts} == {".jpg"}
    page = (pkg / "handout" / "b01" / "review.html").read_text()
    assert str(tmp_path) not in page and "completed_utc" in page  # blind; exports the time
    key = list(csv.DictReader((pkg / "key" / "key.csv").open()))
    assert sum(k["kind"] != "sentinel" and k["batch"] == "b01" for k in key) == 11
    rdir = tmp_path / "returned"
    rdir.mkdir()
    for b in ("b01", "R"):
        with (rdir / f"review_{b}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(single_review.CSV_FIELDS)
            for k in key:
                if k["batch"] == b:
                    d = "contains_fire_or_smoke" if k["kind"] == "sentinel" else "no_fire_smoke"
                    w.writerow(
                        [k["review_id"], d, "vehicle_rear_light", "", T_LATE if b == "R" else T0]
                    )
    out = tmp_path / "merged"
    margs = [
        "merge",
        "--build",
        str(pkg),
        "--reviews",
        str(rdir),
        "--mining",
        str(mining),
        "--out",
        str(out),
    ]
    assert single_review.main(margs) == 0
    summary = json.loads((out / "review_summary.json").read_text())
    assert summary["valid"] and summary["by_status"] == {"verified_single": 11}
    cfg = tmp_path / "sel.yaml"
    sel = {
        "cap_total": 20,
        "priority": ["t", "r"],
        "quotas": {"t": 20, "r": 0},
        "buckets": {
            "t": ["vehicle_rear_light"],
            "r": [c for c in CATEGORIES if c != "vehicle_rear_light"],
        },
        "max_per_group": 20,
        "holdout_fraction": 0.0,
        "rounds": ["r1"],
    }
    cfg.write_text(json.dumps({"selection": sel}))
    sargs = [
        "--screen",
        str(out / "single_review.csv"),
        "--config",
        str(cfg),
        "--out",
        str(tmp_path / "sel"),
    ]
    assert merge_reviews.main(sargs) == 0
    mp = list(csv.DictReader((tmp_path / "sel" / "machine_policy.csv").open()))
    assert len(mp) == 11 and {r["machine_policy"] for r in mp} == {"verified_single"}
    # a changed candidates.csv is refused
    with (mining / "candidates.csv").open("a") as fh:
        fh.write("\n")
    assert single_review.main(margs[:-1] + [str(tmp_path / "m2")]) == 2
