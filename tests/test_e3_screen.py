"""E3 automated negative screen (T4): explanation rules, temporal checks, gates, visual screen,
machine-verdict selection and provisional_machine provenance. No model is run."""

import csv
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from conftest import REPO_ROOT
from firewatch.data import screening as S
from firewatch.data.mining import CATEGORIES
from firewatch.data.provenance import MACHINE_SCREEN_PROVISIONAL

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import canary_screen  # noqa: E402
import merge_reviews  # noqa: E402
import screen_negatives  # noqa: E402
import validate_explainer  # noqa: E402
import visual_screen  # noqa: E402

H, W = 480, 640
VEH = (90, 90, 130, 130)
ON_VEH = (100, 100, 110, 110)  # large and central: a burning-vehicle box, not a light
LIGHT = (92, 115, 96, 119)  # small, lower left of VEH: where a taillight sits


def det(cls, conf, bbox, sat=0.0, red=0.0, luma=100.0):
    stats = {"saturated_frac": sat, "red_orange_frac": red, "luma_mean": luma}
    return {"class_name": cls, "confidence": conf, "bbox": list(bbox), "stats": stats}


def frame(t, boxes=(), vehicles=(VEH,), lights=(), blobs=(), cand=None, path=None):
    return {
        "path": path or f"/f/S-1_{int(t):05d}.png",
        "t_s": float(t),
        "candidate": (int(t) % 2 == 0) if cand is None else cand,
        "width": W,
        "height": H,
        "boxes": list(boxes),
        "vehicles": list(vehicles),
        "traffic_lights": list(lights),
        "light_blobs": list(blobs),
    }


def kw(vehicles=(VEH,), blobs=(), others=(), cls="fire", static=False):
    return dict(
        cls=cls,
        vehicles=list(vehicles),
        light_blobs=list(blobs),
        others=list(others),
        width=W,
        height=H,
        static=static,
    )


# ---------------------------------------------------------------- P3 rules (tightened)
def test_vehicle_light_rule():
    red, white = {"red_orange_frac": 0.5}, {"saturated_frac": 0.1}
    assert S.explain_box(LIGHT, red, **kw()) == ("E-veh", "vehicle_rear_light")
    assert S.explain_box(LIGHT, white, **kw()) == ("E-veh", "headlight_glare")
    assert S.explain_box(LIGHT, {}, **kw())[0] is None  # no light core
    assert S.explain_box(ON_VEH, red, **kw())[0] is None  # too large and central: a fire
    assert S.explain_box((108, 115, 112, 119), red, **kw())[0] is None  # middle of the vehicle
    assert S.explain_box((92, 92, 96, 96), red, **kw())[0] is None  # roof height
    assert S.explain_box(LIGHT, red, **kw(vehicles=()))[0] is None  # rule off (gate Q1)


def test_reflection_rule():
    src, refl = (100, 100, 120, 110), (102, 300, 118, 360)
    assert S.explain_box(refl, {}, **kw(vehicles=(), blobs=(src,))) == (
        "E-refl",
        "wet_road_reflection",
    )
    # not under the source, in the upper frame, wider than 2x the source, or a source that
    # touches another detection (a flame as its own source) or is large: no reflection
    for box, k in (
        ((200, 300, 216, 360), {}),
        ((102, 150, 118, 170), {}),
        ((95, 300, 150, 360), {}),
        (refl, {"others": [(110, 95, 130, 105)]}),
    ):
        assert S.explain_box(box, {}, **kw(vehicles=(), blobs=(src,), **k))[0] is None
    big = (0, 0, 200, 110)  # 22,000 px > 0.5 % of 640 x 480
    assert S.explain_box((40, 300, 140, 360), {}, **kw(vehicles=(), blobs=(big,)))[0] is None


def test_streak_rule_and_smoke():
    streak, sat = (300, 50, 400, 58), {"saturated_frac": 0.3}
    assert S.explain_box(streak, sat, **kw(vehicles=())) == ("E-streak", "light_streak")
    assert S.explain_box(streak, {"saturated_frac": 0.1}, **kw(vehicles=()))[0] is None
    assert S.explain_box((300, 50, 400, 70), sat, **kw(vehicles=()))[0] is None  # too thick
    assert S.explain_box((300, 50, 330, 58), sat, **kw(vehicles=()))[0] is None  # ratio < 5
    touching = kw(vehicles=(), others=[(390, 40, 420, 70)])
    assert S.explain_box(streak, sat, **touching)[0] is None
    assert S.explain_box((300, 50, 330, 80), {}, **kw()) == (None, "")
    assert S.explain_box((300, 50, 330, 80), {}, **kw(static=True))[0] == "E-static"
    # smoke is never explained, not even as a vehicle light or a static light
    assert S.explain_box(LIGHT, {"red_orange_frac": 0.5}, **kw(cls="smoke"))[0] is None
    assert S.explain_box((300, 50, 330, 80), {}, **kw(cls="smoke", static=True))[0] is None


def lamp_frames(n=20, lumas=None, start=0):
    lamp = (500, 20, 510, 30)
    return [
        frame(
            t,
            [det("fire", 0.2, lamp, sat=0.5, luma=(lumas[t] if lumas else 200))]
            if t >= start
            else [],
        )
        for t in range(n)
    ]


def test_static_location_needs_steady_presence_and_a_light_core():
    fr = lamp_frames()
    anchor = fr[3]["boxes"][0]
    assert S.static_location(anchor, fr, [])
    flicker = lamp_frames(lumas=[100 if t % 2 else 250 for t in range(20)])
    assert not S.static_location(flicker[3]["boxes"][0], flicker, [])
    late = lamp_frames(start=1)  # absent from the first frame
    assert not S.static_location(late[3]["boxes"][0], late, [])
    dull = [frame(t, [det("fire", 0.2, (500, 20, 510, 30), sat=0.0)]) for t in range(20)]
    assert not S.static_location(dull[0]["boxes"][0], dull, [])
    assert S.static_location(dull[0]["boxes"][0], dull, [(498, 18, 512, 32)])  # traffic light


def test_link_tracks_is_one_to_one_and_class_agnostic():
    fr = [
        frame(0, [det("fire", 0.5, (0, 0, 10, 10)), det("fire", 0.5, (100, 0, 110, 10))]),
        frame(1, [det("smoke", 0.5, (1, 0, 11, 10))]),
        frame(2, []),
        frame(3, [det("fire", 0.5, (1, 0, 11, 10))]),
    ]
    tracks = S.link_tracks(fr)
    assert sorted(len(t) for t in tracks) == [1, 1, 2]


# ---------------------------------------------------------------- P3-P5 per sequence
def statuses(res):
    return {int(p.rsplit("_", 1)[1][:5]): r["status"] for p, r in res["frames"].items()}


def test_vehicle_lights_pass_and_unexplained_frames_are_excluded():
    fr = [frame(t, [det("fire", 0.4, LIGHT, red=0.6)]) for t in range(30)]
    fr[10]["boxes"].append(det("fire", 0.3, (300, 50, 330, 80)))  # one-second unexplained box
    res = S.screen_sequence(fr, vehicle_rule=True)
    st = statuses(res)
    assert st[10] == "ambiguous_excluded" and st[12] == S.PENDING_VISUAL and not res["rejected"]
    assert res["frames"]["/f/S-1_00012.png"]["category"] == "vehicle_rear_light"
    assert "unexplained fire box" in res["frames"]["/f/S-1_00010.png"]["reason"]
    off = S.screen_sequence(fr, vehicle_rule=False)  # Q1 failed for this lighting
    assert set(statuses(off).values()) == {"ambiguous_excluded"}


def test_unexplained_smoke_is_never_admitted():
    fr = [frame(t) for t in range(12)]
    fr[4]["boxes"] = [det("smoke", 0.15, (300, 250, 380, 330))]  # fog/spray-like, no source
    assert statuses(S.screen_sequence(fr, True))[4] == "ambiguous_excluded"


def test_persistent_unexplained_track_excludes_its_neighbourhood():
    fr = [frame(t) for t in range(40)]
    for t in range(5, 17):  # 12 s, steady, no light core: not static, not explained
        fr[t]["boxes"] = [det("fire", 0.3, (300, 50, 330, 80))]
    res = S.screen_sequence(fr, True)
    st = statuses(res)
    assert not res["rejected"] and len(res["tracks"]) == 1
    assert all(st[t] == "ambiguous_excluded" for t in range(0, 27, 2))
    assert res["frames"]["/f/S-1_00000.png"]["reason"].startswith("within 10 s")
    assert st[28] == S.PENDING_VISUAL and res["frames"]["/f/S-1_00028.png"]["category"] == "other"


@pytest.mark.parametrize(
    "box_at",
    [
        lambda t: (300, 50, 330 + 3 * (t - 5), 80 + 3 * (t - 5)),  # grows > 2x
        lambda t: (300, 300 - 7 * (t - 5), 340, 340 - 7 * (t - 5)),  # smoke rising
    ],
)
def test_growth_or_rising_smoke_rejects_the_whole_sequence(box_at):
    fr = [frame(t) for t in range(40)]
    for t in range(5, 17):
        fr[t]["boxes"] = [det("smoke", 0.3, box_at(t))]
    res = S.screen_sequence(fr, True)
    assert res["rejected"].startswith("possible fire/smoke event")
    assert set(statuses(res).values()) == {"rejected_possible_fire_smoke"}


def test_incomplete_or_gappy_sequences_are_not_computable():
    fr = [frame(t, [det("fire", 0.4, LIGHT, red=0.6)]) for t in range(10)]
    fr[3]["boxes"] = None
    res = S.screen_sequence(fr, True)
    assert set(statuses(res).values()) == {"ambiguous_excluded"}
    gap = [frame(t, [det("fire", 0.4, LIGHT, red=0.6)]) for t in (0, 1, 2, 4, 5)]
    assert "gap-free" in S.screen_sequence(gap, True)["frames"]["/f/S-1_00000.png"]["reason"]


def test_coverage_category_comes_from_the_strongest_weak_box():
    fr = [frame(t) for t in range(4)]
    fr[0]["boxes"] = [det("fire", 0.07, LIGHT, sat=0.1)]
    res = S.screen_sequence(fr, True)["frames"]
    assert res["/f/S-1_00000.png"]["category"] == "headlight_glare"
    assert res["/f/S-1_00002.png"]["category"] == "other"


# ---------------------------------------------------------------- gates
def test_q1_vehicle_recall_and_verdict():
    r = S.vehicle_recall([([(0, 0, 10, 20), (50, 50, 60, 70)], [(0, 0, 10, 20)])])
    assert r == {"gt_boxes": 2, "matched": 1, "recall": 0.5}
    v = S.q1_verdict({"day": {"recall": 0.9}, "night": {"recall": 0.79}, "dusk": {"recall": None}})
    assert v["vehicle_rule"] == {"day": True, "night": False, "dusk": False}


def test_q2_limits_and_explained_away():
    assert S.q2_verdict([True] + [False] * 99, [True] * 3 + [False] * 37)["passed"]  # 40 < 50
    assert not S.q2_verdict([True] + [False] * 99, [True] * 3 + [False] * 47)["passed"]  # 6 %
    assert not S.q2_verdict([True] * 3 + [False] * 97, [])["passed"]
    assert not S.q2_verdict([], [])["passed"]
    img = {
        "gts": [("fire", LIGHT), ("fire", ON_VEH), ("smoke", (300, 50, 330, 80))],
        "boxes": [
            det("fire", 0.5, LIGHT, red=0.6),
            det("fire", 0.5, ON_VEH, red=0.6),
            det("smoke", 0.08, (300, 50, 330, 80)),
        ],
        "vehicles": [VEH],
        "light_blobs": [],
        "width": W,
        "height": H,
    }
    # a fire the size and place of a taillight is explained away; a burning vehicle is not
    assert S.explained_away(img) == [True, False, False]
    img["gts"][0] = ("smoke", LIGHT)  # smoke is never explained
    img["boxes"][0]["class_name"] = "smoke"
    assert S.explained_away(img) == [False, False, False]


# ---------------------------------------------------------------- P6 merge
def key_rows():
    return [
        {"visual_id": "vs-1", "kind": "candidate", "path": "/a", "sequence": "A-1"},
        {"visual_id": "vs-2", "kind": "candidate", "path": "/b", "sequence": "B-1"},
        {"visual_id": "vs-3", "kind": "candidate", "path": "/c", "sequence": "B-1"},
        {"visual_id": "vs-4", "kind": "sentinel", "path": "/s", "sequence": ""},
    ]


def v(*verdicts):
    return {f"vs-{i + 1}": {"verdict": x, "category": ""} for i, x in enumerate(verdicts)}


def test_merge_visual_statuses_and_sentinels():
    assert S.sentinel_count(90) == 10 and S.sentinel_count(1) == 1 and S.sentinel_count(0) == 0
    ok = S.merge_visual(
        key_rows(), v("no_fire_smoke", "unsure", "no_fire_smoke", "possible_fire_smoke")
    )
    assert ok["valid"] and ok["per_path"]["/a"][0] == "provisional_machine"
    assert ok["per_path"]["/b"][0] == "ambiguous_excluded"
    seen = S.merge_visual(
        key_rows(), v("possible_fire_smoke", "no_fire_smoke", "no_fire_smoke", "unsure")
    )
    assert (
        seen["rejected_sequences"] == ["A-1"] and seen["per_path"]["/b"][0] == "provisional_machine"
    )
    assert seen["per_path"]["/a"][0] == "rejected_possible_fire_smoke"
    missed = S.merge_visual(
        key_rows(), v("no_fire_smoke", "no_fire_smoke", "no_fire_smoke", "no_fire_smoke")
    )
    assert not missed["valid"] and missed["missed_sentinels"] == ["vs-4"]
    assert {s for s, *_ in missed["per_path"].values()} == {"ambiguous_excluded"}
    with pytest.raises(S.ScreenError, match="without a verdict"):
        S.merge_visual(key_rows(), v("no_fire_smoke", "", "unsure", "unsure"))
    with pytest.raises(S.ScreenError, match="invalid verdicts"):
        S.merge_visual(key_rows(), v("no", "unsure", "unsure", "unsure"))


# ---------------------------------------------------------------- CLIs
def write_csv(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def write_jsonl(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


@pytest.fixture
def screen_inputs(tmp_path):
    """One night sequence of 12 frames with a taillight on a vehicle in every frame."""
    img_dir = tmp_path / "aau" / "S-1"
    img_dir.mkdir(parents=True)
    frames, fire, expl, mining = [], [], [], []
    sel = {0: "hard", 2: "coverage", 4: "not_selected", 6: "hard", 8: "hard", 10: "coverage"}
    for t in range(12):
        p = img_dir / f"S-1_cam1-{20 * t + 1:05d}.png"
        frames.append(
            {
                "path": str(p),
                "sequence": "S-1",
                "light": "night",
                "t_s": t,
                "role": "candidate" if t % 2 == 0 else "context",
            }
        )
        fire.append(
            {
                "path": str(p),
                "width": 640,
                "height": H,
                "dets": [det("fire", 0.4 if t % 2 == 0 else 0.3, LIGHT, red=0.6)],
            }
        )
        expl.append(
            {
                "path": str(p),
                "width": 640,
                "height": H,
                "light_blobs": [],
                "dets": [{"class_name": "car", "confidence": 0.9, "bbox": list(VEH)}],
            }
        )
        if t % 2 == 0:
            mining.append(
                {
                    "path": str(p),
                    "round": "r1",
                    "group": "aau:S-1_cam1",
                    "source": "aau",
                    "selection": sel[t],
                    "max_fire": 0.4,
                    "max_smoke": 0.0,
                }
            )
    mdir = tmp_path / "mining"
    mdir.mkdir()
    write_csv(mdir / "candidates.csv", mining)
    (mdir / "mining_report.json").write_text(json.dumps({"weights_sha256": "c" * 64}))
    q1 = tmp_path / "q1.json"
    q1.write_text(json.dumps({"gate": "Q1", "vehicle_rule": {"night": True}}))
    q2 = tmp_path / "q2.json"
    q2.write_text(json.dumps({"gate": "Q2", "passed": True}))
    args = [
        "--frames",
        str(write_csv(tmp_path / "frames.csv", frames)),
        "--mining",
        str(mdir),
        "--fire",
        str(write_jsonl(tmp_path / "fire.jsonl", fire)),
        "--explainer",
        str(write_jsonl(tmp_path / "expl.jsonl", expl)),
        "--q1",
        str(q1),
    ]
    return SimpleNamespace(
        tmp=tmp_path, args=args, q2=q2, frames=frames, fire=tmp_path / "fire.jsonl"
    )


def run_screen(si, out="screen"):
    assert screen_negatives.main(si.args + ["--q2", str(si.q2), "--out", str(si.tmp / out)]) == 0
    with (si.tmp / out / "screen.csv").open() as fh:
        return {int(r["t_s"].split(".")[0]): r for r in csv.DictReader(fh)}


def test_screen_negatives_cli(screen_inputs, tmp_path):
    rows = run_screen(screen_inputs)
    assert {t: r["status"] for t, r in rows.items()} == {
        0: "pending_visual",
        2: "pending_visual",
        4: "unscreened",
        6: "pending_visual",
        8: "pending_visual",
        10: "pending_visual",
    }
    assert rows[0]["category"] == "vehicle_rear_light" and rows[0]["source"] == "aau"
    summary = json.loads((tmp_path / "screen" / "summary.json").read_text())
    assert summary["inputs"]["q2_sha256"] and summary["thresholds"]["HARD_CONF"] == 0.10
    screen_inputs.q2.write_text(json.dumps({"gate": "Q2", "passed": False}))
    assert (
        screen_negatives.main(
            screen_inputs.args + ["--q2", str(screen_inputs.q2), "--out", str(tmp_path / "s2")]
        )
        == 2
    )


def test_validate_explainer_cli(tmp_path):
    coco = {
        "categories": [{"id": 3, "name": "car"}, {"id": 4, "name": "motorbike"}],
        "images": [
            {"id": 0, "file_name": "A/A-1/cam1-00001.png"},
            {"id": 1, "file_name": "B/B-1/cam1-00001.png"},
            {"id": 2, "file_name": "C/C-1/cam1-00001.png"},
        ],
        "annotations": [
            {"image_id": 0, "category_id": 3, "bbox": [0, 0, 20, 20]},
            {"image_id": 1, "category_id": 4, "bbox": [0, 0, 20, 20]},
            {"image_id": 1, "category_id": 3, "bbox": [50, 50, 20, 10]},
        ],  # < 16 px
    }
    (tmp_path / "coco.json").write_text(json.dumps(coco))
    root = tmp_path / "raw"
    recs = [
        {
            "path": str(root / "A/A-1/cam1-00001.png"),
            "dets": [{"class_name": "car", "bbox": [0, 0, 20, 20]}],
        },
        {
            "path": str(root / "B/B-1/cam1-00001.png"),
            "dets": [{"class_name": "truck", "bbox": [30, 30, 40, 40]}],
        },
    ]
    write_jsonl(tmp_path / "e.jsonl", recs)
    write_csv(
        tmp_path / "light.csv",
        [{"sequence": "A-1", "light": "day"}, {"sequence": "B-1", "light": "night"}],
    )
    base = [
        "--coco",
        str(tmp_path / "coco.json"),
        "--image-root",
        str(root),
        "--explainer",
        str(tmp_path / "e.jsonl"),
        "--sequence-light",
        str(tmp_path / "light.csv"),
    ]
    assert validate_explainer.main(base + ["--out", str(tmp_path / "q1.json")]) == 0
    q1 = json.loads((tmp_path / "q1.json").read_text())
    assert q1["vehicle_rule"] == {"day": True, "night": False}
    assert q1["by_light"]["night"]["gt_boxes"] == 1  # motorbike counted, the 10 px car not
    write_csv(tmp_path / "light.csv", [{"sequence": "C-1", "light": "day"}])
    assert (
        validate_explainer.main(base + ["--out", str(tmp_path / "q1b.json")]) == 2
    )  # no output for C-1


def test_canary_cli(tmp_path):
    imgs = tmp_path / "dfire" / "train" / "images"
    labs = tmp_path / "dfire" / "train" / "labels"
    imgs.mkdir(parents=True)
    labs.mkdir(parents=True)
    fire, expl = [], []
    cases = (
        ("taillight", LIGHT, True),
        ("burning_car", ON_VEH, True),
        ("forest", (300, 50, 330, 80), False),
    )
    for name, gt, vehicle in cases:
        p = imgs / f"{name}.jpg"
        p.write_bytes(b"x")
        cx, cy = (gt[0] + gt[2]) / 2 / 640, (gt[1] + gt[3]) / 2 / H
        (labs / f"{name}.txt").write_text(
            f"1 {cx} {cy} {(gt[2] - gt[0]) / 640} {(gt[3] - gt[1]) / H}\n"
        )
        d = det("fire", 0.6, gt, red=0.6)
        fire.append({"path": str(p), "width": 640, "height": H, "dets": [d]})
        expl.append(
            {
                "path": str(p),
                "light_blobs": [],
                "dets": [{"class_name": "car", "bbox": list(VEH)}] if vehicle else [],
            }
        )
    (tmp_path / "list.txt").write_text("".join(f"{imgs / n}.jpg\n" for n, _, _ in cases))
    base = [
        "--images",
        str(tmp_path / "list.txt"),
        "--fire",
        str(write_jsonl(tmp_path / "f.jsonl", fire)),
        "--explainer",
        str(write_jsonl(tmp_path / "e.jsonl", expl)),
    ]
    assert canary_screen.main(base + ["--out", str(tmp_path / "q2.json")]) == 0
    q2 = json.loads((tmp_path / "q2.json").read_text())
    assert q2["vehicle_overlap"] == {"boxes": 2, "explained_away": 1, "rate": 0.5, "gated": False}
    assert q2["random"]["rate"] == 0.0 and q2["passed"] and q2["gate"] == "Q2"
    (tmp_path / "bad.txt").write_text(str(tmp_path / "dfire" / "val" / "images" / "x.jpg") + "\n")
    bad = ["--images", str(tmp_path / "bad.txt"), *base[2:], "--out", str(tmp_path / "q2b.json")]
    assert canary_screen.main(bad) == 2


SELECTION = {
    "cap_total": 10,
    "priority": ["taillight", "rest"],
    "quotas": {"taillight": 10, "rest": 0},
    "buckets": {
        "taillight": ["vehicle_rear_light"],
        "rest": [c for c in CATEGORIES if c != "vehicle_rear_light"],
    },
    "top_up": True,
    "max_per_group": 10,
    "holdout_fraction": 0.0,
    "rounds": ["r1"],
}


def test_visual_screen_and_machine_selection_end_to_end(screen_inputs, tmp_path):
    Image = pytest.importorskip("PIL.Image")
    for f in screen_inputs.frames:
        Image.new("RGB", (640, H), (20, 20, 40)).save(f["path"])
    run_screen(screen_inputs)
    sent = tmp_path / "dfire" / "train"
    (sent / "images").mkdir(parents=True)
    (sent / "labels").mkdir()
    for i in range(3):
        Image.new("RGB", (320, 240), (200, 90, 20)).save(sent / "images" / f"s{i}.jpg")
        (sent / "labels" / f"s{i}.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    (tmp_path / "sent.txt").write_text(
        "".join(f"{sent / 'images' / f's{i}.jpg'}\n" for i in range(3))
    )
    vis = tmp_path / "vis"
    build = [
        "build",
        "--screen",
        str(tmp_path / "screen"),
        "--fire",
        str(screen_inputs.fire),
        "--sentinels",
        str(tmp_path / "sent.txt"),
        "--out",
        str(vis),
    ]
    assert visual_screen.main(build) == 0
    handout = sorted(p.name for p in (vis / "handout").rglob("*") if p.is_file())
    assert "key.csv" not in handout and "README.md" in handout and "verdicts.csv" in handout
    assert str(tmp_path) not in (vis / "handout" / "verdicts.csv").read_text()  # blind
    key = list(csv.DictReader((vis / "key" / "key.csv").open()))
    assert sum(k["kind"] == "sentinel" for k in key) == S.sentinel_count(5) == 1

    def verdicts(name, sentinel_verdict):
        rows = [
            {
                "visual_id": k["visual_id"],
                "verdict": sentinel_verdict if k["kind"] == "sentinel" else "no_fire_smoke",
                "category": "" if k["kind"] == "sentinel" else "vehicle_rear_light",
                "notes": "",
            }
            for k in key
        ]
        return write_csv(tmp_path / name, rows)

    merge = ["merge", "--build", str(vis), "--screen", str(tmp_path / "screen")]
    good = merge + [
        "--verdicts",
        str(verdicts("v_ok.csv", "possible_fire_smoke")),
        "--out",
        str(tmp_path / "final"),
    ]
    assert visual_screen.main(good) == 0
    summary = json.loads((tmp_path / "final" / "visual_summary.json").read_text())
    assert summary["valid"] and summary["by_status"]["provisional_machine"] == 5
    assert summary["category_agreement_p3_p6"]["rate"] == 1.0

    cfg = tmp_path / "sel.yaml"
    cfg.write_text(json.dumps({"selection": SELECTION}))
    out = tmp_path / "sel"
    args = [
        "--screen",
        str(tmp_path / "final" / "screen_final.csv"),
        "--config",
        str(cfg),
        "--out",
        str(out),
    ]
    assert merge_reviews.main(args) == 0
    mp = list(csv.DictReader((out / "machine_policy.csv").open()))
    assert len(mp) == 5 and {r["machine_policy"] for r in mp} == {MACHINE_SCREEN_PROVISIONAL}
    assert mp[0]["source_image"].startswith("aau:S-1_cam1-")
    record = hashlib.sha256((tmp_path / "final" / "screen_final.csv").read_bytes()).hexdigest()
    assert {r["machine_policy_record"] for r in mp} == {record}
    assert not (out / "decisions.csv").exists()  # never mistaken for human review
    report = json.loads((out / "report.json").read_text())
    assert (
        report["negative_status"] == {MACHINE_SCREEN_PROVISIONAL: 5}
        and report["audit_status"] == "not_applicable"
    )

    bad = merge + [
        "--verdicts",
        str(verdicts("v_bad.csv", "no_fire_smoke")),
        "--out",
        str(tmp_path / "final2"),
    ]
    assert visual_screen.main(bad) == 1
    rows = list(csv.DictReader((tmp_path / "final2" / "screen_final.csv").open()))
    assert "provisional_machine" not in {r["status"] for r in rows}
    args2 = [
        "--screen",
        str(tmp_path / "final2" / "screen_final.csv"),
        "--config",
        str(cfg),
        "--out",
        str(tmp_path / "sel2"),
    ]
    assert merge_reviews.main(args2) == 2
    assert merge_reviews.main(args[:-1] + [str(tmp_path / "sel3"), "--round", "a", "b", "c"]) == 2


class _T:
    def __init__(self, rows):
        self.rows = rows

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


class FakeDetector:
    names = {0: "smoke", 1: "fire"}

    def __init__(self, weights):
        self.weights = weights

    def predict(self, paths, **kw):
        return [SimpleNamespace(boxes=_Boxes()) for _ in paths]


class _Boxes:
    def __init__(self):
        self.xyxy = _T([[10.0, 10.0, 30.0, 30.0], [40.0, 40.0, 50.0, 50.0]])
        self.conf, self.cls = _T([0.5, 0.03]), _T([1.0, 0.0])

    def __len__(self):
        return 2


def test_detect_frames_writes_stats_blobs_and_meta(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    import detect_frames

    img = np.zeros((64, 64, 3), np.uint8)
    img[12:20, 12:20] = 255  # a saturated light inside the fire box
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), img)
    (tmp_path / "list.txt").write_text(f"{p}\n")
    (tmp_path / "w.pt").write_bytes(b"w")
    monkeypatch.setattr(detect_frames, "load_yolo_class", lambda: FakeDetector)
    base = ["--images", str(tmp_path / "list.txt"), "--weights", str(tmp_path / "w.pt")]
    out = tmp_path / "out" / "d.jsonl"
    assert (
        detect_frames.main(
            base + ["--expect-classes", "smoke", "fire", "--light-blobs", "--out", str(out)]
        )
        == 0
    )
    rec = json.loads(out.read_text())
    assert (rec["width"], rec["height"]) == (64, 64)
    fire_box, weak = rec["dets"]
    assert fire_box["stats"]["saturated_frac"] > 0 and "luma_mean" in fire_box["stats"]
    assert "stats" not in weak  # below --stats-min 0.05
    assert rec["light_blobs"] == [[12, 12, 20, 20]]
    meta = json.loads((tmp_path / "out" / "d.jsonl.meta.json").read_text())
    assert meta["weights_sha256"] == hashlib.sha256(b"w").hexdigest() and meta["images"] == 1
    assert (
        detect_frames.main(
            base + ["--expect-classes", "fire", "smoke", "--out", str(tmp_path / "x.jsonl")]
        )
        == 2
    )
    assert (
        detect_frames.main(base + ["--keep-classes", "car", "--out", str(tmp_path / "y.jsonl")])
        == 2
    )
    assert detect_frames.main(base + ["--out", str(out)]) == 2  # never overwrites
