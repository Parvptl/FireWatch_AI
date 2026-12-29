"""Stage 3: provenance manifest, composite views, preflight, update budgets, run comparison."""
# ruff: noqa: E402  (imports follow the Pillow importorskip)

import csv
import hashlib
import json
import shutil
import sys

import pytest

pytest.importorskip("PIL", reason="Pillow is not installed (CI installs only .[dev])")
import yaml
from PIL import Image

from conftest import NAMES, REPO_ROOT
from firewatch.data.composite_view import build_composite_view, verify_composite_view
from firewatch.data.provenance import COLUMNS, decide, merge_groups, validate
from firewatch.data.yolo_view import ViewError
from firewatch.training.budget import auto_optimizer, epochs_for_budget
from firewatch.training.preflight import PreflightError, check_data_yaml

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_manifest  # noqa: E402
import compare_runs  # noqa: E402
import update_budget  # noqa: E402


def row(path, **kw):
    r = {k: "" for k in COLUMNS}
    r.update(
        dataset="fas",
        original_path=path,
        group_hint=kw.pop("hint", path),
        label_kind="negative",
        dhash=kw.pop("dhash", f"{abs(hash(path)) % (1 << 64):016x}"),
    )
    r.update(kw)
    return r


# ---------------------------------------------------------------- provenance
def test_groups_merge_hints_and_near_duplicates():
    rows = [
        row("a", hint="v1", dhash="0" * 16),
        row("b", hint="v1", dhash="f" * 16),
        row("c", hint="v2", dhash="0" * 15 + "1"),
        row("d", hint="v3", dhash="a" * 16),
    ]
    merge_groups(rows, 4)
    g = [r["source_group"] for r in rows]
    assert g[0] == g[1] == g[2] and g[3] != g[0]


def test_decide_quarantines_whole_groups_and_protects_holdout():
    rows = [
        row(
            "hit",
            hint="v1",
            nearest_test_d=2,
            review_final="accepted_negative",
            selected_bucket="b",
        ),
        row("sibling", hint="v1", review_final="accepted_negative", selected_bucket="b"),
        row("near", hint="v7", nearest_val_d=4, review_final="accepted_negative"),
        row("near_sibling", hint="v7", review_final="accepted_negative", selected_bucket="b"),
        row("clean", hint="v2", review_final="accepted_negative", selected_bucket="b"),
        row("held", hint="v3", review_final="accepted_negative", use="eval_holdout"),
        row("bad", hint="v4", review_final="relabel_queue"),
        row("unsure", hint="v5", review_final="excluded"),
        row("far", hint="v6", nearest_val_d=5),
    ]
    merge_groups(rows, 0)
    decide(rows, 4)
    d = {r["original_path"]: r["decision"] for r in rows}
    assert d == {
        "hit": "quarantine",
        "sibling": "quarantine",
        "near": "overlap_review",  # plain distance 3-4: held for overlap review
        "near_sibling": "overlap_review",
        "clean": "train",
        "held": "eval_holdout",
        "bad": "relabel_queue",
        "unsure": "excluded",
        "far": "not_selected",
    }
    assert validate(rows, 4, cap=1) == []
    assert validate(rows, 4, cap=0)  # cap exceeded
    rows[4]["nearest_eval_d"] = 2
    assert any("nearest_eval_d" in p for p in validate(rows, 4))


def test_decide_refuses_selected_image_that_was_not_accepted():
    rows = [row("x", review_final="excluded", selected_bucket="b")]
    merge_groups(rows, 0)
    with pytest.raises(ValueError):
        decide(rows, 4)


# ---------------------------------------------------------------- composite view
@pytest.fixture
def base(make_view, tmp_path):
    """Default copy-mode view + lists: train (t_*), val (v_smoke), val_eval (v_bg)."""
    _, view = make_view()
    lists = tmp_path / "lists"
    lists.mkdir()
    imgs = {p.stem: p for s in ("train", "val") for p in (view / s / "images").iterdir()}
    (lists / "train.txt").write_text(
        "".join(f"{imgs[s]}\n" for s in ("t_smoke", "t_fire", "t_bg", "t_oob", "t_mixed"))
    )
    (lists / "val.txt").write_text(f"{imgs['v_smoke']}\n")
    (lists / "val_eval.txt").write_text(f"{imgs['v_bg']}\n")
    return view, {k: lists / f"{k}.txt" for k in ("train", "val", "val_eval")}


def external_manifest(tmp_path, n=2, **over):
    rows = []
    for i in range(n):
        p = tmp_path / "ext" / f"neg{i}.jpg"
        p.parent.mkdir(exist_ok=True)
        Image.new("RGB", (32, 32), (i * 50, 10, 10)).save(p)
        r = row(
            str(p),
            hint=f"g{i}",
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            review_final="accepted_negative",
            review_category="street_lamp",
            selected_bucket="lamps_signs",
            source_group=f"fas:g{i}",
            overlap_status="clean",
            decision="train",
            reason="selected",
        )
        r.update(over)
        rows.append(r)
    m = tmp_path / "manifest.csv"
    with m.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return m, hashlib.sha256(m.read_bytes()).hexdigest()


def test_composite_view_from_lists_only(base, tmp_path):
    view, lists = base
    out = tmp_path / "comp"
    man = build_composite_view(view, lists, out, NAMES)
    assert man["format_version"] == 2 and not (out / "test").exists()
    assert man["splits"]["train"]["images"] == 5 and man["splits"]["val"]["images"] == 1
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["val"] == "val/images" and "test" not in data
    assert yaml.safe_load((out / "data_val_eval.yaml").read_text())["val"] == "val_eval/images"
    assert (out / "train" / "labels" / "t_bg.txt").read_text() == ""
    check_data_yaml(out / "data.yaml", NAMES)  # preflight accepts it
    with pytest.raises(ViewError, match="already exists"):
        build_composite_view(view, lists, out, NAMES)


def test_composite_view_adds_reviewed_negatives_to_train_only(base, tmp_path):
    view, lists = base
    m, digest = external_manifest(tmp_path)
    out = tmp_path / "comp"
    man = build_composite_view(
        view,
        lists,
        out,
        NAMES,
        extra_manifest=m,
        extra_manifest_sha256=digest,
        extra_cap=2,
        max_background_share=0.5,
    )
    names = sorted(p.name for p in (out / "train" / "images").iterdir())
    assert "fas__neg0.jpg" in names and man["splits"]["train"]["external"] == 2
    assert (out / "train" / "labels" / "fas__neg0.txt").read_text() == ""
    assert man["splits"]["val"]["external"] == 0
    assert man["extra"]["manifest_sha256"] == digest
    verify_composite_view(out)


@pytest.mark.parametrize("case", ["sha", "cap", "share", "changed", "val_leak", "test_split"])
def test_composite_view_refusals(base, tmp_path, case):
    view, lists = base
    m, digest = external_manifest(tmp_path, n=2)
    kw = dict(extra_manifest=m, extra_manifest_sha256=digest, extra_cap=2, max_background_share=0.5)
    if case == "sha":
        kw["extra_manifest_sha256"] = "0" * 64
    elif case == "cap":
        kw["extra_cap"] = 1
    elif case == "share":
        kw["max_background_share"] = 0.3
    elif case == "changed":
        Image.new("RGB", (32, 32), (1, 2, 3)).save(tmp_path / "ext" / "neg0.jpg")
    elif case == "val_leak":
        lists = {**lists, "val": lists["train"]}
    elif case == "test_split":
        lists = {**lists, "test": lists["val_eval"]}
    with pytest.raises(ViewError):
        build_composite_view(view, lists, tmp_path / "comp", NAMES, **kw)
    assert not (tmp_path / "comp").exists()


def test_preflight_detects_tampered_composite_view(base, tmp_path):
    view, lists = base
    out = tmp_path / "comp"
    build_composite_view(view, lists, out, NAMES)
    shutil.copy(out / "train" / "images" / "t_fire.jpg", out / "val" / "images" / "x__y.jpg")
    with pytest.raises(PreflightError, match="composite view check failed"):
        check_data_yaml(out / "data.yaml", NAMES)


def test_e0p_and_e1_configs_build_plans():
    import build_composite_view as bcv
    from firewatch.utils.config import load_config

    e0 = load_config(REPO_ROOT / "configs" / "e0p_c1v2.yaml")
    e1 = load_config(REPO_ROOT / "configs" / "e1_hardneg.yaml")
    for k in ("weights", "imgsz", "batch", "optimizer", "seed", "deterministic", "amp", "patience"):
        assert e0["train"][k] == e1["train"][k], k
    assert e0["train"]["optimizer"] == "auto" and e0["train"]["epochs"] == 100
    assert e1["train"]["epochs"] is None  # must be filled from the update budget
    assert e1["composite"]["split_lists"] == e0["composite"]["split_lists"]
    assert e1["composite"]["extra_cap"] == 1500 and e0["composite"]["extra_cap"] == 0
    assert "test" not in e0["composite"]["split_lists"]
    assert bcv.main(["--config", str(REPO_ROOT / "configs" / "e0p_c1v2.yaml"), "--dry-run"]) == 0


# ---------------------------------------------------------------- budget
def test_update_budget_for_e1():
    plan = epochs_for_budget(14676, 100, 16176, 32)
    assert plan["reference_batches"] == 45900 and plan["epochs"] == 91
    assert abs(plan["relative_difference"]) < 0.01
    assert auto_optimizer(14676, 32, 100)["name"] == "MuSGD"
    assert auto_optimizer(16176, 32, 91)["momentum"] == 0.9
    assert auto_optimizer(1000, 32, 10)["name"] == "AdamW"
    assert (
        update_budget.main(
            [
                "--reference-images",
                "14676",
                "--reference-epochs",
                "100",
                "--images",
                "16176",
                "--batch",
                "32",
            ]
        )
        == 0
    )


# ---------------------------------------------------------------- compare runs
LOG = (
    "\x1b[34mtrain: \x1b[0mScanning /v/train/labels.cache... {n} images, {bg} backgrounds, "
    "0 corrupt: 100%\noptimizer: MuSGD(lr=0.01, momentum=0.9) with parameter groups 114 "
    "weight(decay=0.0), 126 weight(decay=0.0005), 126 bias(decay=0.0)\n"
)


def fake_run(tmp_path, name, n, epochs, seed=42, val_sha="v1", weights="w"):
    d = tmp_path / name
    d.mkdir()
    (d / "args.yaml").write_text(
        yaml.safe_dump(
            {
                "seed": seed,
                "imgsz": 960,
                "batch": 32,
                "epochs": epochs,
                "optimizer": "auto",
                "name": name,
                "data": f"/v/{name}.yaml",
            }
        )
    )
    (d / "firewatch_run.json").write_text(
        json.dumps(
            {
                "start_weights_sha256": weights,
                "environment": {"packages": {"ultralytics": "8.4.176"}},
                "dataset_view": {
                    "split_lists": {"val": {"sha256": val_sha}},
                    "splits": {"val": {"images": 10}},
                },
            }
        )
    )
    (d / "results.csv").write_text("epoch\n1\n2\n")
    log = tmp_path / f"{name}.out"
    log.write_text(LOG.format(n=n, bg=n // 2))
    return ["--run", str(d), "--log", str(log)]


def test_compare_runs_accepts_controlled_pair_and_rejects_differences(tmp_path):
    a = fake_run(tmp_path, "e0p", 14676, 100)
    b = fake_run(tmp_path, "e1", 16176, 91)
    assert compare_runs.main(a + b) == 0
    c = fake_run(tmp_path, "e1_seed", 16176, 91, seed=43)
    d = fake_run(tmp_path, "e1_budget", 16176, 100)
    e = fake_run(tmp_path, "e1_val", 16176, 91, val_sha="other")
    f = fake_run(tmp_path, "e1_init", 16176, 91, weights="other")
    for bad in (c, d, e, f):
        assert compare_runs.main(a + bad) == 1


# ---------------------------------------------------------------- manifest CLI
def test_build_manifest_cli(tmp_path):
    imgs = []
    for i in range(4):
        p = tmp_path / "img" / f"n{i}.jpg"
        p.parent.mkdir(exist_ok=True)
        Image.new("RGB", (16, 16), (i * 60, 0, 0)).save(p)
        imgs.append(p)
    rec = tmp_path / "records.csv"
    with rec.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "split",
                "path",
                "width",
                "height",
                "category",
                "boxes_smoke",
                "boxes_fire",
                "boxes_dropped",
                "group_hint",
                "readable",
            ]
        )
        for i, p in enumerate(imgs):
            w.writerow(["train", p, 16, 16, "other_only", 0, 0, 1, f"g{i}", "True"])
    ov = tmp_path / "ov"
    ov.mkdir()
    with (ov / "query_inventory.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query_set", "path", "sha256", "dhash", "dhash_mirror", "width", "height"])
        for i, p in enumerate(imgs):
            w.writerow(
                [
                    "fas",
                    p,
                    hashlib.sha256(p.read_bytes()).hexdigest(),
                    f"{(0x0F0F0F0F << (i * 8)) & ((1 << 64) - 1):016x}",
                    "",
                    16,
                    16,
                ]
            )
    with (ov / "nearest.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["query_set", "path", "reference", "distance", "matched_path", "mirrored", "same_bytes"]
        )
        for i, p in enumerate(imgs):
            for ref in ("dfire_val", "dfire_test"):
                d = 2 if (i == 1 and ref == "dfire_test") else ""
                w.writerow(["fas", p, ref, d, "/x.jpg" if d != "" else "", "", ""])
    dec = tmp_path / "decisions.csv"
    with dec.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "final", "category", "use", "selected_bucket"])
        w.writerow([imgs[0], "accepted_negative", "street_lamp", "train_pool", "lamps_signs"])
        w.writerow([imgs[1], "accepted_negative", "street_lamp", "train_pool", "lamps_signs"])
        w.writerow([imgs[2], "relabel_queue", "other", "", ""])
    reg = tmp_path / "sources.yaml"
    reg.write_text(yaml.safe_dump({"sources": {"fas": {"role": "training_pool"}}}))
    out = tmp_path / "man"
    rc = build_manifest.main(
        [
            "--records",
            f"fas={rec}",
            "--overlap",
            str(ov),
            "--val-refs",
            "dfire_val",
            "--test-refs",
            "dfire_test",
            "--decisions",
            str(dec),
            "--registry",
            str(reg),
            "--cap",
            "1500",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["by_decision"] == {"train": 1, "quarantine": 1, "relabel_queue": 1, "not_selected": 1}
    reg.write_text(yaml.safe_dump({"sources": {"fas": {"role": "evaluation"}}}))
    assert (
        build_manifest.main(
            [
                "--records",
                f"fas={rec}",
                "--overlap",
                str(ov),
                "--val-refs",
                "dfire_val",
                "--test-refs",
                "dfire_test",
                "--registry",
                str(reg),
                "--out",
                str(tmp_path / "m2"),
            ]
        )
        == 2
    )


# ---------------------------------------------------------------- video frames
def test_extract_video_frames(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import extract_video_frames

    vdir = tmp_path / "v"
    vdir.mkdir()
    w = cv2.VideoWriter(str(vdir / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(35):
        w.write(np.full((48, 64, 3), i * 7, np.uint8))
    w.release()
    out = tmp_path / "frames"
    assert (
        extract_video_frames.main(["--source", "t", "--videos", str(vdir), "--out", str(out)]) == 0
    )
    s = json.loads((out / "summary.json").read_text())
    assert s["videos"] == 1 and s["cached_frames"] == 4  # frames 0, 10, 20, 30


def test_base_labels_are_checked_not_rewritten(tmp_path):
    from firewatch.data.composite_view import check_sanitised

    # written by the view builder after clipping, rounded to 8 decimals (x1 = -5e-9)
    text = "1 0.03398437 0.34166667 0.06796875 0.11666667\n"
    assert check_sanitised(text, 2, tmp_path) == [text.strip()]
    for bad in ("1 0.5 0.5 1.2 0.1\n", "2 0.5 0.5 0.1 0.1\n", "0 0.5 0.5 0 0.1\n", "x\n"):
        with pytest.raises(ViewError):
            check_sanitised(bad, 2, tmp_path)


def test_e1_view_cannot_be_built_without_a_manifest():
    import build_composite_view as bcv

    assert bcv.main(["--config", str(REPO_ROOT / "configs" / "e1_hardneg.yaml")]) == 2
    assert bcv.main(["--config", str(REPO_ROOT / "configs" / "e0p_c1v2.yaml"), "--dry-run"]) == 0
