"""E3 tooling: fixed-confidence recall, the per-seed validation guard, checkpoint policy."""

import argparse
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from conftest import BASELINE, REPO_ROOT
from firewatch.evaluation import evaluate as ev
from firewatch.evaluation.fixed_conf import (
    check_guard,
    fixed_conf_metrics,
    match_image,
    read_yolo_label,
)
from firewatch.training import runner
from firewatch.training.options import OptionsError, resolve_train_options
from firewatch.training.preflight import RUN_METADATA_NAME
from firewatch.utils.config import load_config

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_val_guard  # noqa: E402
import evaluate as evaluate_cli  # noqa: E402
import train as train_cli  # noqa: E402

FIRE, SMOKE = 1, 0
BOX = (0.4, 0.4, 0.6, 0.6)


# ---------------------------------------------------------------- matching
def test_match_counts_tp_fp_fn_per_class():
    gts = [(FIRE, BOX), (FIRE, (0.0, 0.0, 0.1, 0.1)), (SMOKE, BOX)]
    preds = [
        (FIRE, 0.9, BOX),  # tp
        (FIRE, 0.8, BOX),  # duplicate: fp (one-to-one)
        (SMOKE, 0.5, (0.45, 0.45, 0.65, 0.65)),  # IoU 0.39 < 0.5: fp, smoke gt missed
        (FIRE, 0.2, (0.0, 0.0, 0.1, 0.1)),  # below conf: ignored, that gt is a fn
    ]
    c = match_image(preds, gts, conf=0.35, match_iou=0.5)
    assert c[FIRE] == {"tp": 1, "fp": 1, "fn": 1}
    assert c[SMOKE] == {"tp": 0, "fp": 1, "fn": 1}
    c2 = match_image(preds, gts, conf=0.1, match_iou=0.5)
    assert c2[FIRE] == {"tp": 2, "fp": 1, "fn": 0}


def test_wrong_class_never_matches():
    c = match_image([(SMOKE, 0.9, BOX)], [(FIRE, BOX)], 0.35, 0.5)
    assert c[SMOKE]["fp"] == 1 and c[FIRE]["fn"] == 1


def test_fixed_conf_metrics_and_labels(tmp_path):
    lab = tmp_path / "a.txt"
    lab.write_text("1 0.5 0.5 0.2 0.2\n\n0 0.1 0.1 0.1 0.1\n")
    gts = read_yolo_label(lab)
    assert gts[0][0] == 1 and gts[0][1] == pytest.approx(BOX)
    assert read_yolo_label(tmp_path / "missing.txt") == []
    images = [([(FIRE, 0.5, BOX)], gts), ([(FIRE, 0.3, BOX)], [(FIRE, BOX)]), ([], [])]
    m = fixed_conf_metrics(images, ["smoke", "fire"], [0.25, 0.35])
    assert m["0.35"]["fire"]["recall"] == 0.5 and m["0.25"]["fire"]["recall"] == 1.0
    assert m["0.35"]["smoke"]["recall"] == 0.0 and m["0.35"]["smoke"]["precision"] is None
    bad = tmp_path / "b.txt"
    bad.write_text("1 0.5 0.5\n")
    with pytest.raises(ValueError, match="expected 5"):
        read_yolo_label(bad)


# ---------------------------------------------------------------- guard
def metrics_json(map_, fire_recall, **opt):
    options = {"split": "val", "data": "/v/data.yaml", "imgsz": 960, "iou": 0.7, "match_iou": 0.5}
    options.update(opt)
    return {
        "options": options,
        "checkpoint_sha256": hashlib.sha256(f"{map_}{fire_recall}".encode()).hexdigest(),
        "metrics": {
            "overall": {"mAP50-95": map_},
            "fixed_conf": {"0.35": {"fire": {"recall": fire_recall}}},
        },
    }


REF = metrics_json(0.46, 0.70)


@pytest.mark.parametrize(
    "cand, passed",
    [
        (metrics_json(0.450, 0.68), True),  # exactly at both limits
        (metrics_json(0.449, 0.70), False),  # mAP drop 0.011
        (metrics_json(0.47, 0.679), False),  # fire recall drop 0.021
    ],
)
def test_guard_limits(cand, passed):
    assert check_guard(cand, REF)["passed"] is passed


@pytest.mark.parametrize(
    "cand, message",
    [
        (metrics_json(0.46, 0.7, imgsz=640), "imgsz"),
        (metrics_json(0.46, 0.7, data="/other.yaml"), "data"),
        (metrics_json(0.46, 0.7, match_iou=0.6), "match_iou"),
        ({**metrics_json(0.46, 0.7), "metrics": {"overall": {"mAP50-95": 0.46}}}, "missing"),
    ],
)
def test_guard_refuses_incomparable_evaluations(cand, message):
    with pytest.raises(ValueError, match=message):
        check_guard(cand, REF)
    with pytest.raises(ValueError, match="val split"):
        check_guard(metrics_json(0.46, 0.7, split="test"), metrics_json(0.46, 0.7, split="test"))


def test_any_failing_seed_fails_the_arm(tmp_path):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps(REF))
    seeds = []
    for i, (m, r) in enumerate([(0.47, 0.75), (0.47, 0.75), (0.47, 0.60)]):  # mean would pass
        p = tmp_path / f"s{i}.json"
        p.write_text(json.dumps(metrics_json(m, r)))
        seeds += ["--candidate", str(p)]
    out = tmp_path / "verdict.json"
    assert check_val_guard.main(["--reference", str(ref), *seeds, "--out", str(out)]) == 1
    v = json.loads(out.read_text())
    assert v["arm_passed"] is False and [r["passed"] for r in v["runs"]] == [True, True, False]
    assert check_val_guard.main(["--reference", str(ref), *seeds[:4]]) == 0
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(metrics_json(0.47, 0.75, imgsz=640)))
    assert check_val_guard.main(["--reference", str(ref), "--candidate", str(bad)]) == 2


# ---------------------------------------------------------------- evaluation with --fixed-conf
class _Boxes:
    def __init__(self, rows):
        self.cls = SimpleNamespace(tolist=lambda: [r[0] for r in rows])
        self.conf = SimpleNamespace(tolist=lambda: [r[1] for r in rows])
        self.xyxyn = SimpleNamespace(tolist=lambda: [list(r[2]) for r in rows])


class FakeYOLO:
    names = {0: "smoke", 1: "fire"}
    predict_kwargs: list = []

    def __init__(self, weights):
        self.weights = weights

    def val(self, **kwargs):
        box = SimpleNamespace(mp=0.6, mr=0.5, map50=0.55, map75=0.3, map=0.32)
        return SimpleNamespace(box=box, fitness=0.32, results_dict={}, speed={}, summary=lambda: [])

    def predict(self, source, **kwargs):
        FakeYOLO.predict_kwargs.append(kwargs)
        out = []
        for path in source:
            # the val split has v_smoke (one smoke box at BOX) and v_bg (no boxes)
            rows = [(SMOKE, 0.6, BOX), (FIRE, 0.4, BOX)] if "v_smoke" in path else []
            out.append(SimpleNamespace(path=path, boxes=_Boxes(rows)))
        return out


def test_evaluate_adds_fixed_conf_metrics(make_view, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ev, "load_yolo_class", lambda: FakeYOLO)
    FakeYOLO.predict_kwargs = []
    _, view = make_view()
    run_dir = tmp_path / "runs" / "e3a"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "last.pt").write_bytes(b"last")
    (run_dir / "args.yaml").write_text("imgsz: 960\n")
    args = ["--config", str(BASELINE), "--weights", str(run_dir / "weights" / "last.pt")]
    args += ["--data", str(view / "data.yaml"), "--fixed-conf", "0.35", "--fixed-conf", "0.25"]
    assert evaluate_cli.main(args) == 0, capsys.readouterr().err
    result = json.loads(next(run_dir.glob("eval/*/metrics.json")).read_text())
    fc = result["metrics"]["fixed_conf"]
    assert fc["0.35"]["smoke"] == {
        "tp": 1,
        "fp": 0,
        "fn": 0,
        "instances": 1,
        "precision": 1.0,
        "recall": 1.0,
    }
    assert fc["0.35"]["fire"]["fp"] == 1 and fc["0.35"]["fire"]["recall"] is None
    assert result["metrics"]["fixed_conf_settings"]["images"] == 2
    assert result["options"]["fixed_conf"] == [0.25, 0.35] and result["options"]["match_iou"] == 0.5
    assert FakeYOLO.predict_kwargs[0]["conf"] == 0.25 and FakeYOLO.predict_kwargs[0]["iou"] == 0.7
    assert evaluate_cli.main([*args[:6], "--fixed-conf", "1.5", "--dry-run"]) == 2


# ---------------------------------------------------------------- checkpoint policy and config
def resolve(train, tmp_path):
    cfg = {
        "dataset": {"class_names": ["smoke", "fire"]},
        "train": {"data": str(tmp_path / "d.yaml"), "weights": str(tmp_path / "w.pt"), **train},
    }
    return resolve_train_options(cfg, argparse.Namespace(), tmp_path / "c.yaml")


def test_checkpoint_policy_is_validated(tmp_path):
    assert resolve({}, tmp_path).checkpoint == "best"
    assert resolve({"checkpoint": "last", "patience": 0}, tmp_path).checkpoint == "last"
    with pytest.raises(OptionsError, match="patience 0"):
        resolve({"checkpoint": "last", "patience": 10}, tmp_path)
    with pytest.raises(OptionsError, match="best, last"):
        resolve({"checkpoint": "epoch3"}, tmp_path)


def test_e3a_config_fixes_the_schedule(tmp_path):
    path = REPO_ROOT / "configs" / "e3a_ft.yaml"
    o = resolve_train_options(
        load_config(path), argparse.Namespace(data=str(tmp_path / "d.yaml")), path
    )
    hp = dict(o.hyperparameters)
    assert (o.optimizer, o.epochs, o.patience, o.checkpoint) == ("MuSGD", 30, 0, "last")
    assert (o.imgsz, o.batch) == (960, 32)
    assert hp == {
        "lr0": 0.001,
        "lrf": 0.1,
        "momentum": 0.9,
        "warmup_epochs": 1.0,
        "warmup_bias_lr": 0.0,
        "close_mosaic": 10,
    }
    assert o.weights.name == "best.pt" and "baseline_imgsz960" in str(o.weights)


def test_run_record_names_last_pt_as_the_model(
    make_view, fake_weights, runs_root, monkeypatch, capsys
):
    from test_train import FakeYOLO as FakeTrainYOLO

    FakeTrainYOLO.calls, FakeTrainYOLO.fail_with = [], None
    monkeypatch.setattr(runner, "load_yolo_class", lambda: FakeTrainYOLO)
    monkeypatch.setattr(runner, "amp_check_status", lambda: {"weights": None, "present": False})
    _, view = make_view()
    cfg = runs_root.parent / "e3.yaml"
    cfg.write_text(f"extends: {BASELINE}\ntrain:\n  patience: 0\n  checkpoint: last\n")
    args = ["--config", str(cfg), "--data", str(view / "data.yaml"), "--weights", str(fake_weights)]
    args += ["--project", str(runs_root), "--name", "e3a-s42"]
    assert train_cli.main(args) == 0, capsys.readouterr().err
    record = json.loads((runs_root / "e3a-s42" / RUN_METADATA_NAME).read_text())
    assert record["checkpoint_policy"] == "last"
    assert record["selected_checkpoint"].endswith("weights/last.pt")
    assert record["selected_checkpoint_sha256"] == hashlib.sha256(b"last").hexdigest()
    assert "fixed in advance" in record["model_selection"]
    assert FakeTrainYOLO.calls[1][1]["patience"] == 0
