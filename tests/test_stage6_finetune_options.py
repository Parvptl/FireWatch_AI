"""Stage 6: optional fine-tuning hyperparameters reach Ultralytics only when configured."""

import argparse

import pytest

from conftest import REPO_ROOT
from firewatch.training.options import (
    OptionsError,
    resolve_train_options,
    ultralytics_train_kwargs,
)
from firewatch.utils.config import load_config


def opts(train, tmp_path):
    cfg = {
        "dataset": {"class_names": ["smoke", "fire"]},
        "train": {"data": str(tmp_path / "d.yaml"), "weights": str(tmp_path / "w.pt"), **train},
    }
    return resolve_train_options(cfg, argparse.Namespace(), tmp_path / "c.yaml")


def test_without_hyperparameters_kwargs_are_unchanged(tmp_path):
    kw = ultralytics_train_kwargs(opts({}, tmp_path))
    for k in (
        "lr0",
        "lrf",
        "momentum",
        "warmup_epochs",
        "warmup_bias_lr",
        "cos_lr",
        "close_mosaic",
        "freeze",
    ):
        assert k not in kw


def test_hyperparameters_are_validated_and_passed(tmp_path):
    hp = {
        "lr0": 0.001,
        "lrf": 0.1,
        "momentum": 0.9,
        "warmup_epochs": 1,
        "warmup_bias_lr": 0.0,
        "close_mosaic": 10,
    }
    o = opts({"optimizer": "MuSGD", "hyperparameters": hp}, tmp_path)
    kw = ultralytics_train_kwargs(o)
    assert {k: kw[k] for k in hp} == {**hp, "warmup_epochs": 1.0}
    assert kw["optimizer"] == "MuSGD"
    assert o.to_dict()["hyperparameters"]["lr0"] == 0.001


@pytest.mark.parametrize(
    "train,message",
    [
        ({"hyperparameters": {"lr0": 0.001}}, "ignore lr0"),  # optimizer auto ignores lr0
        ({"optimizer": "SGD", "hyperparameters": {"mosaic": 0.0}}, "not supported"),
        ({"optimizer": "SGD", "hyperparameters": {"lr0": 2.0}}, "lr0 must be in"),
        ({"optimizer": "SGD", "hyperparameters": {"cos_lr": "yes"}}, "true or false"),
        ({"optimizer": "SGD", "hyperparameters": {"close_mosaic": 1.5}}, "integer"),
        ({"optimizer": "SGD", "hyperparameters": [1]}, "mapping"),
    ],
)
def test_invalid_hyperparameters_are_refused(tmp_path, train, message):
    with pytest.raises(OptionsError, match=message):
        opts(train, tmp_path)


def test_existing_and_proposed_configs_resolve(tmp_path):
    for name in (
        "e0p_cont_r1",
        "e1_cont_r1",
        "e1dedup_cont_r1",
        "e0p_ft_r1",
        "e1_ft_r1",
        "e1dedup_ft_r1",
    ):
        cfg = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
        o = resolve_train_options(
            cfg,
            argparse.Namespace(data=str(tmp_path / "d.yaml")),
            REPO_ROOT / "configs" / f"{name}.yaml",
        )
        hp = dict(o.hyperparameters)
        if name.endswith("_ft_r1"):
            assert o.optimizer == "MuSGD" and hp["lr0"] < 0.01 and hp["warmup_bias_lr"] == 0.0
        else:
            assert o.optimizer == "auto" and hp == {}
    ft = [
        load_config(REPO_ROOT / "configs" / f"{n}_ft_r1.yaml")["train"]
        for n in ("e0p", "e1", "e1dedup")
    ]
    for k in (
        "weights",
        "imgsz",
        "batch",
        "optimizer",
        "seed",
        "deterministic",
        "amp",
        "patience",
        "hyperparameters",
    ):
        assert ft[0][k] == ft[1][k] == ft[2][k], k
