"""Stage 6: machine-policy approved negatives are separate from two-person human approval."""
# ruff: noqa: E402, F401, F811  (imports follow the Pillow importorskip; fixtures are re-exported)

import csv
import hashlib

import pytest

pytest.importorskip("PIL", reason="Pillow is not installed (CI installs only .[dev])")
from PIL import Image

from firewatch.data.composite_view import build_composite_view
from firewatch.data.provenance import (
    COLUMNS,
    MACHINE_POLICY_APPROVED,
    approval_basis,
    decide,
    merge_groups,
    validate,
)
from firewatch.data.yolo_view import ViewError
from test_stage3_overlap import build_manifest, manifest_rows, row, screened

REC = "a" * 64


def test_approval_basis_never_mixes_human_and_machine():
    assert approval_basis({"review_final": "accepted_negative"}) == "human"
    m = {"machine_policy": MACHINE_POLICY_APPROVED, "machine_policy_record": REC}
    assert approval_basis(m) == "machine_policy"
    assert approval_basis({**m, "review_final": "accepted_negative"}) is None  # mixed
    assert approval_basis({**m, "review_final": "excluded"}) is None
    assert approval_basis({**m, "machine_policy_record": "short"}) is None
    assert approval_basis({**m, "machine_policy": "accepted_negative"}) is None
    assert approval_basis({}) is None


def test_machine_policy_negative_trains_with_explicit_reason_and_validates():
    rows = [
        row(
            "m",
            hint="g1",
            machine_policy=MACHINE_POLICY_APPROVED,
            machine_policy_record=REC,
            selected_bucket="tier_A",
        ),
        row("h", hint="g2", review_final="accepted_negative", selected_bucket="lamps_signs"),
    ]
    merge_groups(rows, 0)
    decide(rows, 4)
    d = {r["original_path"]: r for r in rows}
    assert d["m"]["decision"] == "train" and "NO human review" in d["m"]["reason"]
    assert d["h"]["decision"] == "train" and "machine" not in d["h"]["reason"]
    assert validate(rows, 4) == []
    # forging: adding a human acceptance to a machine-policy row, or breaking the record
    for change in (
        {"review_final": "accepted_negative"},
        {"machine_policy_record": ""},
        {"machine_policy": "yes"},
    ):
        bad = [dict(r) for r in rows]
        bad[0].update(change)
        assert validate(bad, 4), change


def test_machine_policy_cannot_override_overlap():
    rows = [
        row(
            "m",
            hint="g1",
            machine_policy=MACHINE_POLICY_APPROVED,
            machine_policy_record=REC,
            selected_bucket="tier_A",
            name_match="test:dfire_test:/t/1.jpg",
        ),
    ]
    merge_groups(rows, 0)
    decide(rows, 4)
    assert rows[0]["decision"] == "quarantine"


def _mp(tmp, rows):
    p = tmp / f"mp_{len(list(tmp.glob('mp_*.csv')))}.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "source_image", "selected_bucket", "machine_policy_record"])
        w.writerows(rows)
    return p


def test_build_manifest_machine_policy(screened, capsys):
    tmp, paths = screened["tmp"], screened["paths"]
    base = [a for a in screened["base"]]
    i = base.index("--decisions")
    no_dec = base[:i] + base[i + 2 :]
    args = no_dec + screened["names"]
    ok = _mp(tmp, [[paths[6], "fas:Vid3_f1", "tier_A", REC]])
    assert build_manifest.main(args + ["--machine-policy", str(ok), "--out", str(tmp / "m1")]) == 0
    r = manifest_rows(tmp / "m1")[paths[6].name]
    assert (r["decision"], r["machine_policy"], r["review_final"]) == (
        "train",
        MACHINE_POLICY_APPROVED,
        "",
    )
    # an overlapping image stays excluded even if the policy lists it
    q = _mp(tmp, [[paths[1], "fas:WEB02", "tier_A", REC]])
    assert build_manifest.main(args + ["--machine-policy", str(q), "--out", str(tmp / "m2")]) == 0
    assert manifest_rows(tmp / "m2")[paths[1].name]["decision"] == "quarantine"
    # two copies of one source image, a wrong source id, or a human decision on the same image
    two = _mp(tmp, [[paths[1], "fas:WEB02", "t", REC], [paths[2], "fas:WEB02", "t", REC]])
    assert build_manifest.main(args + ["--machine-policy", str(two), "--out", str(tmp / "m3")]) == 2
    wrong = _mp(tmp, [[paths[6], "fas:Vid2_f1", "t", REC]])
    assert (
        build_manifest.main(args + ["--machine-policy", str(wrong), "--out", str(tmp / "m4")]) == 2
    )
    both = (
        screened["base"]
        + screened["names"]
        + ["--machine-policy", str(ok), "--out", str(tmp / "m5")]
    )
    assert build_manifest.main(both) == 2
    assert "both a machine-policy and a human decision" in capsys.readouterr().err


def test_composite_view_requires_opt_in_for_machine_policy(make_view, tmp_path):
    _, view = make_view()
    imgs = {p.stem: p for s in ("train", "val") for p in (view / s / "images").iterdir()}
    lists = {}
    for k, names in (("train", ["t_smoke", "t_fire", "t_bg"]), ("val", ["v_smoke"])):
        lists[k] = tmp_path / f"{k}.txt"
        lists[k].write_text("".join(f"{imgs[n]}\n" for n in names))
    p = tmp_path / "ext" / "neg.jpg"
    p.parent.mkdir()
    Image.new("RGB", (32, 32), (90, 10, 10)).save(p)
    r = row(
        str(p),
        hint="g1",
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        machine_policy=MACHINE_POLICY_APPROVED,
        machine_policy_record=REC,
        selected_bucket="tier_A",
    )
    rows = [r]
    merge_groups(rows, 0)
    decide(rows, 4)
    m = tmp_path / "manifest.csv"
    with m.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    digest = hashlib.sha256(m.read_bytes()).hexdigest()
    kw = dict(extra_manifest=m, extra_manifest_sha256=digest, extra_cap=10)
    with pytest.raises(ViewError, match="allow_machine_policy_negatives"):
        build_composite_view(view, lists, tmp_path / "o1", ["smoke", "fire"], **kw)
    man = build_composite_view(
        view, lists, tmp_path / "o2", ["smoke", "fire"], allow_machine_policy_negatives=True, **kw
    )
    assert man["extra"]["by_approval_basis"] == {"machine_policy": 1}
    assert (tmp_path / "o2" / "train" / "labels" / "fas__neg.txt").read_text() == ""
