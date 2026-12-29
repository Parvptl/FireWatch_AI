"""E3 screen (T4): provisional_machine negatives in provenance manifests and composite views."""
# ruff: noqa: E402, F401, F811  (imports follow the Pillow importorskip; fixtures are re-exported)

import csv
import hashlib

import pytest

pytest.importorskip("PIL", reason="Pillow is not installed (CI installs only .[dev])")
from PIL import Image

from firewatch.data.composite_view import build_composite_view
from firewatch.data.provenance import (
    COLUMNS,
    MACHINE_SCREEN_PROVISIONAL,
    approval_basis,
    decide,
    merge_groups,
    validate,
)
from firewatch.data.yolo_view import ViewError
from test_stage3_overlap import build_manifest, manifest_rows, row, screened

REC = "b" * 64
PROV = {"machine_policy": MACHINE_SCREEN_PROVISIONAL, "machine_policy_record": REC}


def test_provisional_machine_approval_basis_and_reason():
    assert approval_basis(PROV) == "provisional_machine"
    assert approval_basis({**PROV, "review_final": "accepted_negative"}) is None  # mixed
    assert approval_basis({**PROV, "machine_policy": "verified"}) is None
    rows = [row("/x/a.png", hint="g", selected_bucket="taillight", **PROV)]
    merge_groups(rows, 0)
    decide(rows, 4)
    assert rows[0]["decision"] == "train" and "provisional negative" in rows[0]["reason"]
    assert "NO human review" in rows[0]["reason"] and validate(rows, 4) == []


def test_build_manifest_accepts_the_screen_kind_only(screened):
    tmp, paths = screened["tmp"], screened["paths"]
    base = screened["base"]
    i = base.index("--decisions")
    args = base[:i] + base[i + 2 :] + screened["names"]

    def mp(kind):
        p = tmp / f"mp_{kind}.csv"
        with p.open("w", newline="") as fh:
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
            w.writerow([paths[6], "fas:Vid3_f1", "t", REC, kind])
        return str(p)

    ok = args + ["--machine-policy", mp(MACHINE_SCREEN_PROVISIONAL), "--out", str(tmp / "m1")]
    assert build_manifest.main(ok) == 0
    r = manifest_rows(tmp / "m1")[paths[6].name]
    assert (r["decision"], r["machine_policy"]) == ("train", MACHINE_SCREEN_PROVISIONAL)
    bad = args + ["--machine-policy", mp("verified"), "--out", str(tmp / "m2")]
    assert build_manifest.main(bad) == 2


def test_composite_view_reports_negative_status(make_view, tmp_path):
    _, view = make_view()
    imgs = {p.stem: p for s in ("train", "val") for p in (view / s / "images").iterdir()}
    lists = {}
    for k, names in (("train", ["t_smoke", "t_fire", "t_bg"]), ("val", ["v_smoke"])):
        lists[k] = tmp_path / f"{k}.txt"
        lists[k].write_text("".join(f"{imgs[n]}\n" for n in names))
    p = tmp_path / "ext" / "neg.jpg"
    p.parent.mkdir()
    Image.new("RGB", (32, 32), (90, 10, 10)).save(p)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    rows = [row(str(p), hint="g1", sha256=sha, selected_bucket="taillight", **PROV)]
    merge_groups(rows, 0)
    decide(rows, 4)
    m = tmp_path / "manifest.csv"
    with m.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    digest = hashlib.sha256(m.read_bytes()).hexdigest()
    kw = dict(extra_manifest=m, extra_manifest_sha256=digest, extra_cap=10)
    with pytest.raises(ViewError, match="provisional_machine negative"):
        build_composite_view(view, lists, tmp_path / "o1", ["smoke", "fire"], **kw)
    man = build_composite_view(
        view, lists, tmp_path / "o2", ["smoke", "fire"], allow_machine_policy_negatives=True, **kw
    )
    assert man["extra"]["by_negative_status"] == {"provisional_machine": 1}
    assert man["extra"]["by_approval_basis"] == {"provisional_machine": 1}
    assert "provisional_machine" in man["policy"]["external_images"]
