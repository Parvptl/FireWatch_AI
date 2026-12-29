"""Stage 3: rotation-aware overlap screen and overlap exclusions in the provenance manifest."""
# ruff: noqa: E402  (imports follow the Pillow importorskip)

import csv
import hashlib
import json
import random
import sys

import pytest

pytest.importorskip("PIL", reason="Pillow is not installed (CI installs only .[dev])")
import yaml
from PIL import Image, ImageDraw, ImageOps

from conftest import REPO_ROOT
from firewatch.data.composite_view import build_composite_view
from firewatch.data.dedup import (
    dhash,
    hamming,
    nearest_matches,
    rotation_alternative,
    rotation_query_hashes,
    rotation_reference_hash,
)
from firewatch.data.provenance import COLUMNS, classify_overlap, decide, merge_groups, validate
from firewatch.data.yolo_view import ViewError

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_manifest  # noqa: E402
import check_overlap  # noqa: E402
import overlap_review  # noqa: E402


def scene(seed: int, size=(320, 240)) -> Image.Image:
    rng = random.Random(seed)
    im = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    d = ImageDraw.Draw(im)
    for _ in range(12):
        x0, y0 = rng.randrange(size[0]), rng.randrange(size[1])
        d.rectangle(
            [x0, y0, x0 + rng.randrange(20, 160), y0 + rng.randrange(20, 120)],
            fill=tuple(rng.randrange(256) for _ in range(3)),
        )
    return im


def roboflow_copy(im: Image.Image, angle: float, mirror: bool) -> Image.Image:
    """Stretch to a square, optionally flip, rotate with black corners (as in the exports)."""
    out = im.resize((256, 256))
    if mirror:
        out = ImageOps.mirror(out)
    return out.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))


# ---------------------------------------------------------------- rotation-aware hashing
@pytest.mark.parametrize("angle,mirror", [(13, False), (-18, True), (7, True)])
def test_rotation_screen_finds_rotated_copies_that_plain_dhash_misses(angle, mirror):
    refs = [scene(s) for s in range(30)]
    copy = roboflow_copy(refs[4], angle, mirror)
    assert hamming(dhash(copy), dhash(refs[4])) > 6  # plain screen misses it
    found = nearest_matches(
        [rotation_query_hashes(copy)], [rotation_reference_hash(r) for r in refs], 4
    )[0]
    assert found is not None and found[1] == 4
    derot, mirrored = rotation_alternative(found[2])
    assert mirrored == mirror and abs(abs(derot) - abs(angle)) <= 3


def test_rotation_screen_keeps_unrelated_scenes_apart():
    refs = [rotation_reference_hash(scene(s)) for s in range(40)]
    queries = [rotation_query_hashes(roboflow_copy(scene(s), 9, False)) for s in range(100, 120)]
    assert all(f is None for f in nearest_matches(queries, refs, 4))


def test_rotation_alternative_decodes_all_82_alternatives():
    assert len(rotation_query_hashes(scene(1))) == 82
    assert rotation_alternative(0) == (-20, False)
    assert rotation_alternative(20) == (0, False)
    assert rotation_alternative(41) == (-20, True)
    assert rotation_alternative(81) == (20, True)


def test_check_overlap_rotation_search_cli(tmp_path):
    ref, qry = tmp_path / "ref", tmp_path / "qry"
    ref.mkdir()
    qry.mkdir()
    for s in range(6):
        scene(s).save(ref / f"r{s}.jpg", quality=95)
    roboflow_copy(scene(2), 15, True).save(qry / "rot_copy.jpg", quality=90)
    scene(99).save(qry / "unrelated.jpg")
    out = tmp_path / "out"
    args = ["--query", f"q={qry}", "--reference", f"refs={ref}", "--mirror", "--workers", "1"]
    rc = check_overlap.main(args + ["--max-distance", "4", "--rotation-search", "--out", str(out)])
    assert rc == 0
    plain = {r["path"].rsplit("/", 1)[1]: r for r in csv.DictReader(open(out / "nearest.csv"))}
    rot = {
        r["path"].rsplit("/", 1)[1]: r for r in csv.DictReader(open(out / "rotation_nearest.csv"))
    }
    assert plain["rot_copy.jpg"]["distance"] == ""  # missed without the rotation screen
    assert rot["rot_copy.jpg"]["matched_path"].endswith("r2.jpg")
    assert rot["rot_copy.jpg"]["mirrored"] == "True"
    assert rot["unrelated.jpg"]["distance"] == ""
    s = json.loads((out / "summary.json").read_text())
    assert s["rotation"]["per_reference"]["refs"]["queries_with_match"] == 1
    assert any(x.startswith("rotation_refs_d") for x in s["review_sheets"])
    # without the flag there is no rotation output
    assert check_overlap.main(args + ["--out", str(tmp_path / "plain")]) == 0
    assert not (tmp_path / "plain" / "rotation_nearest.csv").exists()


# ---------------------------------------------------------------- classification
def row(path, si=None, hint=None, **kw):
    r = {k: "" for k in COLUMNS}
    r.update(
        dataset="fas",
        original_path=path,
        source_image=f"fas:{si or path}",
        group_hint=hint or path,
        label_kind="negative",
        dhash=f"{abs(hash(path)) % (1 << 64):016x}",
    )
    r.update(kw)
    return r


def ev(*items):
    return json.dumps([list(i) for i in items])


def decided(rows, threshold=4):
    merge_groups(rows, 0)
    decide(rows, threshold)
    return {r["original_path"]: (r["decision"], r["overlap_status"]) for r in rows}


def test_name_match_quarantines_all_copies_and_the_whole_group():
    rows = [
        # three augmented copies of one source image; only one carries the evidence
        row(
            "a1",
            si="WEB1",
            hint="WEB",
            overlap_evidence=ev(("test", "dfire_test", "name", 0, "/t/WEB1.jpg")),
        ),
        row("a2", si="WEB1", hint="WEB"),
        row("a3", si="WEB1", hint="WEB"),
        row("pos", si="WEB2", hint="WEB", label_kind="positive"),
        row("neg", si="WEB3", hint="WEB", review_final="accepted_negative", selected_bucket="b"),
        row("other", si="X1", hint="X", review_final="accepted_negative", selected_bucket="b"),
    ]
    d = decided(rows)
    assert {d[k] for k in ("a1", "a2", "a3")} == {("quarantine", "confirmed")}
    assert d["pos"] == ("quarantine", "group_confirmed")
    assert d["neg"] == ("quarantine", "group_confirmed")  # selection cannot override overlap
    assert d["other"] == ("train", "clean")
    assert validate(rows, 4) == []
    reasons = {r["original_path"]: r["reason"] for r in rows}
    assert "this source image matches" in reasons["a2"]
    assert "another source image of its source group" in reasons["neg"]


def test_plain_match_confirms_but_rotation_only_is_held_for_review():
    rows = [
        row("plain", hint="g1", nearest_val_d="1", nearest_val_ref="dfire_val:/v/1.jpg"),
        row("plain_mate", hint="g1"),
        row(
            "rot", hint="g2", overlap_evidence=ev(("eval", "firesense", "rotation", 0, "/f/1.jpg"))
        ),
        row("rot_mate", hint="g2", review_final="accepted_negative", selected_bucket="b"),
        row("far", hint="g3", nearest_test_d="3", nearest_test_ref="dfire_test:/t/3.jpg"),
        row("pos", hint="g4", label_kind="positive"),
    ]
    d = decided(rows)
    assert d["plain"] == ("quarantine", "confirmed")
    assert d["plain_mate"] == ("quarantine", "group_confirmed")
    assert d["rot"] == ("overlap_review", "uncertain")
    assert d["rot_mate"] == ("overlap_review", "group_uncertain")
    assert d["far"] == ("overlap_review", "uncertain")  # plain distance 3: uncertain
    assert d["pos"] == ("not_selected", "clean")
    assert validate(rows, 4) == []


def test_matches_to_a_hub_reference_are_uncertain_not_confirmed():
    hub = ("eval", "rise", "plain", 1, "/rise/sunset.jpg")
    rows = [row(f"h{i}", hint=f"g{i}", overlap_evidence=ev(hub)) for i in range(5)]
    rows.append(
        row("solo", hint="g9", overlap_evidence=ev(("eval", "rise", "plain", 1, "/rise/x.jpg")))
    )
    merge_groups(rows, 0)
    status, _, hubs = classify_overlap(rows, 4)
    assert hubs == {"/rise/sunset.jpg"}
    assert {status[f"h{i}"] for i in range(5)} == {"uncertain"}
    assert status["solo"] == "confirmed"


def test_two_reviewer_resolution_releases_only_uncertain_matches():
    rot = ev(("test", "dfire_test", "rotation", 2, "/t/1.jpg"))
    sel = dict(review_final="accepted_negative", selected_bucket="b")
    ok = "distinct; reviewers=alice,bob"
    rows = [
        row("rot", hint="g1", overlap_evidence=rot, overlap_resolution=ok, **sel),
        row("rot_mate", hint="g1", **sel),
        row(
            "named", hint="g2", name_match="test:dfire_test:/t/2.jpg", overlap_resolution=ok, **sel
        ),
        row(
            "one_reviewer",
            hint="g3",
            overlap_evidence=rot,
            overlap_resolution="distinct; reviewers=alice,alice",
        ),
        row(
            "dup",
            hint="g4",
            overlap_evidence=rot,
            overlap_resolution="duplicate; reviewers=alice,bob",
        ),
    ]
    d = decided(rows)
    assert d["rot"] == ("train", "resolved_distinct")
    assert d["rot_mate"] == ("train", "clean")
    assert d["named"] == ("quarantine", "confirmed")  # confirmed evidence cannot be resolved
    assert d["one_reviewer"] == ("overlap_review", "uncertain")
    assert d["dup"] == ("quarantine", "confirmed")
    assert validate(rows, 4) == []


# ---------------------------------------------------------------- no bypass
def _decided_rows():
    rows = [
        row(
            "hit",
            hint="g1",
            name_match="val:dfire_val:/v/WEB9.jpg",
            **{"review_final": "accepted_negative"},
        ),
        row("mate", hint="g1", review_final="accepted_negative", selected_bucket="b"),
        row("rot", hint="g2", rotation_test_d="1", rotation_test_ref="dfire_test:/t/1.jpg"),
        row("clean", hint="g3", review_final="accepted_negative", selected_bucket="b"),
    ]
    decided(rows)
    assert validate(rows, 4) == []
    return rows


@pytest.mark.parametrize(
    "edit",
    [
        # promote a quarantined image or its group mate to train
        {"hit": {"decision": "train", "selected_bucket": "b"}},
        {"mate": {"decision": "train"}},
        {"mate": {"decision": "eval_holdout"}},
        # promote an unresolved rotation match
        {"rot": {"decision": "train", "review_final": "accepted_negative", "selected_bucket": "b"}},
        # relabel the status, or drop the evidence summary but keep the name column
        {"mate": {"decision": "train", "overlap_status": "clean"}},
        {"hit": {"overlap_evidence": "", "overlap_status": "clean", "decision": "train"}},
        # hide the name match but leave the rotation evidence
        {"rot": {"overlap_evidence": "", "overlap_status": "clean"}},
        # a resolution with a single reviewer does not count
        {"rot": {"overlap_resolution": "distinct; reviewers=alice", "decision": "train"}},
        # claim a source image is a different one: the group still holds it
        {"mate": {"source_image": "fas:elsewhere", "decision": "train"}},
    ],
)
def test_validate_rejects_edited_manifests(edit):
    rows = _decided_rows()
    by = {r["original_path"]: r for r in rows}
    for path, changes in edit.items():
        by[path].update(changes)
    assert validate(rows, 4)


def test_validate_rejects_manifest_without_overlap_status():
    rows = _decided_rows()
    for r in rows:
        r["overlap_status"] = ""
    assert any("overlap_status" in p for p in validate(rows, 4))


def test_composite_view_refuses_manifest_that_trains_on_an_excluded_image(make_view, tmp_path):
    _, view = make_view()
    imgs = {p.stem: p for s in ("train", "val") for p in (view / s / "images").iterdir()}
    lists = {}
    for k, names in (("train", ["t_smoke", "t_fire", "t_bg"]), ("val", ["v_smoke"])):
        lists[k] = tmp_path / f"{k}.txt"
        lists[k].write_text("".join(f"{imgs[n]}\n" for n in names))
    rows = []
    for i, extra in enumerate(({}, {"name_match": "test:dfire_test:/t/WEB1.jpg"})):
        p = tmp_path / "ext" / f"neg{i}.jpg"
        p.parent.mkdir(exist_ok=True)
        Image.new("RGB", (32, 32), (i * 90, 10, 10)).save(p)
        rows.append(
            row(
                str(p),
                hint="same_video",
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                review_final="accepted_negative",
                review_category="street_lamp",
                selected_bucket="lamps_signs",
                source_group="fas:g0",
                overlap_status="clean",
                decision="train",
                reason="selected",
                **extra,
            )
        )
    m = tmp_path / "manifest.csv"
    with m.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ViewError, match="manifest invalid"):
        build_composite_view(
            view,
            lists,
            tmp_path / "out",
            ["smoke", "fire"],
            extra_manifest=m,
            extra_manifest_sha256=hashlib.sha256(m.read_bytes()).hexdigest(),
            extra_cap=10,
        )


# ---------------------------------------------------------------- manifest CLI
@pytest.fixture
def screened(tmp_path):
    """Records, plain + rotation screens and name lists for a tiny augmented export."""
    imgs = {}
    spec = [  # name, split, category, original stem, group hint
        ("WEB01_jpg.rf.%s" % ("a" * 32), "train", "positive", "WEB01", "WEB"),
        ("WEB02_jpg.rf.%s" % ("b" * 32), "train", "other_only", "WEB02", "WEB"),
        ("WEB02_jpg.rf.%s" % ("c" * 32), "train", "other_only", "WEB02", "WEB"),
        ("Vid1_f3_jpg.rf.%s" % ("d" * 32), "train", "positive", "Vid1_f3", "Vid1_f"),
        ("Vid1_f9_jpg.rf.%s" % ("e" * 32), "train", "empty", "Vid1_f9", "Vid1_f"),
        ("Vid2_f1_jpg.rf.%s" % ("f" * 32), "valid", "other_only", "Vid2_f1", "Vid2_f"),
        ("Vid3_f1_jpg.rf.%s" % ("0" * 32), "train", "other_only", "Vid3_f1", "Vid3_f"),
    ]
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
                "original_stem",
                "group_hint",
                "readable",
            ]
        )
        for i, (name, split, cat, stem, hint) in enumerate(spec):
            p = tmp_path / "img" / f"{name}.jpg"
            p.parent.mkdir(exist_ok=True)
            scene(i).save(p)
            imgs[name] = p
            w.writerow([split, p, 320, 240, cat, 0, int(cat == "positive"), 0, stem, hint, "True"])
    paths = list(imgs.values())
    hit = {  # (path index, reference) -> distance
        "plain": {(3, "firesense"): 1},
        "rotation": {(5, "dfire_test"): 2, (3, "firesense"): 0},
    }
    ov = tmp_path / "ov"
    ov.mkdir()
    with (ov / "query_inventory.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query_set", "path", "sha256", "dhash", "dhash_mirror", "width", "height"])
        for i, p in enumerate(paths):
            h = f"{random.Random(i).getrandbits(64):016x}"
            w.writerow(["fas", p, hashlib.sha256(p.read_bytes()).hexdigest(), h, "", 320, 240])
    refs = ("dfire_val", "dfire_test", "firesense")
    for kind, fname, extra in (
        ("plain", "nearest.csv", ["mirrored", "same_bytes"]),
        ("rotation", "rotation_nearest.csv", ["derot_deg", "mirrored"]),
    ):
        with (ov / fname).open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["query_set", "path", "reference", "distance", "matched_path", *extra])
            for i, p in enumerate(paths):
                for ref in refs:
                    d = hit[kind].get((i, ref), "")
                    w.writerow(["fas", p, ref, d, f"/{ref}/m{i}.jpg" if d != "" else "", "", ""])
    names = {}
    for ref, stems in (("dfire_val", ["WEB01", "WEB77"]), ("dfire_test", ["WEB55"])):
        names[ref] = tmp_path / f"{ref}.txt"
        names[ref].write_text("".join(f"/dfire/images/{s}.jpg\n" for s in stems))
    reg = tmp_path / "sources.yaml"
    reg.write_text(
        yaml.safe_dump(
            {
                "sources": {
                    "fas": {"role": "training_pool", "screens": ["plain", "rotation", "name"]}
                }
            }
        )
    )
    dec = tmp_path / "decisions.csv"
    with dec.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "final", "category", "use", "selected_bucket"])
        for i in (1, 2, 4, 5, 6):  # try to select every negative candidate
            w.writerow([paths[i], "accepted_negative", "street_lamp", "train_pool", "lamps_signs"])
    base = [
        "--records",
        f"fas={rec}",
        "--overlap",
        str(ov),
        "--val-refs",
        "dfire_val",
        "--test-refs",
        "dfire_test",
        "--eval-refs",
        "firesense",
        "--decisions",
        str(dec),
        "--registry",
        str(reg),
        "--cap",
        "1500",
    ]
    names_args = [
        "--name-refs",
        f"dfire_val={names['dfire_val']}",
        "--name-refs",
        f"dfire_test={names['dfire_test']}",
    ]
    return {"base": base, "names": names_args, "ov": ov, "paths": paths, "tmp": tmp_path}


def manifest_rows(out):
    return {
        r["original_path"].rsplit("/", 1)[1]: r for r in csv.DictReader(open(out / "manifest.csv"))
    }


def test_build_manifest_excludes_overlap_by_source_image_and_group(screened):
    out = screened["tmp"] / "man"
    assert build_manifest.main(screened["base"] + screened["names"] + ["--out", str(out)]) == 0
    m = manifest_rows(out)
    by_stem = {}
    for name, r in m.items():
        by_stem.setdefault(name.split("_jpg")[0], []).append(r)
    # WEB01 (positive) is a D-Fire val image by name: the whole WEB family is quarantined,
    # including both augmented copies of the negative candidate WEB02.
    assert {(r["decision"], r["overlap_status"]) for r in by_stem["WEB01"]} == {
        ("quarantine", "confirmed")
    }
    assert {(r["decision"], r["overlap_status"]) for r in by_stem["WEB02"]} == {
        ("quarantine", "group_confirmed")
    }
    assert by_stem["WEB01"][0]["name_match"] == "val:dfire_val:/dfire/images/WEB01.jpg"
    # Vid1_f3 (positive) matches a FIRESENSE frame: its empty sibling frame is quarantined.
    assert by_stem["Vid1_f3"][0]["overlap_status"] == "confirmed"
    assert by_stem["Vid1_f9"][0]["decision"] == "quarantine"
    # Vid2_f1: rotation-only match with D-Fire test is held for review, not confirmed.
    assert (by_stem["Vid2_f1"][0]["decision"], by_stem["Vid2_f1"][0]["overlap_status"]) == (
        "overlap_review",
        "uncertain",
    )
    assert by_stem["Vid3_f1"][0]["decision"] == "train"
    assert all(r["reason"] for r in m.values())
    assert {r["label_kind"] for r in m.values()} == {"positive", "negative"}
    s = json.loads((out / "summary.json").read_text())
    assert s["by_decision"] == {"quarantine": 5, "overlap_review": 1, "train": 1}
    assert s["rotation_screen"] is True
    excl = (out / "exclude_from_mining.txt").read_text().split()
    assert len(excl) == 6 and str(screened["paths"][6]) not in excl
    cases = list(csv.DictReader(open(out / "overlap_cases.csv")))
    assert {(c["source_image"], c["status"], c["method"]) for c in cases} == {
        ("fas:WEB01", "confirmed", "name"),
        ("fas:Vid1_f3", "confirmed", "plain"),
        ("fas:Vid1_f3", "confirmed", "rotation"),
        ("fas:Vid2_f1", "uncertain", "rotation"),
    }


def test_build_manifest_refuses_sources_without_required_screens(screened, capsys):
    tmp = screened["tmp"]
    # no --name-refs
    assert build_manifest.main(screened["base"] + ["--out", str(tmp / "m1")]) == 2
    assert "--name-refs" in capsys.readouterr().err
    # no rotation screen
    (screened["ov"] / "rotation_nearest.csv").rename(tmp / "rot.csv")
    assert (
        build_manifest.main(screened["base"] + screened["names"] + ["--out", str(tmp / "m2")]) == 2
    )
    assert "rotation screen" in capsys.readouterr().err
    # rotation screen that skipped one image
    lines = (tmp / "rot.csv").read_text().splitlines(keepends=True)
    (screened["ov"] / "rotation_nearest.csv").write_text("".join(lines[:1] + lines[4:]))
    assert (
        build_manifest.main(screened["base"] + screened["names"] + ["--out", str(tmp / "m3")]) == 2
    )
    assert "lack it" in capsys.readouterr().err
    assert not any((tmp / f"m{i}").exists() for i in (1, 2, 3))


def test_build_manifest_overlap_resolutions(screened, capsys):
    tmp, paths = screened["tmp"], screened["paths"]
    res = tmp / "resolutions.csv"

    def run(rows, out):
        with res.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["source_image", "verdict", "reviewer_1", "reviewer_2", "note"])
            w.writerows(rows)
        return build_manifest.main(
            screened["base"]
            + screened["names"]
            + ["--overlap-resolutions", str(res), "--out", str(tmp / out)]
        )

    assert run([["fas:Vid2_f1", "distinct", "alice", "bob", "fog vs smoke"]], "ok") == 0
    m = manifest_rows(tmp / "ok")
    r = m[paths[5].name]
    assert (r["decision"], r["overlap_status"]) == ("train", "resolved_distinct")
    assert r["overlap_resolution"] == "distinct; reviewers=alice,bob"
    assert run([["fas:Vid2_f1", "distinct", "alice", "", ""]], "one") == 2
    assert run([["fas:WEB01", "distinct", "alice", "bob", ""]], "confirmed") == 2
    assert "cannot be resolved" in capsys.readouterr().err
    assert run([["fas:nope", "duplicate", "alice", "bob", ""]], "unknown") == 2


# ---------------------------------------------------------------- disputes and precedence
def test_uncertain_image_in_a_confirmed_group_is_group_confirmed():
    rows = [
        row("hit", hint="g1", name_match="test:dfire_test:/t/1.jpg"),
        row("rot", hint="g1", overlap_evidence=ev(("eval", "rise", "rotation", 1, "/r/1.jpg"))),
    ]
    d = decided(rows)
    assert d["rot"] == ("quarantine", "group_confirmed")  # reviewing it could not release it
    assert classify_overlap(rows, 4).own["fas:rot"] == "uncertain"


def test_disputed_plain_confirmation_is_held_not_released():
    prof = ("eval", "professor", "plain", 2, "/p/f1494.jpg")
    sel = dict(review_final="accepted_negative", selected_bucket="b")
    rows = [
        row("disp", hint="g1", overlap_evidence=ev(prof), overlap_dispute="professor:/p/f1494.jpg"),
        row("disp_mate", hint="g1", **sel),
        # a dispute of one reference does not cover another confirming reference
        row(
            "two",
            hint="g2",
            overlap_evidence=ev(prof, ("val", "dfire_val", "plain", 0, "/v/W1.jpg")),
            overlap_dispute="professor:/p/f1494.jpg",
        ),
        # name evidence cannot be disputed away
        row(
            "named",
            hint="g3",
            name_match="val:dfire_val:/v/W2.jpg",
            overlap_dispute="dfire_val:/v/W2.jpg",
        ),
    ]
    d = decided(rows)
    assert d["disp"] == ("overlap_review", "disputed")
    assert d["disp_mate"] == ("overlap_review", "group_uncertain")
    assert d["two"] == ("quarantine", "confirmed")
    assert d["named"] == ("quarantine", "confirmed")
    assert validate(rows, 4) == []
    # after a two-reviewer "distinct" the disputed image and its group are usable
    rows[0]["overlap_resolution"] = rows[1]["overlap_resolution"] = "distinct; reviewers=a,b"
    rows[0].update(review_final="accepted_negative", selected_bucket="b")
    d = decided(rows)
    assert d["disp"] == ("train", "resolved_distinct") and d["disp_mate"][0] == "train"
    # removing the dispute column again makes the train decision invalid
    rows[0]["overlap_dispute"] = ""
    assert validate(rows, 4)


def _disputes(tmp, items):
    p = tmp / "disputes.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_image", "reference", "matched_path", "earlier_verdict", "note"])
        w.writerows(items)
    return p


def test_build_manifest_disputes(screened, capsys):
    tmp, paths = screened["tmp"], screened["paths"]
    args = screened["base"] + screened["names"]
    # Vid1_f3 is confirmed by a plain FIRESENSE match (index 3, matched /firesense/m3.jpg)
    ok = _disputes(
        tmp, [["fas:Vid1_f3", "firesense", "/firesense/m3.jpg", "false (bright blob)", ""]]
    )
    assert build_manifest.main(args + ["--disputes", str(ok), "--out", str(tmp / "d1")]) == 0
    m = manifest_rows(tmp / "d1")
    assert (m[paths[3].name]["decision"], m[paths[3].name]["overlap_status"]) == (
        "overlap_review",
        "disputed",
    )
    assert m[paths[4].name]["decision"] == "overlap_review"  # group mate held, not released
    assert json.loads((tmp / "d1" / "summary.json").read_text())["overlap_disputes"] == 1
    # name evidence, unknown evidence and a missing earlier verdict are refused
    for i, bad in enumerate(
        [
            ["fas:WEB01", "dfire_val", "/dfire/images/WEB01.jpg", "false", ""],
            ["fas:Vid1_f3", "firesense", "/firesense/other.jpg", "false", ""],
            ["fas:Vid1_f3", "firesense", "/firesense/m3.jpg", "", ""],
        ]
    ):
        assert (
            build_manifest.main(
                args + ["--disputes", str(_disputes(tmp, [bad])), "--out", str(tmp / f"x{i}")]
            )
            == 2
        )
    assert "no plain-dHash evidence" in capsys.readouterr().err


# ---------------------------------------------------------------- overlap review package
def _fill(path, verdicts):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["verdict"] = verdicts.get(r["review_id"], "")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_overlap_review_package_and_merge_round_trip(screened, capsys):
    tmp = screened["tmp"]
    man = tmp / "man"
    args = screened["base"] + screened["names"]
    assert build_manifest.main(args + ["--out", str(man)]) == 0
    pkg = tmp / "pkg"
    assert (
        overlap_review.main(
            ["package", "--manifest", str(man), "--reviewers", "ann", "bo", "--out", str(pkg)]
        )
        == 0
    )
    key = list(csv.DictReader(open(pkg / "key.csv")))
    assert [(k["source_image"], k["batch"], k["own_status"]) for k in key] == [
        ("fas:Vid2_f1", "A", "uncertain")
    ]
    assert (pkg / "sheets" / key[0]["sheet"]).exists() and (pkg / "README.md").exists()
    rid = key[0]["review_id"]
    # sheets show only ids, not distances or reference names; templates are blank
    assert {r["verdict"] for r in csv.DictReader(open(pkg / "review_ann.csv"))} == {""}
    # disagreement stays unresolved
    _fill(pkg / "review_ann.csv", {rid: "different"})
    _fill(pkg / "review_bo.csv", {rid: "same_video"})
    rev = ["--review", str(pkg / "review_ann.csv"), str(pkg / "review_bo.csv")]
    assert (
        overlap_review.main(["merge", "--package", str(pkg), *rev, "--out", str(tmp / "m1")]) == 0
    )
    assert list(csv.DictReader(open(tmp / "m1" / "resolutions.csv"))) == []
    assert len(list(csv.DictReader(open(tmp / "m1" / "unresolved.csv")))) == 1
    # agreement on "different" releases the image through build_manifest
    _fill(pkg / "review_bo.csv", {rid: "different"})
    assert (
        overlap_review.main(["merge", "--package", str(pkg), *rev, "--out", str(tmp / "m2")]) == 0
    )
    res = tmp / "m2" / "resolutions.csv"
    assert [r["verdict"] for r in csv.DictReader(open(res))] == ["distinct"]
    out = tmp / "man2"
    assert build_manifest.main(args + ["--overlap-resolutions", str(res), "--out", str(out)]) == 0
    m = manifest_rows(out)
    assert m[screened["paths"][5].name]["decision"] == "train"
    # the same reviewer twice, or an unknown verdict, is refused
    _fill(pkg / "review_bo.csv", {rid: "maybe"})
    assert (
        overlap_review.main(["merge", "--package", str(pkg), *rev, "--out", str(tmp / "m3")]) == 2
    )
    same = ["--review", str(pkg / "review_ann.csv"), str(pkg / "review_ann.csv")]
    assert (
        overlap_review.main(["merge", "--package", str(pkg), *same, "--out", str(tmp / "m4")]) == 2
    )


def test_extra_evidence_only_holds_and_cannot_confirm(screened):
    tmp, paths = screened["tmp"], screened["paths"]
    args = screened["base"] + screened["names"]
    ex = tmp / "extra.csv"

    def write(rows):
        with ex.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "role", "reference", "method", "distance", "matched_path", "note"])
            w.writerows(rows)

    # Vid3_f1 is the only clean, selected image; embedding evidence holds it (and its group)
    write([[paths[6], "eval", "rise", "embedding", 0, "/rise/x.jpg", "cosine 0.97"]])
    assert build_manifest.main(args + ["--extra-evidence", str(ex), "--out", str(tmp / "e1")]) == 0
    r = manifest_rows(tmp / "e1")[paths[6].name]
    assert (r["decision"], r["overlap_status"]) == ("overlap_review", "uncertain")
    assert "embedding" in r["overlap_evidence"]
    # screen methods cannot be injected (they could confirm); unknown images are refused
    write([[paths[6], "test", "dfire_test", "plain", 0, "/t/x.jpg", ""]])
    assert build_manifest.main(args + ["--extra-evidence", str(ex), "--out", str(tmp / "e2")]) == 2
    write([[tmp / "nope.jpg", "eval", "rise", "embedding", 0, "/r.jpg", ""]])
    assert build_manifest.main(args + ["--extra-evidence", str(ex), "--out", str(tmp / "e3")]) == 2
