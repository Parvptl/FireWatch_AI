"""Stage 3 data tooling: overlap screening, source readers, audit and registration."""
# ruff: noqa: E402  (imports follow the Pillow importorskip)

import csv
import json
import random
import stat
import sys
import zipfile

import pytest

pytest.importorskip("PIL", reason="Pillow is not installed (CI installs only .[dev])")
import yaml
from PIL import Image, ImageDraw, ImageOps

from conftest import REPO_ROOT
from firewatch.data.dedup import dhash, hamming, mirror_dhash, nearest_matches
from firewatch.data.sources import (
    SourceError,
    categorize,
    group_hint,
    normalise_class_map,
    original_stem,
    read_source,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import audit_source  # noqa: E402
import check_overlap  # noqa: E402
import register_source  # noqa: E402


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


# ---------------------------------------------------------------- dedup extensions
def test_mirror_hash_detects_flipped_copy():
    im = scene(3)
    flipped = ImageOps.mirror(im)
    assert hamming(dhash(im), dhash(flipped)) > 10  # plain dHash misses the flip
    assert hamming(mirror_dhash(flipped), dhash(im)) <= 2


def test_nearest_matches_equals_brute_force():
    rng = random.Random(1)
    refs = [rng.getrandbits(64) for _ in range(300)]
    queries = [refs[i] ^ (1 << rng.randrange(64)) for i in range(0, 300, 7)]
    queries += [rng.getrandbits(64) for _ in range(40)]
    queries.append((rng.getrandbits(64), refs[5] ^ 0b111))  # match only through alternative
    got = nearest_matches(queries, refs, 6)
    for q, g in zip(queries, got, strict=True):
        alts = q if isinstance(q, tuple) else (q,)
        best = min(
            ((hamming(h, r), j, k) for k, h in enumerate(alts) for j, r in enumerate(refs)),
            default=None,
        )
        assert g == (best if best[0] <= 6 else None)
    assert got[-1][2] == 1


def test_check_overlap_cli(tmp_path):
    ref, qry = tmp_path / "ref", tmp_path / "qry"
    ref.mkdir()
    qry.mkdir()
    for s in range(5):
        scene(s).save(ref / f"r{s}.jpg", quality=95)
    scene(0).save(qry / "same_reencoded.jpg", quality=60)
    ImageOps.mirror(scene(1)).save(qry / "flipped.jpg", quality=90)
    (qry / "exact.jpg").write_bytes((ref / "r2.jpg").read_bytes())
    scene(99).save(qry / "unrelated.jpg")
    out = tmp_path / "out"
    rc = check_overlap.main(
        [
            "--query",
            f"q={qry}",
            "--reference",
            f"refs={ref}",
            "--reference",
            f"only_r4={ref}",
            "--restrict",
            f"only_r4={_list(tmp_path, [ref / 'r4.jpg'])}",
            "--mirror",
            "--max-distance",
            "6",
            "--out",
            str(out),
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    rows = {
        (r["path"].split("/")[-1], r["reference"]): r
        for r in csv.DictReader((out / "nearest.csv").open())
    }
    assert int(rows["same_reencoded.jpg", "refs"]["distance"]) <= 4
    assert rows["flipped.jpg", "refs"]["mirrored"] == "True"
    assert rows["exact.jpg", "refs"]["same_bytes"] == "True"
    assert rows["unrelated.jpg", "refs"]["distance"] == ""
    assert rows["same_reencoded.jpg", "only_r4"]["distance"] == ""  # restricted away
    summary = json.loads((out / "summary.json").read_text())
    assert summary["per_reference"]["only_r4"]["reference_images"] == 1
    assert (
        check_overlap.main(["--query", f"q={qry}", "--reference", f"r={ref}", "--out", str(out)])
        == 2
    )  # never overwrites


def _list(tmp_path, paths):
    p = tmp_path / f"list{len(list(tmp_path.glob('list*')))}.txt"
    p.write_text("".join(f"{x}\n" for x in paths))
    return p


def test_check_overlap_refuses_output_in_repo(tmp_path):
    (tmp_path / "q").mkdir()
    assert (
        check_overlap.main(
            [
                "--query",
                f"q={tmp_path / 'q'}",
                "--reference",
                f"r={tmp_path / 'q'}",
                "--out",
                str(REPO_ROOT / "x"),
            ]
        )
        == 2
    )


# ---------------------------------------------------------------- source readers
def make_yolo_export(root, items, names=("fire", "other", "smoke")):
    for split, files in items.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i, (stem, label) in enumerate(files.items()):
            scene(i + hash(split) % 50).save(root / split / "images" / f"{stem}.jpg")
            if label is not None:
                (root / split / "labels" / f"{stem}.txt").write_text(label)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": list(names), "nc": len(names)}))


FAS = {
    "train": {
        "vid12_frame_0001_jpg.rf.0123456789abcdef0123": "0 0.5 0.5 0.2 0.2\n",
        "vid12_frame_0002_jpg.rf.abcdef0123456789abcd": "1 0.5 0.5 0.2 0.2\n",
        "night_lights_07_jpg.rf.ffffffffffffffffffff": "1 0.2 0.2 0.1 0.1\n1 0.6 0.6 0.1 0.1\n",
        "empty_scene": "",
        "nolabel": None,
    },
    "valid": {"mixed": "1 0.3 0.3 0.1 0.1\n2 0.6 0.6 0.3 0.3\n"},
}


def test_yolo_reader_maps_names_and_categories(tmp_path):
    make_yolo_export(tmp_path, FAS)
    cmap = normalise_class_map({"fire": 1, "smoke": 0, "other": "drop"})
    recs = {r.image.stem: r for r in read_source(tmp_path, "fas")}
    cats = {k: categorize(r, cmap) for k, r in recs.items()}
    assert cats["vid12_frame_0001_jpg.rf.0123456789abcdef0123"] == "positive"
    assert cats["night_lights_07_jpg.rf.ffffffffffffffffffff"] == "other_only"
    assert cats["empty_scene"] == "empty" and cats["nolabel"] == "unlabelled"
    assert cats["mixed"] == "positive" and recs["mixed"].split == "val"
    r = recs["vid12_frame_0002_jpg.rf.abcdef0123456789abcd"]
    assert r.original_stem == "vid12_frame_0002" and r.group_hint == "vid12"


def test_unmapped_class_is_an_error(tmp_path):
    make_yolo_export(tmp_path, FAS)
    cmap = normalise_class_map({"fire": 1, "smoke": 0})
    with pytest.raises(SourceError, match="not in the class map"):
        for r in read_source(tmp_path, "fas"):
            categorize(r, cmap)
    with pytest.raises(SourceError):
        normalise_class_map({"fire": "fire"})


def test_voc_and_coco_readers(tmp_path):
    voc = tmp_path / "voc"
    voc.mkdir()
    scene(1, (200, 100)).save(voc / "a.jpg")
    (voc / "a.xml").write_text(
        "<annotation><size><width>200</width><height>100</height></size><object><name>flame"
        "</name><bndbox><xmin>50</xmin><ymin>25</ymin><xmax>150</xmax><ymax>75</ymax></bndbox>"
        "</object></annotation>"
    )
    r = next(read_source(voc, "lfdn", "voc"))
    assert r.boxes == [("flame", 0.5, 0.5, 0.5, 0.5)]
    coco = tmp_path / "coco"
    (coco / "img").mkdir(parents=True)
    scene(2, (100, 100)).save(coco / "img" / "b.jpg")
    scene(3, (100, 100)).save(coco / "img" / "c.jpg")
    (coco / "ann.json").write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "b.jpg", "width": 100, "height": 100}],
                "annotations": [{"image_id": 1, "category_id": 7, "bbox": [10, 20, 30, 40]}],
                "categories": [{"id": 7, "name": "smoke"}],
            }
        )
    )
    recs = {x.image.name: x for x in read_source(coco, "x")}
    assert recs["b.jpg"].boxes == [("smoke", 0.25, 0.4, 0.3, 0.4)]
    assert not recs["c.jpg"].labelled


def test_group_hint_and_original_stem():
    assert original_stem("abc_png.rf.0123456789abcdef0123") == "abc"
    assert original_stem("plain") == "plain"
    assert group_hint("fire_video12_frame_0034") == "fire_video12"
    assert group_hint("1234") == "1234"


# ---------------------------------------------------------------- audit CLI
def test_audit_source_cli(tmp_path):
    root = tmp_path / "fas"
    make_yolo_export(root, FAS)
    reg = tmp_path / "sources.yaml"
    reg.write_text(
        yaml.safe_dump(
            {
                "sources": {
                    "fas": {
                        "root": str(root),
                        "format": "yolo",
                        "role": "training_pool",
                        "class_map": {"fire": 1, "smoke": 0, "other": "drop"},
                    }
                }
            }
        )
    )
    out = tmp_path / "audit"
    assert (
        audit_source.main(
            ["--source", "fas", "--registry", str(reg), "--out", str(out), "--sheet-size", "4"]
        )
        == 0
    )
    rep = json.loads((out / "report.json").read_text())
    assert rep["images"] == 6
    # names are [fire, other, smoke]: id 1 is "other"
    assert rep["by_category"] == {"positive": 2, "other_only": 2, "empty": 1, "unlabelled": 1}
    assert rep["boxes"] == {"smoke": 1, "fire": 1, "dropped": 4}
    rows = list(csv.DictReader((out / "records.csv").open()))
    assert {r["category"] for r in rows} == {"positive", "other_only", "empty", "unlabelled"}
    assert any(p.name.startswith("fas_other_only") for p in (out / "sheets").iterdir())
    assert (
        audit_source.main(
            ["--source", "nope", "--registry", str(reg), "--out", str(tmp_path / "o2")]
        )
        == 2
    )


def test_registry_sources_have_required_fields():
    reg = yaml.safe_load((REPO_ROOT / "configs" / "sources.yaml").read_text())["sources"]
    for name, s in reg.items():
        assert s["role"] in ("training_pool", "evaluation", "diagnostic"), name
        assert s["tier"] in ("A", "B", "C") and s["citation"] and s["url"], name
        normalise_class_map(s.get("class_map") or {})
    for name in ("firesmokedataset_v3", "firesmokenewdataset_v2"):
        s = reg[name]
        assert s["class_map"]["other"] == "drop"
        assert s["tier"] == "C" and s["role"] == "training_pool"
        assert {"rotation", "name"} <= set(s["screens"])
        assert s["licence"]["declared"].startswith("CC BY 4.0") and s["licence"]["caveat"]
        assert s["licence"]["redistribute"] is False
        assert s["internal_splits_as_benchmark"] is False


# ---------------------------------------------------------------- registration
def _zip(path, files):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)


REG_ARGS = [
    "--url",
    "https://example.org/x",
    "--method",
    "cluster",
    "--licence",
    "CC0",
    "--tier",
    "A",
    "--citation",
    "Someone 2020",
]


def test_register_source_extracts_hashes_and_locks(tmp_path):
    arc = tmp_path / "dl" / "data.zip"
    arc.parent.mkdir()
    _zip(arc, {"a/x.txt": "hello", "b.txt": "world"})
    md5 = register_source.file_hash(arc, "md5")
    rc = register_source.main(
        [
            "--source",
            "demo",
            "--archive",
            str(arc),
            "--root",
            str(tmp_path / "ext"),
            "--expected-md5",
            f"data.zip={md5}",
            *REG_ARGS,
        ]
    )
    assert rc == 0
    base = tmp_path / "ext" / "demo"
    rec = json.loads((base / "SOURCE.json").read_text())
    assert rec["files_hashed"] == 2 and rec["archives"][0]["md5_verified_against_expected"]
    assert (base / "raw" / "data" / "a" / "x.txt").read_text() == "hello"
    assert not (base / "raw" / "data" / "b.txt").stat().st_mode & stat.S_IWUSR
    assert len((base / "integrity.tsv").read_text().splitlines()) == 3
    assert (
        register_source.main(
            ["--source", "demo", "--archive", str(arc), "--root", str(tmp_path / "ext"), *REG_ARGS]
        )
        == 2
    )  # already registered
    for p in sorted((base / "raw").rglob("*"), reverse=True):  # let pytest clean up
        p.chmod(0o755)
    (base / "raw").chmod(0o755)


def test_register_source_rejects_bad_hash_and_zip_slip(tmp_path):
    arc = tmp_path / "data.zip"
    _zip(arc, {"ok.txt": "x"})
    assert (
        register_source.main(
            [
                "--source",
                "s1",
                "--archive",
                str(arc),
                "--root",
                str(tmp_path / "e1"),
                "--expected-md5",
                "data.zip=00",
                *REG_ARGS,
            ]
        )
        == 2
    )
    evil = tmp_path / "evil.zip"
    _zip(evil, {"../escape.txt": "x"})
    assert (
        register_source.main(
            ["--source", "s2", "--archive", str(evil), "--root", str(tmp_path / "e2"), *REG_ARGS]
        )
        == 1
    )
    assert not (tmp_path / "e2" / "escape.txt").exists()
    assert not (tmp_path / "escape.txt").exists()
