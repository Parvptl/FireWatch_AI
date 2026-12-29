import argparse
import json
import random
import shutil
import sys

import pytest
from PIL import Image, ImageDraw

from conftest import REPO_ROOT
from firewatch.data.dedup import (
    ImageRecord,
    connected_groups,
    dhash,
    hamming,
    hash_image,
    near_duplicate_pairs,
    pair_scope,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import audit_duplicates  # noqa: E402


def scene(seed: int, size=(320, 240)) -> Image.Image:
    """A random scene of coloured rectangles; different seeds give unrelated images."""
    rng = random.Random(seed)
    im = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    d = ImageDraw.Draw(im)
    for _ in range(12):
        x0, y0 = rng.randrange(size[0]), rng.randrange(size[1])
        x1, y1 = x0 + rng.randrange(20, 160), y0 + rng.randrange(20, 120)
        d.rectangle([x0, y0, x1, y1], fill=tuple(rng.randrange(256) for _ in range(3)))
    return im


def rec(dh: int, collection="c", split="train", i=0) -> ImageRecord:
    return ImageRecord(collection, split, f"/x/{i}.jpg", f"sha{i}", dh, 1, 1, 1)


def test_dhash_stable_under_reencode_and_resize(tmp_path):
    im = scene(1)
    im.save(tmp_path / "a.jpg", quality=95)
    im.resize((160, 120)).save(tmp_path / "b.jpg", quality=60)
    a, b = hash_image(tmp_path / "a.jpg", "c"), hash_image(tmp_path / "b.jpg", "c")
    assert a.sha256 != b.sha256
    assert hamming(a.dhash, b.dhash) <= 4
    assert (a.width, a.height, b.width, b.height) == (320, 240, 160, 120)


def test_dhash_separates_unrelated_scenes():
    hashes = [dhash(scene(s)) for s in range(20)]
    distances = [hamming(a, b) for i, a in enumerate(hashes) for b in hashes[i + 1 :]]
    assert min(distances) > 10


def test_band_search_matches_brute_force():
    rng = random.Random(0)
    base = [rng.getrandbits(64) for _ in range(150)]
    hashes = base + [h ^ (1 << rng.randrange(64)) ^ (1 << rng.randrange(64)) for h in base[:60]]
    records = [rec(h, i=i) for i, h in enumerate(hashes)]
    for k in (0, 3, 6):
        brute = sorted(
            (i, j, hamming(hashes[i], hashes[j]))
            for i in range(len(hashes))
            for j in range(i + 1, len(hashes))
            if hamming(hashes[i], hashes[j]) <= k
        )
        assert near_duplicate_pairs(records, k) == brute


def test_bad_max_distance():
    with pytest.raises(ValueError):
        near_duplicate_pairs([], 64)


def test_scope_and_groups():
    a, b, c = rec(0, split="train"), rec(0, split="val", i=1), rec(0, "other", "train", 2)
    assert pair_scope(a, a) == "within_split"
    assert pair_scope(a, b) == "cross_split:train|val"
    assert pair_scope(a, c) == "cross_collection"
    assert connected_groups(5, [(0, 1, 0), (1, 2, 3), (3, 4, 1)]) == [[0, 1, 2], [3, 4]]


def test_cli_reports_cross_split_duplicates(tmp_path):
    src = tmp_path / "data"
    for split in ("train", "val"):
        (src / split).mkdir(parents=True)
    scene(1).save(src / "train" / "t1.jpg", quality=95)
    scene(2).save(src / "train" / "t2.jpg", quality=95)
    shutil.copy(src / "train" / "t1.jpg", src / "val" / "v_exact.jpg")
    scene(2).resize((200, 150)).save(src / "val" / "v_near.jpg", quality=70)
    scene(3).save(src / "val" / "v_new.jpg", quality=95)
    (src / "val" / "broken.jpg").write_bytes(b"not an image")
    before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}

    out = tmp_path / "audit"
    rc = audit_duplicates.main(
        [
            "--images",
            f"d:train={src / 'train'}",
            "--images",
            f"d:val={src / 'val'}",
            "--out",
            str(out),
            "--max-distance",
            "6",
            "--workers",
            "1",
            "--review-pairs",
            "2",
        ]
    )
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["images_hashed"] == 5 and summary["unreadable"] == 1
    assert summary["exact_duplicate_pairs"] == 1
    cov = summary["coverage"]["d:val -> d:train"]["share_with_match_at_or_below"]
    assert cov["0"] == pytest.approx(1 / 3, abs=1e-3) and cov["6"] == pytest.approx(2 / 3, abs=1e-3)
    assert (out / "inventory.csv").read_text().count("\n") == 6
    assert list((out / "review").glob("review_distance_*.png"))
    assert {p: p.read_bytes() for p in src.rglob("*") if p.is_file()} == before  # read-only


def test_cli_refuses_existing_or_repo_output(tmp_path):
    (tmp_path / "imgs").mkdir()
    scene(1).save(tmp_path / "imgs" / "a.jpg")
    args = ["--images", f"d:train={tmp_path / 'imgs'}", "--workers", "1"]
    (tmp_path / "exists").mkdir()
    assert audit_duplicates.main([*args, "--out", str(tmp_path / "exists")]) == 2
    assert audit_duplicates.main([*args, "--out", str(REPO_ROOT / "dedup_out")]) == 2
    assert not (REPO_ROOT / "dedup_out").exists()


def test_source_argument_format():
    with pytest.raises(argparse.ArgumentTypeError):
        audit_duplicates.parse_source("no-equals-sign")
    assert audit_duplicates.parse_source("d:val=/tmp")[:2] == ("d", "val")
