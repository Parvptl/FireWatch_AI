"""Exact and near-duplicate detection for image collections (read-only).

Two signals per image:

- ``sha256`` of the file bytes: identical files (exact duplicates);
- ``dhash``: a 64-bit difference hash of the image content. The image is converted to
  greyscale and resized to 9x8; each bit records whether a pixel is brighter than its
  right-hand neighbour. Re-encoding, mild resizing and small brightness changes keep
  the hash within a few bits; different scenes differ in about half of the 64 bits.

Near-duplicate pairs are those with Hamming distance <= ``max_distance``. The search
splits the 64 bits into ``max_distance + 1`` bands: by the pigeonhole principle any
pair within that distance agrees exactly on at least one band, so bucketing on bands
finds every such pair without comparing all n^2 combinations.

A dHash match means "visually very similar", not "same object instance". Matches are
reported for review; nothing here deletes or moves files. dHash is a *screening* signal:
a large distance does not prove two images are independent (crops, recolouring and
different frames of one video can all hash far apart), so source/video grouping and
manual review of nearest pairs remain necessary.

``nearest_matches`` answers the cross-dataset question "how close is each query image to
anything in a reference set?" without an all-pairs search; with ``mirror_dhash`` it also
catches horizontally flipped copies (a common augmentation in exported datasets).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

HASH_BITS = 64


@dataclass(frozen=True)
class ImageRecord:
    collection: str  # e.g. "dfire" or "fireandsmoke"
    split: str  # e.g. "train", "val", "test" or "" if unsplit
    path: str
    sha256: str
    dhash: int  # 64-bit unsigned integer
    width: int
    height: int
    size_bytes: int


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def dhash(image: Image.Image) -> int:
    """64-bit difference hash; EXIF orientation is applied first."""
    grey = ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = grey.tobytes()  # one byte per pixel (mode L), row-major
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | (px[row * 9 + col] > px[row * 9 + col + 1])
    return value


def mirror_dhash(image: Image.Image) -> int:
    """dHash of the horizontally mirrored image (detects flipped copies)."""
    return dhash(ImageOps.mirror(ImageOps.exif_transpose(image)))


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def hash_image(path: str | Path, collection: str, split: str = "") -> ImageRecord:
    """Hash one image file; raises OSError/PIL errors for unreadable files."""
    path = Path(path)
    with Image.open(path) as im:
        w, h = im.size
        dh = dhash(im)
    return ImageRecord(
        collection, split, str(path), sha256_file(path), dh, w, h, path.stat().st_size
    )


def exact_groups(records: list[ImageRecord]) -> list[list[ImageRecord]]:
    """Groups (size >= 2) of records with identical file bytes."""
    by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        by_sha[r.sha256].append(r)
    return [g for g in by_sha.values() if len(g) > 1]


def _bands(max_distance: int) -> list[tuple[int, int]]:
    """Split HASH_BITS into max_distance + 1 contiguous (shift, width) bands."""
    n = max_distance + 1
    if not 1 <= n <= HASH_BITS:
        raise ValueError(f"max_distance must be in [0, {HASH_BITS - 1}], got {max_distance}")
    widths = [HASH_BITS // n + (1 if i < HASH_BITS % n else 0) for i in range(n)]
    bands, shift = [], 0
    for w in widths:
        bands.append((shift, w))
        shift += w
    return bands


def near_duplicate_pairs(
    records: list[ImageRecord], max_distance: int
) -> list[tuple[int, int, int]]:
    """All index pairs (i, j, distance) with i < j and dHash distance <= max_distance.

    Pairs of byte-identical files are included (distance 0); callers can separate them
    using ``sha256``.
    """
    candidates: set[tuple[int, int]] = set()
    for shift, width in _bands(max_distance):
        mask = (1 << width) - 1
        buckets: dict[int, list[int]] = defaultdict(list)
        for i, r in enumerate(records):
            buckets[(r.dhash >> shift) & mask].append(i)
        for idx in buckets.values():
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    candidates.add((idx[a], idx[b]))
    pairs = []
    for i, j in candidates:
        d = hamming(records[i].dhash, records[j].dhash)
        if d <= max_distance:
            pairs.append((i, j, d))
    return sorted(pairs)


def nearest_matches(
    queries: list[int | tuple[int, ...]], references: list[int], max_distance: int
) -> list[tuple[int, int, int] | None]:
    """For each query, the closest reference within ``max_distance``.

    A query is a dHash or a tuple of alternative hashes (for example the image and its
    mirror); the smallest distance over the alternatives counts. Returns, per query,
    ``(distance, reference_index, alternative_index)`` or ``None`` when nothing is within
    ``max_distance``. Ties go to the lowest reference index (deterministic).
    """
    bands = _bands(max_distance)
    tables: list[dict[int, list[int]]] = []
    for shift, width in bands:
        mask = (1 << width) - 1
        table: dict[int, list[int]] = defaultdict(list)
        for j, h in enumerate(references):
            table[(h >> shift) & mask].append(j)
        tables.append(table)
    out: list[tuple[int, int, int] | None] = []
    for q in queries:
        alts = q if isinstance(q, tuple) else (q,)
        best: tuple[int, int, int] | None = None
        for k, h in enumerate(alts):
            seen: set[int] = set()
            for (shift, width), table in zip(bands, tables, strict=True):
                for j in table.get((h >> shift) & ((1 << width) - 1), ()):
                    if j in seen:
                        continue
                    seen.add(j)
                    d = hamming(h, references[j])
                    if d <= max_distance and (best is None or (d, j, k) < best):
                        best = (d, j, k)
        out.append(best)
    return out


def pair_scope(a: ImageRecord, b: ImageRecord) -> str:
    """Where a pair sits: within one split, across splits, or across collections."""
    if a.collection != b.collection:
        return "cross_collection"
    if a.split == b.split:
        return "within_split"
    return "cross_split:" + "|".join(sorted((a.split, b.split)))


def connected_groups(n: int, pairs: list[tuple[int, int, int]]) -> list[list[int]]:
    """Connected components (size >= 2) of the near-duplicate graph (union-find)."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [sorted(g) for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------- rotation-aware screen
# Roboflow train exports hold copies that are stretched to a square, flipped and rotated
# (FireAndSmoke: uniform in [-20, 20] degrees). Plain dHash finds only about 10 % of true
# pairs at 10 degrees. The rotation-aware screen hashes the centre 70 % of a 96 px square
# resize (cutting off the black rotation corners); each query is also de-rotated on a 1-degree
# grid, with and without a mirror, and the closest alternative counts. Calibration (Stage 3
# intake, 300 D-Fire images with a random +-20 degree rotation): 99 % of true pairs within
# distance 6, 0 of 300 unrelated pairs. Augmented copies of 2,427 name-confirmed D-Fire images
# in FireAndSmoke v3 were found at distance <= 2 (97 %) and <= 4 (100 %); plain dHash found
# 39 % at <= 2. Like dHash it is a screening signal: precision is low for bright blobs,
# sunsets and fog, so rotation-only matches need review.
ROTATION_SIDE = 96
ROTATION_CROP = 0.15
ROTATION_MAX_DEG = 20


def _rotation_centre(image: Image.Image) -> Image.Image:
    c = int(ROTATION_SIDE * ROTATION_CROP)
    return image.crop((c, c, ROTATION_SIDE - c, ROTATION_SIDE - c))


def rotation_reference_hash(image: Image.Image) -> int:
    """Centre-crop dHash of a reference image (no de-rotation)."""
    return dhash(_rotation_centre(image.convert("RGB").resize((ROTATION_SIDE, ROTATION_SIDE))))


def rotation_query_hashes(image: Image.Image, max_deg: int = ROTATION_MAX_DEG) -> tuple[int, ...]:
    """Centre-crop dHashes of the image de-rotated by -max_deg..max_deg, then of its mirror.

    Alternative ``k`` decodes with ``rotation_alternative``.
    """
    small = image.convert("RGB").resize((ROTATION_SIDE, ROTATION_SIDE))
    out = []
    for src in (small, ImageOps.mirror(small)):
        for angle in range(-max_deg, max_deg + 1):
            r = src.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
            out.append(dhash(_rotation_centre(r)))
    return tuple(out)


def rotation_alternative(k: int, max_deg: int = ROTATION_MAX_DEG) -> tuple[int, bool]:
    """(de-rotation angle in degrees, mirrored) of alternative ``k`` of rotation_query_hashes."""
    n = 2 * max_deg + 1
    return (k % n) - max_deg, k >= n
