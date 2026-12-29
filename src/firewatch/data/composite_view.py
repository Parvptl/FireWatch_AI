"""Composite training view: D-Fire splits from image lists + train-only external images.

Builds a new view directory (format 2) without touching any source::

    <out>/data.yaml            train + val (val = the model-selection split, e.g. C1 v2 calib)
    <out>/data_<split>.yaml    one YAML per extra evaluation split (e.g. val_eval), with that
                               split as ``val`` so scripts/evaluate.py can score it
    <out>/firewatch_view.json  format 2 manifest: base view, lists (+SHA-256), external
                               manifest (+SHA-256), per-split counts and name digests
    <out>/<split>/images/*     per-file links to the original image files
    <out>/<split>/labels/*.txt labels copied from the base view (already sanitised)

Rules enforced here (the builder refuses to build otherwise):

- every list entry is an image of the base FireWatch view with its sanitised label; no
  image appears in two splits; file stems are unique across the whole view;
- external images come only from a provenance manifest (firewatch.data.provenance) whose
  SHA-256 matches, only rows with ``decision == train`` are used, they go to ``train`` only,
  the manifest validates, and each file still has the recorded SHA-256;
- external file names are ``<dataset>__<original name>`` (so they are recognisable and
  can never collide with D-Fire stems); negatives get an empty label file;
- the number of external images is <= ``extra_cap`` and the background share of train is
  <= ``max_background_share``.

There is deliberately no ``test`` split: composite views cannot be used to evaluate the
locked test set.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

from firewatch import __version__
from firewatch.data.provenance import approval_basis
from firewatch.data.provenance import validate as validate_manifest
from firewatch.data.yolo import LabelParseError, parse_label_line
from firewatch.data.yolo_view import (
    DATA_YAML_NAME,
    MANIFEST_NAME,
    ViewError,
    load_view_manifest,
)
from firewatch.utils.paths import is_within

FORMAT = 2
EXTERNAL_SEP = "__"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _names_digest(names) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def _label_for(image: Path) -> Path:
    parts = list(image.parts)
    if "images" not in parts:
        raise ViewError(f"{image}: list entry is not inside an images/ directory")
    i = len(parts) - 1 - parts[::-1].index("images")
    return Path(*parts[:i], "labels", *parts[i + 1 : -1], image.stem + ".txt")


def check_sanitised(text: str, num_classes: int, source: Path, tol: float = 1e-6) -> list[str]:
    """Validate a base-view label (already sanitised) and return its lines verbatim.

    Re-running the sanitiser is not idempotent at the 8-decimal precision the view writes
    clipped boxes with, so labels are checked (parseable, known class, corners inside
    [0, 1] within ``tol``, positive size) instead of being rewritten.
    """
    lines = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            box = parse_label_line(line)
        except LabelParseError as exc:
            raise ViewError(f"{source}:{lineno}: {exc}") from exc
        x1, x2 = box.x_center - box.width / 2, box.x_center + box.width / 2
        y1, y2 = box.y_center - box.height / 2, box.y_center + box.height / 2
        if (
            box.class_id >= num_classes
            or box.width <= 0
            or box.height <= 0
            or min(x1, y1) < -tol
            or max(x2, y2) > 1 + tol
        ):
            raise ViewError(f"{source}:{lineno}: base-view label is not sanitised: {line!r}")
        lines.append(line)
    return lines


def read_list(path: Path) -> list[Path]:
    return [Path(x.strip()) for x in Path(path).read_text().splitlines() if x.strip()]


def build_composite_view(
    base_view: str | Path,
    split_lists: dict[str, str | Path],
    out_dir: str | Path,
    class_names: list[str],
    train_split: str = "train",
    val_split: str = "val",
    extra_manifest: str | Path | None = None,
    extra_manifest_sha256: str | None = None,
    extra_cap: int = 0,
    max_background_share: float = 0.5,
    protected_distance: int = 4,
    allow_machine_policy_negatives: bool = False,
) -> dict:
    base_view = Path(base_view).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().absolute()
    base_manifest = load_view_manifest(base_view)
    if base_manifest.get("class_names") != list(class_names):
        raise ViewError(f"base view classes {base_manifest.get('class_names')} != {class_names}")
    if train_split not in split_lists or val_split not in split_lists:
        raise ViewError(f"split_lists needs '{train_split}' and '{val_split}'")
    if "test" in split_lists:
        raise ViewError("composite views have no test split (the test set is locked)")
    if out_dir.exists():
        raise ViewError(f"{out_dir} already exists; composite views are never overwritten")
    if is_within(out_dir, base_view):
        raise ViewError("output must not be inside the base view")

    plan: dict[str, list[tuple[Path, Path, str]]] = {}  # split -> (image source, link name, label)
    seen_paths, seen_stems = {}, {}
    lists_meta = {}
    for split, lst in split_lists.items():
        lst = Path(lst).expanduser()
        entries = read_list(lst)
        lists_meta[split] = {"path": str(lst), "sha256": _sha256(lst), "entries": len(entries)}
        items = []
        for img in entries:
            if not is_within(img, base_view) and not str(img).startswith(str(base_view)):
                raise ViewError(f"{lst}: {img} is not inside the base view {base_view}")
            key = os.path.realpath(img)
            if key in seen_paths:
                raise ViewError(f"{img} is listed in both {seen_paths[key]} and {split}")
            seen_paths[key] = split
            if img.stem in seen_stems:
                raise ViewError(f"duplicate stem {img.stem} ({seen_stems[img.stem]}, {split})")
            seen_stems[img.stem] = split
            label = _label_for(img)
            if not img.exists() or not label.is_file():
                raise ViewError(f"missing image or label for {img}")
            text = label.read_text(encoding="utf-8")
            lines = check_sanitised(text, len(class_names), label)
            items.append((Path(key), Path(img.name), "".join(f"{ln}\n" for ln in lines)))
        plan[split] = items

    extras_meta = None
    if extra_manifest:
        mpath = Path(extra_manifest).expanduser()
        digest = _sha256(mpath)
        if extra_manifest_sha256 and digest != extra_manifest_sha256:
            raise ViewError(f"{mpath}: SHA-256 {digest} != expected {extra_manifest_sha256}")
        with mpath.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        problems = validate_manifest(rows, protected_distance, extra_cap)
        if problems:
            raise ViewError(f"{mpath}: manifest invalid: {problems[:5]}")
        train_rows = [r for r in rows if r["decision"] == "train"]
        if len(train_rows) > extra_cap:
            raise ViewError(f"{len(train_rows)} external images exceed extra_cap {extra_cap}")
        for r in train_rows:
            src = Path(r["original_path"])
            if r["label_kind"] != "negative":
                raise ViewError(f"{src}: only reviewed negatives are supported (positives: E2)")
            if approval_basis(r) != "human" and not allow_machine_policy_negatives:
                raise ViewError(
                    f"{src}: {approval_basis(r)} negative (no human review); the config must "
                    "set allow_machine_policy_negatives: true to use it"
                )
            if not src.is_file() or _sha256(src) != r["sha256"]:
                raise ViewError(f"{src}: missing or changed since the manifest was built")
            name = f"{r['dataset']}{EXTERNAL_SEP}{src.name}"
            stem = Path(name).stem
            if stem in seen_stems:
                raise ViewError(f"external name collision: {name}")
            seen_stems[stem] = train_split
            plan[train_split].append((src.resolve(), Path(name), ""))
        extras_meta = {
            "manifest": str(mpath),
            "manifest_sha256": digest,
            "train_images": len(train_rows),
            "by_dataset": dict(Counter(r["dataset"] for r in train_rows)),
            "by_category": dict(Counter(r["review_category"] for r in train_rows)),
            "by_selected_bucket": dict(Counter(r["selected_bucket"] for r in train_rows)),
            "by_approval_basis": dict(Counter(approval_basis(r) for r in train_rows)),
            "by_negative_status": dict(
                Counter(
                    "verified" if approval_basis(r) == "human" else approval_basis(r)
                    for r in train_rows
                )
            ),
            "machine_policy_negatives_allowed": allow_machine_policy_negatives,
            "cap": extra_cap,
        }

    train = plan[train_split]
    bg = sum(1 for _, _, lab in train if not lab)
    share = bg / len(train) if train else 0.0
    if share > max_background_share + 1e-12:
        raise ViewError(f"train background share {share:.4f} > {max_background_share}")

    staging = out_dir.with_name(f".{out_dir.name}.partial-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        splits_meta = {}
        for split, items in plan.items():
            (staging / split / "images").mkdir(parents=True)
            (staging / split / "labels").mkdir(parents=True)
            boxes = Counter()
            for src, name, label in items:
                (staging / split / "images" / name).symlink_to(src)
                (staging / split / "labels" / f"{name.stem}.txt").write_text(label, "utf-8")
                for ln in label.splitlines():
                    boxes[class_names[int(ln.split()[0])]] += 1
            splits_meta[split] = {
                "images": len(items),
                "background": sum(1 for *_, lab in items if not lab),
                "external": sum(1 for _, n, _ in items if EXTERNAL_SEP in n.name),
                "boxes": dict(boxes),
                "names_sha256": _names_digest(n.name for _, n, _ in items),
            }
        data = {
            "path": str(out_dir),
            "train": f"{train_split}/images",
            "val": f"{val_split}/images",
            "nc": len(class_names),
            "names": dict(enumerate(class_names)),
        }
        (staging / DATA_YAML_NAME).write_text(yaml.safe_dump(data, sort_keys=False), "utf-8")
        for split in plan:
            if split not in (train_split, val_split):
                extra = {**data, "val": f"{split}/images"}
                (staging / f"data_{split}.yaml").write_text(
                    yaml.safe_dump(extra, sort_keys=False), "utf-8"
                )
        manifest = {
            "format_version": FORMAT,
            "kind": "composite",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "firewatch_version": __version__,
            "view_root": str(out_dir),
            "class_names": list(class_names),
            "base_view": str(base_view),
            "base_view_manifest_sha256": _sha256(base_view / MANIFEST_NAME),
            "train_split": train_split,
            "val_split": val_split,
            "split_lists": lists_meta,
            "extra": extras_meta,
            "train_background_share": round(share, 5),
            "max_background_share": max_background_share,
            "protected_distance": protected_distance,
            "splits": splits_meta,
            "policy": {
                "external_images": (
                    "train only, from a validated provenance manifest; approved by two human "
                    "reviewers"
                    + (
                        " or by the machine policy / E3 screen (provisional_machine; no human "
                        "review), see extra.by_negative_status"
                        if allow_machine_policy_negatives
                        else ""
                    )
                ),
                "test_split": "absent by design (locked test set)",
                "labels": "copied verbatim from the sanitised base view; negatives empty",
            },
        }
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def verify_composite_view(root: str | Path, manifest: dict | None = None) -> dict:
    """Re-check a built composite view on disk (used by training preflight)."""
    root = Path(root)
    manifest = manifest or load_view_manifest(root)
    if manifest.get("format_version") != FORMAT:
        raise ViewError(f"{root}: not a composite view")
    if (root / "test").exists():
        raise ViewError(f"{root}: composite views must not contain a test split")
    for split, meta in manifest["splits"].items():
        names = [p.name for p in (root / split / "images").iterdir()]
        if len(names) != meta["images"] or _names_digest(names) != meta["names_sha256"]:
            raise ViewError(f"{root}/{split}: contents differ from the manifest")
        dangling = [n for n in names if not (root / split / "images" / n).exists()]
        if dangling:
            raise ViewError(f"{root}/{split}: {len(dangling)} dangling links, e.g. {dangling[0]}")
        ext = sum(EXTERNAL_SEP in n for n in names)
        if split != manifest["train_split"] and ext:
            raise ViewError(f"{root}/{split}: {ext} external images outside train")
    for meta in manifest["split_lists"].values():
        if Path(meta["path"]).is_file() and _sha256(Path(meta["path"])) != meta["sha256"]:
            raise ViewError(f"split list {meta['path']} changed since the view was built")
    return manifest
