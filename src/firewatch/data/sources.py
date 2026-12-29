"""Readers and class mapping for external fire/smoke datasets (read-only).

Every source is reduced to the same per-image record so that auditing, mining, the
provenance manifest and the composite view do not depend on the published format:

    SourceImage(source, split, image, label, boxes=[(class_name, xc, yc, w, h), ...])

Supported layouts (detected automatically, or forced with ``fmt``):

- ``yolo``: ``<split>/images/*`` + ``<split>/labels/*.txt`` (Roboflow/Ultralytics export).
  Class ids are turned into *names* through the export's ``data.yaml``, so a class map is
  always written in names and cannot silently depend on id order.
- ``voc``: one Pascal VOC ``.xml`` per image (any directory layout; matched by stem).
- ``coco``: one or more COCO ``.json`` files with ``images``/``annotations``/``categories``.

The class map (``{source_name: target_id | "drop"}``) is applied by ``map_boxes``; a box
whose class is not in the map is an error, never a silent drop. ``categorize`` gives each
image one category:

    positive     at least one mapped fire/smoke box (other boxes ignored)
    other_only   only boxes of dropped classes (e.g. FireAndSmoke "other")
    empty        a label file/entry with no boxes
    unlabelled   no annotation found for the image

``other_only`` and ``empty`` images are *candidates* for negatives; only human review
(scripts/merge_reviews.py) can turn one into a background training image.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from firewatch.data.dfire import DEFAULT_IMAGE_EXTENSIONS

DROP = "drop"
CATEGORIES = ("positive", "other_only", "empty", "unlabelled")
_ROBOFLOW = re.compile(r"^(?P<stem>.+?)_(?:jpe?g|png|bmp|webp)\.rf\.[0-9a-f]{20,}$", re.I)
_TRAILING_NUMBER = re.compile(r"[ _\-.]*(?:frame)?[ _\-.]*\d+$", re.I)


class SourceError(ValueError):
    """Unreadable or inconsistent annotations, or an unmapped class."""


@dataclass
class SourceImage:
    source: str
    split: str
    image: Path
    label: Path | None
    boxes: list[tuple[str, float, float, float, float]] = field(default_factory=list)
    labelled: bool = True
    width: int | None = None
    height: int | None = None

    @property
    def original_stem(self) -> str:
        return original_stem(self.image.stem)

    @property
    def group_hint(self) -> str:
        return group_hint(self.image.stem)


def original_stem(stem: str) -> str:
    """Strip a Roboflow export suffix ``<stem>_jpg.rf.<hash>`` (other names unchanged)."""
    m = _ROBOFLOW.match(stem)
    return m.group("stem") if m else stem


def group_hint(stem: str) -> str:
    """A coarse source-video key: the original stem without a trailing frame number.

    Heuristic only (``fire_video12_frame_0034`` -> ``fire_video12``); the manifest combines
    it with dHash components, and unrelated images may share a key.
    """
    base = original_stem(stem)
    key = _TRAILING_NUMBER.sub("", base)
    return key or base


def _images_under(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS
    )


def detect_format(root: Path) -> str:
    root = Path(root)
    n_txt = sum(1 for p in root.rglob("labels/*.txt"))
    n_xml = sum(1 for _ in root.rglob("*.xml"))
    n_json = sum(1 for p in root.rglob("*.json") if _looks_coco(p))
    counts = {"yolo": n_txt, "voc": n_xml, "coco": n_json}
    fmt = max(counts, key=counts.get)
    if counts[fmt] == 0:
        return "none"
    return fmt


def _looks_coco(path: Path) -> bool:
    try:
        with path.open(encoding="utf-8") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    return '"annotations"' in head or '"categories"' in head or '"images"' in head


def _yolo_names(root: Path) -> dict[int, str]:
    for cand in sorted(root.rglob("data.yaml")) + sorted(root.rglob("*.yaml")):
        try:
            data = yaml.safe_load(cand.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, list):
            return dict(enumerate(str(n) for n in names))
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
    raise SourceError(f"{root}: YOLO layout without a data.yaml 'names' list")


def _split_of(path: Path, root: Path) -> str:
    parts = path.relative_to(root).parts
    for s in ("train", "valid", "val", "test"):
        if s in parts:
            return "val" if s == "valid" else s
    return ""


def read_yolo(
    root: Path, source: str, names: dict[int, str] | None = None
) -> Iterator[SourceImage]:
    root = Path(root)
    names = names or _yolo_names(root)
    for img in _images_under(root):
        if "images" not in img.parts:
            continue
        idx = len(img.parts) - 1 - img.parts[::-1].index("images")
        label = Path(*img.parts[:idx], "labels", *img.parts[idx + 1 : -1], img.stem + ".txt")
        rec = SourceImage(source, _split_of(img, root), img, label if label.is_file() else None)
        if rec.label is None:
            rec.labelled = False
            yield rec
            continue
        for lineno, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:  # polygons / extra columns are not boxes
                raise SourceError(f"{label}:{lineno}: expected 5 values, got {len(parts)}")
            try:
                cid = int(float(parts[0]))
                xc, yc, w, h = (float(v) for v in parts[1:])
            except ValueError as exc:
                raise SourceError(f"{label}:{lineno}: {exc}") from exc
            if cid not in names:
                raise SourceError(f"{label}:{lineno}: class id {cid} not in data.yaml names")
            rec.boxes.append((names[cid], xc, yc, w, h))
        yield rec


def read_voc(root: Path, source: str) -> Iterator[SourceImage]:
    root = Path(root)
    xmls = {p.stem: p for p in root.rglob("*.xml")}
    for img in _images_under(root):
        xml = xmls.get(img.stem)
        rec = SourceImage(source, _split_of(img, root), img, xml)
        if xml is None:
            rec.labelled = False
            yield rec
            continue
        try:
            tree = ET.parse(xml).getroot()
        except ET.ParseError as exc:
            raise SourceError(f"{xml}: {exc}") from exc
        size = tree.find("size")
        try:
            w = float(size.findtext("width"))
            h = float(size.findtext("height"))
        except (AttributeError, TypeError, ValueError):
            w = h = 0.0
        if w <= 0 or h <= 0:
            from PIL import Image  # size missing in some VOC exports

            with Image.open(img) as im:
                w, h = im.size
        rec.width, rec.height = int(w), int(h)
        for obj in tree.iter("object"):
            name = (obj.findtext("name") or "").strip()
            bb = obj.find("bndbox")
            try:
                x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            except (AttributeError, TypeError, ValueError) as exc:
                raise SourceError(f"{xml}: object {name!r} without a valid bndbox") from exc
            rec.boxes.append(
                (name, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
            )
        yield rec


def read_coco(root: Path, source: str) -> Iterator[SourceImage]:
    root = Path(root)
    by_name = {p.name: p for p in _images_under(root)}
    seen: set[Path] = set()
    for js in sorted(p for p in root.rglob("*.json") if _looks_coco(p)):
        data = json.loads(js.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in data.get("categories", [])}
        anns: dict[int, list] = {}
        for an in data.get("annotations", []):
            anns.setdefault(an["image_id"], []).append(an)
        for im in data.get("images", []):
            path = by_name.get(Path(im["file_name"]).name)
            if path is None:
                continue
            w, h = float(im["width"]), float(im["height"])
            rec = SourceImage(source, _split_of(path, root), path, js, width=int(w), height=int(h))
            for an in anns.get(im["id"], []):
                x, y, bw, bh = an["bbox"]
                rec.boxes.append(
                    (cats[an["category_id"]], (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h)
                )
            seen.add(path)
            yield rec
    for path in sorted(set(by_name.values()) - seen):
        yield SourceImage(source, _split_of(path, root), path, None, labelled=False)


def read_source(root: Path, source: str, fmt: str | None = None) -> Iterator[SourceImage]:
    fmt = fmt or detect_format(root)
    readers = {"yolo": read_yolo, "voc": read_voc, "coco": read_coco}
    if fmt == "none":
        for img in _images_under(Path(root)):
            yield SourceImage(source, _split_of(img, Path(root)), img, None, labelled=False)
        return
    if fmt not in readers:
        raise SourceError(f"unknown format {fmt!r}")
    yield from readers[fmt](root, source)


def normalise_class_map(class_map: dict) -> dict[str, int | str]:
    out: dict[str, int | str] = {}
    for k, v in class_map.items():
        key = str(k).strip().lower()
        if v == DROP:
            out[key] = DROP
        elif isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out[key] = v
        else:
            raise SourceError(f"class map value for {k!r} must be a class id or 'drop', got {v!r}")
    return out


def map_boxes(rec: SourceImage, class_map: dict[str, int | str]):
    """Return (kept_boxes [(target_id, xc, yc, w, h)], dropped_boxes [(name, ...)])."""
    kept, dropped = [], []
    for name, *xywh in rec.boxes:
        target = class_map.get(name.strip().lower())
        if target is None:
            raise SourceError(f"{rec.label or rec.image}: class {name!r} not in the class map")
        (dropped if target == DROP else kept).append(
            (name, *xywh) if target == DROP else (target, *xywh)
        )
    return kept, dropped


def categorize(rec: SourceImage, class_map: dict[str, int | str]) -> str:
    if not rec.labelled:
        return "unlabelled"
    kept, dropped = map_boxes(rec, class_map)
    if kept:
        return "positive"
    return "other_only" if dropped else "empty"
