"""Per-class precision and recall at fixed confidence thresholds, and the E3 validation guard.

Ultralytics' validator reports precision/recall at the max-F1 confidence, which moves between
checkpoints. The E3 guard needs recall at a *fixed* operating confidence (0.35, the app's event
threshold) so a checkpoint cannot pass by shifting its threshold:

    matching   per image and class, predictions in descending confidence each take the
               unmatched ground-truth box of the same class with the highest IoU, if that IoU
               is >= ``match_iou`` (0.5); everything else is a false positive
    boxes      normalised xyxy (IoU is invariant to scaling x and y independently, so image
               sizes are not needed); ground truth from YOLO label files (class xc yc w h)

No model is run here; ``firewatch.evaluation.evaluate`` collects the predictions.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

Box = tuple[float, float, float, float]

# E3 pre-registration (section 4): per-run validation guard against the deployed checkpoint.
GUARD_MAX_MAP_DROP = 0.010
GUARD_MAX_FIRE_RECALL_DROP = 0.02
GUARD_CONF = 0.35
GUARD_MATCH_IOU = 0.5


def iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_yolo_label(path: Path) -> list[tuple[int, Box]]:
    """Ground truth as (class id, normalised xyxy); a missing file means no boxes."""
    if not path.is_file():
        return []
    out = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{path}:{lineno}: expected 5 values, got {len(parts)}")
        c = int(float(parts[0]))
        xc, yc, w, h = (float(v) for v in parts[1:])
        out.append((c, (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)))
    return out


def match_image(
    preds: Iterable[tuple[int, float, Box]],
    gts: list[tuple[int, Box]],
    conf: float,
    match_iou: float,
) -> dict[int, dict[str, int]]:
    """Counts per class id: tp, fp, fn for one image at confidence >= ``conf``."""
    out: dict[int, dict[str, int]] = {}

    def slot(c: int) -> dict[str, int]:
        return out.setdefault(c, {"tp": 0, "fp": 0, "fn": 0})

    taken = [False] * len(gts)
    for c, _score, box in sorted(
        (p for p in preds if p[1] >= conf), key=lambda p: (-p[1], p[0], p[2])
    ):
        best, best_j = match_iou, None
        for j, (gc, gbox) in enumerate(gts):
            if taken[j] or gc != c:
                continue
            v = iou(box, gbox)
            if v >= best:
                best, best_j = v, j
        if best_j is None:
            slot(c)["fp"] += 1
        else:
            taken[best_j] = True
            slot(c)["tp"] += 1
    for j, (gc, _box) in enumerate(gts):
        if not taken[j]:
            slot(gc)["fn"] += 1
    return out


def summarise(
    per_image: Iterable[dict[int, dict[str, int]]], class_names: list[str] | tuple[str, ...]
) -> dict[str, dict]:
    """Aggregate per-image counts into precision/recall per class name."""
    tot = {i: {"tp": 0, "fp": 0, "fn": 0} for i in range(len(class_names))}
    for counts in per_image:
        for c, v in counts.items():
            for k in ("tp", "fp", "fn"):
                tot.setdefault(c, {"tp": 0, "fp": 0, "fn": 0})[k] += v[k]
    out = {}
    for c, v in sorted(tot.items()):
        name = class_names[c] if c < len(class_names) else str(c)
        tp, fp, fn = v["tp"], v["fp"], v["fn"]
        out[name] = {
            **v,
            "instances": tp + fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        }
    return out


def fixed_conf_metrics(
    images: list[tuple[list[tuple[int, float, Box]], list[tuple[int, Box]]]],
    class_names: list[str] | tuple[str, ...],
    thresholds: Iterable[float],
    match_iou: float = GUARD_MATCH_IOU,
) -> dict[str, dict]:
    """{"<conf>": {class: {...}}} for each threshold over (predictions, ground truth) pairs."""
    return {
        f"{t:g}": summarise((match_image(p, g, t, match_iou) for p, g in images), class_names)
        for t in thresholds
    }


def check_guard(
    candidate: dict,
    reference: dict,
    max_map_drop: float = GUARD_MAX_MAP_DROP,
    max_fire_recall_drop: float = GUARD_MAX_FIRE_RECALL_DROP,
    conf: float = GUARD_CONF,
) -> dict:
    """E3 validation guard on two ``metrics.json`` results (val split, same settings).

    Pass only if mAP50-95 >= reference - max_map_drop AND fire recall at ``conf`` >=
    reference - max_fire_recall_drop. Raises ValueError when the two evaluations are not
    comparable (different split, data, imgsz, NMS IoU, match IoU, or a missing threshold).
    """
    ca, ra = candidate["options"], reference["options"]
    for key in ("split", "data", "imgsz", "iou", "match_iou"):
        if ca.get(key) != ra.get(key):
            raise ValueError(f"evaluations differ in {key}: {ca.get(key)!r} vs {ra.get(key)!r}")
    if ca.get("split") != "val":
        raise ValueError("the guard is defined on the val split only")
    key = f"{conf:g}"
    try:
        c_fire = candidate["metrics"]["fixed_conf"][key]["fire"]["recall"]
        r_fire = reference["metrics"]["fixed_conf"][key]["fire"]["recall"]
    except KeyError as exc:
        raise ValueError(f"fixed-confidence metrics at {key} missing ({exc})") from exc
    if c_fire is None or r_fire is None:
        raise ValueError("fire recall undefined (no fire instances)")
    c_map = candidate["metrics"]["overall"]["mAP50-95"]
    r_map = reference["metrics"]["overall"]["mAP50-95"]
    checks = {
        "map50_95": {
            "candidate": c_map,
            "reference": r_map,
            "minimum": r_map - max_map_drop,
            "ok": c_map >= r_map - max_map_drop - 1e-12,
        },
        f"fire_recall_at_{key}": {
            "candidate": c_fire,
            "reference": r_fire,
            "minimum": r_fire - max_fire_recall_drop,
            "ok": c_fire >= r_fire - max_fire_recall_drop - 1e-12,
        },
    }
    return {
        "passed": all(v["ok"] for v in checks.values()),
        "checks": checks,
        "candidate_checkpoint_sha256": candidate.get("checkpoint_sha256"),
        "reference_checkpoint_sha256": reference.get("checkpoint_sha256"),
        "rule": (
            f"mAP50-95 drop <= {max_map_drop}; fire recall at conf {key} (match IoU "
            f"{ca.get('match_iou')}) drop <= {max_fire_recall_drop}; any failing seed fails the arm"
        ),
    }
