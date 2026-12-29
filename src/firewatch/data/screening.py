"""E3 automated negative screen (no I/O): explanation rules, temporal checks, gates, sentinels.

Approved 2026-11-01 (E3 pre-registration, P0) to replace two-person review, which is not
feasible for this project. A machine screen can only make a negative ``provisional_machine``:
never ``verified``. Anything that fails, is inconclusive or cannot be computed is excluded.

Steps (thresholds are module constants, fixed before any model output on AAU):

P1  fire-detector boxes per frame (``detections.jsonl`` of scripts/detect_frames.py), for the
    candidates and, as temporal context only, the other 1 frame/s frames of their sequences.
P2  a generic COCO detector's vehicle and traffic-light boxes plus saturated light blobs per
    frame. The vehicle rule is used only for lightings where it passed gate Q1
    (``vehicle_recall`` against the source's own road-user annotations).
P3  every fire/smoke box >= HARD_CONF in a candidate needs one explanation (``explain_box``):
    E-veh vehicle light, E-refl wet-road reflection, E-streak light streak, E-static steady
    static light; an unexplained box excludes the frame. The rules are the tightened set
    approved 2026-11-01 after the first Q2 failure (the one tightening P7 allows; design in
    ~/firewatch_runs/analysis/e3b_tightening_20261101T153759Z/TIGHTENING_PROPOSAL.md): a vehicle
    light is small, inside the vehicle and where vehicle lights sit; a reflection's source is
    small, separate and touches no other detection; a streak is thin and isolated.
P4  temporal consistency (``screen_sequence``): boxes >= HARD_CONF are linked across
    consecutive seconds; a persistent (>= 10 s) track with an unexplained box excludes the
    candidates within +-10 s; such a track that grows >= 2x, or a smoke track that rises
    >= 10 % of the frame height, rejects the whole sequence (possible fire or smoke).
P5  a smoke box >= HARD_CONF is never explained: it always excludes the frame.
P6  an AI visual screen with sentinel positives (``sentinel_count``, ``merge_visual``).
P7  canary (gate Q2): the share of known fire/smoke boxes that P3 would explain away
    (``explained_away``).
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter

from firewatch.evaluation.fixed_conf import iou

Box = tuple[float, float, float, float]

STATUSES = (
    "verified",  # human review in this project; never assigned by this module
    "provisional_machine",
    "ambiguous_excluded",
    "rejected_possible_fire_smoke",
    "overlap_excluded",
    "unscreened",
    "not_candidate",
)
PENDING_VISUAL = "pending_visual"  # passed P1-P5; P6 decides
VISUAL_VERDICTS = ("no_fire_smoke", "possible_fire_smoke", "unsure")

HARD_CONF = 0.10  # boxes that need an explanation (M1 hard threshold)
PRESENCE_CONF = 0.05  # mining confidence floor; presence for the static rule and coverage
VEHICLE_CLASSES = ("car", "bus", "truck", "motorcycle", "bicycle")
TRAFFIC_LIGHT = "traffic light"
CLASS_ALIASES = {"motorbike": "motorcycle"}  # AAU annotations vs COCO model names
# E-veh: box inside the enlarged vehicle box, small, with a light core, where lights sit
VEH_ENLARGE = 0.15
VEH_MAX_AREA = 0.02  # of the vehicle box
VEH_MIN_CORE = 0.05  # saturated share (or RED_ORANGE_REAR red/orange share)
VEH_ROWS = (0.3, 0.9)  # centre between 30 % and 90 % of the vehicle height
VEH_SIDE = 0.35  # and in the outer 35 % on either side
RED_ORANGE_REAR = 0.25
# E-refl: below a separate, small source that touches no other detection
REFL_MIN_HOVERLAP = 0.5
REFL_MIN_CY = 0.4  # box centre in the lowest 60 % of the frame
REFL_MAX_SOURCE_AREA = 0.005  # light-blob sources, share of the image
REFL_MAX_WIDTH = 2.0  # box width <= 2x the source width
# E-streak: thin, saturated, isolated
STREAK_RATIO = 5.0
STREAK_MAX_THICKNESS = 0.02  # short side, share of the image width
STREAK_MIN_SATURATED = 0.20
# E-static
STATIC_MIN_IOU = 0.5
STATIC_MIN_FRAMES = 0.90
STATIC_MAX_LUMA_CV = 0.15
STATIC_MIN_SATURATED = 0.05
# P4
TRACK_IOU = 0.3
PERSISTENT_S = 10
NEIGHBOUR_S = 10
GROWTH = 2.0
SMOKE_RISE = 0.10
# gates
Q1_MIN_RECALL = 0.80
Q1_MATCH_IOU = 0.5
Q1_MIN_HEIGHT = 16
Q2_MAX_RANDOM = 0.02
Q2_MAX_VEHICLE = 0.05
Q2_MIN_VEHICLE_BOXES = 50
SENTINEL_FRACTION = 0.10


class ScreenError(ValueError):
    pass


def canonical_class(name: str) -> str:
    return CLASS_ALIASES.get(name, name)


def _enlarge(b: Box, f: float) -> Box:
    dw, dh = (b[2] - b[0]) * f / 2, (b[3] - b[1]) * f / 2
    return (b[0] - dw, b[1] - dh, b[2] + dw, b[3] + dh)


def _centre(b: Box) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(p: tuple[float, float], b: Box) -> bool:
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def _intersects(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def vehicle_light(box: Box, stats: dict, v: Box) -> bool:
    """E-veh: a small light with a bright or red core at a vehicle-light position of ``v``."""
    if not all(a <= b for a, b in zip(_enlarge(v, VEH_ENLARGE)[:2], box[:2], strict=True)):
        return False
    if not all(a <= b for a, b in zip(box[2:], _enlarge(v, VEH_ENLARGE)[2:], strict=True)):
        return False
    core = (
        stats.get("saturated_frac", 0.0) >= VEH_MIN_CORE
        or stats.get("red_orange_frac", 0.0) >= RED_ORANGE_REAR
    )
    if not core or _area(box) > VEH_MAX_AREA * _area(v):
        return False
    cx, cy = _centre(box)
    rx = (cx - v[0]) / max(1e-9, v[2] - v[0])
    ry = (cy - v[1]) / max(1e-9, v[3] - v[1])
    return VEH_ROWS[0] <= ry <= VEH_ROWS[1] and (rx <= VEH_SIDE or rx >= 1 - VEH_SIDE)


def below_source(
    box: Box,
    vehicles: list[Box],
    light_blobs: list[Box],
    others: list[Box],
    width: float,
    height: float,
) -> bool:
    """E-refl: under a separate source (a vehicle, or a light blob <= 0.5 % of the image) that
    touches neither the box nor any other detection, overlapping it horizontally by >= 50 % of
    the box width, the box at most 2x the source width, its centre in the lower 60 %."""
    _, cy = _centre(box)
    w = box[2] - box[0]
    if cy / height < REFL_MIN_CY or w <= 0:
        return False
    small = [b for b in light_blobs if _area(b) <= REFL_MAX_SOURCE_AREA * width * height]
    for s in vehicles + small:
        if _intersects(s, box) or any(_intersects(s, o) for o in others):
            continue
        overlap = min(box[2], s[2]) - max(box[0], s[0])
        if (
            box[1] >= s[3]
            and overlap >= REFL_MIN_HOVERLAP * w
            and w <= REFL_MAX_WIDTH * (s[2] - s[0])
        ):
            return True
    return False


def explain_box(
    box: Box,
    stats: dict,
    *,
    cls: str,
    vehicles: list[Box],
    light_blobs: list[Box],
    others: list[Box],
    width: float,
    height: float,
    static: bool,
) -> tuple[str | None, str]:
    """(rule, category) by the fixed rule order, or (None, '') when nothing explains the box.

    ``vehicles`` is empty when the vehicle rule is switched off (gate Q1); ``others`` are the
    frame's other fire/smoke boxes >= PRESENCE_CONF; ``static`` is the sequence-level E-static
    result for this box (``static_location``). Smoke boxes are never explained (P5).
    """
    if cls == "smoke":
        return None, ""
    if any(vehicle_light(box, stats, v) for v in vehicles):
        rear = stats.get("red_orange_frac", 0.0) >= RED_ORANGE_REAR
        return "E-veh", "vehicle_rear_light" if rear else "headlight_glare"
    if below_source(box, vehicles, light_blobs, others, width, height):
        return "E-refl", "wet_road_reflection"
    w, h = box[2] - box[0], box[3] - box[1]
    if (
        min(w, h) > 0
        and max(w, h) / min(w, h) >= STREAK_RATIO
        and min(w, h) <= STREAK_MAX_THICKNESS * width
        and stats.get("saturated_frac", 0.0) >= STREAK_MIN_SATURATED
        and not any(_intersects(box, v) for v in vehicles)
        and not any(_intersects(box, o) for o in others)
    ):
        return "E-streak", "light_streak"
    if static:
        return "E-static", "street_lamp"
    return None, ""


def static_location(anchor: dict, frames: list[dict], traffic_lights: list[Box]) -> bool:
    """E-static: the anchor box's location holds a detection (>= PRESENCE_CONF, IoU >= 0.5) in
    >= 90 % of the sequence's frames including the first and last, its brightness is steady
    (luma coefficient of variation < 0.15) and it is a traffic light or has a saturated core.

    ``frames`` are the sequence's frames in time order, each {'boxes': [det, ...]} with det
    {'bbox', 'confidence', 'stats'}.
    """
    box = tuple(anchor["bbox"])
    if not (
        any(_intersects(box, t) for t in traffic_lights)
        or anchor.get("stats", {}).get("saturated_frac", 0.0) >= STATIC_MIN_SATURATED
    ):
        return False
    hits, lumas = [], []
    for f in frames:
        best = max(
            (d for d in f["boxes"] if d["confidence"] >= PRESENCE_CONF),
            key=lambda d: iou(box, tuple(d["bbox"])),
            default=None,
        )
        ok = best is not None and iou(box, tuple(best["bbox"])) >= STATIC_MIN_IOU
        hits.append(ok)
        if ok:
            luma = best.get("stats", {}).get("luma_mean")
            if luma is None:
                return False  # cannot be computed: not explained
            lumas.append(luma)
    if not frames or not hits[0] or not hits[-1] or sum(hits) < STATIC_MIN_FRAMES * len(frames):
        return False
    mean = statistics.fmean(lumas)
    return mean > 0 and statistics.pstdev(lumas) / mean < STATIC_MAX_LUMA_CV


def link_tracks(frames: list[dict]) -> list[list[tuple[int, dict]]]:
    """Greedy one-to-one IoU linking (>= TRACK_IOU) of hard boxes between consecutive frames.

    Returns tracks as lists of (frame index, box dict); class-agnostic so a glare that flips
    between fire and smoke stays one track.
    """
    tracks: list[list[tuple[int, dict]]] = []
    active: list[int] = []  # indices into tracks, extended in the previous frame
    for i, f in enumerate(frames):
        boxes = [d for d in f["boxes"] if d["confidence"] >= HARD_CONF]
        pairs = sorted(
            (
                (iou(tuple(tracks[t][-1][1]["bbox"]), tuple(d["bbox"])), t, j)
                for t in active
                for j, d in enumerate(boxes)
            ),
            key=lambda p: (-p[0], p[1], p[2]),
        )
        used_t, used_j, nxt = set(), set(), []
        for v, t, j in pairs:
            if v < TRACK_IOU:
                break
            if t in used_t or j in used_j:
                continue
            tracks[t].append((i, boxes[j]))
            used_t.add(t)
            used_j.add(j)
            nxt.append(t)
        for j, d in enumerate(boxes):
            if j not in used_j:
                tracks.append([(i, d)])
                nxt.append(len(tracks) - 1)
        active = nxt
    return tracks


def _median_area(items) -> float:
    return statistics.median(_area(tuple(d["bbox"])) for _, d in items)


def possible_event(track: list[tuple[int, dict]], height: float) -> str:
    """'growth', 'smoke_rise' or '' for a persistent unexplained track."""
    head, tail = track[:3], track[-3:]
    a0 = _median_area(head)
    if a0 > 0 and _median_area(tail) / a0 >= GROWTH:
        return "growth"
    smoke = [_centre(tuple(d["bbox"]))[1] for _, d in track if d["class_name"] == "smoke"]
    if len(smoke) >= 2 and (smoke[0] - min(smoke[1:])) / height >= SMOKE_RISE:
        return "smoke_rise"
    return ""


def screen_sequence(frames: list[dict], vehicle_rule: bool) -> dict:
    """P3-P5 for one sequence.

    ``frames``: the sequence's 1 frame/s frames in time order (candidates and context), each
    {'path', 't_s', 'candidate': bool, 'width', 'height', 'boxes': [fire/smoke dets] or None,
    'vehicles': [Box] or None, 'traffic_lights': [Box], 'light_blobs': [Box]} where None means
    the detector record is missing. Returns {'frames': {path: result}, 'tracks': [...],
    'rejected': reason or ''}; a result has status PENDING_VISUAL or 'ambiguous_excluded',
    'reason', 'category' and 'explanations'.
    """
    cands = [f for f in frames if f["candidate"]]
    out = {"frames": {}, "tracks": [], "rejected": ""}

    def all_excluded(reason: str) -> dict:
        for f in cands:
            out["frames"][f["path"]] = {
                "status": "ambiguous_excluded",
                "reason": reason,
                "category": "",
                "explanations": [],
            }
        return out

    if not frames:
        return out
    if any(f["boxes"] is None or f["vehicles"] is None for f in frames):
        return all_excluded("detections missing for part of the sequence (P4 not computable)")
    steps = {round(b["t_s"] - a["t_s"], 6) for a, b in zip(frames, frames[1:], strict=False)}
    if steps - {1.0}:
        return all_excluded("sequence is not a gap-free 1 frame/s series (P4 not computable)")

    traffic = [t for f in frames for t in f["traffic_lights"]]
    explained: dict[int, tuple[str | None, str]] = {}
    for f in frames:
        vehicles = f["vehicles"] if vehicle_rule else []
        present = [d for d in f["boxes"] if d["confidence"] >= PRESENCE_CONF]
        for d in present:
            kw = dict(
                cls=d["class_name"],
                vehicles=vehicles,
                light_blobs=f["light_blobs"],
                others=[tuple(o["bbox"]) for o in present if o is not d],
                width=f["width"],
                height=f["height"],
            )
            rule, cat = explain_box(tuple(d["bbox"]), d.get("stats", {}), static=False, **kw)
            if rule is None and d["class_name"] != "smoke" and static_location(d, frames, traffic):
                rule, cat = "E-static", "street_lamp"
            explained[id(d)] = (rule, cat)

    near: set[str] = set()
    for track in link_tracks(frames):
        t0, t1 = frames[track[0][0]]["t_s"], frames[track[-1][0]]["t_s"]
        unexplained = [d for _, d in track if explained[id(d)][0] is None]
        info = {
            "start_s": t0,
            "end_s": t1,
            "boxes": len(track),
            "unexplained": len(unexplained),
            "event": "",
        }
        if t1 - t0 + 1 >= PERSISTENT_S and unexplained:
            info["event"] = possible_event(track, frames[0]["height"])
            out["tracks"].append(info)
            if info["event"] and not out["rejected"]:
                out["rejected"] = f"possible fire/smoke event ({info['event']}) at {t0:g}-{t1:g} s"
            for f in cands:
                if t0 - NEIGHBOUR_S <= f["t_s"] <= t1 + NEIGHBOUR_S:
                    near.add(f["path"])

    for f in cands:
        hard = sorted(
            (d for d in f["boxes"] if d["confidence"] >= HARD_CONF),
            key=lambda d: -d["confidence"],
        )
        expl = [
            {
                "class": d["class_name"],
                "conf": d["confidence"],
                "rule": explained[id(d)][0] or "",
                "category": explained[id(d)][1],
            }
            for d in hard
        ]
        if out["rejected"]:
            status, reason, cat = "rejected_possible_fire_smoke", out["rejected"], ""
        elif any(e["rule"] == "" for e in expl):
            status, cat = "ambiguous_excluded", ""
            kinds = sorted({e["class"] for e in expl if e["rule"] == ""})
            reason = f"unexplained {'/'.join(kinds)} box >= {HARD_CONF}"
        elif f["path"] in near:
            status, reason, cat = (
                "ambiguous_excluded",
                "within 10 s of a persistent unexplained track",
                "",
            )
        else:
            status = PENDING_VISUAL
            if expl:
                cat, reason = expl[0]["category"], "every hard box explained"
            else:
                weak = max(
                    (d for d in f["boxes"] if d["confidence"] >= PRESENCE_CONF),
                    key=lambda d: d["confidence"],
                    default=None,
                )
                cat = (explained[id(weak)][1] or "other") if weak is not None else "other"
                reason = "no hard box"
        out["frames"][f["path"]] = {
            "status": status,
            "reason": reason,
            "category": cat,
            "explanations": expl,
        }
    return out


# ---------------------------------------------------------------- gates
def vehicle_recall(
    pairs: list[tuple[list[Box], list[Box]]], match_iou: float = Q1_MATCH_IOU
) -> dict:
    """Q1: class-agnostic greedy recall of annotated vehicle boxes (each list: one image's
    ground-truth boxes, already filtered to vehicles >= Q1_MIN_HEIGHT px, and predictions)."""
    tp = n = 0
    for gts, preds in pairs:
        n += len(gts)
        free = list(preds)
        for g in sorted(gts, key=lambda b: -_area(b)):
            best = max(free, key=lambda p: iou(g, p), default=None)
            if best is not None and iou(g, best) >= match_iou:
                tp += 1
                free.remove(best)
    return {"gt_boxes": n, "matched": tp, "recall": round(tp / n, 4) if n else None}


def q1_verdict(by_light: dict[str, dict]) -> dict:
    """Vehicle rule on per lighting only where recall >= Q1_MIN_RECALL (missing data: off)."""
    rule = {
        light: r["recall"] is not None and r["recall"] >= Q1_MIN_RECALL
        for light, r in by_light.items()
    }
    return {
        "threshold": Q1_MIN_RECALL,
        "match_iou": Q1_MATCH_IOU,
        "min_height_px": Q1_MIN_HEIGHT,
        "by_light": by_light,
        "vehicle_rule": rule,
    }


def explain_still(d: dict, image: dict) -> tuple[str | None, str]:
    """``explain_box`` for one detection of a still image (no sequence, so E-static is off).

    ``image``: {'boxes': [det], 'vehicles', 'light_blobs', 'width', 'height'} in pixels.
    """
    others = [
        tuple(o["bbox"]) for o in image["boxes"] if o is not d and o["confidence"] >= PRESENCE_CONF
    ]
    return explain_box(
        tuple(d["bbox"]),
        d.get("stats", {}),
        cls=d["class_name"],
        vehicles=image["vehicles"],
        light_blobs=image["light_blobs"],
        others=others,
        width=image["width"],
        height=image["height"],
        static=False,
    )


def explained_away(image: dict, match_iou: float = 0.5) -> list[bool]:
    """P7 canary, one still image with known fire/smoke boxes: for each ground-truth box,
    whether a detection matching it (same class, IoU >= match_iou, >= HARD_CONF) gets an
    explanation from E-veh, E-refl or E-streak (E-static needs a sequence and is off).

    ``image``: {'gts': [(class_name, Box)], 'boxes': [det], 'vehicles', 'light_blobs',
    'width', 'height'} in pixel coordinates.
    """
    out = []
    hard = [d for d in image["boxes"] if d["confidence"] >= HARD_CONF]
    for cls, g in image["gts"]:
        best = max(
            (d for d in hard if d["class_name"] == cls),
            key=lambda d: iou(g, tuple(d["bbox"])),
            default=None,
        )
        if best is None or iou(g, tuple(best["bbox"])) < match_iou:
            out.append(False)
            continue
        out.append(explain_still(best, image)[0] is not None)
    return out


def q2_verdict(random_flags: list[bool], vehicle_flags: list[bool]) -> dict:
    def rate(flags):
        return round(sum(flags) / len(flags), 4) if flags else None

    r, v = rate(random_flags), rate(vehicle_flags)
    gated_vehicle = len(vehicle_flags) >= Q2_MIN_VEHICLE_BOXES
    passed = r is not None and r <= Q2_MAX_RANDOM and (not gated_vehicle or v <= Q2_MAX_VEHICLE)
    return {
        "random": {"boxes": len(random_flags), "explained_away": sum(random_flags), "rate": r},
        "vehicle_overlap": {
            "boxes": len(vehicle_flags),
            "explained_away": sum(vehicle_flags),
            "rate": v,
            "gated": gated_vehicle,
        },
        "limits": {
            "random": Q2_MAX_RANDOM,
            "vehicle_overlap": Q2_MAX_VEHICLE,
            "vehicle_min_boxes": Q2_MIN_VEHICLE_BOXES,
        },
        "passed": passed,
    }


def sentinel_count(items: int, fraction: float = SENTINEL_FRACTION) -> int:
    """Sentinels so that they make up ``fraction`` of the mixed batch (at least 1)."""
    if items <= 0:
        return 0
    return max(1, math.ceil(items * fraction / (1 - fraction)))


def assign_visual_ids(n: int, seed: int) -> list[str]:
    ids = [f"vs-{i:05d}" for i in range(n)]
    random.Random(seed).shuffle(ids)
    return ids


def merge_visual(key: list[dict], verdicts: dict[str, dict]) -> dict:
    """P6: key rows {'visual_id', 'kind' (candidate|sentinel), 'path', 'sequence'}; verdicts
    visual_id -> {'verdict', 'category'}. Every id needs a valid verdict.

    Returns {'valid', 'missed_sentinels', 'per_path': {path: (status, reason, category)},
    'rejected_sequences'}. Any sentinel answered 'no_fire_smoke' invalidates the whole screen:
    nothing is admitted.
    """
    missing = [k["visual_id"] for k in key if not verdicts.get(k["visual_id"], {}).get("verdict")]
    if missing:
        raise ScreenError(f"{len(missing)} items without a verdict (e.g. {missing[0]})")
    bad = {v["verdict"] for v in verdicts.values()} - set(VISUAL_VERDICTS)
    if bad:
        raise ScreenError(f"invalid verdicts {sorted(bad)}; use {VISUAL_VERDICTS}")
    unknown = set(verdicts) - {k["visual_id"] for k in key}
    if unknown:
        raise ScreenError(f"verdicts for unknown ids (e.g. {sorted(unknown)[0]})")
    missed = [
        k["visual_id"]
        for k in key
        if k["kind"] == "sentinel" and verdicts[k["visual_id"]]["verdict"] == "no_fire_smoke"
    ]
    rejected = sorted(
        {
            k["sequence"]
            for k in key
            if k["kind"] == "candidate"
            and verdicts[k["visual_id"]]["verdict"] == "possible_fire_smoke"
        }
    )
    per_path = {}
    for k in key:
        if k["kind"] != "candidate":
            continue
        v = verdicts[k["visual_id"]]
        cat = v.get("category", "")
        if missed:
            per_path[k["path"]] = (
                "ambiguous_excluded",
                "visual screen invalid: a sentinel was marked no_fire_smoke",
                cat,
            )
        elif k["sequence"] in rejected:
            per_path[k["path"]] = (
                "rejected_possible_fire_smoke",
                "visual screen saw possible fire/smoke in this sequence",
                cat,
            )
        elif v["verdict"] == "unsure":
            per_path[k["path"]] = ("ambiguous_excluded", "visual screen: unsure", cat)
        else:
            per_path[k["path"]] = ("provisional_machine", "passed P1-P6 (no human review)", cat)
    sentinels = [k for k in key if k["kind"] == "sentinel"]
    return {
        "valid": not missed,
        "sentinels": len(sentinels),
        "missed_sentinels": missed,
        "sentinel_verdicts": dict(Counter(verdicts[k["visual_id"]]["verdict"] for k in sentinels)),
        "rejected_sequences": rejected,
        "per_path": per_path,
    }
