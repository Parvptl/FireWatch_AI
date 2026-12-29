"""E3′ single-reviewer protocol (no I/O): batches, hidden-fire sentinels, delayed repeats, merge.

Decided 2026-11-01 (E3′ pre-registration D1, D5): one reviewer, because two independent
reviewers are not feasible. Safeguards:

- batches of at most ``batch_size`` (200) real items;
- sentinels: known fire/smoke images numbering 10 % of each batch's real items; any sentinel
  answered ``no_fire_smoke`` voids that batch;
- repeats: a seeded 10 % of all real items are shown again, under new ids, in a final repeat
  batch completed >= 24 h after the last original batch; decision agreement (Cohen's kappa)
  must be >= 0.80, otherwise the whole round is void;
- a void batch may be redone once (new ids, new sentinels, new order); a second void excludes
  its items.

Statuses: ``verified_single`` (no_fire_smoke in a valid batch of a valid round; never
"verified", which needs two people), ``excluded_unsure``, ``rejected_fire_smoke`` (the reviewer
saw fire or smoke: the frame **and its group** are excluded), ``excluded_void_batch``,
``excluded_round_void``.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta

from firewatch.data.mining import CATEGORIES, DECISIONS, cohen_kappa

BATCH_SIZE = 200
SENTINEL_FRACTION = 0.10
REPEAT_FRACTION = 0.10
MIN_KAPPA = 0.80
MIN_REPEAT_DELAY = timedelta(hours=24)
REPEAT_BATCH = "R"


class ReviewError(ValueError):
    pass


def _ids(entries: list[dict], batch: str, rng: random.Random) -> None:
    rng.shuffle(entries)
    for i, e in enumerate(entries, 1):
        e["review_id"] = f"{batch}-{i:04d}"
        e["batch"] = batch


def plan(
    items: list[str],
    sentinel_pool: list[str],
    seed: int,
    batch_size: int = BATCH_SIZE,
    sentinel_fraction: float = SENTINEL_FRACTION,
    repeat_fraction: float = REPEAT_FRACTION,
) -> list[dict]:
    """Key rows {review_id, batch, kind (candidate | sentinel | repeat), path, repeat_of}.

    Real items are shuffled and split into ceil(n / batch_size) batches of near-equal size
    (b01, b02, ...); the repeat batch ``R`` holds a seeded ``repeat_fraction`` of all items.
    Every batch gets ceil(sentinel_fraction * real items) sentinels, never reused.
    """
    if len(set(items)) != len(items) or not items:
        raise ReviewError("items must be non-empty and unique")
    if set(items) & set(sentinel_pool):
        raise ReviewError("a sentinel is also a review item")
    rng = random.Random(seed)
    order = sorted(items)
    rng.shuffle(order)
    n_batches = math.ceil(len(order) / batch_size)
    sizes = [len(order) // n_batches + (i < len(order) % n_batches) for i in range(n_batches)]
    repeats = sorted(rng.sample(order, round(repeat_fraction * len(order))))
    need = sum(math.ceil(sentinel_fraction * s) for s in sizes)
    need += math.ceil(sentinel_fraction * len(repeats)) if repeats else 0
    pool = sorted(set(sentinel_pool))
    if len(pool) < need:
        raise ReviewError(f"{need} sentinels needed, {len(pool)} available")
    sentinels = rng.sample(pool, need)
    rows, start = [], 0
    batches = [(f"b{i + 1:02d}", order[start : (start := start + s)]) for i, s in enumerate(sizes)]
    if repeats:
        batches.append((REPEAT_BATCH, repeats))
    for name, real in batches:
        kind = "repeat" if name == REPEAT_BATCH else "candidate"
        entries = [
            {"kind": kind, "path": p, "repeat_of": p if kind == "repeat" else ""} for p in real
        ]
        for _ in range(math.ceil(sentinel_fraction * len(real))):
            entries.append({"kind": "sentinel", "path": sentinels.pop(), "repeat_of": ""})
        _ids(entries, name, rng)
        rows += entries
    return rows


def plan_redo(key: list[dict], batch: str, sentinel_pool: list[str], seed: int) -> list[dict]:
    """A one-time redo of a void original batch: same real items, new ids, sentinels and order."""
    if batch == REPEAT_BATCH or batch.endswith("r"):
        raise ReviewError("only an original batch can be redone, once")
    if any(k["batch"] == f"{batch}r" for k in key):
        raise ReviewError(f"{batch} was already redone")
    real = [k["path"] for k in key if k["batch"] == batch and k["kind"] == "candidate"]
    if not real:
        raise ReviewError(f"unknown batch {batch}")
    used = {k["path"] for k in key if k["kind"] == "sentinel"}
    pool = sorted(set(sentinel_pool) - used)
    rng = random.Random(f"{seed}-{batch}r")
    n = math.ceil(SENTINEL_FRACTION * len(real))
    if len(pool) < n:
        raise ReviewError(f"{n} fresh sentinels needed, {len(pool)} available")
    entries = [{"kind": "candidate", "path": p, "repeat_of": ""} for p in real]
    entries += [{"kind": "sentinel", "path": p, "repeat_of": ""} for p in rng.sample(pool, n)]
    _ids(entries, f"{batch}r", rng)
    return entries


def _when(text: str) -> datetime:
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, AttributeError) as exc:
        raise ReviewError(f"invalid completed_utc {text!r}") from exc


def batch_result(rows: list[dict], answers: dict[str, dict]) -> dict:
    """One batch: complete and valid answers required; a sentinel marked clean voids it."""
    missing = [k["review_id"] for k in rows if not answers.get(k["review_id"], {}).get("decision")]
    if missing:
        raise ReviewError(f"{len(missing)} items unanswered (e.g. {missing[0]})")
    for k in rows:
        a = answers[k["review_id"]]
        if a["decision"] not in DECISIONS:
            raise ReviewError(f"{k['review_id']}: invalid decision {a['decision']!r}")
        if a.get("category") and a["category"] not in CATEGORIES:
            raise ReviewError(f"{k['review_id']}: invalid category {a['category']!r}")
    missed = [
        k["review_id"]
        for k in rows
        if k["kind"] == "sentinel" and answers[k["review_id"]]["decision"] == "no_fire_smoke"
    ]
    times = {answers[k["review_id"]].get("completed_utc", "") for k in rows}
    if len(times) != 1 or not next(iter(times)):
        raise ReviewError(f"batch {rows[0]['batch']}: one completed_utc per batch is required")
    return {"void": bool(missed), "missed_sentinels": missed, "completed": _when(next(iter(times)))}


def merge(key: list[dict], answers: dict[str, dict], groups: dict[str, str]) -> dict:
    """Statuses per candidate path, batch validity, repeat kappa (see the module docstring)."""
    by_batch: dict[str, list[dict]] = {}
    for k in key:
        by_batch.setdefault(k["batch"], []).append(k)
    present = {b for b, rows in by_batch.items() if all(k["review_id"] in answers for k in rows)}
    results = {b: batch_result(by_batch[b], answers) for b in sorted(present)}
    originals = sorted(b for b in by_batch if b.startswith("b") and not b.endswith("r"))
    absent = [
        b
        for b in originals + ([REPEAT_BATCH] if REPEAT_BATCH in by_batch else [])
        if b not in present
    ]
    if absent:
        raise ReviewError(f"batches without complete answers: {absent}")
    effective, decision_of, status = {}, {}, {}
    for b in originals:
        use = b
        if results[b]["void"]:
            redo = f"{b}r"
            use = redo if redo in results and not results[redo]["void"] else None
        effective[b] = use
        for k in by_batch[b]:
            if k["kind"] != "candidate":
                continue
            if use is None:
                status[k["path"]] = (
                    "excluded_void_batch",
                    "batch void (sentinel marked clean)",
                    "",
                )
                continue
            row = next(
                r for r in by_batch[use] if r["path"] == k["path"] and r["kind"] == "candidate"
            )
            a = answers[row["review_id"]]
            decision_of[k["path"]] = a["decision"]
            cat = a.get("category") or "other"
            status[k["path"]] = {
                "no_fire_smoke": ("verified_single", "single reviewer: no fire/smoke", cat),
                "unsure": ("excluded_unsure", "single reviewer: unsure", cat),
                "contains_fire_or_smoke": (
                    "rejected_fire_smoke",
                    "single reviewer saw fire/smoke",
                    cat,
                ),
            }[a["decision"]]
    round_void, reason, kappa, pairs = False, "", None, []
    rep = results.get(REPEAT_BATCH)
    if REPEAT_BATCH in by_batch:
        done = [results[effective[b]]["completed"] for b in originals if effective[b]]
        last = max(done) if done else None
        if rep["void"]:
            round_void, reason = True, "repeat batch void (sentinel marked clean)"
        elif last is not None and rep["completed"] - last < MIN_REPEAT_DELAY:
            round_void, reason = True, "repeat batch completed < 24 h after the last original batch"
        else:
            for k in by_batch[REPEAT_BATCH]:
                if k["kind"] == "repeat" and k["repeat_of"] in decision_of:
                    pairs.append((decision_of[k["repeat_of"]], answers[k["review_id"]]["decision"]))
            kappa = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
            # no pairs: every repeated item's original batch is void, so nothing to admit
            if pairs and kappa < MIN_KAPPA:
                round_void, reason = True, f"repeat agreement kappa {kappa} < {MIN_KAPPA}"
    rejected_groups = {groups[p] for p, s in status.items() if s[0] == "rejected_fire_smoke"}
    for p, s in list(status.items()):
        if round_void:
            status[p] = ("excluded_round_void", reason, s[2])
        elif s[0] == "verified_single" and groups[p] in rejected_groups:
            status[p] = (
                "rejected_fire_smoke",
                "group excluded: fire/smoke seen in another frame",
                s[2],
            )
    return {
        "status": status,
        "batches": {
            b: {
                "void": r["void"],
                "missed_sentinels": r["missed_sentinels"],
                "completed_utc": r["completed"].isoformat(),
            }
            for b, r in results.items()
        },
        "effective_batch": effective,
        "round_void": round_void,
        "round_void_reason": reason,
        "repeat_pairs": len(pairs),
        "repeat_agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None,
        "kappa": kappa,
        "rejected_groups": sorted(rejected_groups),
    }
