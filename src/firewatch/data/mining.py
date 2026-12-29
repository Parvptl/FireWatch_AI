"""Hard-negative mining: candidate selection, review merging and quota selection (no I/O).

Workflow (scripts/mine_hard_negatives.py, scripts/merge_reviews.py):

1. A deployed detector scores every *candidate* negative (other_only / empty images that
   passed the overlap screen). ``select_for_review`` keeps every image whose highest
   fire/smoke confidence is >= ``hard_threshold`` ("hard") plus a seeded random
   ``coverage_fraction`` of the rest ("coverage"). The coverage sample keeps the reviewed
   set representative and gives an unbiased estimate of the pool's hard rate.
2. Two reviewers label each image blind to the selection reason: ``no_fire_smoke`` /
   ``contains_fire_or_smoke`` / ``unsure`` and a confuser category (``CATEGORIES``).
3. ``merge_decisions``: accepted as a background candidate only when *both* reviewers say
   ``no_fire_smoke``; any ``contains_fire_or_smoke`` sends the image to the relabel queue;
   everything else is excluded. Cohen's kappa is reported.
4. ``split_holdout`` holds out whole groups per category for category-wise evaluation.
5. ``select_training`` fills per-bucket quotas up to ``cap_total`` (1,500 for E1; 3,000 or
   other balances later), preferring hard images while keeping ``coverage_share`` of
   coverage images, with at most ``max_per_group`` images from one source group. With
   ``top_up`` the capacity left by short buckets is filled from the other buckets.
6. ``finalize_selection`` (optional, E3): minimum category shares, and maximum shares per
   group and per supergroup (e.g. sequence and intersection), all relative to the *final*
   selection size; trims (coverage images first, then a seeded random choice; model scores
   are never used) until every rule holds, and refuses a selection below ``min_total``.

Rounds (``round_id``) let later experiments re-mine with a newer model and add to the pool
without changing earlier decisions.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

_EPS = 1e-9  # shares such as 0.1 * 600 are not exact in binary floating point

DECISIONS = ("no_fire_smoke", "contains_fire_or_smoke", "unsure")
CATEGORIES = (
    "vehicle_rear_light",
    "headlight_glare",
    "wet_road_reflection",
    "light_streak",
    "street_lamp",
    "illuminated_sign",
    "sun_sunset",
    "cloud_sky",
    "fog_haze",
    "dust_steam",
    "flag_cloth_red_object",
    "other",
)
DEFAULT_BUCKETS = {
    "vehicle_lights_reflections": [
        "vehicle_rear_light",
        "headlight_glare",
        "wet_road_reflection",
        "light_streak",
    ],
    "lamps_signs": ["street_lamp", "illuminated_sign"],
    "sun_cloud": ["sun_sunset", "cloud_sky"],
    "fog_dust_flags": ["fog_haze", "dust_steam", "flag_cloth_red_object"],
    "other": ["other"],
}


class MiningError(ValueError):
    pass


@dataclass
class SelectionConfig:
    cap_total: int = 1500
    quotas: dict[str, int] = field(
        default_factory=lambda: {
            "vehicle_lights_reflections": 700,
            "lamps_signs": 400,
            "sun_cloud": 200,
            "fog_dust_flags": 200,
            "other": 0,
        }
    )
    buckets: dict[str, list[str]] = field(default_factory=lambda: dict(DEFAULT_BUCKETS))
    priority: list[str] = field(
        default_factory=lambda: [
            "vehicle_lights_reflections",
            "lamps_signs",
            "sun_cloud",
            "fog_dust_flags",
            "other",
        ]
    )
    coverage_share: float = 0.2
    max_per_group: int = 25
    holdout_fraction: float = 0.2
    rounds: list[str] = field(default_factory=lambda: ["r1"])
    seed: int = 0
    # Optional final-set rules (finalize_selection); the defaults leave E1 behaviour unchanged.
    top_up: bool = False
    min_shares: dict[str, float] = field(default_factory=dict)  # bucket -> minimum share
    max_group_share: float | None = None
    supergroup_pattern: str | None = None  # regex with a named group 'supergroup'
    max_supergroup_share: float | None = None
    min_total: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> SelectionConfig:
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise MiningError(f"unknown selection keys: {sorted(unknown)}")
        cfg = cls(**d)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.cap_total <= 0:
            raise MiningError("cap_total must be > 0")
        if not 0 <= self.coverage_share <= 1 or not 0 <= self.holdout_fraction < 1:
            raise MiningError("coverage_share must be in [0, 1], holdout_fraction in [0, 1)")
        cats = [c for b in self.buckets.values() for c in b]
        if sorted(cats) != sorted(set(cats)) or set(cats) - set(CATEGORIES):
            raise MiningError("each category must belong to exactly one known bucket")
        if set(self.quotas) - set(self.buckets) or set(self.priority) != set(self.buckets):
            raise MiningError("quotas/priority must name the configured buckets")
        if self.max_per_group <= 0:
            raise MiningError("max_per_group must be > 0")
        missing = set(CATEGORIES) - set(cats)
        if missing:
            raise MiningError(f"review categories in no bucket: {sorted(missing)}")
        if set(self.min_shares) - set(self.buckets):
            raise MiningError("min_shares must name configured buckets")
        if any(not 0 < s <= 1 for s in self.min_shares.values()):
            raise MiningError("each min_shares value must be in (0, 1]")
        if sum(self.min_shares.values()) > 1 + _EPS:
            raise MiningError("min_shares must sum to at most 1")
        for name in ("max_group_share", "max_supergroup_share"):
            v = getattr(self, name)
            if v is not None and not 0 < v <= 1:
                raise MiningError(f"{name} must be in (0, 1]")
        if (self.supergroup_pattern is None) != (self.max_supergroup_share is None):
            raise MiningError("supergroup_pattern and max_supergroup_share go together")
        if self.supergroup_pattern is not None:
            try:
                rx = re.compile(self.supergroup_pattern)
            except re.error as exc:
                raise MiningError(f"supergroup_pattern: {exc}") from exc
            if "supergroup" not in rx.groupindex:
                raise MiningError("supergroup_pattern needs a named group (?P<supergroup>...)")
        if self.min_total < 0 or self.min_total > self.cap_total:
            raise MiningError("min_total must be in [0, cap_total]")

    @property
    def has_final_rules(self) -> bool:
        return bool(
            self.min_shares
            or self.max_group_share is not None
            or self.max_supergroup_share is not None
            or self.min_total
        )


def supergroup_of(group: str, pattern: str) -> str:
    m = re.search(pattern, group)
    if m is None or not m.group("supergroup"):
        raise MiningError(f"group {group!r} does not match supergroup_pattern {pattern!r}")
    return m.group("supergroup")


def bucket_of(category: str, buckets: dict[str, list[str]]) -> str:
    for b, cats in buckets.items():
        if category in cats:
            return b
    raise MiningError(f"category {category!r} is in no bucket")


# ---------------------------------------------------------------- selection for review
def select_for_review(
    cands: list[dict], hard_threshold: float, coverage_fraction: float, seed: int
) -> list[dict]:
    """Mark each candidate 'hard', 'coverage' or 'not_selected' (stratified by source)."""
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for c in cands:
        score = max(c.get("max_fire", 0.0), c.get("max_smoke", 0.0))
        c["selection"] = "hard" if score >= hard_threshold else None
        if c["selection"] is None:
            by_source[c["source"]].append(c)
    for _src, rest in sorted(by_source.items()):
        rest.sort(key=lambda c: c["path"])
        k = round(len(rest) * coverage_fraction)
        chosen = {id(c) for c in rng.sample(rest, k)}
        for c in rest:
            c["selection"] = "coverage" if id(c) in chosen else "not_selected"
    return cands


def assign_review_ids(cands: list[dict], round_id: str, seed: int) -> list[dict]:
    """Shuffled, opaque review ids so reviewers are blind to the selection reason."""
    sel = [c for c in cands if c["selection"] in ("hard", "coverage")]
    random.Random(seed).shuffle(sel)
    for i, c in enumerate(sel, 1):
        c["review_id"] = f"{round_id}-{i:05d}"
    return sel


def bias_report(pool: list[dict], selected: list[dict], keys: tuple[str, ...]) -> dict:
    """Distribution of the pool vs the selection for each key (share per value)."""
    out = {}
    for k in keys:
        p, s = Counter(str(c.get(k)) for c in pool), Counter(str(c.get(k)) for c in selected)
        np_, ns = max(1, len(pool)), max(1, len(selected))
        out[k] = {
            v: {
                "pool_share": round(p[v] / np_, 4),
                "selected_share": round(s[v] / ns, 4),
                "diff": round(s[v] / ns - p[v] / np_, 4),
            }
            for v in sorted(set(p) | set(s))
        }
    groups = Counter(c.get("group") for c in selected)
    out["largest_group_share_in_selection"] = (
        round(groups.most_common(1)[0][1] / len(selected), 4) if selected else 0.0
    )
    return out


# ---------------------------------------------------------------- reviews
def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if not a or len(a) != len(b):
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 4)


def merge_decisions(review_ids: list[str], reviews: dict[str, dict[str, dict]]) -> dict:
    """reviews: reviewer -> review_id -> {decision, category}. Exactly two reviewers."""
    if len(reviews) != 2:
        raise MiningError(f"exactly two reviewers are required, got {sorted(reviews)}")
    (n1, r1), (n2, r2) = sorted(reviews.items())
    out, d1, d2 = {}, [], []
    for rid in review_ids:
        a, b = r1.get(rid), r2.get(rid)
        if a is None or b is None or not a.get("decision") or not b.get("decision"):
            out[rid] = {"final": "pending", "reason": "missing review"}
            continue
        for x in (a, b):
            if x["decision"] not in DECISIONS:
                raise MiningError(f"{rid}: invalid decision {x['decision']!r}")
            if x.get("category") and x["category"] not in CATEGORIES:
                raise MiningError(f"{rid}: invalid category {x['category']!r}")
        d1.append(a["decision"])
        d2.append(b["decision"])
        if "contains_fire_or_smoke" in (a["decision"], b["decision"]):
            final, reason = "relabel_queue", "a reviewer saw fire or smoke"
        elif a["decision"] == b["decision"] == "no_fire_smoke":
            final, reason = "accepted_negative", "both reviewers: no fire/smoke"
        else:
            final, reason = "excluded", "unsure or disagreement"
        cat_a, cat_b = a.get("category") or "other", b.get("category") or "other"
        out[rid] = {
            "final": final,
            "reason": reason,
            "category": cat_a,
            "category_agreed": cat_a == cat_b,
            f"decision_{n1}": a["decision"],
            f"decision_{n2}": b["decision"],
            f"category_{n1}": cat_a,
            f"category_{n2}": cat_b,
        }
    return {"per_image": out, "kappa_decision": cohen_kappa(d1, d2), "reviewers": [n1, n2]}


def audit_status(audit_rows: list[dict]) -> str:
    """Third-person audit of accepted negatives: any fire/smoke sighting fails the batch."""
    if not audit_rows:
        return "not_done"
    if any(r.get("decision") == "contains_fire_or_smoke" for r in audit_rows):
        return "failed"
    if any(not r.get("decision") for r in audit_rows):
        return "incomplete"
    return "passed"


# ---------------------------------------------------------------- holdout and training selection
def split_holdout(accepted: list[dict], fraction: float, seed: int) -> None:
    """Whole groups to 'eval_holdout' (deterministic); the rest 'train_pool'.

    A group never straddles the two uses. Groups are stratified by their majority category
    so every category with more than one group is represented in the holdout.
    """
    rng = random.Random(seed)
    groups = defaultdict(list)
    for c in accepted:
        groups[c["group"]].append(c)
    by_cat = defaultdict(list)
    for g, items in groups.items():
        by_cat[Counter(c["category"] for c in items).most_common(1)[0][0]].append(g)
    for _cat, keys in sorted(by_cat.items()):
        keys.sort()
        rng.shuffle(keys)
        target, taken = fraction * sum(len(groups[g]) for g in keys), 0
        for g in keys:
            use = "eval_holdout" if taken < target and len(keys) > 1 else "train_pool"
            if use == "eval_holdout":
                taken += len(groups[g])
            for c in groups[g]:
                c["use"] = use


def select_training(pool: list[dict], cfg: SelectionConfig) -> list[dict]:
    """Fill bucket quotas up to cap_total; unused quota passes down the priority list."""
    rng = random.Random(cfg.seed)
    eligible = [c for c in pool if c.get("use") == "train_pool" and c["round"] in cfg.rounds]
    per_bucket = defaultdict(list)
    for c in eligible:
        per_bucket[bucket_of(c["category"], cfg.buckets)].append(c)
    for items in per_bucket.values():
        items.sort(key=lambda c: (-c["score"], c["path"]))
    chosen, group_count, carry = [], Counter(), 0
    for b in cfg.priority:
        quota = cfg.quotas.get(b, 0) + carry
        quota = min(quota, cfg.cap_total - len(chosen))
        items = per_bucket.get(b, [])
        hard = [c for c in items if c["selection"] == "hard"]
        cov = [c for c in items if c["selection"] == "coverage"]
        rng.shuffle(cov)
        n_cov = min(len(cov), round(quota * cfg.coverage_share))
        picked, ids = [], set()
        for src, limit in ((cov, n_cov), (hard, quota), (cov, quota)):
            for c in src:
                if len(picked) >= min(limit, quota):
                    break
                if id(c) in ids or group_count[c["group"]] >= cfg.max_per_group:
                    continue
                picked.append(c)
                ids.add(id(c))
                group_count[c["group"]] += 1
        for c in picked:
            c["bucket"] = b
        chosen += picked
        carry = quota - len(picked)
    if cfg.top_up and len(chosen) < cfg.cap_total:
        ids = {id(c) for c in chosen}
        for b in cfg.priority:
            items = per_bucket.get(b, [])
            hard = [c for c in items if c["selection"] == "hard"]
            cov = sorted(
                (c for c in items if c["selection"] == "coverage"), key=lambda c: c["path"]
            )
            rng.shuffle(cov)
            for c in hard + cov:
                if len(chosen) >= cfg.cap_total:
                    break
                if id(c) in ids or group_count[c["group"]] >= cfg.max_per_group:
                    continue
                c["bucket"] = b
                chosen.append(c)
                ids.add(id(c))
                group_count[c["group"]] += 1
    if len(chosen) > cfg.cap_total:
        raise MiningError("internal: cap exceeded")
    return chosen


def _share_report(final: list[dict], key, limit_share: float | None) -> dict:
    n = len(final)
    counts = Counter(key(c) for c in final)
    largest = counts.most_common(1)[0] if counts else (None, 0)
    out = {
        "counts": dict(sorted(counts.items())),
        "largest": largest[0],
        "largest_share": round(largest[1] / n, 4) if n else 0.0,
    }
    if limit_share is not None:
        out["limit"] = math.floor(limit_share * n + _EPS)
        out["ok"] = largest[1] <= out["limit"]
    return out


def finalize_selection(selected: list[dict], cfg: SelectionConfig) -> dict:
    """Apply the final-set rules to a selection (items carry 'bucket', 'group', 'selection').

    The final size N is the largest size, from the selection's size downwards, for which a
    subset satisfies every rule at once (all shares are relative to N):
      - minimum shares: each listed bucket keeps count >= share * N;
      - groups: at most floor(max_group_share * N) images per group (e.g. sequence);
      - supergroups: at most floor(max_supergroup_share * N) per supergroup (intersection).
    For each candidate N, images are removed one at a time from the most over-represented
    group (then supergroup), choosing within it coverage images before hard ones and then a
    seeded shuffle of the paths, and only images whose bucket stays at or above its minimum.
    Model scores never decide. If no N >= ``min_total`` works, nothing is selected.
    """
    rng = random.Random(cfg.seed)
    order = sorted(selected, key=lambda c: c["path"])
    rng.shuffle(order)
    rank = {id(c): (c["selection"] != "coverage", i) for i, c in enumerate(order)}
    sup = (
        (lambda c: supergroup_of(c["group"], cfg.supergroup_pattern))
        if cfg.supergroup_pattern
        else (lambda c: "")
    )
    g_share = cfg.max_group_share if cfg.max_group_share is not None else 1.0
    s_share = cfg.max_supergroup_share if cfg.max_supergroup_share is not None else 1.0
    base = sorted(selected, key=lambda c: rank[id(c)])
    sup_of = {id(c): sup(c) for c in base}
    bucket_n = Counter(c["bucket"] for c in base)

    def limits(n: int) -> tuple[dict, int, int]:
        need = {b: math.ceil(s * n - _EPS) for b, s in cfg.min_shares.items()}
        return need, math.floor(g_share * n + _EPS), math.floor(s_share * n + _EPS)

    def plausible(n: int) -> bool:
        need, lg, ls = limits(n)
        if any(bucket_n[b] < k for b, k in need.items()):
            return False
        groups = Counter(c["group"] for c in base)
        sups = Counter(sup_of[id(c)] for c in base)
        return (
            sum(min(v, lg) for v in groups.values()) >= n
            and sum(min(v, ls) for v in sups.values()) >= n
        )

    def attempt(n: int) -> tuple[list[dict], list[dict]] | None:
        need, lg, ls = limits(n)
        by_group: dict[str, list[dict]] = defaultdict(list)
        for c in base:
            by_group[c["group"]].append(c)
        g_cnt = Counter({k: len(v) for k, v in by_group.items()})
        s_cnt = Counter(sup_of[id(c)] for c in base)
        b_cnt = Counter(bucket_n)
        removed = []
        size = len(base)
        group_sup = {k: sup_of[id(v[0])] for k, v in by_group.items()}

        def order_key(k: str) -> tuple:
            # groups over the group cap first, then groups of a supergroup over its cap, then
            # the most over-represented group
            g_ex, s_ex = g_cnt[k] - lg, s_cnt[group_sup[k]] - ls
            return (g_ex <= 0, s_ex <= 0, -g_ex, -s_ex, k)

        while size > n:
            for grp in sorted((k for k in by_group if by_group[k]), key=order_key):
                victim = next(
                    (c for c in by_group[grp] if b_cnt[c["bucket"]] > need.get(c["bucket"], 0)),
                    None,
                )
                if victim is None:
                    continue
                sg = sup_of[id(victim)]
                reason = (
                    "group_cap"
                    if g_cnt[grp] > lg
                    else "supergroup_cap"
                    if s_cnt[sg] > ls
                    else "final_size"
                )
                by_group[grp].remove(victim)
                g_cnt[grp] -= 1
                s_cnt[sg] -= 1
                b_cnt[victim["bucket"]] -= 1
                size -= 1
                removed.append((victim, reason))
                break
            else:
                return None  # nothing removable keeps the minimums
        if max(g_cnt.values(), default=0) > lg or max(s_cnt.values(), default=0) > ls:
            return None
        kept = [c for c in base if c in by_group[c["group"]]]
        return kept, removed

    final, removed, n = [], [], min(len(base), cfg.cap_total)
    while n >= max(cfg.min_total, 1):
        res = attempt(n) if plausible(n) else None
        if res is not None:
            final, removed = res
            break
        n -= 1
    status = "ok" if final else "below_min_total"
    trimmed = [
        {
            "path": c["path"],
            "group": c["group"],
            "bucket": c["bucket"],
            "selection": c["selection"],
            "reason": reason,
        }
        for c, reason in removed
    ]
    n = len(final)
    bucket_counts = Counter(c["bucket"] for c in final)
    minimums = {
        b: {
            "share": round(bucket_counts[b] / n, 4) if n else 0.0,
            "count": bucket_counts[b],
            "required_share": s,
            "ok": n > 0 and bucket_counts[b] + _EPS >= s * n,
        }
        for b, s in sorted(cfg.min_shares.items())
    }
    return {
        "status": status,
        "selected": final,
        "n_before": len(selected),
        "n_after": n,
        "min_total": cfg.min_total,
        "trimmed": trimmed,
        "minimums": minimums,
        "groups": _share_report(final, lambda c: c["group"], cfg.max_group_share),
        "supergroups": (
            _share_report(final, sup, cfg.max_supergroup_share) if cfg.supergroup_pattern else None
        ),
    }
