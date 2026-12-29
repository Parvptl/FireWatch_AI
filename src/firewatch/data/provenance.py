"""Provenance manifest for external images: one row per candidate image, one decision each.

The manifest is the only input through which external images can enter a training view
(firewatch.data.composite_view). It joins the source audit, the overlap screen, the mining
round and the merged reviews, and records *why* each image was or was not used.

Decisions:
    train          selected negative (or, later, a reviewed positive). A negative is approved
                   EITHER by two human reviewers (``review_final == accepted_negative``) OR by
                   the separate machine policy (``machine_policy ==
                   machine_policy_approved_negative`` with a 64-hex ``machine_policy_record``
                   and no human review at all). The two are never mixed on one row, the reason
                   string says which applied, and composite views must opt in explicitly to
                   machine-policy negatives: it is not equivalent to two-person approval.
                   The E3 automated screen uses the same columns with ``machine_policy ==
                   provisional_machine`` (machine-screened provisional negative, never
                   "verified"; scripts/screen_negatives.py, visual_screen.py, merge_reviews.py
                   --screen).
    eval_holdout   accepted negative held out (whole group) for category-wise evaluation
    quarantine     confirmed overlap: the source image, or another source image of its group,
                   matches D-Fire val/test or an evaluation-video frame
    overlap_review possible overlap that a human has not resolved yet (own or in the group)
    relabel_queue  a reviewer saw fire or smoke: never a negative
    excluded       reviewed but unsure / disagreement, or unreadable
    not_selected   not reviewed in this round, above the cap, or a positive (positives need
                   a reviewed positive manifest)

Groups are the union of the file-name group hint and dHash components within each source
(``merge_groups``), so near-identical frames with different names stay together.

Overlap evidence (``overlap_evidence``, a JSON list of [role, reference, method, distance,
matched_path]) is pooled per *source image* (``source_image``: all augmented copies of one
original) and then per source group (``classify_overlap``):

    confirmed  file-name match with a protected image (``name``), identical bytes, or plain
               dHash distance <= CONFIRM_DISTANCE to a reference image that is not a hub
    uncertain  any other admitted evidence: rotation-aware matches, plain distances above
               CONFIRM_DISTANCE (up to the screening threshold), matches to hub references
               (matched by source images of >= HUB_MIN_GROUPS different groups: sunsets,
               bright blobs, fog). Uncertain evidence holds the group for review; two
               reviewers can resolve it (``overlap_resolution``) as distinct or duplicate.
               Confirmed evidence cannot be resolved away.
    disputed   plain-dHash evidence that would confirm, but whose (reference, matched_path)
               is listed in ``overlap_dispute`` because a visual audit judged it false. It no
               longer confirms; the source image is held like an uncertain one until two
               reviewers resolve it. Name and identical-byte evidence cannot be disputed.

Precedence per row: own confirmed > group confirmed > own disputed / uncertain > group
uncertain > resolved distinct / clean. An image whose group holds confirmed overlap is
``group_confirmed`` even if its own evidence is only uncertain: reviewing it cannot release
it.

``validate`` recomputes this classification from the evidence columns, so a manifest whose
statuses or decisions were edited, or built without the classification, does not validate.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import NamedTuple

from firewatch.data.dedup import connected_groups, near_duplicate_pairs

DECISIONS = (
    "train",
    "eval_holdout",
    "quarantine",
    "overlap_review",
    "relabel_queue",
    "excluded",
    "not_selected",
)
ROLES = ("val", "test", "eval")
CONFIRM_DISTANCE = 2
HUB_MIN_GROUPS = 5
OVERLAP_STATUSES = (
    "clean",
    "confirmed",
    "group_confirmed",
    "uncertain",
    "disputed",
    "group_uncertain",
    "resolved_distinct",
)
USABLE_STATUSES = ("clean", "resolved_distinct")
MACHINE_POLICY_APPROVED = "machine_policy_approved_negative"
MACHINE_SCREEN_PROVISIONAL = "provisional_machine"
SINGLE_REVIEW_VERIFIED = "verified_single"  # E3′: one reviewer with sentinels and repeats
# Approvals other than two-person review, recorded in the ``machine_policy`` column (the name
# predates the single-reviewer protocol) -> approval basis.
MACHINE_APPROVALS = {
    MACHINE_POLICY_APPROVED: "machine_policy",
    MACHINE_SCREEN_PROVISIONAL: "provisional_machine",
    SINGLE_REVIEW_VERIFIED: "verified_single",
}
_RECORD_ID = re.compile(r"^[0-9a-f]{64}$")
_RESOLUTION = re.compile(r"^(distinct|duplicate); reviewers=([^,]+),([^,]+)$")
COLUMNS = [
    "dataset",
    "source_split",
    "original_path",
    "source_image",
    "sha256",
    "dhash",
    "width",
    "height",
    "category_in_source",
    "source_group",
    "label_kind",
    "boxes_smoke",
    "boxes_fire",
    "boxes_dropped",
    "nearest_val_d",
    "nearest_val_ref",
    "nearest_test_d",
    "nearest_test_ref",
    "nearest_eval_d",
    "nearest_eval_ref",
    "rotation_val_d",
    "rotation_val_ref",
    "rotation_test_d",
    "rotation_test_ref",
    "rotation_eval_d",
    "rotation_eval_ref",
    "name_match",
    "overlap_evidence",
    "overlap_status",
    "overlap_resolution",
    "overlap_dispute",
    "mining_round",
    "mining_model_sha256",
    "mining_max_conf",
    "review_final",
    "review_category",
    "use",
    "selected_bucket",
    "machine_policy",
    "machine_policy_record",
    "decision",
    "reason",
]


class ManifestError(ValueError):
    pass


def merge_groups(rows: list[dict], max_distance: int) -> None:
    """Set row['source_group'] = union of group hint, source image and within-source dHash
    components (augmented copies of one source image always share a group)."""
    parent: dict[int, int] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_hint = defaultdict(list)
    for i, r in enumerate(rows):
        by_hint[(r["dataset"], "hint", r["group_hint"])].append(i)
        if r.get("source_image"):
            by_hint[(r["dataset"], "image", r["source_image"])].append(i)
    for idx in by_hint.values():
        for j in idx[1:]:
            union(idx[0], j)
    by_ds = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("dhash") not in (None, ""):
            by_ds[r["dataset"]].append(i)

    class _R:  # minimal record for near_duplicate_pairs
        __slots__ = ("dhash",)

        def __init__(self, h):
            self.dhash = h

    for idx in by_ds.values():
        recs = [_R(int(rows[i]["dhash"], 16)) for i in idx]
        for comp in connected_groups(len(recs), near_duplicate_pairs(recs, max_distance)):
            for j in comp[1:]:
                union(idx[comp[0]], idx[j])
    for i, r in enumerate(rows):
        root = find(i)
        r["source_group"] = f"{rows[root]['dataset']}:g{root:06d}"


def _d(v) -> int | None:
    return None if v in (None, "") else int(v)


def source_image_key(r: dict) -> str:
    return r.get("source_image") or f"{r['dataset']}:{r['original_path']}"


def row_evidence(r: dict, threshold: int) -> set[tuple]:
    """(role, reference, method, distance, matched_path) items admitted for one row.

    Reads ``overlap_evidence`` and, so that hand-built rows cannot hide a match, the summary
    columns ``nearest_<role>_d`` (plain, admitted up to ``threshold``), ``rotation_<role>_d``
    and ``name_match``.
    """
    ev = set()
    for item in json.loads(r.get("overlap_evidence") or "[]"):
        role, ref, method, d, path = item
        if method == "plain" and int(d) > threshold:
            continue
        ev.add((role, ref, method, int(d), path))
    for role in ROLES:
        for method, col in (("plain", "nearest"), ("rotation", "rotation")):
            d = _d(r.get(f"{col}_{role}_d"))
            if d is None or (method == "plain" and d > threshold):
                continue
            ref, _, path = (r.get(f"{col}_{role}_ref") or "").partition(":")
            ev.add((role, ref, method, d, path))
    for item in filter(None, (r.get("name_match") or "").split(";")):
        role, ref, path = item.split(":", 2)
        ev.add((role, ref, "name", 0, path))
    return ev


def parse_resolution(text: str) -> str | None:
    """'distinct'/'duplicate' for a well-formed two-reviewer resolution, else None."""
    m = _RESOLUTION.match((text or "").strip())
    if not m or m.group(2).strip() == m.group(3).strip():
        return None
    return m.group(1)


def parse_dispute(text: str) -> set[tuple[str, str]]:
    """(reference, matched_path) pairs listed in an ``overlap_dispute`` cell."""
    return {tuple(x.split(":", 1)) for x in filter(None, (text or "").split(";"))}


class OverlapResult(NamedTuple):
    status: dict[str, str]  # per original_path
    own: dict[str, str]  # per source image: clean/confirmed/uncertain/disputed/resolved_distinct
    hubs: set[str]  # hub reference paths


def classify_overlap(rows: list[dict], threshold: int) -> OverlapResult:
    """Overlap status per row and per source image; pure, rows need source_group.

    See the module docstring for the rules.
    """
    ev_by_si: dict[str, set] = defaultdict(set)
    groups_of_si: dict[str, set] = defaultdict(set)
    disputed: dict[str, set] = defaultdict(set)
    resolution = {}
    for r in rows:
        si = source_image_key(r)
        ev_by_si[si] |= row_evidence(r, threshold)
        groups_of_si[si].add(r["source_group"])
        disputed[si] |= parse_dispute(r.get("overlap_dispute", ""))
        res = parse_resolution(r.get("overlap_resolution", ""))
        if res:
            resolution[si] = res
    groups_by_ref = defaultdict(set)
    for si, ev in ev_by_si.items():
        for _, _, method, _, path in ev:
            if method in ("plain", "rotation") and path:
                groups_by_ref[path] |= groups_of_si[si]
    hubs = {p for p, g in groups_by_ref.items() if len(g) >= HUB_MIN_GROUPS}
    own = {}
    for si, ev in ev_by_si.items():
        strong = {
            (ref, p)
            for _, ref, m, d, p in ev
            if m in ("name", "same_bytes")
            or (m == "plain" and d <= CONFIRM_DISTANCE and p not in hubs)
        }
        hard = any(m in ("name", "same_bytes") for _, _, m, _, _ in ev)
        if resolution.get(si) == "duplicate" or hard or strong - disputed[si]:
            own[si] = "confirmed"
        elif resolution.get(si) == "distinct" and ev:
            own[si] = "resolved_distinct"
        elif strong:
            own[si] = "disputed"
        elif ev:
            own[si] = "uncertain"
        else:
            own[si] = "clean"
    group_state = defaultdict(set)
    for si, st in own.items():
        for g in groups_of_si[si]:
            group_state[g].add(st)
    out = {}
    for r in rows:
        st = own[source_image_key(r)]
        g = group_state[r["source_group"]]
        if st != "confirmed" and "confirmed" in g:
            st = "group_confirmed"
        elif st in ("clean", "resolved_distinct") and g & {"uncertain", "disputed"}:
            st = "group_uncertain"
        out[r["original_path"]] = st
    return OverlapResult(out, own, hubs)


_OVERLAP_REASONS = {
    "confirmed": ("quarantine", "confirmed overlap: this source image matches a protected image"),
    "group_confirmed": (
        "quarantine",
        "confirmed overlap: another source image of its source group matches a protected image",
    ),
    "uncertain": ("overlap_review", "possible overlap of this source image, not yet reviewed"),
    "disputed": (
        "overlap_review",
        "automated confirmation disputed by visual audit, awaiting two-reviewer review",
    ),
    "group_uncertain": (
        "overlap_review",
        "possible overlap of another source image of the same source group, not yet reviewed",
    ),
}


def approval_basis(r: dict) -> str | None:
    """'human', 'machine_policy', 'provisional_machine' or None (not approved, or both
    mechanisms on one row)."""
    human = r.get("review_final") == "accepted_negative"
    machine = bool(r.get("machine_policy"))
    if human and not machine:
        return "human"
    if (
        machine
        and not r.get("review_final")
        and r.get("machine_policy") in MACHINE_APPROVALS
        and _RECORD_ID.match(r.get("machine_policy_record") or "")
    ):
        return MACHINE_APPROVALS[r["machine_policy"]]
    return None


def decide(rows: list[dict], threshold: int) -> None:
    """Assign overlap_status, decision and reason to every row (in place).

    Overlap is decided per source image and applied to its whole source group (see
    ``classify_overlap``); it takes precedence over every review outcome.
    """
    status = classify_overlap(rows, threshold).status
    for r in rows:
        r["overlap_status"] = status[r["original_path"]]
        if r["overlap_status"] in _OVERLAP_REASONS:
            r["decision"], r["reason"] = _OVERLAP_REASONS[r["overlap_status"]]
        elif r.get("review_final") == "relabel_queue":
            r["decision"], r["reason"] = "relabel_queue", "reviewer saw fire or smoke"
        elif r.get("selected_bucket"):
            basis = approval_basis(r)
            if basis is None or r.get("label_kind") != "negative":
                raise ManifestError(f"{r['original_path']}: selected but not an accepted negative")
            r["decision"] = "train"
            r["reason"] = {
                "human": f"selected ({r['selected_bucket']})",
                "machine_policy": f"selected ({r['selected_bucket']}) by machine policy; "
                "NO human review",
                "provisional_machine": f"selected ({r['selected_bucket']}): machine-screened "
                "provisional negative (E3 screen); NO human review",
                "verified_single": f"selected ({r['selected_bucket']}): verified by a single "
                "reviewer (E3′); not two-person review",
            }[basis]
        elif r.get("label_kind") == "positive":
            r["decision"] = "not_selected"
            r["reason"] = "positive: enters training only through a reviewed positive manifest"
        elif r.get("use") == "eval_holdout":
            r["decision"], r["reason"] = "eval_holdout", "accepted negative, held-out group"
        elif r.get("review_final") in ("excluded", "pending"):
            r["decision"], r["reason"] = "excluded", f"review: {r['review_final']}"
        else:
            r["decision"] = "not_selected"
            r["reason"] = (
                "accepted, above cap/quota"
                if r.get("review_final") == "accepted_negative"
                else "not reviewed in this round"
            )
    # dHash merging can join a training image's group with a held-out group: keep the
    # holdout clean and drop those training images instead.
    holdout_groups = {r["source_group"] for r in rows if r["decision"] == "eval_holdout"}
    for r in rows:
        if r["decision"] == "train" and r["source_group"] in holdout_groups:
            r["decision"] = "not_selected"
            r["reason"] = "source group also holds eval_holdout images (after dHash merging)"


def validate(rows: list[dict], threshold: int, cap: int | None = None) -> list[str]:
    """Problems that must block a training view (empty list = valid)."""
    problems = []
    seen = set()
    groups_by_use = defaultdict(set)
    try:
        status = classify_overlap(rows, threshold).status
    except (KeyError, ValueError, TypeError) as exc:  # malformed evidence columns
        return [f"overlap evidence cannot be read: {exc!r}"]
    for r in rows:
        st = status[r["original_path"]]
        if r.get("overlap_status") != st:
            problems.append(
                f"{r['original_path']}: overlap_status {r.get('overlap_status')!r} != {st!r}"
            )
        if r.get("decision") in ("train", "eval_holdout") and st not in USABLE_STATUSES:
            problems.append(f"{r['original_path']}: {r['decision']} image with overlap {st}")
        if r.get("decision") not in DECISIONS:
            problems.append(f"{r.get('original_path')}: invalid decision {r.get('decision')!r}")
        if r["original_path"] in seen:
            problems.append(f"{r['original_path']}: duplicate row")
        seen.add(r["original_path"])
        if r.get("decision") in ("train", "eval_holdout"):
            groups_by_use[r["decision"]].add(r["source_group"])
        if r.get("decision") == "train":
            for k in ("nearest_val_d", "nearest_test_d", "nearest_eval_d"):
                d = _d(r.get(k))
                if d is not None and d <= threshold and st != "resolved_distinct":
                    problems.append(f"{r['original_path']}: train image with {k}={d}")
            if r.get("label_kind") == "negative" and approval_basis(r) is None:
                problems.append(
                    f"{r['original_path']}: negative without two-reviewer acceptance or a valid "
                    "machine-policy record"
                )
        if r.get("machine_policy") and approval_basis(r) not in MACHINE_APPROVALS.values():
            problems.append(f"{r['original_path']}: malformed or mixed machine-policy approval")
    both = groups_by_use["train"] & groups_by_use["eval_holdout"]
    if both:
        problems.append(f"{len(both)} source group(s) in both train and eval_holdout")
    n_train = sum(r.get("decision") == "train" for r in rows)
    if cap is not None and n_train > cap:
        problems.append(f"{n_train} train images exceed the cap {cap}")
    return problems
