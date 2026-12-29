# Data expansion pipeline (Stage 3): external data, hard negatives, E0′/E1

FireWatch is an academic course project engineered with production practices. This document
describes how external datasets enter training, how hard negatives are mined and reviewed,
and how the first controlled comparison (E0′ vs E1) is prepared. Nothing here trains a model.

## Policy

- **Academic-use datasets are in scope.** A missing commercial licence is recorded, not
  disqualifying. Each source's terms, attribution and no-redistribution conditions bind us.
  Sources and tiers are in `configs/sources.yaml`:
  - A: open licence;
  - B: research use on request or academic-only;
  - C: published for research with no formal licence;
  - D (not usable): no access.
- **Never in Git** (the repository is public): datasets, frames, crops, contact sheets, review
  packages, manifests and weights trained on tier B/C data. Data lives in `~/datasets`;
  outputs live in `~/firewatch_runs`.
- **Protected and untouched:** D-Fire raw data, `dfire_view_v2`, the deployed checkpoint, the
  application and its config, and the locked test set and its audit log. The test set is used
  only as a set of *image hashes* in the overlap screen. No model is run on it.
- **Evaluation and diagnostic data are never trained on.** The professor's video is diagnostic
  only.
- **Write "academic prototype".** Deployment claims require the evidence levels of the Stage 2
  report.

## Directory layout

```
~/datasets/external/<source>/{archives,raw}/, SOURCE.json, integrity.tsv, terms/
~/datasets/eval_videos/<source>/ (+ gt/<source>.csv)
~/datasets/views/dfire_c1v2/            E0' view (built)
~/datasets/views/dfire_c1v2_e1/         E1 view (only after a validated manifest)
~/firewatch_runs/analysis/stage3_*/     audits, overlap screens, mining, reviews, manifests
```

## Workflow

1. **Acquire and register** each source. Downloads are checked against published checksums.
   Each source gets archive SHA-256 values, safe extraction, a read-only `raw/`,
   `integrity.tsv` and `SOURCE.json` (URL, date, method, terms, tier, citation):

       python scripts/register_source.py --source firesmokedataset_v3 --archive ... --url ... \
           --method browser_scp --licence "..." --tier C --citation "..."

2. **Audit** each source: format, image counts, class and box statistics, dimensions, a
   day/night proxy, group hints, and seeded contact sheets per category:

       python scripts/audit_source.py --source firesmokedataset_v3 --out ~/firewatch_runs/analysis/...

   Categories are `positive`, `other_only`, `empty` and `unlabelled`. `other_only` and `empty`
   images are *candidates*, never negatives by default.

3. **Overlap screen.** Run each candidate pool against the protected sets: D-Fire validation
   (original val + C1 v2 val), D-Fire test (content hashes only) and the 1 frame/s caches of
   all evaluation videos (`scripts/extract_video_frames.py`):

       python scripts/check_overlap.py --query fas=<raw> --reference dfire_val=<inventory.csv> \
           --restrict dfire_val=<protected list> ... --mirror --rotation-search --out ...

   - `--rotation-search` adds the rotation-aware screen, required for sources whose registry
     entry lists `screens: [.., rotation]` (the Roboflow FireAndSmoke exports: flip plus
     ±20° rotation).
   - Plain dHash finds only about 10 % of copies rotated by 10°. On name-confirmed D-Fire
     copies in FireAndSmoke v3, the rotation screen finds 97 % at distance ≤ 2 and 100 % at
     ≤ 4.

   dHash is a **screening signal, not proof of independence**:
   - review the nearest-pair sheets (`review/nearest_<ref>_dNN.png`,
     `review/rotation_<ref>_dNN.png`) at every distance before trusting a "no overlap" result;
   - keep source-video groups intact (step 6).

4. **Mine** with the deployed checkpoint:

       python scripts/mine_hard_negatives.py --round r1 --records fas=.../records.csv \
           --records lfdn=... --weights ~/firewatch_runs/baseline_imgsz960/weights/best.pt ...

   - The review set is every image the model fires on at ≥ 0.10 ("hard"), plus a seeded random
     20 % of the rest ("coverage").
   - Coverage is kept so the reviewed set is representative and the pool's hard rate is
     estimated without bias.
   - `mining_report.json` reports hard rates per source, luma band and cue, and a
     sampling-bias table (pool vs selection).

5. **Two-person blind review.** Reviewers see shuffled opaque IDs with clean images (no model
   boxes) in `review/review.html`, or the sheets plus CSV.
   - Each image gets a decision (`no_fire_smoke` / `contains_fire_or_smoke` / `unsure`) and a
     category.
   - Reviewer names are configurable (`--reviewers`).
   - **An image becomes a background candidate only if both reviewers say `no_fire_smoke`.**
     Any fire or smoke sighting sends it to the relabel queue.

   Then merge:

       python scripts/merge_reviews.py --round <candidates.csv> <review_A.csv> <review_B.csv> \
           --config configs/mining/e1_selection.yaml --audit <audit.csv> --out ...

   - A third person audits a seeded sample of accepted negatives. Any genuine fire or smoke
     fails the batch, and no training negatives are selected until the audit passes.
   - Whole groups are held out (20 %) as a **category-wise evaluation set**.
   - The rest fill bucket quotas up to `cap_total`: 1,500 for E1, and a different cap or
     balance for later runs via a copied config (e.g. `e1wide_selection_example.yaml`, 3,000).
   - At most `max_per_group` images come from one source group.
   - Re-mined rounds (`r2`, …) with a newer model are added through `rounds`.
   - The report gives per-category acceptance and model hit rates, kappa, and bias tables.

6. **Provenance manifest.** One row per image of the source (positives included), with
   group-wide exclusion:

       python scripts/build_manifest.py --records ... --overlap ... --val-refs ... \
           --test-refs ... --eval-refs ... --name-refs dfire_val=<list> --name-refs \
           dfire_test=<list> [--overlap-resolutions ...] --candidates ... --decisions ... \
           --cap 1500 --out ...

   - Groups are the union of file-name hints, source images (all augmented copies of one
     original) and within-source dHash components.
   - Evidence is pooled per source image:
     - **Confirmed:** a file-name match with a protected image, identical bytes, or plain
       distance ≤ 2 to a reference that is not a hub. The whole group is quarantined.
     - **Uncertain:** rotation-only matches, plain distance 3–4, and matches to hub
       references (images matched by ≥ 5 groups, e.g. sunsets, bright blobs, fog). The whole
       group gets `overlap_review` until two reviewers resolve the case in
       `--overlap-resolutions` (`distinct` or `duplicate`). Confirmed cases cannot be
       resolved away.
     - **Disputed:** a plain-dHash confirmation that a visual audit judged false can be listed
       in `--disputes` (with the earlier verdict). It then holds the image like an uncertain
       one instead of quarantining it; it never releases anything by itself. File-name and
       identical-byte matches cannot be disputed.
     - A group holding any confirmed overlap is quarantined as a whole, including members whose
       own evidence is only uncertain.
   - Every row keeps its evidence, status and reason. `overlap_cases.csv` is the review queue
     and audit trail. `exclude_from_mining.txt` feeds `mine_hard_negatives.py --exclude-list`.
   - Overlap review (two reviewers, blind to distances and model outputs):

         python scripts/overlap_review.py package --manifest <manifest dir> \
             --reviewers <A> <B> --out <package>
         python scripts/overlap_review.py merge --package <package> \
             --review review_A.csv review_B.csv --out <merged>

     Verdicts: `same_image`, `same_video`, `different`, `uncertain`. Both `different` gives
     `distinct`; both `same_*` gives `duplicate`; anything else stays unresolved (excluded).
     Feed `<merged>/resolutions.csv` back as `--overlap-resolutions`.
   - The tool refuses a source whose required `screens` were not run.
   - `validate` (also run by the composite view builder) recomputes the overlap status from
     the evidence columns. A hand-edited manifest that trains on an excluded image or its
     group does not validate.

7. **Composite view** from the experiment config. It refuses to build unless the manifest
   SHA-256 matches, the manifest validates, files are unchanged, external images go to train
   only, the cap holds, and the train background share is ≤ 0.5:

       python scripts/build_composite_view.py --config configs/e1_hardneg.yaml

8. **Preflight and dry-run.** Preflight re-verifies composite views: no test split, split
   contents match the manifest digests, no external image outside train, no dangling links.

       python scripts/train.py --config configs/e1_hardneg.yaml --data <view>/data.yaml --dry-run

## Machine-policy negatives (Stage 6, no human review)

When human review is not available, negatives can be approved by an explicit machine policy
instead of `scripts/merge_reviews.py`:

    python scripts/build_manifest.py ... --machine-policy machine_policy_input.csv --out ...

- Each row names one canonical copy per source image with a 64-hex `machine_policy_record`
  (the SHA-256 of its JSON decision record).
- The manifest sets `machine_policy = machine_policy_approved_negative`. `review_final` stays
  empty: the image was never reviewed by people.
- The train reason says "by machine policy; NO human review". `validate` refuses rows that
  mix both mechanisms or carry a malformed record.
- Overlap exclusions still take precedence.
- A composite view uses such rows only when its config sets
  `allow_machine_policy_negatives: true`. The view manifest reports `extra.by_approval_basis`.
- This is not equivalent to two-person approval.
- Continued-training configs that use it: `configs/e0p_cont_r1.yaml` and
  `configs/e1_cont_r1.yaml`.
- **E3 does not allow it.** E3 negatives need two-person review and the audit.

## E3: final-set rules and validation guard

These are the E3 (light-source negatives) additions. Earlier configs behave exactly as before.

- **Review category `light_streak`.** It joins `vehicle_rear_light`, `headlight_glare` and
  `wet_road_reflection`. Every review category must belong to a bucket in the selection config
  (the E1 configs put `light_streak` in `vehicle_lights_reflections`).
- **Final-set rules** (`firewatch.data.mining.finalize_selection`, applied by
  `merge_reviews.py` when the selection config sets any of them):
  - `min_shares`: the minimum share per bucket;
  - `max_group_share`: the per-group cap (e.g. a sequence);
  - `supergroup_pattern` with `max_supergroup_share`: the cap per supergroup (e.g. an
    intersection);
  - `min_total`.

  All shares are relative to the **final** size N.
  - N is the largest size at which every rule holds together.
  - Images are removed from the most over-represented group first, coverage images before hard
    ones, then by a seeded order; model scores never decide.
  - Below `min_total`, nothing is selected and the exit code is 1.
  - With `top_up: true`, capacity left by short buckets is filled from the others.
  - The run writes `final_checks.json` and `trimmed.csv`.
  - E3-B config: `configs/mining/e3b_aau_selection.yaml`.
- **Fixed-confidence metrics.** `scripts/evaluate.py --fixed-conf 0.35` adds per-class
  precision and recall at that confidence (one-to-one matching, IoU ≥ `--match-iou` 0.5) under
  `metrics.fixed_conf`.
- **Validation guard.** `scripts/check_val_guard.py --reference <deployed metrics.json>
  --candidate <seed metrics.json> ...` compares each seed with the deployed model on val.
  - A seed passes if its mAP50-95 drop is ≤ 0.010 and its fire recall at 0.35 drops by
    ≤ 0.02.
  - The arm fails if any seed fails (exit 1).
  - Evaluations with different data, imgsz, NMS or match IoU are refused.
- **Checkpoint policy.** `train.checkpoint: last` (requires `patience: 0`) makes the final epoch
  the run's model. The run record then names `selected_checkpoint` and its SHA-256.
  `configs/e3a_ft.yaml` is the E3-A control with the fixed schedule.

## E3: automated negative screen (no human reviewers)

Two independent human reviewers are not feasible for this project, so E3 replaces the
two-person review with an automated screen. It was approved on 2026-11-01 (E3 pre-registration,
P0).

**Statuses.** A machine screen can only make a negative `provisional_machine`, never
`verified`. Anything that fails, is inconclusive or cannot be computed is excluded. The rules
and thresholds are the constants in `firewatch.data.screening`.

| Step | Tool | What it does |
| --- | --- | --- |
| P1 / P2 | `scripts/detect_frames.py` | Runs the fire detector, and the COCO explainer with `--light-blobs` (vehicles, traffic lights, saturated blobs), over a frame list. It writes detections.jsonl in the miner's format plus per-box statistics, with a `.meta.json` holding the weights hash. |
| Q1 | `scripts/validate_explainer.py` | Explainer vehicle recall against the source's own road-user annotations, per lighting. The vehicle rule stays on only where recall is ≥ 0.80. |
| Q2 / P7 | `scripts/canary_screen.py` | On D-Fire **train** positives, the share of real fire/smoke boxes the rules would explain away. Passes at ≤ 2 % (random 500) and ≤ 5 % (vehicle-overlap subset, gated from 50 boxes). Only `train/images` paths are accepted. |
| mining | `scripts/mine_hard_negatives.py --detections <P1> --no-review-package` | Selects hard and coverage candidates exactly as before, without a human review package. |
| P3–P5 | `scripts/screen_negatives.py` | Every fire box ≥ 0.10 needs one explanation, under the rules tightened after the first Q2 failure (passed on an independent re-test on 2026-11-01): a small vehicle light at a vehicle-light position (daytime only, per Q1), a reflection from a separate small source, a thin isolated streak, or a steady static light. A smoke box ≥ 0.10 is never explained. A persistent unexplained track (≥ 10 s) excludes the frames within ±10 s; growth or rising smoke rejects the whole sequence. It refuses to run unless Q2 passed. |
| P6 | `scripts/visual_screen.py build` / `merge` | A blind visual screen by a fresh AI subagent (not a human) given only `handout/`, with 10 % sentinel positives mixed in. One sentinel marked `no_fire_smoke` invalidates the screen (exit 1, nothing admitted). |
| selection | `scripts/merge_reviews.py --screen <screen_final.csv>` | The same quotas, final-set rules and `min_total`. It writes `screened.csv` and `machine_policy.csv` (no decisions.csv) and refuses an invalid visual screen. |
| manifest / view | `scripts/build_manifest.py --machine-policy machine_policy.csv` | Rows get `machine_policy = provisional_machine`, with the SHA-256 of screen_final.csv as the record id. Views need `allow_machine_policy_negatives: true` and report `extra.by_negative_status`. |

Every step runs only with separate approval. The protocol and its limitations are in
`~/firewatch_runs/analysis/e3_automated_screening_proposal_20261101T135636Z/PROTOCOL_PROPOSAL.md`.

## E0′ and E1: one variable

| | E0′ | E1 |
| --- | --- | --- |
| Data | C1 v2 train (14,676) | C1 v2 train + ≤ 1,500 reviewed negatives |
| Model selection | C1 v2 val_calib (1,229) | same |
| Reported | val_eval (1,277), Track B videos, category holdout | same |
| Initialisation | COCO `yolo26n.pt` | same |
| imgsz / batch / seeds | 960 / 32 / 42, 43 | same |
| Optimizer | `auto`: MuSGD(lr=0.01, momentum=0.9), because ceil(N/64)·epochs > 10,000 | same (verified from the log) |
| Update budget | ceil(14,676/32)·100 = 45,900 batches | epochs from `scripts/update_budget.py` (≈ 91 for 16,176 images) |

**C1 v2 is a reduced-leakage control, not a leakage-free split.** It failed its acceptance
review: about 48 % of its web/public validation images still have a same-video training image,
and it has no fixed-camera fire. It keeps E0′ and E1 comparable; its absolute numbers are
in-distribution checks.

After training, `scripts/compare_runs.py` reads both runs' `args.yaml`, run records and logs. It
fails unless seeds, initialisation hash, settings, **the optimizer line actually printed by
Ultralytics**, the update budget (±1 %) and the validation split all match.

## Later experiments

### E1 variants (no code changes)

- **3,000 negatives** (E1-wide): copy `configs/mining/e1_selection.yaml` and raise `cap_total`
  and the quotas. Keep the background share ≤ 0.5. If that cannot hold, replace the easiest
  D-Fire backgrounds one for one and report it as a second variable.
- **Category balance:** change the quotas and priority.
- **Re-mined negatives:** mine round `r2` with the E1 model on the remaining pool and new
  sources, review it, and add `r2` to `rounds`.

### E2: positive-data expansion

E2 adds reviewed **positives** to E1's data. Its purpose is recall on the hard positive cases
the current model and D-Fire cover poorly. Every slice below is both a **training target** and a
**separately reported evaluation stratum**, measured on held-out groups (and on Track B video
events where available) for E0′, E1 and E2.

| Slice | Definition (measured on reviewed boxes) | Candidate sources (to audit) | E2 metric |
| --- | --- | --- | --- |
| Small / distant fire | fire box < 32 px at 960 px model scale, or < 0.1 % of the image | LFDN (long-range ONFIRE frames), FireAndSmoke "far" scenes | small-fire recall at the deployed threshold; AP50 for small boxes |
| Early fire | first seconds of a fire in a video, or a small flame without a developed plume | video-derived frames (FIRESENSE/KMU are evaluation only); LFDN frames near the ignition time | event recall and delay on positive videos with annotated start times |
| Faint smoke | low-contrast, thin or transparent smoke (reviewer tag) | LFDN smoke (159 ONFIRE smoke-only videos, mostly distant), FireAndSmoke thin smoke | faint-smoke recall; smoke false alerts on steam/fog negatives |
| Night fire | luma proxy plus reviewer tag "night" | FireAndSmoke night fire-only (1,228) and fire+smoke (2,657) | night fire recall vs day; night false alerts on vehicle lights |
| Indoor fire | reviewer tag "indoor" | FireAndSmoke interior scenes; further academic sources as found | indoor recall |
| Industrial fire | reviewer tag "industrial" (plant, warehouse, machinery, stacks) | further academic or permitted surveillance footage (documented gap) | industrial recall; steam/exhaust false alerts (RISE) |

Rules for E2:

1. Positives enter through the same pipeline: audit, overlap screen, groups, manifest. Each
   positive image also needs **two-reviewer label verification**. Every visible fire and
   smoke instance must be boxed under D-Fire's box conventions (checked on 200 overlays per
   source), with no unlabelled flame and no box on look-alikes.
2. Class-map conflicts (for example a source boxing whole fire regions where D-Fire boxes
   individual flames) are resolved by a recorded per-source rule, or the source is excluded.
3. Caps per slice keep any one source below about 20 % of train. Total background share stays
   ≤ 0.5.
4. Equal update budget against E1. The only new variable is the positives.
5. Accept E2 only if recall improves in the target slices beyond the seed spread, without
   giving back E1's false-alert gains.

### New sources

New academic datasets or permitted surveillance footage can be added at any time when they
address a documented gap (e.g. industrial scenes, rain, Indian traffic):

1. add a `configs/sources.yaml` entry (role, tier, class map, citation);
2. register and audit the source;
3. screen it for overlap;
4. mine or review it;
5. include it through the manifest.

No pipeline code changes are needed for YOLO, VOC or COCO layouts.

## Evaluation (Track B, primary)

**Primary metrics:**
- positive-video **event recall** (and detection delay);
- negative-video **false alerts per hour**.

Both are computed by record-once/replay with the application's own event logic
(`fp_video_analysis.py` in the Stage 2 analysis directory).

**Videos:** FIRESENSE, KMU, MIVIA-SDD (on request) and RISE (steam clips), plus the professor's
video as a diagnostic.

**Secondary:** the image-level category holdout (false positives per image per confuser
category) and C1 v2 val_eval.

**Citations** (keep in every report that uses a source) are in `configs/sources.yaml`.
