# Data expansion plan: audit, shortlist and experiment design (October 2026)

Status: **plan only**. No external data has been downloaded and nothing has been trained
for this phase. The locked D-Fire test set was not evaluated, and no test predictions
were inspected. The only new measurement is a read-only perceptual-hash duplicate audit
of the raw D-Fire images (Section 2), which uses image content only, not model output.

Each statement is marked **[verified]** (checked in this repository, on disk, or in a
primary source), **[reported]** (stated by a source and not checked by us) or
**[unknown]**.

## 1. Repository audit

| Item | Finding |
| --- | --- |
| Code state | `main` at `555d4fb`; untracked `docs/experiment-summary-2026-10.md` [verified] |
| Data tooling | `firewatch.data.dfire` (split scan/validation), `firewatch.data.yolo` (label parsing, coordinate conversion), `firewatch.data.yolo_view` (sanitised view, change manifest), `scripts/prepare_data.py` [verified] |
| Integrity tooling | SHA-256 manifest of the raw dataset (`~/firewatch_runs/integrity/`), per-run `firewatch_run.json` with git state and weights/checkpoint hashes, test-set audit log (1 entry) [verified] |
| Missing before this phase | near-duplicate detection, source/sequence grouping, multi-source provenance manifest, class-mapping utility [verified] |
| Labels | YOLO txt, `0 = smoke`, `1 = fire`; Ultralytics maps `images/` to `labels/` by path; views use per-file symlinks and LF label files [verified] |
| Error analysis | `~/firewatch_runs/analysis/val_error_analysis_seed43_imgsz960/stage2_validator/` and `~/firewatch_runs/analysis/yolo26s_vs_n_960/` (summaries, per-instance CSVs, validator predictions for val) [verified] |
| Compute | login node `master` (32 CPU, 124 GB RAM); `gpu04` = 1 node, 2 × NVIDIA L40 (exclusive allocation); `gpu03` = 2 × A30; `/home` 10 TB, 92 % used, 836 GB free (shared) [verified] |
| Python packages | `PIL`, `cv2`, `numpy`, `torch` available; `imagehash`, `scipy`, `pandas`, `sklearn`, `faiss`, `open_clip` **not** installed [verified]; installing requires approval |
| Network | login node can reach GitHub, Crossref and Europe PMC; publisher pages (MDPI, Taylor & Francis) and Roboflow Universe returned HTTP 403 to automated fetches [verified] |

## 2. Finding: D-Fire's train, val and test splits are not source-disjoint

Measured with `scripts/audit_duplicates.py` on the raw images (21,527 files, 0
unreadable, 0 byte-identical files; output
`~/firewatch_runs/analysis/dedup_dfire_20261019T092427Z/`). Metric: 64-bit dHash
Hamming distance (Section 4.1).

Share of images with at least one **train** image within the given distance [verified]:

| Query split / source | n | d ≤ 0 | d ≤ 2 | d ≤ 4 | d ≤ 6 |
| --- | --- | --- | --- | --- | --- |
| val, AoF (fixed CCTV) | 1,187 | 0.529 | 0.835 | **0.912** | 0.945 |
| val, WEB | 1,704 | 0.025 | 0.089 | 0.156 | 0.209 |
| val, PublicDataset | 208 | 0.091 | 0.260 | 0.365 | 0.486 |
| val, all | 3,099 | 0.222 | 0.386 | **0.460** | 0.510 |
| test, AoF | 1,661 | 0.544 | 0.834 | **0.915** | 0.943 |
| test, WEB | 2,364 | 0.025 | 0.092 | 0.154 | 0.224 |
| test, PublicDataset | 281 | 0.103 | 0.281 | 0.427 | 0.566 |
| test, all | 4,306 | 0.230 | 0.391 | **0.465** | 0.524 |

Visual review (`review/` sheets plus a WEB-only sample):

- **AoF**: matches are frames of the **same fixed CCTV cameras** (same view, overlay and
  timestamp style), sometimes minutes apart and sometimes with different fire content.
  This is camera-level overlap, not byte duplication. A 9×8 hash captures scene layout,
  so it cannot separate "same moment" from "same camera, different moment".
- **WEB**: matches at d = 1–3 were **consecutive frames of one video** split between
  train and val (file numbers differing by 1–5). A sampled d = 5 match was a false
  positive (fire scene versus sunset).
- Consecutive file IDs alternate between train and val about 5,200 times but involve
  test only 3 times; the test split is a separate ID block yet shares cameras.

Consequences:

1. **Validation is optimistic** for fixed-camera scenes, and early stopping/model
   selection reward memorising camera backgrounds. All previous decisions used this
   validation set; their *relative* conclusions may still hold, but this is untested.
2. **The locked test result is likely optimistic too.** Our 46.5 % (test images with a
   train match at d ≤ 4) agrees with the 46.0 % reported for the D-Fire test split by
   the cross-dataset study [reported, Section 3.4]. The test result stays locked and
   unchanged; future reports should state this caveat. A clean-subset test re-evaluation
   would be a new look at the test set and is **not** proposed here.
3. The D-Fire file names carry **no camera, video or incident identifiers** [verified];
   grouping must be inferred from content.

## 3. External sources

### 3.1 D-Fire (current data)

| Field | Finding |
| --- | --- |
| Source | `github.com/gaia-solutions-on-demand/DFireDataset` (links to OneDrive and Kaggle) [verified] |
| Licence | CC0 1.0; the authors state the images are public-domain material they do not hold copyright over [verified, local `LICENSE`] |
| Content | 21,527 images; smoke 11,865 / fire 14,692 boxes; 9,838 background images [verified] |
| Provenance | prefixes AoF (fixed cameras, "Apaga o Fogo"), WEB, PublicDataset; no video/camera ids [verified]; surveillance videos available separately [reported] |

### 3.2 FireAndSmoke (Catargiu et al., Sensors 24(17):5597, 2024, PMC11398105)

| Field | Finding |
| --- | --- |
| Download | two public Roboflow projects; the repository's `DownloadFireDataset.py` contains public export links (no account needed for those links) [verified: script]; pages not retrievable automatically (403) |
| Licence | article is CC BY 4.0 [verified]; **dataset licence on Roboflow not verified** [unknown]; images come from YouTube videos and web images, whose rights are not addressed [reported] |
| Size | 22,970 images from ~1,200 YouTube videos and web images; split table 20,108 / 4,757 / 2,417 = 27,282 images (does not match 22,970; possibly augmented copies) [reported, unexplained] |
| Classes | fire, smoke, other; "other" = light sources and look-alikes (sunsets, clouds, street lamps, headlights, emergency lights, screens, reflections, bonfire glows) [reported] |
| Scene mix | day 15,812 / night 7,158; includes 3,138 drone images, 645 day + 1,421 night "other-only" images [reported] |
| Annotation | YOLOv8m pre-labels on all but 1,000 images, then manual review on Roboflow [reported] |
| Format | **resized to 640 × 640** before export [reported]; stretch versus letterbox unknown |
| Split | method not stated; frames of one video may span splits [unknown] |
| Overlap risk | includes "public datasets"; D-Fire inclusion not ruled out [unknown] |
| Relevance | night scenes and explicit hard negatives match our gaps (low-confidence fire, background FPs); 640 px resizing works against small-fire detail at 960 px training |

### 3.3 FASDD (Wang et al., Geo-spatial Information Science 28(2), 2025)

| Field | Finding |
| --- | --- |
| Download | Science Data Bank DOI 10.57760/sciencedb.j00104.00103 (page is script-rendered; contents not retrievable automatically) [verified: DOI resolves] |
| Licence | article CC BY 4.0 [verified: Crossref]; dataset licence [unknown]; a Roboflow mirror lists CC BY 4.0 [reported, third-party search result] |
| Size | 122,634 images: CV 95,314, UAV 25,097, RS 2,223; 52,073 negatives overall [reported] |
| Format | "four annotation formats" [reported; formats unknown] |
| Sources | surveillance cameras, drones, satellites, web, social media, "open-access fire datasets" [reported]; overlap with D-Fire likely but unquantified |
| Relevance | the CV subset is large and includes negatives; scene mix, resolution and label conventions [unknown] |

### 3.4 Cross-dataset methodology (Drones 10(8):635, 2026; CC BY 4.0)

From the abstract [verified via Crossref]: YOLOv8 trained on D-Fire and on FASDD_UAV lost
38 and 65 mAP@0.5 points when evaluated on the other corpus; a perceptual-hash audit
found near-duplicates of training images in **46.0 %** and **90.7 %** of the two test
sets; removing them lowered in-domain scores by 2.8 and 12.4 points. Lessons for us:
in-corpus test scores overstate transfer, near-duplicate audits are necessary before
comparing datasets, and fire degrades more than smoke across domains. Its UAV results
are not assumed to transfer to fixed CCTV.

## 4. Data-quality plan

### 4.1 Duplicates and grouping

1. **Exact**: SHA-256 of file bytes (implemented).
2. **Near**: 64-bit dHash, all pairs to d ≤ 10 reported, with scope labels and review
   sheets (implemented). Working threshold for "same scene" **d ≤ 4**, chosen from the
   review sheets; d = 5 already produced a false match. Re-confirm per source, because
   640 × 640 re-encodes (FireAndSmoke) change the hash statistics.
3. **Groups**: connected components of the d ≤ 4 graph approximate camera/video groups.
   Because one fixed camera chains thousands of frames, a component is treated as a
   *source group*, not a duplicate cluster.
4. **Embeddings** (only if dHash proves insufficient, e.g. for cropped or recoloured
   copies): requires installing a model or package, so it is deferred.
5. Nothing is deleted. Every decision is a column in the provenance manifest.

### 4.2 Leakage prevention

- **Test**: unchanged and locked. New training data must not contain any image within
  d ≤ 4 of a test image (checked against test image *content* only).
- **Validation**: propose a **source-disjoint validation protocol**: keep the current
  val split as "val-full" for continuity and define "val-clean" as val images with no
  train image within d ≤ 4. AoF retains only ~9 % of its val images, so val-clean
  over-represents web images; report both. A grouped re-split of train/val (by
  component) is the stronger fix but changes the baseline and needs approval.
- **External data**: assign whole source groups to train or to an external held-out
  set; drop or quarantine any external image within d ≤ 4 of D-Fire val or test.

### 4.3 Label policy for FireAndSmoke "other" (proposed, not applied)

| Case | Proposed handling | Reason |
| --- | --- | --- |
| Image with only `other` boxes | keep as a **negative image** (empty label file) | the deployed detector has no `other` class; these are exactly the hard negatives we lack |
| `other` boxes alongside fire/smoke | **drop the `other` boxes**, keep fire/smoke | for a two-class detector, a lamp or sunset *is* background; a detection there is correctly penalised |
| `other` box overlapping a fire/smoke box (IoU > 0) | **flag for review**, exclude from training until reviewed | ambiguous (for example bonfire glow beside flames) |
| All `other` boxes | **kept in the manifest** | enables a hard-negative false-positive metric on these regions |

Adding an `other` output class is not proposed: it changes the task and deployment
behaviour, and `other` annotation completeness is unknown.

### 4.4 Provenance manifest (per retained image)

`dataset`, `source_split`, `original_path`, `sha256`, `dhash`, `width`, `height`,
`source_group` (dHash component id), `nearest_dfire_val_d`, `nearest_dfire_test_d`,
`class_mapping_applied`, `boxes_in` / `boxes_out`, `decision`
(`train` / `external_holdout` / `quarantine` / `excluded`) and `reason`. The existing
dedup inventory already provides the first six columns.

## 5. Experiment design (staged; nothing launched)

**Controlled**: YOLO26n from `yolo26n.pt`, imgsz 960, batch 32, augmentation defaults,
same optimizer **pinned explicitly** to what `auto` chose for the baseline (MuSGD,
lr0 0.01), because `auto` switches with iteration count. Same evaluation code, seeds 42
and 43, L40.

**Training budget**: a larger dataset means more updates per epoch. Primary comparison
at an **equal number of optimizer updates** (the baseline's maximum, 442 × 100 =
44,200 at batch 32), with `epochs` set per arm so total updates match; patience scaled
in updates. Report updates, images seen and epochs per arm. An equal-epochs run is a
secondary analysis only.

**Selection and evaluation**: early stopping and `best.pt` on the same validation
definition for all arms (Section 4.2). The test set is not used.

| Stage | Arm | Purpose | Cost |
| --- | --- | --- | --- |
| 0 | — | val-clean metrics for existing checkpoints from saved validator predictions | CPU only |
| 1 | A: D-Fire only (reproduced only if Stage 0/val-clean changes the protocol) | control | 2 × ~1.5 h |
| 1 | B: D-Fire + FireAndSmoke (ground-level, deduplicated, policy 4.3) | main question | 2 × ~1.5–2 h |
| 2 | C: D-Fire + FASDD_CV subset | after access/licence verified | 2 × ~1.5–2 h |
| 3 | D: combined or hard-negative-only | only if B or C helps | TBD |

A single-seed run is exploratory only; a decision needs both seeds.

## 6. Evaluation criteria (to be fixed before Stage 1)

Image-level, validation only:

- **Primary (proposed)**: fire AP50–95 on val-clean, with a matched operating point
  reported alongside. The numerical acceptance thresholds should come from measured
  seed spread (0.003–0.005 so far) and from stakeholder requirements; no deployment
  target is assumed here.
- **Supporting**: fire recall/precision at the F1-optimal and 0.25 thresholds, fire
  AP75, small-fire recall and AP50, smoke metrics, false positives on hard-negative
  regions (FireAndSmoke `other` boxes, excluded from training), false alarms on empty
  images, day/night and indoor/outdoor where metadata exists, threshold sensitivity,
  latency and memory.
- **Cross-domain**: performance on each external held-out set.

Video-level (later, separate protocol): event-level recall, time to detection and false
alarms per hour on independent recorded CCTV footage. **Not available yet.** Image-level
metrics must not be presented as operational rates.

## 7. Implementation plan

| File | Status | Purpose |
| --- | --- | --- |
| `src/firewatch/data/dedup.py` | **added** | SHA-256, dHash, banded near-duplicate search, scopes, groups |
| `scripts/audit_duplicates.py` | **added** | read-only audit CLI: inventory, pairs, coverage, review sheets |
| `tests/test_dedup.py` | **added** | 8 tests (hash stability, brute-force equivalence, CLI read-only, refusals) |
| `docs/data-expansion-plan.md` | **added** | this plan |
| `scripts/val_clean_metrics.py` | proposed | Stage 0: metrics on val-clean from saved validator predictions |
| `src/firewatch/data/harmonise.py` | proposed after a sample is inspected | class mapping and policy 4.3 with review report |
| provenance manifest builder | proposed | joins inventory, groups, mapping and decisions |
| experiment configs | proposed after Stage 0 | pin optimizer and budgets per arm |

## 8. Resources (estimates)

- FireAndSmoke: ~27k images at 640 × 640, roughly 1–2 GB [estimate]. FASDD_CV: 95k
  images, size [unknown]; inspect metadata before any download.
- Dedup audit: D-Fire took 1 min 42 s on 8 CPU workers; ~150k images would take
  ~12 min plus pair search, which grows with near-duplicate density.
- GPU: about 1.5–2 h per YOLO26n run at equal updates on an L40; 2 seeds per arm.

## 9. Immediate next action

Stage 0 (CPU only, no download, no training, no test access): compute val-full and
val-clean metrics for the four existing 960 px checkpoints from their saved validator
predictions, using the d ≤ 4 train-match list from the dedup audit. This shows how much
the contamination affects validation scores and the YOLO26s decision, and fixes the
validation protocol for all later arms.

## 10. Uncertainties and risks

- dHash conflates "same camera" with "same moment"; finer grouping (higher-resolution
  hashes, timestamps from overlays, or embeddings) may be needed for AoF.
- val-clean is small and skewed towards web images; its estimates are noisier.
- Licences of FireAndSmoke and FASDD datasets are unverified; YouTube-frame rights are
  unclear. Use must stay non-commercial research until clarified.
- FireAndSmoke's 640 × 640 resizing and model-assisted labels may conflict with our
  resolution and annotation conventions.
- FASDD access may require registration; contents and formats are unverified.
- External sources probably include D-Fire images; dedup must run before any training.
- Earlier conclusions (960 px, YOLO26n over YOLO26s) were made on contaminated
  validation and should be rechecked in Stage 0.
