# Project architecture

## Goal

Detect fire and smoke in CCTV frames and still images: an object detector
trained on D-Fire (YOLO-format boxes, classes `smoke` and `fire`), later applied
to video streams.

## Current layout

```
configs/baseline.yaml            dataset, prepare and train settings
configs/smoke_test.yaml          extends baseline: 2 epochs, full train split
configs/sources.yaml             external data sources: role, licence tier, class map, citation
configs/e0p_c1v2.yaml            E0': reduced-leakage control on the C1 v2 split
configs/e1_hardneg.yaml          E1: E0' + <= 1,500 reviewed hard negatives (train only)
configs/mining/*.yaml            hard-negative selection: cap, quotas, holdout, rounds
constraints/cluster-torch.txt    pins torch/torchvision during pip installs
src/firewatch/
  data/yolo.py                   YOLO label parsing, coordinate conversion
  data/dfire.py                  split scanning / validation
  data/yolo_view.py              sanitised, linked training view + manifest
  data/dedup.py                  exact (SHA-256) and near-duplicate (dHash) detection
  data/sources.py                external dataset readers (YOLO/VOC/COCO), class maps
  data/mining.py                 hard-negative selection, review merging, quotas
  data/provenance.py             provenance manifest: groups, decisions, validation
  data/composite_view.py         D-Fire split lists + train-only reviewed external images
  training/options.py            CLI/config resolution and validation
  training/preflight.py          pre-import checks: data YAML, weights, output paths
  training/metadata.py           provenance: git, versions, GPU, hashes
  training/runner.py             Ultralytics training (lazy import, offline mode)
  training/budget.py             equal optimizer-update budgets, auto-optimizer prediction
  evaluation/evaluate.py         Ultralytics validation, per-class metrics, test guard
  utils/config.py                YAML loading with `extends:`
  utils/paths.py                 path expansion, "outside the repo" checks
scripts/prepare_data.py          validate; --output-dir builds the view
scripts/audit_duplicates.py      read-only duplicate/leakage audit across splits and datasets
scripts/register_source.py       verify, extract and record a downloaded external dataset
scripts/audit_source.py          per-source counts, classes, sizes, groups, contact sheets
scripts/check_overlap.py         screen images against protected sets (val/test/eval frames)
scripts/extract_video_frames.py  evaluation-video inventory + 1 frame/s screening cache
scripts/mine_hard_negatives.py   score candidate negatives, blind two-reviewer package
scripts/merge_reviews.py         merge reviews, audit, holdout, quota selection
scripts/build_manifest.py        provenance manifest for external images
scripts/build_composite_view.py  composite training view from an experiment config
scripts/update_budget.py         epochs for an equal optimizer-update budget
scripts/compare_runs.py          verify a controlled pair of runs from their logs
scripts/train.py                 train / resume / --dry-run
scripts/evaluate.py              evaluate val (default) or test (--final-test)
slurm/submit.sh                  creates log dir, calls sbatch
slurm/train_gpu03.sh             1-GPU training job (builds view if missing)
slurm/evaluate_gpu03.sh          1-GPU evaluation job
tests/                           pytest; stubs replace Ultralytics, no downloads
```

The code uses a `src/` layout and is installed with `pip install -e .`, so
imports are always `firewatch.*` and never depend on the working directory.

## Design rules

- **Config-driven.** Experiments are YAML files in `configs/`, and command-line
  options override them. Defaults are written down, not implicit.
- **Raw data is read-only.** Training reads a derived view. Every label change it
  makes is recorded in the view manifest.
- **No data or artifacts in Git.** Views, runs and logs live outside the
  repository; the code refuses output paths inside it.
- **Offline by construction.** Weights must be local files. Ultralytics runs with
  `YOLO_OFFLINE=1` and `YOLO_AUTOINSTALL=false`. Torch is never installed by this
  project.
- **Fail before the GPU.** All checks on options, data, weights and paths run
  before Ultralytics is imported (`--dry-run` stops there).
- **Validation and test are separate.** Model selection uses val; test needs an
  explicit flag and is logged.
- **Provenance.** Every run records the commit, dirty diff, merged config, seed,
  versions, GPU and hashes.

## Planned (not implemented)

| Subpackage | Purpose |
| --- | --- |
| `firewatch.inference` | Image / video / RTSP inference for CCTV |

The detection framework is Ultralytics YOLO (AGPL-3.0); see
[training.md](training.md#licensing). It is isolated in
`training/runner.py` and `evaluation/evaluate.py` and imported lazily, so the
data tooling does not depend on it.
