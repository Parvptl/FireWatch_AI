# Experiment summary: YOLO26n on D-Fire (October 2026)

Results of the first FireWatch-AI training campaign: a 640 px baseline, a
schedule check, a 640 vs 960 px comparison on two seeds, and **one** final
evaluation of the selected model on the held-out test split. A later,
validation-only comparison of YOLO26s against YOLO26n (Section "Follow-up")
did not change the selected model.

**Validation** numbers were used to make decisions (schedule, image size,
checkpoint). **Test** numbers come from a single evaluation after all decisions
were final. Do not compare models on the test numbers below.

## Final result (held-out test split)

Model: YOLO26n (COCO-pretrained), trained at 960 px, seed 43
(`seed43_imgsz960/weights/best.pt`, epoch 55).

| Class | Images | Instances | Precision | Recall | F1 | mAP@50 | mAP@75 | mAP@50–95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **all** | 4,306 | 5,189 | 0.7884 | 0.7306 | — | 0.7932 | 0.4518 | **0.4580** |
| smoke | 2,081 | 2,311 | 0.8356 | 0.7937 | 0.8141 | 0.8465 | 0.5376 | **0.5227** |
| fire | 1,115 | 2,878 | 0.7412 | 0.6675 | 0.7024 | 0.7399 | 0.3659 | **0.3933** |

Precision and recall are at Ultralytics' max-F1 confidence; mAP uses
`conf=0.001`. Overall F1 was not reported by the evaluator.

## Provenance

| Item | Value |
| --- | --- |
| Code | commit `555d4fb5ab4367497a20fd1dbcf2d9445b1b8608` (`main`, clean) for the test evaluation; training runs used `b752d44788473e7e0c30574adeb0ade4fc11dd5a` (clean). The two commits differ only in `configs/baseline.yaml` (`imgsz` default), one test and docs; the selected run passed `--imgsz 960` explicitly. |
| Checkpoint | `~/firewatch_runs/seed43_imgsz960/weights/best.pt`, SHA-256 `5d604fced51fea681fc3dfb4696d167c46b9e7d4851d6c83e630b4fe9f1a979e` |
| Pretrained start | `~/firewatch_weights/yolo26n.pt`, SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` (Ultralytics assets v8.4.0) |
| Software | Ultralytics 8.4.176, torch 2.5.1+cu121, Python 3.10.22 |
| Data | D-Fire, sanitised view `~/datasets/dfire_view_v2` (train 14,122 / val 3,099 / test 4,306 images). Raw dataset verified against `~/firewatch_runs/integrity/dfire-raw-sha256-20261013T222126Z.tsv` (43,054 files) before and after every run. |
| Test evaluation | Slurm job 13906, `gpu04`/`node004`, NVIDIA L40, 2026-10-19 03:01:44–03:02:10 IST. `scripts/evaluate.py --split test --final-test`, imgsz 960, batch 32, conf 0.001, NMS IoU 0.7, classes `[smoke, fire]`. |
| Test artifacts | `~/firewatch_runs/seed43_imgsz960/eval/test-final-best/metrics.json` (SHA-256 `42b90fa6898c88badc32df178765589bab434ab1250915d468c6d7e0d5e98ae1`), plots; audit log `~/firewatch_runs/seed43_imgsz960/test_set_evaluations.jsonl` (exactly one entry); log `~/firewatch_runs/slurm_logs/firewatch-eval-13906.out` |

## Training runs (validation metrics)

All runs: YOLO26n from `yolo26n.pt`, epochs ≤ 100, batch 32, fraction 1.0,
deterministic, AMP, `optimizer: auto` (selected MuSGD, lr0 0.01, linear decay,
lrf 0.01), `close_mosaic: 10`. Model selection: `best.pt` = epoch with the
highest val mAP50-95 (Ultralytics 8.4.176 fitness). Per-class values are
printed by Ultralytics to 3 significant figures.

| Run (job) | GPU | imgsz | Seed | Patience | Epochs run | Best epoch | Val mAP50 | Val mAP50-95 | Smoke mAP50-95 | Fire mAP50-95 | Wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline-13273` (13273) | A30 | 640 | 42 | 20 | 83 | 63 | 0.787 | 0.4646 | 0.527 | 0.403 | 1:18:13 |
| `baseline_full_schedule` (13859) | L40 | 640 | 42 | 0 | 100 | 66 | 0.784 | 0.4628 | 0.527 | 0.399 | 1:06:31 |
| `baseline_imgsz960` (13897) | L40 | 960 | 42 | 20 | 84 | 64 | 0.794 | 0.4701 | 0.529 | 0.410 | 1:35:55 |
| `seed43_imgsz640` (13900) | L40 | 640 | 43 | 20 | 75 | 55 | 0.788 | 0.4666 | 0.531 | 0.402 | 0:49:58 |
| `seed43_imgsz960` (13901) | L40 | 960 | 43 | 20 | 75 | 55 | 0.798 | 0.4728 | 0.531 | 0.415 | 1:25:51 |

Overall val mAP50-95 is the best `results.csv` row; final re-validation of
`best.pt` agrees within 0.0003.

### Schedule (13859)

With early stopping disabled, the full 100-epoch schedule (including the final
LR decay and 10 mosaic-off epochs) selected the same epoch (66) as a
patience-20 stop would have (replayed from the same run; it would have stopped
at epoch 86). Training loss kept falling while val mAP50-95 stayed at
0.460–0.461 for epochs 81–100. Decision: keep patience 20.

### Image size: 960 vs 640 (paired seeds, same L40)

| Seed | Fire mAP50-95 | Overall mAP50-95 | Smoke mAP50-95 |
| --- | --- | --- | --- |
| 42 | 0.399 → 0.410 (+0.011) | 0.4628 → 0.4701 (+0.0073) | 0.527 → 0.529 (+0.002) |
| 43 | 0.402 → 0.415 (+0.013) | 0.4666 → 0.4728 (+0.0063) | 0.531 → 0.531 (0.000) |

- Pre-agreed decision rule (per seed): fire ≥ +0.010, overall ≥ +0.005, smoke
  drop ≤ 0.005. Met for both seeds.
- Seed-to-seed spread at a fixed size: 0.0038 (640) and 0.0027 (960) overall;
  0.003 (640) and 0.005 (960) for fire. Every 960 run exceeded every 640 run on
  fire and overall val mAP50-95.
- Rationale: fire boxes are small (val median 0.53 % of image area, 32 % under
  32×32 px at 640; smoke median 15.5 %).
- With two seeds per setting this is consistent evidence, **not** a
  statistically significant result.
- Cost (L40): peak training memory 16.7 vs 7.1 GB; about 68 vs 39 s per epoch.

## Validation vs test for the selected checkpoint

| Metric | Validation (selection) | Test (held out) | Test − val |
| --- | --- | --- | --- |
| Precision | 0.7788 | 0.7884 | +0.0096 |
| Recall | 0.7371 | 0.7306 | −0.0065 |
| mAP@50 | 0.7984 | 0.7932 | −0.0052 |
| mAP@50–95 | 0.4726 | 0.4580 | −0.0146 |
| Smoke mAP@50–95 | 0.531 | 0.5227 | −0.008 |
| Fire mAP@50–95 | 0.415 | 0.3933 | −0.022 |

The validation split chose both the image size and the checkpoint, so its
numbers are optimistically biased; a lower test score is expected. The class
ordering (smoke above fire) and the weakness of fire localisation (test mAP@75
0.366 vs 0.538 for smoke) hold on test.

## Follow-up: YOLO26s vs YOLO26n at 960 px (validation only)

A validation error analysis of the selected model found that most fire misses
had a correct box below the operating confidence (85 % at the F1-optimal
threshold) and that most fire false positives were localisation or background
errors. The single follow-up change tested was model capacity: YOLO26s instead
of YOLO26n. **The test split was not used**; the final test result above is
unchanged.

**Setup.** `yolo26s.pt` from the Ultralytics assets release v8.4.0 (SHA-256
`646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`, matches
GitHub's published digest; 10,009,784 parameters, COCO-pretrained). Everything
else as the YOLO26n 960 px runs: `dfire_view_v2`, imgsz 960, batch 32 (a
one-epoch probe peaked at 33.4 GiB of the L40's 44.4 GiB), ≤ 100 epochs,
patience 20, MuSGD (`optimizer: auto`), AMP, deterministic, seeds 42 and 43,
NVIDIA L40. Code commit `555d4fb` (run records show `dirty: True` only because
this document was untracked).

| Run (job) | Seed | Epochs run | Best epoch | Wall time | `best.pt` SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `yolo26s_960_seed42` (13917) | 42 | 87 | 67 | 2:48:37 | `49f3d4c7…68b96b8` |
| `yolo26s_960_seed43` (13918) | 43 | 78 | 58 | 2:30:54 | `a7b2d5f2…47874d1` |

**Evaluation protocol (fixed before the runs).** All four checkpoints (YOLO26n
and YOLO26s, seeds 42 and 43) were validated with the same standalone FP32
validator (imgsz 960, batch 32, conf 0.001, NMS IoU 0.7); per-image predictions
were saved and AP recomputed with Ultralytics' own matching; every
reconstruction matched the validator within ±0.003 (largest difference
0.00039). Rule, per seed: fire mAP50–95 gain ≥ +0.010, overall gain ≥ +0.005,
smoke drop ≤ 0.005; YOLO26s is adopted only if all three pass for both seeds.

| Seed | Model | mAP@50 | mAP@50–95 | Smoke mAP@50–95 | Fire mAP@50–95 | Fire mAP@75 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | YOLO26n | 0.7942 | 0.4707 | 0.5300 | 0.4113 | 0.4024 |
| 42 | YOLO26s | 0.7983 | 0.4777 | 0.5407 | 0.4147 | 0.4057 |
| 43 | YOLO26n | 0.7976 | 0.4727 | 0.5312 | 0.4142 | 0.3990 |
| 43 | YOLO26s | 0.8010 | 0.4802 | 0.5431 | 0.4172 | 0.4160 |

| Criterion | Seed 42 | Seed 43 |
| --- | --- | --- |
| Fire gain ≥ +0.010 | +0.0034 ✗ | +0.0030 ✗ |
| Overall gain ≥ +0.005 | +0.0071 ✓ | +0.0075 ✓ |
| Smoke drop ≤ 0.005 | +0.0107 (gain) ✓ | +0.0119 (gain) ✓ |

**Decision: YOLO26s not adopted** (fails the fire criterion in both seeds).
YOLO26n at 960 px remains the selected model.

Secondary measurements (validation; each model at its own F1-optimal
confidence, 0.35–0.38):

- YOLO26s had fewer low-confidence fire misses (433 vs 579 for seed 42; 492 vs
  591 for seed 43) and higher fire recall (0.712 vs 0.681; 0.702 vs 0.682), but
  more fire localisation and background false positives (548 vs 420; 507 vs
  458), so fire precision did not improve.
- Small-fire (< 32 px at model scale) recall rose by about 0.04 (0.543 vs 0.509;
  0.547 vs 0.501), but small-fire AP@50 did not improve (0.569 vs 0.580; 0.579
  vs 0.577).
- Fewer empty validation images had any detection (14 vs 20; 15 vs 18).
- Cost: inference 2.2 vs 1.0 ms per image (FP32 standalone validation, batch
  32, L40); training about 116 vs 68 s per epoch; peak GPU memory 33.7 GiB.

With two seeds the smoke gain (+0.011 / +0.012) is consistent but not
significance-tested. A plausible but untested explanation for the small fire
gain is inconsistent fire annotation (unlabelled flames and differing box
granularity seen in the error review), which extra capacity cannot fix.

Analysis artifacts: `~/firewatch_runs/analysis/yolo26s_vs_n_960/`
(`decision.json`, captures, reconstruction gates, error analyses) and
`~/firewatch_runs/analysis/val_error_analysis_seed43_imgsz960/stage2_validator/report.md`.

## Limitations

- **Two seeds per setting.** The 960 px decision rests on consistent direction
  and pre-agreed thresholds, not on a significance test.
- **Hardware.** All 960 px results and the test evaluation are on an NVIDIA L40.
  Batch 32 at 960 px has not been run on the 24 GB A30; A30 vs L40 runs with
  identical settings differed by 0.0018 val mAP50-95 (13273 vs 13859).
- **Latency is indicative only.** Ultralytics' per-image timings come from
  batched validation (batch 32, fused model) on an L40: 0.6 ms inference at
  960 px in the post-training validation (FP16 inputs, because training used
  AMP) and 0.9 ms (+0.5 ms preprocess, 0.2 ms postprocess) in the 26 s test
  job, which runs in FP32 (`scripts/evaluate.py` leaves `quantize` unset).
  Neither is an end-to-end, batch-1 or deployment-hardware latency.
- **Determinism is best effort.** Same-seed runs on different GPUs diverge.
- **Label and image handling.** The view clips out-of-bounds boxes and drops
  zero-size boxes (test: 62 clipped, 4 dropped) and normalises label line
  endings. Ultralytics re-encoded 37 JPEGs with trailing bytes inside the view
  (21 train, 5 val, 11 test); the raw files are unchanged.
- **One dataset.** No evaluation on other cameras or datasets; D-Fire
  performance may not transfer.
