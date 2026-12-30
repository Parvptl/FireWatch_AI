# FireWatch-AI

**Course project submission — fire/smoke detection.** Team:
Parv Patel, Mayank Tewatia, Kokane Pratik. Report: [`report/REPORT.pdf`](report/REPORT.pdf)
(IEEE-format LaTeX source [`report/REPORT.tex`](report/REPORT.tex); build with `pdflatex REPORT.tex` twice inside `report/`).

> **Not in this repository:** the trained weights (`weights/firewatch_final.pt`) and the three example
> videos (`examples/clips/`) are not tracked by Git, so the inference and verification commands below
> need your own copies of them. Results of the retraining stages are in the
> [report](report/REPORT.pdf); the first training campaign is in the
> [experiment summary](docs/experiment-summary-2026-10.md).

## Results: fewer false alarms on traffic cameras

Vehicle lights and wet-road reflections at night look like fire to our detector trained only on
D-Fire. Retraining in stages, with a larger fire dataset and fire-free traffic images, cut false
positives on 6,275 held-out traffic-CCTV images from 17.9% to 0.27%:

| Training stage | Images with a false positive | Rate | 95% CI |
|---|--:|--:|--:|
| 1. D-Fire | 1,121 | 17.9% | 7.7–30.9% |
| 2. + AAU fire-free traffic images | 704 | 11.2% | 5.0–19.6% |
| 3. + FASDD | 47 | 0.75% | 0.32–1.22% |
| **4. + SentinelEdge fire-free traffic images (final model)** | **17** | **0.27%** | 0.03–0.56% |

A false positive is an image with at least one fire or smoke box at confidence ≥ 0.35. These are
single-image rates, before the 3-hits-in-4-s alarm rule. The held-out images come from different
cameras than the stage 4 training images, but from the same camera networks, so the last row is partly
in-domain. The final model is still weak on white steam and industrial emissions, which it often
reports as smoke. The [report](report/REPORT.pdf) has the video-level results and failure cases.

## Submission quick start

### Requirements

| | |
|---|---|
| OS | Linux x86_64 (tested: Rocky Linux 8.7, kernel 4.18). Other Linux distributions with glibc ≥ 2.28 should work. Windows 10/11 x86_64 is not tested; see the Windows commands below. |
| Python | **3.10** (tested 3.10.22) |
| GPU (optional) | NVIDIA GPU with a driver for CUDA ≥ 12.1 (driver ≥ 530). Tested on NVIDIA L40 and A30. The CUDA runtime comes with the torch wheel; no system CUDA toolkit is needed. |
| CPU-only | Supported (`--device cpu`). About 18 processed frames/s on 32 cores, i.e. about 9× real time at the configured 2 frames/s. |
| RAM / disk | ≥ 4 GB RAM; about 6 GB disk for the Python environment, 6 MB for the weights |
| System libraries | `libGL.so.1` and `libglib-2.0` (needed by `opencv-python`). If `import cv2` fails, run `sudo apt-get install -y libgl1 libglib2.0-0` (Debian/Ubuntu) or `sudo dnf install -y mesa-libGL glib2` (RHEL/Rocky). |

### Installation (exact commands)

```bash
cd FireWatch_AI
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows (PowerShell or cmd), same `requirements.txt`; the Linux-only CUDA/triton pins are skipped
automatically by their `sys_platform` markers:

```bat
cd FireWatch_AI
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins every package, including dependencies, to the versions used for the results. It
pulls torch 2.5.1 / torchvision 0.20.1 CUDA 12.1 builds from the PyTorch index; they also run on
CPU-only machines. Internet is needed only for this installation step. Inference never downloads
anything (`YOLO_OFFLINE=1`); it expects the weights in `weights/`.

### Inference

```bash
python infer.py --source INPUT.mp4 --config config.yaml --output-dir results --device cuda:0 --no-display
```

| Argument | Meaning |
|---|---|
| `--source` | A video file (`.mp4 .avi .mkv .mov .m4v …`). Also accepted: a directory of videos (each processed with fresh temporal state), an `rtsp://` / `http(s)://` stream URL, or a camera index such as `0`. |
| `--config` | `config.yaml` (model path, thresholds, input size, frame sampling, temporal window, alarm settings). Relative paths inside it are resolved against the config file's own directory. |
| `--output-dir` | Created if missing. Existing output files in it are overwritten. |
| `--device` | `cuda:0` (or `cuda:N`), `cuda` (= `cuda:0`), `0` / `N` (GPU index), `cpu`, `auto` (GPU if available, otherwise CPU; the default), `mps` (Apple). If CUDA is requested but unavailable, the run falls back to the CPU and records a warning in `run_summary.json`. |
| `--no-display` | Accepted for compatibility. No window is ever opened, and no GUI or interactive input is used. |
| `--source-id` | Optional override for `source_id` (default: the file name without its extension). |

Exit code: 0 = completed, 1 = failed (see `errors` in `run_summary.json`), 130 = interrupted.

### Outputs (in `--output-dir`)

| File | Content |
|---|---|
| `predictions.jsonl` | One record per **processed** frame: `source_id`, `frame_index` (0-based index in the video), `timestamp_s` (= frame_index / fps), `predictions` (list, empty when nothing is detected). Each prediction has `label` (`fire`/`smoke`), `confidence` and `bbox_xyxy` (pixels). |
| `alarms.jsonl` | One record per **newly raised alarm**, written and flushed when it is raised: `source_id`, `event_id`, `label` (`fire`/`smoke`), `decision_timestamp_s` (time of the latest frame used for the decision), `confidence` (of the deciding detection), `decision_frame_index`. The estimated onset is recorded separately as `estimated_onset_s` / `estimated_onset_frame_index` (the first hit of the event). |
| `run_summary.json` | `status` (`completed`, `completed_with_errors`, `failed`, `interrupted`), `frames_read` / `frames_processed` / `frames_skipped`, `decode_failures`, `alarms_raised` and per label, `total_runtime_s`, `model_load_s`, `processed_frames_per_s`, `device_used`, per-video details (fps, resolution, stride), model and config SHA-256, package versions, `errors`, `warnings`. Always written, even when the run fails. |
| `events.jsonl` | Extra information: every confirmed event with onset, alarm and end time, and whether its alarm was suppressed by the cooldown. |

Processing is sequential. Each decision uses only the current frame and earlier ones, and temporal
state is reset for every video. Frames are sampled at `sampling.sample_fps` (2 per second).
Frames between samples are read but skipped (counted in `frames_skipped`).

### Verification example

The three short clips in `examples/clips/` come from the FIRESENSE database (Grammalidis et al., 2017,
doi:10.5281/zenodo.836749, **CC BY 4.0**). They were converted to MP4 without trimming and were
never used for training.

| Clip | Content | Expected alarms |
|---|---|---|
| `fire_event.mp4` | FIRESENSE `posVideo3` (12.7 s, 480×272, 30 fps): a close-up of a burning brush pile, with flames from the first frame. This is the only FIRESENSE fire video with no near-duplicate in the training data | 1 `fire` alarm, `decision_timestamp_s` 1.001 (onset 0.0) |
| `smoke_event.mp4` | FIRESENSE `testpos01` (17.0 s, 640×360, 24 fps): white smoke from a smoke source on a garden lawn, filmed with a moving camera | 1 `smoke` alarm, `decision_timestamp_s` 1.5 (onset 0.5) |
| `normal.mp4` | FIRESENSE `negsVideo3` (16.0 s, 320×240, 10 fps): a fire-free night street with car headlights and pedestrians, the hard case for false fire alarms | none |

```bash
python infer.py --source examples/clips/fire_event.mp4  --config config.yaml --output-dir results/fire_event  --device cuda:0 --no-display
python infer.py --source examples/clips/smoke_event.mp4 --config config.yaml --output-dir results/smoke_event --device cuda:0 --no-display
python infer.py --source examples/clips/normal.mp4      --config config.yaml --output-dir results/normal      --device cuda:0 --no-display
```

The expected output files are in `examples/expected/<clip>/`. Compare them with:

```bash
python scripts/compare_outputs.py examples/expected/fire_event results/fire_event
```

Alarm times must match exactly. Confidences may differ in the 3rd–4th decimal between GPU and CPU,
and `run_summary.json` runtimes always differ.

### What is where

| Path | Content |
|---|---|
| `infer.py`, `config.yaml` | Submission entry point and the final, fixed configuration |
| `src/firewatch/infer.py` | Sequential inference, frame sampling and output writing |
| `src/firewatch/app/events.py` | Temporal and alarm logic (per-class event state machine) |
| `src/firewatch/app/detector.py` | Model wrapper (pre- and post-processing via Ultralytics) |
| `src/firewatch/data/`, `scripts/prepare_data.py` | Dataset validation and pre-processing (sanitised training views) |
| `src/firewatch/training/`, `scripts/train.py`, `configs/`, `slurm/` | Training |
| `scripts/evaluate.py`, `src/firewatch/evaluation/` | Image-level evaluation |
| `scripts/plot_training_curves.py` | Train and val curves in the report |
| `weights/firewatch_final.pt` | Final detector (the only model needed; no auxiliary models) |
| `tests/` | pytest suite (`python -m pytest`; needs `pytest` installed) |

---

# Development documentation

Fire and smoke detection for CCTV footage and images, being developed with the
public [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset) dataset.
The intended use is early visual warning of fire and smoke in camera feeds. It is
a research and student project, not a certified safety system.

> **Naming:** the GitHub repository is `Parvptl/FireWatch_AI` (underscore), the
> project is called FireWatch-AI, and the Python package is `firewatch`. The
> cluster clone lives at `~/projects/FireWatch-AI` (hyphen), cloned there explicitly.
> Local clones may use any directory name.

## Implementation status

| Component | Status |
| --- | --- |
| YOLO label parsing, coordinate conversion | Implemented, tested |
| D-Fire validation and statistics (`scripts/prepare_data.py`) | Implemented, tested; run on the full local D-Fire copy |
| Sanitised training view (`prepare_data.py --output-dir`) | Implemented, tested; built from the full local D-Fire copy |
| Training (`scripts/train.py`, Ultralytics YOLO26n) | Implemented and run on the cluster (YOLO26n, 960 px baseline) |
| Evaluation (`scripts/evaluate.py`) | Implemented and run on the cluster |
| SLURM jobs (`slurm/`) | Implemented and used |
| Video analysis application (`scripts/serve.py`, `scripts/analyze_video.py`) | Implemented, tested; end-to-end smoke test with the real checkpoint on CPU |
| Live streams (RTSP/HTTP) | Implemented via OpenCV/FFmpeg; tested with an HTTP-served video, **not yet with a real RTSP camera** |

D-Fire is a development resource, not an independent benchmark: its splits share
incidents, videos and cameras, so D-Fire scores do not predict performance on new
CCTV cameras or sites. Software tests check the application, not detection quality.

## Repository structure

```
configs/          baseline.yaml, smoke_test.yaml (extends baseline), app.yaml (application)
constraints/      pip constraints protecting the cluster's torch build
docs/             training, dataset, cluster setup, workflow, architecture
scripts/          prepare_data.py, train.py, evaluate.py, serve.py, analyze_video.py
slurm/            submit.sh, train_gpu03.sh, evaluate_gpu03.sh
src/firewatch/    data/ (labels, validation, view), training/, evaluation/, utils/,
                  app/ (inference, events, jobs, storage, HTTP API, dashboard)
tests/            pytest suite (no downloads, no real training)
```

These paths are local only and gitignored: `data/`, `outputs/`, `checkpoints/`,
`runs/`, `weights/`, `slurm_logs/`, `DFireDataset/` (upstream clone plus your local
data) and `.venv/`.

## Environment

Requires Python ≥ 3.10. The cluster uses 3.10.22 with torch 2.5.1+cu121. Torch is
**not** a declared dependency and must not be reinstalled. Training needs the
optional `train` extra (`ultralytics==8.4.176`, AGPL-3.0; see
[Licensing](docs/training.md#licensing)).

Cluster (the login node has internet):

```bash
~/envs/firewatch/bin/python -m pip install -e ".[train,dev]" -c constraints/cluster-torch.txt
```

Local development and tests need no torch or Ultralytics:

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv -e ".[dev]"
```

Offline installation, model weights and headless OpenCV are covered in
[docs/cluster-setup.md](docs/cluster-setup.md).

## Running the application

The application analyses recorded videos (and optionally live streams) with the trained
checkpoint, groups per-frame detections into fire/smoke events, raises one alert per
confirmed event, and serves the results through a JSON API and a browser dashboard.
It uses only the Python standard library plus OpenCV/Ultralytics already in the
cluster environment (no web framework). All settings are in `configs/app.yaml`.

```bash
# 1. Put authorised videos in the input directory (default ~/firewatch_app/input)
mkdir -p ~/firewatch_app/input && cp /path/to/video.mp4 ~/firewatch_app/input/

# 2. Start the API and dashboard (Ctrl-C or SIGTERM stops it cleanly)
~/envs/firewatch/bin/python scripts/serve.py --config configs/app.yaml

# 3. Open http://127.0.0.1:8000/  (from a laptop: ssh -L 8000:127.0.0.1:8000 <cluster>)
```

Use `--device 0` on a GPU node, `--port` to change the port and `--weights` (or
`FIREWATCH_MODEL_PATH`) to use another checkpoint. A non-loopback `--host` requires
`FIREWATCH_API_TOKEN`. One server per data directory.

Command-line analysis of one video (stored in the same database, so it also appears in
the dashboard):

```bash
~/envs/firewatch/bin/python scripts/analyze_video.py --config configs/app.yaml --video video.mp4
```

API examples:

```bash
curl -s localhost:8000/api/health
curl -s -X POST -H 'Content-Type: application/json' -d '{"video":"video.mp4"}' localhost:8000/api/jobs
curl -s localhost:8000/api/jobs/<job_id>             # status, progress, summary, error
curl -s localhost:8000/api/jobs/<job_id>/events      # events with start/alert/end times
curl -s localhost:8000/api/jobs/<job_id>/detections  # per-frame boxes, classes, confidences
curl -s localhost:8000/api/alerts                    # alert history
curl -s -X POST --data-binary @video.mp4 'localhost:8000/api/uploads?filename=video.mp4&submit=1'
curl -s -X POST -H 'Content-Type: application/json' -d '{"url":"rtsp://camera/stream"}' localhost:8000/api/streams
```

Event logic (`events:` in the config): a class becomes an event after `activate_hits`
analysed frames with a detection of at least `min_confidence` within
`activate_window_s`; the alert is raised once at that moment; the event ends after
`resolve_gap_s` without detections. Jobs, events and alerts are stored in SQLite under
`storage.data_dir`, with key frames, `detections.jsonl` and an annotated MP4 per job.

## Dataset

D-Fire images and YOLO labels (`0 = smoke`, `1 = fire`) are downloaded separately
and kept outside the repo ([docs/dataset-guide.md](docs/dataset-guide.md)).
Validate the download and build the sanitised training view:

```bash
python scripts/prepare_data.py --config configs/baseline.yaml --data-root /path/to/dfire \
    --output-dir /path/to/dfire_view
```

The source dataset is never modified.

## Training and evaluation

See [docs/training.md](docs/training.md). Pretrained weights must be downloaded
beforehand, because the trainer never downloads anything. Run the smoke test first:

```bash
python scripts/train.py --config configs/smoke_test.yaml --data /path/to/dfire_view/data.yaml --dry-run
bash slurm/submit.sh train configs/smoke_test.yaml        # on the cluster
bash slurm/submit.sh train configs/baseline.yaml
python scripts/evaluate.py --weights <run_dir>/weights/best.pt --data /path/to/dfire_view/data.yaml
```

Model selection uses val. Test evaluation needs `--split test --final-test`, and
every test evaluation is logged.

## Cluster workflow

Develop locally, push to GitHub, run `git pull --ff-only` on the login node,
submit with `slurm/submit.sh`, and train on `gpu03` (1 × A30). See
[docs/development-workflow.md](docs/development-workflow.md) and
[docs/cluster-setup.md](docs/cluster-setup.md).

## Experiment artifacts

Each run writes to `$FIREWATCH_RUNS_ROOT/<config>-<jobid>/` (default
`~/firewatch_runs`). A run directory holds:

- checkpoints, `results.csv` and plots (from Ultralytics);
- `firewatch_run.json`: git commit and dirty flag, versions, GPU, seed, options
  and weight hashes;
- the merged config;
- `eval/…/metrics.json`.

SLURM logs go to `$FIREWATCH_RUNS_ROOT/slurm_logs/`. Nothing is written inside
the repository.

## Tests

With the project environment active (`source .venv/Scripts/activate` in Git Bash
on Windows, `source .venv/bin/activate` on Linux):

```bash
python -m pytest
ruff check . && ruff format --check .
for f in slurm/*.sh; do bash -n "$f"; done
```

The tests never download weights, never import Ultralytics, and never train.
Ultralytics is replaced by small stubs that check the calling contract. The same
checks run on GitHub Actions (`.github/workflows/ci.yml`).

## Known limitations and next steps

- Choose a LICENSE for the repository that is compatible with AGPL-3.0 if it will
  be published with Ultralytics.
- Bit-exact reproducibility is not guaranteed (see
  [Reproducibility](docs/training.md#reproducibility)).
- The video application has not been validated on a real RTSP camera, and its
  detection quality on unseen CCTV cameras is unknown; an independent, rights-cleared
  CCTV evaluation is needed before any operational use.
- The commercial-use rights of individual D-Fire images are unresolved.

## Acknowledgements

D-Fire dataset © Gaia, solutions on demand, CC0-1.0. Cite de Venâncio et al.,
*Neural Computing and Applications* (2022) when using it.
