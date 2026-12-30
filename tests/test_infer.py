"""Submission inference (src/firewatch/infer.py): output contract, causality and state reset."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from firewatch.app.detector import Detection  # noqa: E402
from firewatch.infer import InferenceError, load_config, resolve_device, run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

CONFIG = """
model:
  weights: missing.pt
  imgsz: 960
  class_names: [smoke, fire]
  conf_threshold: 0.25
sampling:
  sample_fps: {fps}
temporal:
  min_confidence: 0.35
  activate_hits: 3
  activate_window_s: 4.0
  resolve_gap_s: 10.0
alarm:
  cooldown_s: 30.0
  labels: {{smoke: smoke, fire: fire}}
"""


def write_video(path, n=100, fps=10.0, bright=range(0), size=(96, 64)):
    """Frames listed in ``bright`` are white (the fake detector 'sees fire'), the rest black."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert w.isOpened()
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), 255 if i in bright else 0, np.uint8))
    w.release()
    return path


class Bright:
    """Fire with confidence 0.9 on bright frames; records every frame it sees."""

    def __init__(self):
        self.means = []

    def predict(self, image):
        self.means.append(float(image.mean()))
        return [Detection("fire", 0.9, (1.0, 2.0, 30.0, 40.0))] if image.mean() > 128 else []


def cfg_file(tmp_path, fps=2.0):
    p = tmp_path / "config.yaml"
    p.write_text(CONFIG.format(fps=fps))
    return p


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def test_outputs_and_alarm_timing(tmp_path):
    vid = write_video(tmp_path / "clip.avi", n=100, fps=10.0, bright=range(40, 100))
    out = tmp_path / "out"
    s = run(str(vid), cfg_file(tmp_path), out, detector=Bright(), install_signal_handlers=False)
    assert s["status"] == "completed"
    assert (s["frames_read"], s["frames_processed"], s["frames_skipped"]) == (100, 20, 80)

    preds = read_jsonl(out / "predictions.jsonl")
    assert len(preds) == 20
    assert [p["frame_index"] for p in preds] == list(range(0, 100, 5))
    assert preds[0] == {
        "source_id": "clip",
        "frame_index": 0,
        "timestamp_s": 0.0,
        "predictions": [],
    }
    hit = preds[8]
    assert hit["timestamp_s"] == 4.0
    assert hit["predictions"][0]["label"] == "fire" and hit["predictions"][0]["confidence"] == 0.9

    alarms = read_jsonl(out / "alarms.jsonl")
    assert len(alarms) == 1
    a = alarms[0]
    assert {"source_id", "event_id", "label", "decision_timestamp_s", "confidence"} <= set(a)
    # hits at 4.0, 4.5, 5.0 s -> decision on the third (latest frame used), onset at the first
    assert (
        a["label"] == "fire"
        and a["decision_timestamp_s"] == 5.0
        and a["decision_frame_index"] == 50
    )
    assert a["estimated_onset_s"] == 4.0
    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["alarms_by_label"] == {"fire": 1}
    assert summary["total_runtime_s"] is not None and summary["errors"] == []


def test_cooldown_suppresses_alarm_but_keeps_event(tmp_path):
    """Fires confirmed at 1, 16 and 41 s: the second falls within 30 s of the first alarm."""
    bright = [*range(0, 15), *range(150, 165), *range(400, 415)]
    vid = write_video(tmp_path / "v.avi", n=420, fps=10.0, bright=bright)
    out = tmp_path / "out"
    s = run(str(vid), cfg_file(tmp_path), out, detector=Bright(), install_signal_handlers=False)
    alarms = read_jsonl(out / "alarms.jsonl")
    assert [a["decision_timestamp_s"] for a in alarms] == [1.0, 41.0]
    assert s["alarms_by_label"] == {"fire": 2}
    events = read_jsonl(out / "events.jsonl")
    assert [e["alert_suppressed"] for e in events] == [False, True, False]


def test_every_frame_when_sample_fps_zero(tmp_path):
    vid = write_video(tmp_path / "v.avi", n=12, fps=10.0)
    det = Bright()
    s = run(
        str(vid),
        cfg_file(tmp_path, fps=0),
        tmp_path / "o",
        detector=det,
        install_signal_handlers=False,
    )
    assert s["frames_processed"] == 12 and s["frames_skipped"] == 0 and len(det.means) == 12


def test_causal_alarm_does_not_depend_on_future_frames(tmp_path):
    """Truncating the video after the decision frame must not change the alarm."""
    full = write_video(tmp_path / "full.avi", n=100, fps=10.0, bright=range(40, 100))
    cut = write_video(tmp_path / "cut.avi", n=51, fps=10.0, bright=range(40, 100))
    a1 = run(
        str(full),
        cfg_file(tmp_path),
        tmp_path / "o1",
        detector=Bright(),
        install_signal_handlers=False,
    )
    a2 = run(
        str(cut),
        cfg_file(tmp_path),
        tmp_path / "o2",
        detector=Bright(),
        install_signal_handlers=False,
    )
    r1 = read_jsonl(tmp_path / "o1/alarms.jsonl")[0]
    r2 = read_jsonl(tmp_path / "o2/alarms.jsonl")[0]
    assert a1["status"] == a2["status"] == "completed"
    for k in ("decision_timestamp_s", "confidence", "estimated_onset_s", "label"):
        assert r1[k] == r2[k]


def test_state_resets_between_videos(tmp_path):
    """Two hits at the end of video A plus one at the start of B must not raise an alarm."""
    d = tmp_path / "vids"
    d.mkdir()
    write_video(d / "a.avi", n=40, fps=10.0, bright=range(30, 40))  # hits at 3.0, 3.5 s
    write_video(d / "b.avi", n=40, fps=10.0, bright=range(0, 1))  # hit at 0.0 s
    s = run(
        str(d), cfg_file(tmp_path), tmp_path / "o", detector=Bright(), install_signal_handlers=False
    )
    assert [v["source_id"] for v in s["videos"]] == ["a", "b"]
    assert s["alarms_raised"] == 0
    preds = read_jsonl(tmp_path / "o/predictions.jsonl")
    assert {p["source_id"] for p in preds} == {"a", "b"}


def test_missing_source_and_weights_still_write_summary(tmp_path):
    out = tmp_path / "o"
    s = run(
        str(tmp_path / "nope.mp4"),
        cfg_file(tmp_path),
        out,
        device="cpu",
        install_signal_handlers=False,
    )
    assert s["status"] == "failed" and "source not found" in s["errors"][0]
    assert (out / "run_summary.json").is_file()
    assert (out / "predictions.jsonl").is_file() and (out / "alarms.jsonl").is_file()

    vid = write_video(tmp_path / "v.avi", n=5)
    s = run(
        str(vid), cfg_file(tmp_path), tmp_path / "o2", device="cpu", install_signal_handlers=False
    )
    assert s["status"] == "failed" and "checkpoint not found" in s["errors"][0]


def test_corrupt_video_is_reported(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00" * 1000)
    s = run(
        str(bad),
        cfg_file(tmp_path),
        tmp_path / "o",
        detector=Bright(),
        install_signal_handlers=False,
    )
    assert s["status"] == "failed"
    assert s["videos"][0]["errors"]


def test_config_validation(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(CONFIG.format(fps=2.0).replace("min_confidence: 0.35", "min_confidence: 0.1"))
    with pytest.raises(InferenceError, match="min_confidence"):
        load_config(p)
    p.write_text(CONFIG.format(fps=2.0) + "\nbogus: 1\n")
    with pytest.raises(InferenceError, match="unknown"):
        load_config(p)
    p.write_text(CONFIG.format(fps=2.0).replace("fire: fire}", "fire: flames}"))
    with pytest.raises(InferenceError, match="alarm label"):
        load_config(p)
    cfg = load_config(cfg_file(tmp_path))
    assert cfg.weights == (tmp_path / "missing.pt").resolve()  # relative to the config file


def test_device_strings():
    assert resolve_device("cpu")[0] == "cpu"
    with pytest.raises(InferenceError):
        resolve_device("tpu")
    pytest.importorskip("torch")
    dev, name, warn = resolve_device("cuda:0")
    assert (dev, name) in {("0", "cuda:0"), ("cpu", "cpu")}
    if dev == "cpu":
        assert warn


def test_cli_entry_point(tmp_path):
    out = tmp_path / "o"
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "infer.py"),
            "--source",
            str(tmp_path / "x.mp4"),
            "--config",
            str(cfg_file(tmp_path)),
            "--output-dir",
            str(out),
            "--device",
            "cpu",
            "--no-display",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 1
    assert json.loads((out / "run_summary.json").read_text())["status"] == "failed"
