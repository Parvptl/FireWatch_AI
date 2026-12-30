"""Offline, sequential fire/smoke inference for one or more videos (the course submission entry).

``infer.py`` at the repository root is a thin command-line wrapper around :func:`run`.

Contract (see README "Inference"):

* Frames are read strictly in order. Only the current frame and earlier frames are used; alarms
  are written (and flushed) the moment they are raised.
* Temporal state (the event aggregator) is created fresh for every input video.
* ``predictions.jsonl``: one record per *processed* (sampled) frame.
* ``alarms.jsonl``: one record per newly raised alarm. ``decision_timestamp_s`` is the time of the
  frame that completed the activation rule (the latest frame used); the estimated onset (first
  qualifying frame of the event) is stored separately as ``estimated_onset_s``.
* ``events.jsonl``: every confirmed event with onset, alarm and end time (written at the end of
  each video; informational).
* ``run_summary.json``: status, frame counts, runtime, errors. Written even when the run fails.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from firewatch.app.config import EventConfig

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".mpg", ".mpeg", ".wmv", ".webm", ".ts")
STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "udp://", "tcp://")
ALARM_LABELS = ("fire", "smoke", "person_collapse")


class InferenceError(RuntimeError):
    """A configuration, model or input problem that stops the run."""


# --------------------------------------------------------------------------- configuration


@dataclass
class InferConfig:
    weights: Path
    imgsz: int = 960
    class_names: list[str] = field(default_factory=lambda: ["smoke", "fire"])
    conf_threshold: float = 0.25
    iou_threshold: float = 0.7
    max_det: int = 100
    cpu_threads: int = 0
    sample_fps: float = 2.0
    events: EventConfig = field(default_factory=EventConfig)
    label_map: dict[str, str] = field(default_factory=lambda: {"smoke": "smoke", "fire": "fire"})
    stream_max_duration_s: float = 0.0
    stream_reconnect_attempts: int = 5
    stream_reconnect_delay_s: float = 2.0
    raw: dict = field(default_factory=dict)
    path: Path | None = None
    sha256: str | None = None


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _section(raw: dict, name: str, allowed: set[str]) -> dict:
    sec = raw.get(name) or {}
    if not isinstance(sec, dict):
        raise InferenceError(f"config section '{name}' must be a mapping")
    unknown = set(sec) - allowed
    if unknown:
        raise InferenceError(f"unknown key(s) in config section '{name}': {sorted(unknown)}")
    return sec


def load_config(path: str | Path) -> InferConfig:
    """Load and validate ``config.yaml``. Relative paths are relative to the config file."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise InferenceError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise InferenceError(f"cannot parse config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise InferenceError("config.yaml must be a mapping")
    unknown = set(raw) - {"model", "sampling", "temporal", "alarm", "stream", "meta"}
    if unknown:
        raise InferenceError(f"unknown top-level config section(s): {sorted(unknown)}")

    m = _section(
        raw,
        "model",
        {
            "weights",
            "imgsz",
            "class_names",
            "conf_threshold",
            "iou_threshold",
            "max_det",
            "cpu_threads",
        },
    )
    s = _section(raw, "sampling", {"sample_fps"})
    t = _section(
        raw, "temporal", {"min_confidence", "activate_hits", "activate_window_s", "resolve_gap_s"}
    )
    a = _section(raw, "alarm", {"cooldown_s", "labels"})
    st = _section(raw, "stream", {"max_duration_s", "reconnect_attempts", "reconnect_delay_s"})

    if "weights" not in m:
        raise InferenceError("config: model.weights is required")
    weights = Path(os.path.expandvars(str(m["weights"]))).expanduser()
    if not weights.is_absolute():
        weights = (path.parent / weights).resolve()

    ev = EventConfig(
        min_confidence=float(t.get("min_confidence", 0.35)),
        activate_hits=int(t.get("activate_hits", 3)),
        activate_window_s=float(t.get("activate_window_s", 4.0)),
        resolve_gap_s=float(t.get("resolve_gap_s", 10.0)),
        alert_cooldown_s=float(a.get("cooldown_s", 30.0)),
    )
    class_names = [str(c) for c in m.get("class_names", ["smoke", "fire"])]
    label_map = {
        str(k): str(v) for k, v in (a.get("labels") or {c: c for c in class_names}).items()
    }
    cfg = InferConfig(
        weights=weights,
        imgsz=int(m.get("imgsz", 960)),
        class_names=class_names,
        conf_threshold=float(m.get("conf_threshold", 0.25)),
        iou_threshold=float(m.get("iou_threshold", 0.7)),
        max_det=int(m.get("max_det", 100)),
        cpu_threads=int(m.get("cpu_threads", 0)),
        sample_fps=float(s.get("sample_fps", 2.0)),
        events=ev,
        label_map=label_map,
        stream_max_duration_s=float(st.get("max_duration_s", 0.0)),
        stream_reconnect_attempts=int(st.get("reconnect_attempts", 5)),
        stream_reconnect_delay_s=float(st.get("reconnect_delay_s", 2.0)),
        raw=raw,
        path=path,
        sha256=_sha256(path),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: InferConfig) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise InferenceError(f"config: {msg}")

    need(cfg.imgsz > 0 and cfg.imgsz % 32 == 0, "model.imgsz must be a positive multiple of 32")
    need(0.0 <= cfg.conf_threshold <= 1.0, "model.conf_threshold must be in [0, 1]")
    need(0.0 < cfg.iou_threshold <= 1.0, "model.iou_threshold must be in (0, 1]")
    need(cfg.max_det > 0, "model.max_det must be > 0")
    need(cfg.sample_fps >= 0, "sampling.sample_fps must be >= 0 (0 = every frame)")
    e = cfg.events
    need(
        e.min_confidence >= cfg.conf_threshold, "temporal.min_confidence must be >= conf_threshold"
    )
    need(e.min_confidence <= 1.0, "temporal.min_confidence must be <= 1")
    need(e.activate_hits >= 1, "temporal.activate_hits must be >= 1")
    need(e.activate_window_s >= 0, "temporal.activate_window_s must be >= 0")
    need(e.resolve_gap_s >= 0, "temporal.resolve_gap_s must be >= 0")
    need(e.alert_cooldown_s >= 0, "alarm.cooldown_s must be >= 0")
    need(len(cfg.class_names) > 0, "model.class_names must not be empty")
    for c in cfg.class_names:
        need(c in cfg.label_map, f"alarm.labels has no entry for class '{c}'")
    for c, lab in cfg.label_map.items():
        need(
            lab in ALARM_LABELS, f"alarm label '{lab}' (class '{c}') must be one of {ALARM_LABELS}"
        )


# --------------------------------------------------------------------------- device


def resolve_device(requested: str) -> tuple[str, str, list[str]]:
    """Map a user device string to an Ultralytics device.

    Accepted: ``cpu``, ``cuda``, ``cuda:N``, ``N`` (GPU index), ``gpu``, ``auto``, ``mps``.
    Returns (ultralytics_device, human_readable, warnings). A CUDA request on a machine without
    a usable GPU falls back to the CPU with a warning (recorded in run_summary.json), so an
    evaluation never fails only because of the device flag.
    """
    req = (requested or "auto").strip().lower()
    warnings: list[str] = []
    if req == "cpu":
        return "cpu", "cpu", warnings
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise InferenceError("PyTorch is not installed; see requirements.txt") from exc
    cuda_ok = torch.cuda.is_available()
    if req == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps", "mps", warnings
        warnings.append("device 'mps' requested but not available; using cpu")
        return "cpu", "cpu", warnings
    if req in ("auto", ""):
        return ("0", "cuda:0", warnings) if cuda_ok else ("cpu", "cpu", warnings)
    if req in ("cuda", "gpu"):
        req = "cuda:0"
    if req.isdigit():
        req = f"cuda:{req}"
    if req.startswith("cuda:") and req[5:].isdigit():
        idx = int(req[5:])
        if not cuda_ok:
            warnings.append(f"device '{requested}' requested but CUDA is not available; using cpu")
            return "cpu", "cpu", warnings
        n = torch.cuda.device_count()
        if idx >= n:
            warnings.append(
                f"device '{requested}' requested but only {n} GPU(s) visible; using cuda:0"
            )
            idx = 0
        return str(idx), f"cuda:{idx}", warnings
    raise InferenceError(
        f"unsupported --device '{requested}' (use cpu, cuda, cuda:N, N, auto or mps)"
    )


# --------------------------------------------------------------------------- sources


def is_stream(source: str) -> bool:
    s = source.strip().lower()
    return s.startswith(STREAM_SCHEMES) or (s.isdigit() and not Path(source).exists())


def expand_sources(source: str) -> list[str]:
    """A video file, a directory of videos (sorted, non-recursive), a stream URL or a camera id."""
    if is_stream(source):
        return [source]
    p = Path(source).expanduser()
    if p.is_dir():
        vids = sorted(
            q for q in p.iterdir() if q.is_file() and q.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not vids:
            raise InferenceError(f"no video files ({', '.join(VIDEO_EXTENSIONS)}) in {p}")
        return [str(q) for q in vids]
    if not p.is_file():
        raise InferenceError(f"source not found: {source}")
    return [str(p)]


def default_source_id(source: str) -> str:
    if is_stream(source):
        s = source.strip()
        return f"camera{s}" if s.isdigit() else s.rstrip("/").rsplit("/", 1)[-1] or "stream"
    return Path(source).stem


@dataclass
class ReadStats:
    frames_read: int = 0
    frames_processed: int = 0
    decode_failures: int = 0
    warnings: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def iter_video_file(path: str, sample_fps: float, stats: ReadStats, stop: threading.Event):
    """Yield (frame_index, timestamp_s, image) for sampled frames of a file, strictly in order.

    Non-sampled frames are grabbed but not decoded. Timestamps are frame_index / fps (constant
    frame-rate assumption); when the container reports no usable fps the decoder's position
    timestamp is used instead.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise InferenceError(f"cannot open video {path} (unsupported codec or corrupt file)")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps_ok = math.isfinite(fps) and 0 < fps <= 1000
        if not fps_ok:
            stats.warnings.append(f"invalid fps ({fps}) reported; using decoder timestamps")
        stats.meta.update(
            fps=round(fps, 4) if fps_ok else None,
            frame_count_reported=count if count > 0 else None,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            duration_s=round(count / fps, 3) if fps_ok and count > 0 else None,
            time_base="frame_index/fps" if fps_ok else "decoder_pos_msec",
        )
        stride = 1 if (sample_fps <= 0 or not fps_ok) else max(1, round(fps / sample_fps))
        stats.meta["stride"] = stride
        stats.meta["effective_sample_fps"] = round(fps / stride, 4) if fps_ok else None
        next_t = 0.0  # used only without a valid fps
        idx = 0
        consecutive_fail = 0
        while not stop.is_set():
            want = idx % stride == 0 if fps_ok else True
            if want:
                ok, img = cap.read()
                ok = ok and img is not None
            else:
                ok, img = cap.grab(), None
            if not ok:
                # End of file, or a corrupt frame inside it. Keep going only if the container says
                # more frames exist; give up after a few consecutive failures.
                if count > 0 and idx < count - 1 and consecutive_fail < 25:
                    consecutive_fail += 1
                    stats.decode_failures += 1
                    idx += 1
                    continue
                break
            consecutive_fail = 0
            stats.frames_read += 1
            if fps_ok:
                ts = idx / fps
            else:
                ts = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                if sample_fps > 0 and ts + 1e-9 < next_t:
                    idx += 1
                    continue
                next_t = ts + (1.0 / sample_fps if sample_fps > 0 else 0.0)
            if want:
                stats.frames_processed += 1
                yield idx, ts, img
            idx += 1
        if count > 0 and idx < count - 2 and not stop.is_set():
            stats.warnings.append(
                f"decoding stopped at frame {idx} of {count} reported (truncated or corrupt video)"
            )
        if stats.decode_failures:
            stats.warnings.append(f"{stats.decode_failures} frame(s) could not be decoded")
    finally:
        cap.release()


def iter_stream(source: str, cfg: InferConfig, stats: ReadStats, stop: threading.Event):
    """Live source (URL or camera index): frames sampled on the stream clock."""
    from firewatch.app.sources import SourceError, StreamSource

    url: str | int = int(source) if source.strip().isdigit() else source
    src = StreamSource(
        url,  # type: ignore[arg-type]
        cfg.sample_fps if cfg.sample_fps > 0 else 1000.0,
        cfg.stream_reconnect_attempts,
        cfg.stream_reconnect_delay_s,
        cfg.stream_max_duration_s,
    )
    try:
        last_idx = -1
        for fr in src.frames(stop):
            stats.frames_read += fr.index - last_idx
            last_idx = fr.index
            stats.frames_processed += 1
            yield fr.index, fr.time_s, fr.image
    except SourceError as exc:
        raise InferenceError(str(exc)) from exc
    finally:
        stats.meta.update({k: v for k, v in src.meta.items() if k != "url"})
        stats.meta["reconnects"] = src.reconnects
        if src.warning:
            stats.warnings.append(src.warning)


# --------------------------------------------------------------------------- run


def _r(x: float | None, nd: int = 4):
    return None if x is None else round(float(x), nd)


class _Writer:
    """Line-buffered JSONL writer that flushes every record (alarms are visible immediately)."""

    def __init__(self, path: Path):
        self.fh = path.open("w", encoding="utf-8")

    def write(self, rec: dict) -> None:
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def _versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("torch", "ultralytics", "cv2", "numpy"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", None)
    try:
        import torch

        out["cuda_available"] = torch.cuda.is_available()
        out["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover
        pass
    return out


def run(
    source: str,
    config_path: str | Path,
    output_dir: str | Path,
    device: str = "auto",
    source_id: str | None = None,
    detector=None,
    install_signal_handlers: bool = True,
) -> dict:
    """Run inference and write all outputs. Returns the run summary (also written to disk).

    ``detector`` may be injected for tests (an object with ``predict(frame) -> [Detection]``).
    """
    t_start = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "status": "failed",
        "started_at": started_at,
        "finished_at": None,
        "command": sys.argv,
        "source": source,
        "output_dir": str(out.resolve()),
        "device_requested": device,
        "device_used": None,
        "frames_read": 0,
        "frames_processed": 0,
        "frames_skipped": 0,
        "decode_failures": 0,
        "alarms_raised": 0,
        "alarms_by_label": {},
        "total_runtime_s": None,
        "model_load_s": None,
        "processing_s": None,
        "processed_frames_per_s": None,
        "videos": [],
        "errors": [],
        "warnings": [],
    }
    stop = threading.Event()
    old_handlers = {}

    def _on_signal(signum, _frame):  # pragma: no cover - interactive
        summary["warnings"].append(f"received signal {signum}; stopping after the current frame")
        stop.set()

    if install_signal_handlers and threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, _on_signal)

    writers: list[_Writer] = []
    try:
        cfg = load_config(config_path)
        summary["config"] = {"path": str(cfg.path), "sha256": cfg.sha256, "settings": cfg.raw}
        sources = expand_sources(source)
        if source_id and len(sources) > 1:
            raise InferenceError("--source-id can only be used with a single video or stream")

        if detector is None:
            from firewatch.app.detector import DetectorUnavailable, YoloDetector

            ul_device, dev_name, dev_warn = resolve_device(device)
            summary["warnings"].extend(dev_warn)
            summary["device_used"] = dev_name
            detector = YoloDetector(
                cfg.weights,
                cfg.imgsz,
                ul_device,
                cfg.class_names,
                cfg.conf_threshold,
                cfg.iou_threshold,
                cfg.max_det,
                cfg.cpu_threads,
            )
            t0 = time.monotonic()
            try:
                detector.load()
            except DetectorUnavailable as exc:
                raise InferenceError(str(exc)) from exc
            summary["model_load_s"] = round(time.monotonic() - t0, 3)
            summary["model"] = detector.info()
        else:
            summary["device_used"] = "injected"
            summary["model"] = {"weights": "injected"}

        pred_w = _Writer(out / "predictions.jsonl")
        alarm_w = _Writer(out / "alarms.jsonl")
        event_w = _Writer(out / "events.jsonl")
        writers = [pred_w, alarm_w, event_w]

        t_proc = time.monotonic()
        for src in sources:
            if stop.is_set():
                break
            vrec = _run_one(
                src,
                source_id or default_source_id(src),
                cfg,
                detector,
                stop,
                pred_w,
                alarm_w,
                event_w,
            )
            summary["videos"].append(vrec)
            for k in (
                "frames_read",
                "frames_processed",
                "frames_skipped",
                "decode_failures",
                "alarms_raised",
            ):
                summary[k] += vrec[k]
            for lab, n in vrec["alarms_by_label"].items():
                summary["alarms_by_label"][lab] = summary["alarms_by_label"].get(lab, 0) + n
            summary["errors"].extend(f"{vrec['source_id']}: {e}" for e in vrec["errors"])
            summary["warnings"].extend(f"{vrec['source_id']}: {w}" for w in vrec["warnings"])
        proc = time.monotonic() - t_proc
        summary["processing_s"] = round(proc, 3)
        if proc > 0:
            summary["processed_frames_per_s"] = round(summary["frames_processed"] / proc, 3)
        failed = [v for v in summary["videos"] if v["status"] == "failed"]
        if stop.is_set():
            summary["status"] = "interrupted"
        elif failed and len(failed) == len(summary["videos"]):
            summary["status"] = "failed"
        elif failed or summary["errors"]:
            summary["status"] = "completed_with_errors"
        else:
            summary["status"] = "completed"
    except InferenceError as exc:
        summary["errors"].append(str(exc))
        summary["status"] = "failed"
    except Exception as exc:  # unexpected: still write a summary
        summary["errors"].append(f"unexpected error: {type(exc).__name__}: {exc}")
        summary["status"] = "failed"
    finally:
        for w in writers:
            w.close()
        # Always leave the three required files, even after an early failure.
        for name in ("predictions.jsonl", "alarms.jsonl"):
            (out / name).touch(exist_ok=True)
        for sig, h in old_handlers.items():
            signal.signal(sig, h)
        summary["total_runtime_s"] = round(time.monotonic() - t_start, 3)
        summary["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        summary["versions"] = _versions()
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def _run_one(src, sid, cfg, detector, stop, pred_w, alarm_w, event_w) -> dict:
    """Process one video with fresh temporal state."""
    from firewatch.app.events import EventAggregator

    t0 = time.monotonic()
    stats = ReadStats()
    rec = {
        "source": src,
        "source_id": sid,
        "kind": "stream" if is_stream(src) else "file",
        "status": "failed",
        "frames_read": 0,
        "frames_processed": 0,
        "frames_skipped": 0,
        "decode_failures": 0,
        "alarms_raised": 0,
        "alarms_by_label": {},
        "events_confirmed": 0,
        "runtime_s": None,
        "errors": [],
        "warnings": [],
    }
    agg = EventAggregator(cfg.events, cfg.class_names, id_prefix=sid)  # fresh state per video
    try:
        frames = (
            iter_stream(src, cfg, stats, stop)
            if rec["kind"] == "stream"
            else iter_video_file(src, cfg.sample_fps, stats, stop)
        )
        last_ts = None
        last_alarm_s: dict[str, float] = {}  # per class, for alarm.cooldown_s
        for idx, ts, img in frames:
            dets = detector.predict(img)
            pred_w.write(
                {
                    "source_id": sid,
                    "frame_index": int(idx),
                    "timestamp_s": _r(ts),
                    "predictions": [
                        {
                            "label": cfg.label_map.get(d.class_name, d.class_name),
                            "confidence": _r(d.confidence),
                            "bbox_xyxy": [round(float(v), 1) for v in d.bbox],
                        }
                        for d in sorted(dets, key=lambda d: -d.confidence)
                    ],
                }
            )
            upd = agg.update(ts, int(idx), dets)
            for al in upd.alerts:
                ev = next(e for e in upd.activated if e.event_id == al.event_id)
                # The aggregator alerts on every confirmed event; the cooldown is applied here.
                prev = last_alarm_s.get(al.class_name)
                if prev is not None and al.time_s - prev < cfg.events.alert_cooldown_s:
                    ev.alert_suppressed = True
                    continue
                last_alarm_s[al.class_name] = al.time_s
                label = cfg.label_map.get(al.class_name, al.class_name)
                alarm_w.write(
                    {
                        "source_id": sid,
                        "event_id": al.event_id,
                        "label": label,
                        "decision_timestamp_s": _r(al.time_s),
                        "confidence": _r(al.confidence),
                        "decision_frame_index": al.frame_index,
                        "estimated_onset_s": _r(ev.start_s),
                        "estimated_onset_frame_index": ev.start_frame,
                    }
                )
                rec["alarms_raised"] += 1
                rec["alarms_by_label"][label] = rec["alarms_by_label"].get(label, 0) + 1
            last_ts = ts
        agg.finish()
        rec["status"] = "interrupted" if stop.is_set() else "completed"
        rec["last_timestamp_s"] = _r(last_ts)
    except InferenceError as exc:
        rec["errors"].append(str(exc))
    except Exception as exc:
        rec["errors"].append(f"unexpected error: {type(exc).__name__}: {exc}")
    finally:
        for ev in agg.events:
            d = ev.to_dict()
            d["label"] = cfg.label_map.get(ev.class_name, ev.class_name)
            event_w.write({"source_id": sid, **d})
        rec["events_confirmed"] = len(agg.events)
        rec["frames_read"] = stats.frames_read
        rec["frames_processed"] = stats.frames_processed
        rec["frames_skipped"] = stats.frames_read - stats.frames_processed
        rec["decode_failures"] = stats.decode_failures
        rec["warnings"].extend(stats.warnings)
        rec["video"] = stats.meta
        rec["runtime_s"] = round(time.monotonic() - t0, 3)
        if rec["status"] == "completed" and rec["errors"]:
            rec["status"] = "completed_with_errors"
    return rec
