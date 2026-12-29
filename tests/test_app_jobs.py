"""Job lifecycle, queue limits, cancellation, failure handling and persistence across restarts."""

import json
import time

import pytest

from app_fakes import FakeDetector, FakeSource, fire_schedule, make_config, wait_for
from firewatch.app.jobs import (
    Conflict,
    InvalidInput,
    JobManager,
    ModelUnavailable,
    NotFound,
    QueueFull,
)
from firewatch.app.sources import SourceError
from firewatch.app.store import Store


def make_manager(tmp_path, detector=None, source=None, **cfg_sections):
    cfg = make_config(tmp_path, **cfg_sections)
    cfg.input_dir.mkdir(parents=True, exist_ok=True)
    (cfg.input_dir / "clip.mp4").write_bytes(b"x")
    (cfg.input_dir / "other.mp4").write_bytes(b"x")
    store = Store(cfg.db_path)
    factory = source if callable(source) else (lambda path: source or FakeSource())
    mgr = JobManager(
        cfg, store, detector or FakeDetector(), video_source_factory=factory, annotate=False
    )
    mgr.start(warm_model=False)
    return cfg, store, mgr


def finished(store, job_id):
    return lambda: store.get_job(job_id)["status"] not in ("queued", "running")


def test_completed_job_records_events_alerts_and_detections(tmp_path):
    det = FakeDetector(fire_schedule(range(3, 9)))
    cfg, store, mgr = make_manager(tmp_path, det, FakeSource(n_frames=20))
    job = mgr.submit_video("clip.mp4")
    assert job["status"] == "queued" and job["frames_total"] == 20
    assert wait_for(finished(store, job["id"]))
    j = store.get_job(job["id"])
    assert j["status"] == "completed" and j["progress"] == 1.0 and j["frames_done"] == 20
    assert j["summary"]["per_class"]["fire"]["frames_with_detections"] == 6
    assert j["summary"]["events"] == 1 and j["summary"]["alerts"] == 1
    events = store.list_events(job["id"])
    assert len(events) == 1 and events[0]["status"] == "resolved"
    assert events[0]["start_s"] == 3.0 and events[0]["alert_s"] == 4.0 and events[0]["end_s"] == 8.0
    alerts = store.list_alerts(job_id=job["id"])
    assert len(alerts) == 1 and alerts[0]["event_id"] == events[0]["event_id"]
    lines = (cfg.jobs_dir / job["id"] / "detections.jsonl").read_text().splitlines()
    assert len(lines) == 6 and json.loads(lines[0])["frame"] == 3
    mgr.shutdown()


@pytest.mark.parametrize(
    "rel, exc",
    [
        ("../etc/passwd.mp4", InvalidInput),
        ("/abs/clip.mp4", InvalidInput),
        ("clip.txt", InvalidInput),
        ("missing.mp4", NotFound),
        ("", InvalidInput),
        (None, InvalidInput),
    ],
)
def test_invalid_video_paths(tmp_path, rel, exc):
    _, _, mgr = make_manager(tmp_path)
    with pytest.raises(exc):
        mgr.submit_video(rel)
    mgr.shutdown()


def test_symlink_escaping_input_dir_rejected(tmp_path):
    cfg, _, mgr = make_manager(tmp_path)
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"x")
    (cfg.input_dir / "link.mp4").symlink_to(outside)
    with pytest.raises(InvalidInput, match="outside"):
        mgr.submit_video("link.mp4")
    mgr.shutdown()


def test_unreadable_video_rejected_at_submission(tmp_path):
    def bad(path):
        raise SourceError("video contains no decodable frames")

    _, store, mgr = make_manager(tmp_path, source=bad)
    with pytest.raises(InvalidInput, match="no decodable frames"):
        mgr.submit_video("clip.mp4")
    assert store.list_jobs() == []
    mgr.shutdown()


def test_missing_model_refused(tmp_path):
    _, _, mgr = make_manager(tmp_path, FakeDetector(state="missing"))
    with pytest.raises(ModelUnavailable):
        mgr.submit_video("clip.mp4")
    mgr.shutdown()


def test_queue_is_bounded(tmp_path):
    slow = lambda path: FakeSource(n_frames=200, delay=0.02)  # noqa: E731
    _, store, mgr = make_manager(tmp_path, source=slow)
    first = mgr.submit_video("clip.mp4")
    assert wait_for(lambda: store.get_job(first["id"])["status"] == "running")
    mgr.submit_video("clip.mp4")
    mgr.submit_video("other.mp4")  # max_queued = 2 waiting
    with pytest.raises(QueueFull):
        mgr.submit_video("clip.mp4")
    mgr.shutdown(timeout=5)
    assert store.count_active() == 0


def test_cancel_running_and_queued(tmp_path):
    slow = lambda path: FakeSource(n_frames=500, delay=0.01)  # noqa: E731
    _, store, mgr = make_manager(tmp_path, source=slow)
    a = mgr.submit_video("clip.mp4")
    b = mgr.submit_video("other.mp4")
    assert wait_for(lambda: store.get_job(a["id"])["status"] == "running")
    assert mgr.cancel(b["id"])["status"] == "cancelled"
    mgr.cancel(a["id"])
    assert wait_for(finished(store, a["id"]))
    ja = store.get_job(a["id"])
    assert ja["status"] == "cancelled" and 0 < ja["frames_done"] < 500
    with pytest.raises(Conflict):
        mgr.cancel(a["id"])
    with pytest.raises(NotFound):
        mgr.cancel("0123456789abcdef")
    mgr.shutdown()


def test_failures_are_recorded_and_worker_survives(tmp_path):
    det = FakeDetector(fail_at=5)
    _, store, mgr = make_manager(tmp_path, det, FakeSource(n_frames=10))
    j1 = mgr.submit_video("clip.mp4")
    assert wait_for(finished(store, j1["id"]))
    r1 = store.get_job(j1["id"])
    assert r1["status"] == "failed" and "simulated inference failure" in r1["error"]
    assert r1["frames_done"] == 5  # partial progress kept
    det.fail_at = None
    j2 = mgr.submit_video("clip.mp4")
    assert wait_for(finished(store, j2["id"]))
    assert store.get_job(j2["id"])["status"] == "completed"
    mgr.shutdown()


def test_decode_error_mid_video_fails_job(tmp_path):
    _, store, mgr = make_manager(tmp_path, source=lambda p: FakeSource(n_frames=10, raise_after=4))
    j = mgr.submit_video("clip.mp4")
    assert wait_for(finished(store, j["id"]))
    r = store.get_job(j["id"])
    assert r["status"] == "failed" and r["error"].startswith("video error")
    mgr.shutdown()


def test_shutdown_interrupts_running_and_queued(tmp_path):
    slow = lambda path: FakeSource(n_frames=1000, delay=0.01)  # noqa: E731
    _, store, mgr = make_manager(tmp_path, source=slow)
    a = mgr.submit_video("clip.mp4")
    b = mgr.submit_video("other.mp4")
    assert wait_for(lambda: store.get_job(a["id"])["status"] == "running")
    mgr.shutdown(timeout=5)
    assert store.get_job(a["id"])["status"] == "interrupted"
    assert store.get_job(b["id"])["status"] == "interrupted"


def test_results_persist_and_stale_jobs_recovered_after_restart(tmp_path):
    det = FakeDetector(fire_schedule(range(0, 5)))
    cfg, store, mgr = make_manager(tmp_path, det, FakeSource(n_frames=10))
    j = mgr.submit_video("clip.mp4")
    assert wait_for(finished(store, j["id"]))
    mgr.shutdown()
    # a job left 'running' by a crashed process
    store.create_job("ffffffffffffffff", "video", "x", "x.mp4", {}, {}, 10)
    store.update_job("ffffffffffffffff", status="running")
    store.close()

    store2 = Store(cfg.db_path)
    assert store2.recover_after_restart() == 1
    assert store2.get_job("ffffffffffffffff")["status"] == "interrupted"
    assert store2.get_job(j["id"])["status"] == "completed"
    assert len(store2.list_events(j["id"])) == 1 and len(store2.list_alerts()) == 1
    store2.close()


def test_cli_style_manager_does_not_interrupt_live_jobs(tmp_path):
    slow = lambda path: FakeSource(n_frames=300, delay=0.01)  # noqa: E731
    cfg, store, mgr = make_manager(tmp_path, source=slow)
    job = mgr.submit_video("clip.mp4")
    assert wait_for(lambda: store.get_job(job["id"])["status"] == "running")
    other = JobManager(
        cfg, Store(cfg.db_path), FakeDetector(), video_source_factory=slow, annotate=False
    )
    other.start(warm_model=False, recover=False)
    assert store.get_job(job["id"])["status"] == "running"
    other.shutdown()
    mgr.shutdown()


def _active_event(store, job_id):
    evs = store.list_events(job_id)
    return evs and evs[0]["status"] == "active"


def test_cancel_with_active_incident_marks_it_interrupted_not_cleared(tmp_path):
    det = FakeDetector(fire_schedule(range(0, 1000)))
    cfg, store, mgr = make_manager(tmp_path, det, FakeSource(n_frames=1000, delay=0.01))
    j = mgr.submit_video("clip.mp4")
    assert wait_for(lambda: _active_event(store, j["id"]))
    mgr.cancel(j["id"])
    assert wait_for(finished(store, j["id"]))
    (ev,) = store.list_events(j["id"])
    assert ev["status"] == "interrupted" and ev["ended_by"] == "stopped"
    assert ev["end_s"] == ev["last_seen_s"]
    mgr.shutdown()


def test_restart_recovery_interrupts_incidents_left_active(tmp_path):
    cfg = make_config(tmp_path)
    store = Store(cfg.db_path)
    # a crashed process left job A running with an active incident, and job B completed
    store.create_job("aaaaaaaaaaaaaaaa", "stream", "cam", "Camera 01", {}, {}, None)
    store.update_job("aaaaaaaaaaaaaaaa", status="running")
    active = {
        "event_id": "aaaaaaaa-e0002",
        "class_name": "fire",
        "status": "active",
        "start_s": 40.0,
        "alert_s": 41.0,
        "end_s": None,
        "last_seen_s": 55.5,
        "last_seen_frame": 111,
        "hit_frames": 30,
    }
    cleared = {
        **active,
        "event_id": "aaaaaaaa-e0001",
        "status": "resolved",
        "start_s": 1.0,
        "alert_s": 2.0,
        "end_s": 9.0,
        "ended_by": "gap",
    }
    store.upsert_event("aaaaaaaaaaaaaaaa", active, "aaaaaaaa-e0002_alert.jpg")
    store.upsert_event("aaaaaaaaaaaaaaaa", cleared)
    store.create_job("bbbbbbbbbbbbbbbb", "video", "x", "x.mp4", {}, {}, 10)
    store.finish_job("bbbbbbbbbbbbbbbb", "completed")
    store.close()

    store2 = Store(cfg.db_path)
    assert store2.recover_after_restart() == 1
    evs = {e["event_id"]: e for e in store2.list_events("aaaaaaaaaaaaaaaa")}
    ev = evs["aaaaaaaa-e0002"]
    assert ev["status"] == "interrupted" and ev["ended_by"] == "server_restart"
    assert ev["end_s"] == 55.5 and ev["end_frame"] == 111 and ev["interrupted_at"]
    assert ev["keyframe"] == "aaaaaaaa-e0002_alert.jpg"  # nothing else lost
    assert evs["aaaaaaaa-e0001"]["status"] == "resolved"  # a genuine clearance stays one
    assert evs["aaaaaaaa-e0001"]["ended_by"] == "gap"
    # idempotent: a second recovery changes nothing
    assert store2.recover_after_restart() == 0
    assert store2.list_events("aaaaaaaaaaaaaaaa")[1]["status"] == "interrupted"
    store2.close()


def test_every_positive_frame_recorded_with_incident_fields(tmp_path):
    # fire in frames 3..8 plus a below-threshold box (0.28 < min_confidence 0.3) in frame 12
    sched = fire_schedule(range(3, 9))
    sched[12] = [("fire", 0.28)]
    cfg, store, mgr = make_manager(tmp_path, FakeDetector(sched), FakeSource(n_frames=20))
    job = mgr.submit_video("clip.mp4")
    assert wait_for(finished(store, job["id"]))
    rows = [
        json.loads(x)
        for x in (cfg.jobs_dir / job["id"] / "detections.jsonl").read_text().splitlines()
    ]
    assert [r["frame"] for r in rows] == [3, 4, 5, 6, 7, 8, 12]
    (ev,) = store.list_events(job["id"])
    for r in rows:
        assert r["job_id"] == job["id"] and r["ts"].endswith("+00:00")
        d = r["detections"][0]
        assert set(d) >= {"class_name", "confidence", "bbox", "qualifying", "event_id"}
    # frame 3 was still a candidate when written; from activation (frame 4) on it is known
    assert rows[0]["detections"][0]["event_id"] is None
    assert all(r["detections"][0]["event_id"] == ev["event_id"] for r in rows[1:6])
    assert rows[6]["detections"][0] == {
        **rows[6]["detections"][0],
        "qualifying": False,
        "event_id": None,
    }
    mgr.shutdown()


def test_positive_frames_are_flushed_while_the_job_runs(tmp_path):
    # 0.2 s per frame: a default 8 KB write buffer would hold ~75 lines (~15 s) before writing
    det = FakeDetector(fire_schedule(range(0, 100)))
    cfg, store, mgr = make_manager(tmp_path, det, FakeSource(n_frames=100, delay=0.2))
    j = mgr.submit_video("clip.mp4")
    path = cfg.jobs_dir / j["id"] / "detections.jsonl"
    assert wait_for(lambda: path.is_file() and len(path.read_text().splitlines()) >= 3, timeout=3)
    assert store.get_job(j["id"])["status"] == "running"
    mgr.cancel(j["id"])
    assert wait_for(finished(store, j["id"]))
    mgr.shutdown()


class FakeStream:
    """A live camera: frames keyed (camera, i) so one shared FakeDetector can tell them apart."""

    kind = "stream"

    def __init__(self, cam, n, delay=0.01):
        self.cam, self.n, self.delay = cam, n, delay
        self.meta, self.expected_frames, self.stride, self.reconnects = {}, None, None, 0
        self.warning, self.lost = None, False

    def frames(self, stop=None):
        from firewatch.app.sources import Frame

        for i in range(self.n):
            if stop is not None and stop.is_set():
                return
            time.sleep(self.delay)
            yield Frame(i, i * 0.5, (self.cam, i))


def test_two_cameras_have_independent_incidents_and_alerts(tmp_path):
    sched = {("cam01", i): [("fire", 0.8)] for i in range(0, 20)}  # one fire incident
    sched |= {("cam02", i): [("smoke", 0.7)] for i in range(5, 15)}  # smoke ...
    sched |= {("cam02", i): [("fire", 0.9)] for i in range(30, 40)}  # ... and later fire
    det = FakeDetector(sched)
    streams = {
        "rtsp://cam01/live": FakeStream("cam01", 60),
        "rtsp://cam02/live": FakeStream("cam02", 60),
    }
    cfg = make_config(tmp_path, stream={"max_concurrent": 2})
    store = Store(cfg.db_path)
    factory = lambda url, max_s: streams[url]  # noqa: E731
    mgr = JobManager(cfg, store, det, stream_source_factory=factory, annotate=False)
    mgr.start(warm_model=False)
    a = mgr.submit_stream("rtsp://cam01/live", 0, "Camera 01")
    b = mgr.submit_stream("rtsp://cam02/live", 0, "Camera 02")
    assert wait_for(lambda: all(finished(store, j["id"])() for j in (a, b)))
    ev_a, ev_b = store.list_events(a["id"]), store.list_events(b["id"])
    assert [(e["class_name"], e["status"]) for e in ev_a] == [("fire", "resolved")]
    assert [(e["class_name"], e["status"]) for e in ev_b] == [
        ("smoke", "resolved"),
        ("fire", "resolved"),
    ]
    al_a, al_b = store.list_alerts(job_id=a["id"]), store.list_alerts(job_id=b["id"])
    assert len(al_a) == 1 and len(al_b) == 2
    assert {x["source_name"] for x in al_a} == {"Camera 01"}
    assert {x["source_name"] for x in al_b} == {"Camera 02"}
    ids = [e["event_id"] for e in ev_a + ev_b]
    assert len(set(ids)) == 3  # no collisions between the two cameras
    mgr.shutdown()
