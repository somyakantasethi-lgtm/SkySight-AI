import pytest

from src.config import StorageConfig
from src.reid import Identity
from src.storage import SQLiteBackend, StorageSink
from src.tracker import TrackedObject
from src.trajectory import Trajectory


def make_identity():
    return Identity(
        id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        short_id="AAAA",
        class_name="person",
        first_seen=0.0,
        last_seen=2.0,
        first_frame=0,
        last_frame=4,
        frames=5,
        active_track_id=1,
        prototype=None,
        last_bbox=(1.0, 2.0, 11.0, 22.0),
    )


def test_sqlite_sink_roundtrip(tmp_path):
    db_path = tmp_path / "test.db"
    backend = SQLiteBackend(db_path)
    cfg = StorageConfig(every_n_frames=2, flush_interval_s=0.05, sqlite_path=str(db_path))
    sink = StorageSink(cfg, backend=backend)

    session_id = "11111111-1111-1111-1111-111111111111"
    meta = {"source": "unit-test", "camera_type": "webcam", "model": "yolo11n.pt", "device": "cpu"}
    started = 1_700_000_000.0
    sink.start_session(session_id, meta, started_unix=started)

    ident = make_identity()
    identities = {ident.id: ident}
    traj = Trajectory(smoothing=1.0)
    traj.add(6.0, 12.0, 0.0)
    trajectories = {ident.id: traj}
    obj = TrackedObject(
        identity_id=ident.id,
        short_id=ident.short_id,
        track_id=1,
        class_name="person",
        confidence=0.9,
        bbox=(1.0, 2.0, 11.0, 22.0),
        center=(6.0, 12.0),
        speed=4.0,
    )
    for f in range(5):
        sink.record_frame(session_id, f, f * 0.5, [obj], identities, trajectories)
    ident.last_seen = 2.0
    ident.active_track_id = None
    summary = {"frames_processed": 5, "total_identities": 1, "reid_matches": 0, "fps_avg": 12.5}
    sink.end_session(session_id, meta, started, summary, identities, trajectories)

    data = backend.read_summary()
    assert data["backend"] == "sqlite"
    assert len(data["sessions"]) == 1
    session = data["sessions"][0]
    assert session["id"] == session_id
    assert session["frames_processed"] == 5
    assert session["ended_at"] is not None
    assert session["fps_avg"] == pytest.approx(12.5)
    assert data["total_identities"] == 1
    assert len(data["identities"]) == 1
    row = data["identities"][0]
    assert row["class_name"] == "person"
    assert row["first_seen"].startswith("2023-11-14")
    assert row["last_bbox"] == "[1.0, 2.0, 11.0, 22.0]"
    assert data["class_counts"] == [{"class_name": "person", "count": 3}]

    with backend._lock:
        n_det = backend._conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        n_traj = backend._conn.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0]
    assert n_det == 3 and n_traj == 3  # frames 0, 2, 4 sampled
    assert sink.errors == 0
    sink.close()


def test_sink_survives_failing_backend(tmp_path):
    class BrokenBackend:
        name = "broken"

        def write(self, table, rows):
            raise RuntimeError("db down")

        def close(self):
            pass

    cfg = StorageConfig(every_n_frames=1, flush_interval_s=0.05)
    sink = StorageSink(cfg, backend=BrokenBackend())
    session_id = "22222222-2222-2222-2222-222222222222"
    meta = {"source": "unit-test", "camera_type": "webcam", "model": "yolo11n.pt", "device": "cpu"}
    sink.start_session(session_id, meta, started_unix=1_700_000_000.0)
    ident = make_identity()
    obj = TrackedObject(ident.id, ident.short_id, 1, "person", 0.9, (0.0, 0.0, 10.0, 10.0), (5.0, 5.0))
    sink.record_frame(session_id, 0, 0.0, [obj], {ident.id: ident}, {})
    sink.end_session(
        session_id, meta, 1_700_000_000.0,
        {"frames_processed": 1, "total_identities": 1, "reid_matches": 0, "fps_avg": 1.0},
        {ident.id: ident}, {},
    )
    sink.close()
    assert sink.errors > 0 and sink.rows_written == 0
    assert "db down" in sink.last_error
