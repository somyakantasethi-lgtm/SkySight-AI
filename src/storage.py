"""Persistence layer: Supabase PostgreSQL (preferred) or local SQLite fallback.

The pipeline never waits on the network: ``StorageSink`` queues rows and a
background thread batches them into four tables:

* ``sessions``      one row per started pipeline run
* ``identities``    one row per persistent UUID identity (upserted)
* ``detections``    sampled per-frame detections
* ``trajectories``  sampled trajectory points

Backends share the same logical schema, so the dashboard and tests work
identically with either one.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import StorageConfig, resolve_path

log = logging.getLogger(__name__)

UPSERT_KEYS = {"sessions": "id", "identities": "id"}
CHUNK_SIZE = 200

# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
class SQLiteBackend:
    name = "sqlite"

    def __init__(self, path: str | Path):
        self.path = resolve_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_schema()

    def _create_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    source TEXT,
                    camera_type TEXT,
                    model TEXT,
                    device TEXT,
                    frames_processed INTEGER DEFAULT 0,
                    total_identities INTEGER DEFAULT 0,
                    reid_matches INTEGER DEFAULT 0,
                    fps_avg REAL
                );
                CREATE TABLE IF NOT EXISTS identities (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    class_name TEXT NOT NULL,
                    first_seen TEXT,
                    last_seen TEXT,
                    first_frame INTEGER,
                    last_frame INTEGER,
                    frames_tracked INTEGER DEFAULT 0,
                    segments INTEGER DEFAULT 1,
                    reid_hits INTEGER DEFAULT 0,
                    distance_px REAL DEFAULT 0,
                    avg_speed_px_s REAL DEFAULT 0,
                    last_bbox TEXT
                );
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    identity_id TEXT,
                    track_id INTEGER,
                    frame_idx INTEGER NOT NULL,
                    ts TEXT NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL,
                    bbox TEXT
                );
                CREATE TABLE IF NOT EXISTS trajectories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    identity_id TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    ts TEXT NOT NULL,
                    x REAL,
                    y REAL,
                    speed_px_s REAL,
                    bbox TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_detections_session ON detections(session_id, frame_idx);
                CREATE INDEX IF NOT EXISTS idx_trajectories_identity ON trajectories(session_id, identity_id, frame_idx);
                CREATE INDEX IF NOT EXISTS idx_identities_session ON identities(session_id);
                """
            )
            self._conn.commit()

    def write(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        cols = list(rows[0].keys())
        placeholders = ",".join("?" for _ in cols)
        if table in UPSERT_KEYS:
            key = UPSERT_KEYS[table]
            updates = ",".join(f"{c}=excluded.{c}" for c in cols if c != key)
            sql = (
                f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) "
                f"ON CONFLICT({key}) DO UPDATE SET {updates}"
            )
        else:
            sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders})"
        params = [
            tuple(json.dumps(v) if isinstance(v, (list, dict)) else v for v in (row.get(c) for c in cols))
            for row in rows
        ]
        with self._lock:
            self._conn.executemany(sql, params)
            self._conn.commit()

    def read_summary(self, limit_sessions: int = 10) -> dict[str, Any]:
        with self._lock:
            sessions = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?", (limit_sessions,)
                ).fetchall()
            ]
            latest = sessions[0]["id"] if sessions else None
            identities: list[dict] = []
            class_counts: list[dict] = []
            if latest:
                identities = [
                    dict(r)
                    for r in self._conn.execute(
                        "SELECT * FROM identities WHERE session_id=? ORDER BY first_seen ASC LIMIT 500", (latest,)
                    ).fetchall()
                ]
                class_counts = [
                    dict(r)
                    for r in self._conn.execute(
                        "SELECT class_name, COUNT(*) AS count FROM detections WHERE session_id=? "
                        "GROUP BY class_name ORDER BY count DESC LIMIT 20",
                        (latest,),
                    ).fetchall()
                ]
            total_identities = self._conn.execute("SELECT COUNT(*) FROM identities").fetchone()[0]
            total_detections = self._conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        return {
            "backend": self.name,
            "sessions": sessions,
            "identities": identities,
            "class_counts": class_counts,
            "latest_session": latest,
            "total_identities": total_identities,
            "total_detections": total_detections,
        }

    # -- detailed read APIs (used by the web API) ----------------------- #
    def list_sessions(self, limit: int = 50, offset: int = 0, q: str | None = None) -> dict[str, Any]:
        with self._lock:
            where, params = "", []
            if q:
                where = "WHERE source LIKE ? OR id LIKE ?"
                like = f"%{q}%"
                params = [like, like]
            total = self._conn.execute(f"SELECT COUNT(*) FROM sessions {where}", params).fetchone()[0]
            rows = [
                dict(r)
                for r in self._conn.execute(
                    f"SELECT * FROM sessions {where} ORDER BY started_at DESC LIMIT ? OFFSET ?",
                    [*params, int(limit), int(offset)],
                ).fetchall()
            ]
        return {"sessions": rows, "total": int(total), "limit": int(limit), "offset": int(offset)}

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return dict(row) if row else None

    def get_identities(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM identities WHERE session_id=? ORDER BY first_frame ASC", (session_id,)
                ).fetchall()
            ]
        return _decode_json_fields(rows, ("last_bbox",))

    def get_class_counts(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute(
                    "SELECT class_name, COUNT(*) AS count FROM detections WHERE session_id=? "
                    "GROUP BY class_name ORDER BY count DESC",
                    (session_id,),
                ).fetchall()
            ]

    def get_activity(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute(
                    "SELECT frame_idx, COUNT(*) AS count FROM detections WHERE session_id=? "
                    "GROUP BY frame_idx ORDER BY frame_idx",
                    (session_id,),
                ).fetchall()
            ]

    def get_trajectories(self, session_id: str, identity_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT identity_id, frame_idx, ts, x, y, speed_px_s, bbox FROM trajectories WHERE session_id=?"
        params: list[Any] = [session_id]
        if identity_id:
            sql += " AND identity_id=?"
            params.append(identity_id)
        sql += " ORDER BY identity_id, frame_idx"
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(sql, params).fetchall()]
        return _decode_json_fields(rows, ("bbox",))

    def get_detections(self, session_id: str, limit: int = 5000, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            rows = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT identity_id, track_id, frame_idx, ts, class_name, confidence, bbox "
                    "FROM detections WHERE session_id=? ORDER BY frame_idx ASC LIMIT ? OFFSET ?",
                    (session_id, int(limit), int(offset)),
                ).fetchall()
            ]
        return _decode_json_fields(rows, ("bbox",))

    def overview(self) -> dict[str, Any]:
        with self._lock:
            def count(table: str) -> int:
                return int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

            latest = self._conn.execute(
                "SELECT id, source, started_at FROM sessions ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        return {
            "backend": self.name,
            "sessions": count("sessions"),
            "identities": count("identities"),
            "detections": count("detections"),
            "trajectories": count("trajectories"),
            "latest_session": dict(latest) if latest else None,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _decode_json_fields(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> list[dict[str, Any]]:
    for row in rows:
        for field in fields:
            value = row.get(field)
            if isinstance(value, str) and value:
                try:
                    row[field] = json.loads(value)
                except (ValueError, TypeError):
                    pass
    return rows


class SupabaseBackend:
    name = "supabase"

    def __init__(self, url: str, key: str):
        from supabase import create_client

        self.client = create_client(url, key)
        self._lock = threading.Lock()

    def write(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with self._lock:
            if table in UPSERT_KEYS:
                self.client.table(table).upsert(rows, on_conflict=UPSERT_KEYS[table]).execute()
            else:
                self.client.table(table).insert(rows).execute()

    def read_summary(self, limit_sessions: int = 10) -> dict[str, Any]:
        with self._lock:
            sessions = (
                self.client.table("sessions").select("*").order("started_at", desc=True).limit(limit_sessions).execute().data
                or []
            )
            latest = sessions[0]["id"] if sessions else None
            identities: list[dict] = []
            class_counts: list[dict] = []
            if latest:
                identities = (
                    self.client.table("identities").select("*").eq("session_id", latest).order("first_seen").limit(500).execute().data
                    or []
                )
                detections = (
                    self.client.table("detections").select("class_name").eq("session_id", latest).limit(10000).execute().data
                    or []
                )
                counts: dict[str, int] = defaultdict(int)
                for row in detections:
                    counts[row["class_name"]] += 1
                class_counts = [
                    {"class_name": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:20]
                ]
            total_identities = self.client.table("identities").select("id", count="exact").limit(1).execute().count or 0
            total_detections = self.client.table("detections").select("id", count="exact").limit(1).execute().count or 0
        return {
            "backend": self.name,
            "sessions": sessions,
            "identities": identities,
            "class_counts": class_counts,
            "latest_session": latest,
            "total_identities": total_identities,
            "total_detections": total_detections,
        }

    # -- detailed read APIs (used by the web API) ----------------------- #
    def list_sessions(self, limit: int = 50, offset: int = 0, q: str | None = None) -> dict[str, Any]:
        with self._lock:
            query = self.client.table("sessions").select("*", count="exact")
            if q:
                query = query.ilike("source", f"%{q}%")
            result = query.order("started_at", desc=True).range(offset, offset + limit - 1).execute()
        return {"sessions": result.data or [], "total": int(result.count or 0), "limit": limit, "offset": offset}

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            rows = self.client.table("sessions").select("*").eq("id", session_id).limit(1).execute().data or []
        return rows[0] if rows else None

    def get_identities(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = (
                self.client.table("identities")
                .select("*")
                .eq("session_id", session_id)
                .order("first_frame")
                .limit(2000)
                .execute()
                .data
                or []
            )
        return rows

    def get_class_counts(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = (
                self.client.table("detections").select("class_name").eq("session_id", session_id).limit(50000).execute().data
                or []
            )
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[row["class_name"]] += 1
        return [{"class_name": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]

    def get_activity(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = (
                self.client.table("detections").select("frame_idx").eq("session_id", session_id).limit(50000).execute().data
                or []
            )
        counts: dict[int, int] = defaultdict(int)
        for row in rows:
            counts[int(row["frame_idx"])] += 1
        return [{"frame_idx": k, "count": v} for k, v in sorted(counts.items())]

    def get_trajectories(self, session_id: str, identity_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            query = (
                self.client.table("trajectories")
                .select("identity_id, frame_idx, ts, x, y, speed_px_s, bbox")
                .eq("session_id", session_id)
            )
            if identity_id:
                query = query.eq("identity_id", identity_id)
            rows = query.order("identity_id").order("frame_idx").limit(20000).execute().data or []
        return rows

    def get_detections(self, session_id: str, limit: int = 5000, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            rows = (
                self.client.table("detections")
                .select("identity_id, track_id, frame_idx, ts, class_name, confidence, bbox")
                .eq("session_id", session_id)
                .order("frame_idx")
                .range(offset, offset + limit - 1)
                .execute()
                .data
                or []
            )
        return rows

    def overview(self) -> dict[str, Any]:
        with self._lock:
            def count(table: str) -> int:
                return int(self.client.table(table).select("id", count="exact").limit(1).execute().count or 0)

            latest = (
                self.client.table("sessions").select("id, source, started_at").order("started_at", desc=True).limit(1).execute().data
                or []
            )
        return {
            "backend": self.name,
            "sessions": count("sessions"),
            "identities": count("identities"),
            "detections": count("detections"),
            "trajectories": count("trajectories"),
            "latest_session": latest[0] if latest else None,
        }

    def close(self) -> None:  # nothing persistent to release
        return None


def _read_secret(name: str) -> str:
    """Read a secret from the environment, falling back to Streamlit Cloud secrets."""
    value = (os.getenv(name) or "").strip()
    if value:
        return value
    try:  # st.secrets is only available inside a Streamlit runtime
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return ""


def supabase_credentials() -> tuple[str, str] | None:
    url = _read_secret("SUPABASE_URL")
    key = _read_secret("SUPABASE_KEY")
    if url and key:
        return url, key
    return None


def create_backend(cfg: StorageConfig | None = None, prefer_supabase: bool = True):
    """Supabase when credentials exist, otherwise SQLite."""
    if prefer_supabase:
        creds = supabase_credentials()
        if creds:
            try:
                return SupabaseBackend(*creds)
            except Exception as exc:
                log.warning("Supabase backend unavailable (%s); falling back to SQLite.", exc)
    sqlite_path = cfg.sqlite_path if cfg is not None else "data/skysight.db"
    return SQLiteBackend(sqlite_path)


def storage_backend_name() -> str:
    return "supabase" if supabase_credentials() else "sqlite"


def fetch_summary(limit_sessions: int = 10) -> dict[str, Any]:
    """Read recent sessions / identities / class counts from the active backend."""
    backend = create_backend()
    try:
        return backend.read_summary(limit_sessions=limit_sessions)
    finally:
        backend.close()


def fetch_overview() -> dict[str, Any]:
    backend = create_backend()
    try:
        return backend.overview()
    finally:
        backend.close()


def fetch_sessions(limit: int = 50, offset: int = 0, q: str | None = None) -> dict[str, Any]:
    backend = create_backend()
    try:
        return backend.list_sessions(limit=limit, offset=offset, q=q)
    finally:
        backend.close()


def fetch_session_bundle(session_id: str, include_trajectories: bool = True) -> dict[str, Any] | None:
    """Everything the session-detail page needs in one round trip."""
    backend = create_backend()
    try:
        session = backend.get_session(session_id)
        if session is None:
            return None
        identities = backend.get_identities(session_id)
        class_counts = backend.get_class_counts(session_id)
        activity = backend.get_activity(session_id)
        trajectories = backend.get_trajectories(session_id) if include_trajectories else []
        detections_total = sum(int(row["count"]) for row in class_counts)
        return {
            "session": session,
            "identities": identities,
            "class_counts": class_counts,
            "activity": activity,
            "trajectories": trajectories,
            "detections_total": detections_total,
            "trajectory_points": len(trajectories),
        }
    finally:
        backend.close()


def fetch_trajectories(session_id: str, identity_id: str | None = None) -> list[dict[str, Any]]:
    backend = create_backend()
    try:
        return backend.get_trajectories(session_id, identity_id)
    finally:
        backend.close()


def fetch_detections(session_id: str, limit: int = 5000, offset: int = 0) -> list[dict[str, Any]]:
    backend = create_backend()
    try:
        return backend.get_detections(session_id, limit=limit, offset=offset)
    finally:
        backend.close()


# --------------------------------------------------------------------------- #
# Row builders
# --------------------------------------------------------------------------- #
def _iso(unix_seconds: float) -> str:
    return datetime.fromtimestamp(unix_seconds, tz=timezone.utc).isoformat()


def build_session_row(
    session_id: str,
    meta: dict[str, Any],
    started_unix: float,
    ended_unix: float | None = None,
    frames_processed: int = 0,
    total_identities: int = 0,
    reid_matches: int = 0,
    fps_avg: float | None = None,
) -> dict[str, Any]:
    return {
        "id": session_id,
        "started_at": _iso(started_unix),
        "ended_at": _iso(ended_unix) if ended_unix is not None else None,
        "source": str(meta.get("source", "")),
        "camera_type": str(meta.get("camera_type", "")),
        "model": str(meta.get("model", "")),
        "device": str(meta.get("device", "")),
        "frames_processed": int(frames_processed),
        "total_identities": int(total_identities),
        "reid_matches": int(reid_matches),
        "fps_avg": float(fps_avg) if fps_avg is not None else None,
    }


def build_identity_row(ident, session_id: str, started_unix: float, trajectory=None) -> dict[str, Any]:
    distance = float(trajectory.distance_px) if trajectory is not None else 0.0
    duration = max(ident.last_seen - ident.first_seen, 1e-3)
    return {
        "id": ident.id,
        "session_id": session_id,
        "class_name": ident.class_name,
        "first_seen": _iso(started_unix + ident.first_seen),
        "last_seen": _iso(started_unix + ident.last_seen),
        "first_frame": int(ident.first_frame),
        "last_frame": int(ident.last_frame),
        "frames_tracked": int(ident.frames),
        "segments": int(ident.segments),
        "reid_hits": int(ident.reid_hits),
        "distance_px": round(distance, 2),
        "avg_speed_px_s": round(distance / duration, 2),
        "last_bbox": [round(float(v), 2) for v in ident.last_bbox] if ident.last_bbox else None,
    }


# --------------------------------------------------------------------------- #
# Asynchronous sink used by the pipeline / dashboard / CLI
# --------------------------------------------------------------------------- #
class StorageSink:
    """Thread-safe, batched writer. Call ``start_session``, ``record_frame``,
    ``end_session`` and finally ``close``."""

    def __init__(self, cfg: StorageConfig, backend=None):
        self.cfg = cfg
        self.backend = backend or create_backend(cfg)
        self.rows_written = 0
        self.errors = 0
        self.last_error: str | None = None
        self._q: "queue.Queue[tuple[str, Any] | None]" = queue.Queue()
        self._started_unix: float | None = None
        self._thread = threading.Thread(target=self._worker, name="skysight-storage", daemon=True)
        self._thread.start()

    @property
    def name(self) -> str:
        return self.backend.name

    # -- producer side -------------------------------------------------- #
    def start_session(self, session_id: str, meta: dict[str, Any], started_unix: float | None = None) -> None:
        self._started_unix = started_unix if started_unix is not None else time.time()
        row = build_session_row(session_id, meta, self._started_unix)
        self._q.put(("start", row))

    def record_frame(self, session_id: str, frame_idx: int, ts_rel: float, objects, identities, trajectories) -> None:
        """Queue sampled detections / trajectory points / identity snapshots."""
        if self._started_unix is None or frame_idx % max(1, int(self.cfg.every_n_frames)) != 0:
            return
        base = self._started_unix + ts_rel
        ts_iso = _iso(base)
        det_rows, traj_rows, ident_rows = [], [], []
        for obj in objects:
            bbox = [round(float(v), 2) for v in obj.bbox]
            det_rows.append(
                {
                    "session_id": session_id,
                    "identity_id": obj.identity_id,
                    "track_id": int(obj.track_id),
                    "frame_idx": int(frame_idx),
                    "ts": ts_iso,
                    "class_name": obj.class_name,
                    "confidence": round(float(obj.confidence), 4),
                    "bbox": bbox,
                }
            )
            traj_rows.append(
                {
                    "session_id": session_id,
                    "identity_id": obj.identity_id,
                    "frame_idx": int(frame_idx),
                    "ts": ts_iso,
                    "x": round(float(obj.center[0]), 2),
                    "y": round(float(obj.center[1]), 2),
                    "speed_px_s": round(float(obj.speed), 2),
                    "bbox": bbox,
                }
            )
            ident = identities.get(obj.identity_id)
            if ident is not None:
                ident_rows.append(build_identity_row(ident, session_id, self._started_unix, trajectories.get(ident.id)))
        if det_rows or ident_rows:
            self._q.put(("frame", {"detections": det_rows, "trajectories": traj_rows, "identities": ident_rows}))

    def end_session(
        self,
        session_id: str,
        meta: dict[str, Any],
        started_unix: float,
        summary: dict[str, Any],
        identities: dict,
        trajectories: dict,
    ) -> None:
        """Queue the final session row + final identity snapshots, then wait for flush."""
        session_row = build_session_row(
            session_id,
            meta,
            started_unix,
            ended_unix=time.time(),
            frames_processed=summary.get("frames_processed", 0),
            total_identities=summary.get("total_identities", 0),
            reid_matches=summary.get("reid_matches", 0),
            fps_avg=summary.get("fps_avg"),
        )
        ident_rows = [build_identity_row(i, session_id, started_unix, trajectories.get(i.id)) for i in identities.values()]
        done = threading.Event()
        self._q.put(("end", {"session": session_row, "identities": ident_rows, "done": done}))
        done.wait(timeout=30.0)

    def close(self, timeout: float = 10.0) -> None:
        self._q.put(None)
        self._thread.join(timeout=timeout)

    # -- worker side ---------------------------------------------------- #
    def _worker(self) -> None:
        sessions: dict[str, dict] = {}
        identities: dict[str, dict] = {}
        detections: list[dict] = []
        trajectories: list[dict] = []
        last_flush = time.monotonic()

        def flush() -> None:
            nonlocal last_flush
            # Order matters: parent rows (sessions, identities) before children.
            batches = [
                ("sessions", list(sessions.values())),
                ("identities", list(identities.values())),
                ("detections", detections),
                ("trajectories", trajectories),
            ]
            for table, rows in batches:
                for i in range(0, len(rows), CHUNK_SIZE):
                    chunk = rows[i : i + CHUNK_SIZE]
                    try:
                        self.backend.write(table, chunk)
                        self.rows_written += len(chunk)
                    except Exception as exc:  # keep the video loop alive even if the DB hiccups
                        self.errors += 1
                        self.last_error = f"{table}: {exc}"
                        log.warning("Storage write failed for %s: %s", table, exc)
            sessions.clear()
            identities.clear()
            detections.clear()
            trajectories.clear()
            last_flush = time.monotonic()

        while True:
            timeout = max(0.05, self.cfg.flush_interval_s - (time.monotonic() - last_flush))
            try:
                item = self._q.get(timeout=timeout)
            except queue.Empty:
                flush()
                continue
            if item is None:
                flush()
                break
            kind, payload = item
            if kind == "start":
                sessions[payload["id"]] = payload
            elif kind == "frame":
                detections.extend(payload["detections"])
                trajectories.extend(payload["trajectories"])
                for row in payload["identities"]:
                    identities[row["id"]] = row
                if len(detections) >= CHUNK_SIZE * 2:
                    flush()
            elif kind == "end":
                sessions[payload["session"]["id"]] = payload["session"]
                for row in payload["identities"]:
                    identities[row["id"]] = row
                flush()
                payload["done"].set()
        try:
            self.backend.close()
        except Exception:
            pass
