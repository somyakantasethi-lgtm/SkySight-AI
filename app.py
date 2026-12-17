"""SkySight AI - interactive Streamlit dashboard.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.config import device_label, load_config, resolve_device, resolve_path
from src.device import available_gpu
from src.storage import StorageSink, fetch_summary, storage_backend_name
from src.tracker import VisionPipeline
from src.video_source import DEFAULT_SAMPLE, SAMPLE_FILES, FrameQueueSource, list_webcams, open_source
from src.viz import draw_overlay

try:  # browser-side webcam streamed with WebRTC (optional dependency)
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
except Exception:  # pragma: no cover - package missing
    WebRtcMode = None  # type: ignore[assignment]
    webrtc_streamer = None  # type: ignore[assignment]

try:  # control-flow exceptions raised by Streamlit on reruns / stops
    from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException
except Exception:  # pragma: no cover - older Streamlit layout
    try:
        from streamlit.runtime.scriptrunner import RerunException, StopException  # type: ignore[no-redef]
    except Exception:
        class RerunException(BaseException):  # type: ignore[no-redef]
            pass

        class StopException(BaseException):  # type: ignore[no-redef]
            pass

load_dotenv(resolve_path(".env"))

st.set_page_config(page_title="SkySight AI", page_icon="🎯", layout="wide")


@st.cache_resource
def _browser_camera_registry() -> dict[str, FrameQueueSource]:
    """token -> FrameQueueSource shared across Streamlit reruns and script modules.

    The WebRTC callback runs on a worker thread that keeps a reference to the
    module globals of the run that created it, so a plain module-level dict
    would be recreated (and emptied) on every rerun.
    """
    return {}


def _browser_camera_callback(token: str):
    # Resolve the shared registry on the script thread and capture it: the
    # callback itself runs on the WebRTC worker thread, outside Streamlit's
    # script context.
    registry = _browser_camera_registry()

    def callback(frame):
        source = registry.get(token)
        if source is not None:
            try:
                source.push(frame.to_ndarray(format="bgr24"))
            except Exception:
                pass
        return frame

    return callback

log = logging.getLogger(__name__)

HERO_HTML = """
<div style="background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
            border-radius: 16px; padding: 34px 34px 28px 34px; color: #f5f7fa; min-height: 430px;">
  <div style="font-size: 13px; letter-spacing: 2px; opacity: .75; text-transform: uppercase;">Intelligent video monitoring</div>
  <h2 style="margin: 8px 0 6px 0; color: #ffffff; font-size: 30px;">Detect &middot; Track &middot; Re-Identify &middot; Analyse</h2>
  <p style="opacity: .85; max-width: 720px; font-size: 15px; line-height: 1.55;">
    Point a webcam, a recorded clip or a drone stream at the pipeline. Every person gets a
    persistent UUID that survives occlusions and re-entries, every movement is turned into a
    trajectory, and everything is stored for later analysis.
  </p>
  <div style="display: flex; gap: 14px; flex-wrap: wrap; margin-top: 22px;">
    <div style="flex: 1 1 170px; background: rgba(255,255,255,.08); border-radius: 12px; padding: 14px 16px;">
      <div style="font-weight: 700; color: #7ee8fa;">1 &middot; Detection</div>
      <div style="font-size: 13px; opacity: .85; margin-top: 4px;">YOLO11n finds objects in every frame with a confidence score.</div>
    </div>
    <div style="flex: 1 1 170px; background: rgba(255,255,255,.08); border-radius: 12px; padding: 14px 16px;">
      <div style="font-weight: 700; color: #7ee8fa;">2 &middot; Tracking</div>
      <div style="font-size: 13px; opacity: .85; margin-top: 4px;">ByteTrack links detections into short-lived track IDs frame to frame.</div>
    </div>
    <div style="flex: 1 1 170px; background: rgba(255,255,255,.08); border-radius: 12px; padding: 14px 16px;">
      <div style="font-weight: 700; color: #7ee8fa;">3 &middot; Re-ID</div>
      <div style="font-size: 13px; opacity: .85; margin-top: 4px;">OSNet appearance embeddings re-associate lost tracks with persistent UUIDs.</div>
    </div>
    <div style="flex: 1 1 170px; background: rgba(255,255,255,.08); border-radius: 12px; padding: 14px 16px;">
      <div style="font-weight: 700; color: #7ee8fa;">4 &middot; Analytics</div>
      <div style="font-size: 13px; opacity: .85; margin-top: 4px;">Trails, speed and distance are visualised live and saved to Supabase.</div>
    </div>
  </div>
  <div style="margin-top: 22px; font-size: 13px; opacity: .7;">
    &larr; Pick a source in the sidebar and press <b>Start</b>. First run downloads YOLO11n (~5 MB) and OSNet (~2 MB).
  </div>
</div>
"""


# --------------------------------------------------------------------------- #
# Session lifecycle helpers
# --------------------------------------------------------------------------- #
def finalize_session(notice: str | None = None) -> bool:
    """Close source / pipeline / sink for the current session. Idempotent."""
    pipe = st.session_state.pop("pipeline", None)
    src = st.session_state.pop("source", None)
    token = st.session_state.get("webrtc_token")
    if token:
        _browser_camera_registry().pop(token, None)
    sink = st.session_state.pop("sink", None)
    meta = st.session_state.pop("session_meta", None)
    started_unix = st.session_state.pop("started_unix", None)
    st.session_state.pop("cfg", None)
    st.session_state["running"] = False

    if pipe is None and src is None and sink is None:
        return False

    if src is not None:
        try:
            src.close()
        except Exception:
            pass
    if pipe is not None:
        summary = pipe.summary()
        st.session_state["last_summary"] = summary
        try:
            st.session_state["last_rows"] = pipe.identity_rows()
        except Exception:
            pass
        if sink is not None and meta is not None and started_unix is not None:
            try:
                sink.end_session(
                    pipe.session_id, meta, started_unix, summary, pipe.gallery.identities, pipe.trajectories
                )
            except Exception as exc:
                log.warning("Could not finalize storage: %s", exc)
            finally:
                try:
                    sink.close()
                except Exception:
                    pass
        elif sink is not None:
            try:
                sink.close()
            except Exception:
                pass

    st.session_state["notice"] = notice or "Session finished."
    st.session_state.pop("db_summary", None)
    return True


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
running_now = st.session_state.get("running", False)

with st.sidebar:
    st.title("🎯 SkySight AI")
    st.caption("Detection · Tracking · Re-ID · Trajectories")

    source_type = st.radio(
        "Video source",
        ["Sample video", "Webcam", "Browser webcam (WebRTC)", "Video file", "Drone stream (RTSP / URL)"],
        index=0,
        disabled=running_now,
    )

    sample_name = DEFAULT_SAMPLE
    cam_index = 0
    webcam_playing = False
    uploaded = None
    stream_url = ""
    if source_type == "Sample video":
        sample_name = st.selectbox(
            "Sample clip",
            list(SAMPLE_FILES),
            index=list(SAMPLE_FILES).index(DEFAULT_SAMPLE),
            format_func=lambda k: f"{k} - {SAMPLE_FILES[k][:28]}",
            disabled=running_now,
        )
        st.caption(SAMPLE_FILES[sample_name])
    elif source_type == "Webcam":
        if "webcam_scan" not in st.session_state:
            st.session_state["webcam_scan"] = list_webcams()
        if st.button("↻ Rescan cameras", disabled=running_now):
            st.session_state["webcam_scan"] = list_webcams()
        detected = st.session_state["webcam_scan"]
        if detected:
            cam_index = int(
                st.selectbox(
                    "Camera index",
                    detected,
                    index=0,
                    format_func=lambda i: f"Camera {i}" + (" (default)" if i == 0 else ""),
                    disabled=running_now,
                    help="Only cameras that answered a quick test grab are listed.",
                )
            )
            st.caption("Pick the camera that answered. Close other apps that hold it.")
        else:
            cam_index = 0
            st.info(
                "No camera is available to this app. On a hosted deployment (such as Streamlit Cloud) it runs on a "
                "remote server with no webcam — use **Sample video**, upload a **Video file**, or a **Drone stream** "
                "instead. For live camera capture, run `streamlit run app.py` on your own computer."
            )
            st.caption("On your own machine: close other apps using the camera, check camera permissions, then rescan.")
    elif source_type == "Browser webcam (WebRTC)":
        token = st.session_state.setdefault("webrtc_token", uuid.uuid4().hex[:8])
        if webrtc_streamer is None or WebRtcMode is None:
            st.error("Browser camera support needs the `streamlit-webrtc` package (`pip install streamlit-webrtc`).")
        else:
            ctx = webrtc_streamer(
                key=f"skysight-webcam-{token}",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=_browser_camera_callback(token),
                media_stream_constraints={
                    "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                    "audio": False,
                },
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                async_processing=True,
            )
            webcam_playing = bool(ctx is not None and ctx.state.playing)
            if webcam_playing:
                st.caption("Camera live. Press **▶ Start** below to analyse the stream.")
            else:
                st.caption("Press **START** in the camera panel, allow camera access, then press **▶ Start** below.")
    elif source_type == "Video file":
        uploaded = st.file_uploader(
            "Upload a clip (webcam recording or drone footage)", type=["mp4", "mov", "avi", "mkv", "webm"], disabled=running_now
        )
    else:
        stream_url = st.text_input("Stream URL", placeholder="rtsp://user:pass@192.168.1.10:8554/stream", disabled=running_now)
        st.caption("Drone ground-station RTSP/UDP feed or any HTTP video URL.")

    profile = st.selectbox(
        "Camera profile",
        ["webcam", "aerial"],
        index=0,
        format_func=lambda p: {"webcam": "Webcam / CCTV", "aerial": "Aerial / drone footage"}.get(p, p),
        disabled=running_now,
    )
    base_cfg = load_config(profile)

    gpu_device = available_gpu()
    use_gpu = st.checkbox(
        "Use GPU acceleration" + (f" ({device_label(gpu_device)})" if gpu_device else ""),
        value=False,
        disabled=running_now or gpu_device is None,
        help=(
            "Off by default: YOLO11n and OSNet run on the CPU. Turn this on to run them on the GPU "
            "when this machine has a CUDA GPU (or Apple Silicon GPU)."
        ),
    )
    if gpu_device is None:
        st.caption("No GPU detected on this machine — running on CPU.")
    device_choice = gpu_device if (use_gpu and gpu_device) else "cpu"

    with st.expander("Pipeline settings", expanded=False):
        save_db = st.checkbox("Save session to database", value=base_cfg.storage.enabled)
        conf = st.slider("Detection confidence", 0.05, 0.95, float(base_cfg.conf), 0.05, key=f"conf_{profile}")
        imgsz = st.select_slider(
            "Inference image size", options=[320, 480, 640, 800, 960, 1280], value=int(base_cfg.imgsz), key=f"imgsz_{profile}"
        )
        reid_enabled = st.checkbox("Person re-identification (OSNet)", value=base_cfg.reid.enabled)
        reid_model = st.selectbox(
            "ReID model",
            ["osnet_x0_25_msmt17", "osnet_x0_5_msmt17", "osnet_x0_75_msmt17", "osnet_x1_0_msmt17"],
            index=0,
            disabled=not reid_enabled,
            help="x0.25 is fastest (great on CPU); x1.0 is the most accurate.",
        )
        reid_threshold = st.slider(
            "Re-ID match threshold", 0.30, 0.95, float(base_cfg.reid.threshold), 0.05, key=f"reid_{profile}"
        )
        show_speed = st.checkbox("Show speed in box labels", value=False)

    st.divider()
    camera_blocked = (source_type == "Webcam" and not st.session_state.get("webcam_scan")) or (
        source_type == "Browser webcam (WebRTC)" and not webcam_playing
    )
    if camera_blocked and not running_now:
        st.caption("Start is disabled until a camera is live.")
    btn_start_col, btn_stop_col = st.columns(2)
    start_clicked = btn_start_col.button("▶ Start", type="primary", width="stretch", disabled=running_now or camera_blocked)
    stop_clicked = btn_stop_col.button("⏹ Stop", width="stretch", disabled=not running_now)
    st.caption(
        f"Device: {device_label(resolve_device(device_choice))} · Storage: {storage_backend_name().upper()}"
    )
    if storage_backend_name() == "sqlite":
        st.caption("Tip: add `SUPABASE_URL` + `SUPABASE_KEY` to `.env` to store sessions in Supabase PostgreSQL.")


# --------------------------------------------------------------------------- #
# Header + session start / stop handling
# --------------------------------------------------------------------------- #
st.markdown("<h1 style='margin-bottom:0'>🎯 SkySight AI</h1>", unsafe_allow_html=True)
st.caption("Real-time object detection (YOLO11n) · multi-object tracking (ByteTrack) · person re-identification (OSNet) · trajectory analytics")

if (notice := st.session_state.pop("notice", None)) is not None:
    st.info(notice)
if (start_error := st.session_state.pop("start_error", None)) is not None:
    st.error(f"Could not start the session: {start_error}")

if stop_clicked and st.session_state.get("running"):
    finalize_session("Session stopped.")
    running_now = False
    st.rerun()
elif start_clicked and not st.session_state.get("running"):
    pipe = src = sink = None
    try:
        if source_type == "Sample video":
            source_arg = sample_name
        elif source_type == "Webcam":
            source_arg = cam_index
        elif source_type == "Browser webcam (WebRTC)":
            if webrtc_streamer is None:
                raise RuntimeError("Browser camera support needs the `streamlit-webrtc` package.")
            if not webcam_playing:
                raise RuntimeError("Press START in the camera panel first.")
            source_arg = None
        elif source_type == "Video file":
            if uploaded is None:
                raise ValueError("Upload a video file first.")
            upload_dir = resolve_path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)
            upload_path = upload_dir / Path(uploaded.name).name
            upload_path.write_bytes(uploaded.getvalue())
            source_arg = upload_path
        else:
            if not stream_url.strip():
                raise ValueError("Enter an RTSP / HTTP stream URL.")
            source_arg = stream_url.strip()

        overrides = {
            "device": device_choice,
            "conf": conf,
            "imgsz": imgsz,
            "reid": {"enabled": reid_enabled, "model": reid_model, "threshold": reid_threshold},
            "storage": {"enabled": save_db},
        }
        cfg = load_config(profile, overrides=overrides)

        with st.spinner("Loading YOLO11n + OSNet and opening the video source..."):
            pipe = VisionPipeline(cfg)
            pipe.load()
            if source_type == "Browser webcam (WebRTC)":
                token = str(st.session_state.get("webrtc_token", ""))
                src = FrameQueueSource("browser webcam")
                _browser_camera_registry()[token] = src
            else:
                src = open_source(source_arg, cfg)
            meta = pipe.session_meta(src.label)
            started_unix = time.time()
            if save_db:
                sink = StorageSink(cfg.storage)
                sink.start_session(pipe.session_id, meta, started_unix=started_unix)
                pipe.attach_sink(sink)

        st.session_state.update(
            running=True,
            pipeline=pipe,
            source=src,
            sink=sink,
            cfg=cfg,
            session_meta=meta,
            started_unix=started_unix,
            show_speed=show_speed,
            start_error=None,
        )
        # Rerun once so the sidebar renders the "running" state (Stop enabled,
        # Start disabled) before the blocking live loop takes over this run.
        st.rerun()
    except Exception as exc:
        if isinstance(src, FrameQueueSource):
            _browser_camera_registry().pop(str(st.session_state.get("webrtc_token", "")), None)
        if src is not None:
            src.close()
        if sink is not None:
            try:
                sink.close()
            except Exception:
                pass
        st.session_state["running"] = False
        st.session_state["start_error"] = str(exc)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_live, tab_db, tab_about = st.tabs(["📹 Live", "🗄️ Database", "ℹ️ About"])

with tab_live:
    video_col, side_col = st.columns([2.05, 1], gap="medium")
    with video_col:
        video_ph = st.empty()
        status_ph = st.empty()
    with side_col:
        row1 = st.columns(2)
        row2 = st.columns(2)
        fps_ph = row1[0].empty()
        active_ph = row1[1].empty()
        ids_ph = row2[0].empty()
        reid_ph = row2[1].empty()
        info_ph = st.empty()
        class_ph = st.empty()
        st.markdown("**Tracked identities**")
        table_ph = st.empty()

with tab_db:
    st.subheader("Stored sessions & identities")
    backend_label = storage_backend_name().upper()
    if backend_label == "SUPABASE":
        st.caption("Backend: **Supabase PostgreSQL** (credentials found in environment / `.env`).")
    else:
        st.caption(
            "Backend: **SQLite fallback** (`data/skysight.db`). Set `SUPABASE_URL` and `SUPABASE_KEY` in `.env` "
            "and run `db/schema.sql` in the Supabase SQL editor to switch to Supabase PostgreSQL."
        )
    db_top = st.columns([1, 4])
    if db_top[0].button("🔄 Refresh", key="refresh_db"):
        st.session_state.pop("db_summary", None)
    if "db_summary" not in st.session_state:
        try:
            st.session_state["db_summary"] = fetch_summary()
        except Exception as exc:
            st.session_state["db_summary"] = {"error": str(exc)}

    data = st.session_state["db_summary"]
    if data.get("error"):
        db_top[1].error(f"Could not read the database: {data['error']}")
    else:
        m = st.columns(4)
        m[0].metric("Sessions", len(data.get("sessions", [])))
        m[1].metric("Total identities", data.get("total_identities", 0))
        m[2].metric("Total detections", data.get("total_detections", 0))
        m[3].metric("Latest session", (data.get("latest_session") or "—")[:8])

        sessions = data.get("sessions", [])
        if sessions:
            st.markdown("**Recent sessions**")
            cols = ["id", "started_at", "ended_at", "source", "camera_type", "model", "device",
                    "frames_processed", "total_identities", "reid_matches", "fps_avg"]
            sdf = pd.DataFrame(sessions)
            st.dataframe(sdf[[c for c in cols if c in sdf.columns]], hide_index=True, width="stretch")

            identities = data.get("identities", [])
            if identities:
                st.markdown("**Identities in the latest session**")
                idf = pd.DataFrame(identities)
                icols = ["id", "class_name", "first_seen", "last_seen", "frames_tracked", "segments", "reid_hits",
                         "distance_px", "avg_speed_px_s"]
                st.dataframe(idf[[c for c in icols if c in idf.columns]].head(100), hide_index=True, width="stretch")
            counts = data.get("class_counts", [])
            if counts:
                st.markdown("**Detections by class (latest session)**")
                cdf = pd.DataFrame(counts).set_index("class_name")
                st.bar_chart(cdf, height=240)
        else:
            st.info("No sessions stored yet. Run a session with 'Save session to database' enabled.")

with tab_about:
    st.subheader("How SkySight AI works")
    st.markdown(
        """
1. **Detection - YOLO11n** (`ultralytics`): single-stage object detector run on the NVIDIA GPU when CUDA is available.
2. **Multi-object tracking - ByteTrack** (`bytetrack.yaml`): associates detections across frames using motion and IoU, producing ephemeral numeric track IDs.
3. **Person re-identification - OSNet (TorchReID weights)**: every person crop is embedded into a 512-d appearance vector. A gallery compares new track IDs against prototypes of identities that are currently off-screen (cosine similarity >= threshold, within a TTL) and re-uses their **persistent UUID**. Prototypes are updated with an exponential moving average. If OSNet weights cannot be downloaded, a colour-histogram embedder is used as a fallback.
4. **Trajectory analytics**: per-identity smoothed trails, speed (px/s over a sliding window) and distance travelled; visualised as fading motion paths.
5. **Storage**: sessions, identities, sampled detections and trajectory points are batched on a background thread and written to **Supabase PostgreSQL** (`db/schema.sql`) or to the local SQLite fallback (`data/skysight.db`).
6. **Dashboard**: this Streamlit app provides the live view, identity table and database browser. `python -m scripts.run_cli` runs the same pipeline headlessly.

**Camera profiles** (edit in `config.yaml`): `webcam` is tuned for 720p close-range footage and `aerial` raises the inference resolution to 1280 with a lower confidence threshold and smaller minimum box height for drone footage.
        """
    )
    st.markdown("**Useful commands**")
    st.code(
        "streamlit run app.py\n"
        "python -m scripts.run_cli --source sample --max-frames 300\n"
        "python -m scripts.run_cli --source 0 --profile webcam\n"
        "python -m scripts.run_cli --source data/drone.mp4 --profile aerial --no-display --output out/drone.mp4\n"
        "python -m pytest -q",
        language="bash",
    )


# --------------------------------------------------------------------------- #
# Landing state or live loop
# --------------------------------------------------------------------------- #
if not st.session_state.get("running"):
    status_ph.empty()
    video_ph.markdown(HERO_HTML, unsafe_allow_html=True)
    last = st.session_state.get("last_summary")
    if last:
        fps_ph.metric("Avg FPS", f"{last.get('fps_avg', 0):.1f}")
        active_ph.metric("Frames processed", last.get("frames_processed", 0))
        ids_ph.metric("Unique identities", last.get("total_identities", 0))
        reid_ph.metric("Re-ID matches", last.get("reid_matches", 0))
        info_ph.caption(f"Last session `{str(last.get('session_id', ''))[:8]}` · {last.get('profile')} · {last.get('device')}")
        counts = st.session_state.get("last_counts") or {}
        if counts:
            class_ph.markdown("**Objects by class (end of last session)**")
            class_ph.bar_chart(pd.DataFrame({"count": list(counts.values())}, index=list(counts.keys())), height=180)
        rows = st.session_state.get("last_rows") or []
        if rows:
            df = pd.DataFrame(rows)
            table_ph.dataframe(
                df[["id", "class", "status", "frames", "reid_hits", "speed_px_s", "distance_px"]].head(50),
                hide_index=True,
                width="stretch",
                height=280,
            )
    else:
        fps_ph.metric("FPS", "—")
        active_ph.metric("Active objects", "—")
        ids_ph.metric("Unique identities", "—")
        reid_ph.metric("Re-ID matches", "—")
        info_ph.caption("No session yet - pick a source in the sidebar and press **Start**.")
else:
    pipe = st.session_state["pipeline"]
    src = st.session_state["source"]
    sink = st.session_state.get("sink")
    cfg = st.session_state["cfg"]
    show_speed_now = st.session_state.get("show_speed", False)

    status_ph.info(
        f"**{src.label}** · profile `{cfg.profile}` · {device_label(pipe.device)} · "
        f"ReID: {pipe.embedder.describe() if pipe.embedder is not None else 'off'} · "
        f"storage: {sink.name.upper() if sink is not None else 'off'}"
    )
    end_reason: str | None = None
    # Optional frame cap (handy for smoke tests / quick demos); 0 = run until the source ends.
    max_frames = int(os.getenv("SKYSIGHT_MAX_FRAMES", "0") or 0)
    waiting_notice_at = 0.0
    did_finalize = False
    try:
        while st.session_state.get("running", False):
            ok, frame, ts = src.read()
            if not ok:
                if getattr(src, "is_queue", False):
                    if getattr(src, "stalled", False):
                        end_reason = "Camera stream ended - session saved."
                        break
                    # Still waiting for browser frames: refresh the status (which also
                    # lets Streamlit process Stop clicks) about once a second.
                    if time.monotonic() - waiting_notice_at >= 1.0:
                        waiting_notice_at = time.monotonic()
                        status_ph.info(
                            f"**{src.label}** · waiting for the camera — press **START** in the camera panel "
                            f"and allow camera access · profile `{cfg.profile}` · {device_label(pipe.device)}"
                        )
                    continue
                end_reason = "Source ended - session saved."
                break
            result = pipe.process_frame(frame, ts)
            annotated = draw_overlay(frame, result, show_trails=True, show_hud=True, show_speed=show_speed_now)
            video_ph.image(annotated, channels="BGR", width="stretch")
            if max_frames and result.frame_idx >= max_frames:
                end_reason = f"Stopped after {result.frame_idx} frames (SKYSIGHT_MAX_FRAMES)."
                break

            if result.frame_idx % 2 == 0 or result.frame_idx < 3:
                fps_ph.metric("FPS", f"{result.fps:.1f}")
                active_ph.metric("Active objects", result.active_objects)
                ids_ph.metric("Unique identities", result.total_identities)
                reid_ph.metric("Re-ID matches", result.reid_matches)
                info_ph.caption(f"Inference {result.latency_ms:.1f} ms · {device_label(pipe.device)}")

            if result.frame_idx % 10 == 0:
                st.session_state["last_counts"] = result.class_counts
                if result.class_counts:
                    class_ph.markdown("**Objects by class (live)**")
                    class_ph.bar_chart(
                        pd.DataFrame({"count": list(result.class_counts.values())}, index=list(result.class_counts.keys())),
                        height=180,
                    )
                rows = pipe.identity_rows()
                if rows:
                    df = pd.DataFrame(rows)
                    table_ph.dataframe(
                        df[["id", "class", "status", "frames", "reid_hits", "speed_px_s", "distance_px"]].head(40),
                        hide_index=True,
                        width="stretch",
                        height=280,
                    )
    except RerunException:
        # Streamlit wants to rerun the script (widget click, WebRTC component
        # update, Stop click, ...). Keep the running pipeline and source alive in
        # session_state: the next run re-enters this loop and resumes streaming.
        raise
    except StopException:
        # The script run was stopped for good (e.g. st.stop); release resources.
        did_finalize = finalize_session(end_reason or "Session finished.")
        raise
    except Exception as exc:  # keep the UI responsive and persist what we have
        end_reason = f"Session ended with an error: {exc}"
        try:
            st.exception(exc)
        except Exception:
            pass
    did_finalize = finalize_session(end_reason or "Session finished.") or did_finalize
    if did_finalize:
        st.rerun()
