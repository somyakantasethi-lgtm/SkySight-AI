# 🎯 SkySight AI

**Real-time multi-object detection, tracking and person re-identification with trajectory analytics.**

SkySight AI started as a webcam prototype with a live-camera interface and AI detection visualisation, and grew with a drone (aerial) camera profile for aerial video analysis. It detects objects with **YOLO11n**, tracks them with **ByteTrack**, re-identifies people with **OSNet/TorchReID** appearance embeddings under persistent UUID identities, analyses their trajectories, stores everything in **Supabase PostgreSQL** (with a local SQLite fallback) and presents it all in an interactive **Streamlit** dashboard.

> Status: rebuilt from scratch and ready to run. It works on CPU out of the box and automatically uses an NVIDIA GPU (CUDA) when one is available.

---

## ✨ Features

| Area | What it does |
| --- | --- |
| **Detection** | YOLO11n (`ultralytics`) on webcam, video files, RTSP/UDP drone streams or the bundled sample clip. |
| **Tracking** | ByteTrack (`bytetrack.yaml`) links detections across frames into short-lived numeric track IDs. |
| **Person re-identification** | OSNet embeddings (512-d, official TorchReID weights) + a UUID gallery that re-associates lost tracks with their previous identity (cosine similarity + TTL + EMA prototype). Offline colour-histogram fallback. |
| **Trajectory analytics** | Per-identity smoothed trails, speed (px/s over a sliding window), distance travelled, fading motion paths. |
| **Storage** | Sessions, identities, sampled detections and trajectory points batched on a background thread into Supabase PostgreSQL or local SQLite. |
| **Dashboard** | Live annotated video, FPS / latency / identity metrics, class chart, identity table, database browser. |
| **Camera profiles** | `webcam` (720p close range) and `aerial` (1280 inference, lower confidence, smaller persons) in `config.yaml`. |

---

## 🏗️ How it works

```
   webcam / video file / RTSP drone stream / sample clip
                         │
                         ▼
        ┌──────────────────────────────────┐
        │  1. Detection - YOLO11n          │   class, confidence, bbox
        └──────────────────────────────────┘
                         │
                         ▼
        ┌──────────────────────────────────┐
        │  2. Tracking - ByteTrack         │   ephemeral numeric track IDs
        └──────────────────────────────────┘
                         │  person crops
                         ▼
        ┌──────────────────────────────────┐
        │  3. Re-ID - OSNet (512-d)        │   embedding ──► IdentityGallery
        │     cosine match vs. prototypes  │   persistent UUID identities
        └──────────────────────────────────┘
                         │
                         ▼
        ┌──────────────────────────────────┐
        │  4. Trajectories                 │   trails, speed (px/s), distance
        └──────────────────────────────────┘
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
   Streamlit dashboard      StorageSink (background thread)
   (live view + stats)      Supabase PostgreSQL  /  SQLite fallback
```

### Persistent identities (the interesting part)

ByteTrack IDs are not stable: when a person is occluded or walks out of frame and comes back, they get a **new** track ID. SkySight AI fixes this with an appearance gallery (`src/reid.py`):

1. Every tracked object gets a `uuid4` identity. Person crops (tall enough boxes) are embedded with OSNet into a 512-d L2-normalised vector.
2. While a track ID is visible, its identity's **prototype** is updated with an exponential moving average (`ema`).
3. When a ByteTrack track disappears it is released, and its UUID becomes matchable again for `ttl_s` seconds.
4. A newly appearing track is compared against all inactive same-class identities; if the best cosine similarity ≥ `threshold`, it **inherits that UUID** (counted as a Re-ID match and shown with a `REID` badge). Otherwise it becomes a new identity.

Tuning in `config.yaml`: lower `threshold` → more merges (risk of confusing look-alikes); higher → stricter matching. `osnet_x0_25_msmt17` is the default (fast on CPU); switch to `osnet_x1_0_msmt17` for better accuracy when you have a GPU.

---

## 🚀 Quickstart

Requires **Python 3.10+** (developed and tested on Python 3.14, Windows) and **Node 18+** for the React UI.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate         # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Build the React dashboard once
cd frontend
npm install
npm run build
cd ..

# 4. Start the web app
python -m scripts.run_web
```

Open <http://127.0.0.1:8000>. On first run the pipeline downloads `yolo11n.pt` (~5 MB), `osnet_x0_25_msmt17.pth` (~2 MB) and the sample clip into `models/` and `data/samples/`.

For UI development run the API and Vite together:

```powershell
python -m scripts.run_web --reload      # API on :8000
cd frontend; npm run dev                # UI on :5173 with /api + /ws proxy
```

### Using the dashboard

* **Live** – pick a source (sample clip, uploaded file, browser webcam, or an RTSP/HTTP drone stream), choose a camera profile, tune detection/Re-ID, then **Start**. Annotated frames stream over WebSocket with live FPS, latency, class counts and tracked identities.
* **Sessions** – every stored run with pagination and search.
* **Session detail** – H.264 recording, interactive trajectory map, class/activity charts, identity table, plus identities/detections/trajectories CSV downloads.
* **About** – pipeline explanation, stack, profiles and run commands.
* **Stop** ends the session, finalises the recording and flushes everything to SQLite (or Supabase when configured).

---

## 🪟 Desktop app (offline)

The same dashboard ships as a Windows desktop app: a native window (Edge WebView2), a bundled FastAPI backend, cached models and a local SQLite database — no terminal, browser or internet needed.

```powershell
# Cache the models and sample clips first (one-time, needs internet)
python -m scripts.run_cli --source sample --max-frames 1 --no-display --no-save

# Build the executable (frontend must be built first)
python -m PyInstaller skysight.spec --noconfirm --clean
# → dist/SkySight AI/SkySight AI.exe
```

Or run `powershell -ExecutionPolicy Bypass -File scripts\build_desktop.ps1`, which does the caching, icon and build in one go.

Run `SkySight AI.exe` (or a shortcut to it). On first launch the app seeds `config.yaml`, YOLO11n + OSNet weights and the sample clips into `%LOCALAPPDATA%\SkySight AI\`, then starts the backend on a free localhost port.

| What | Where |
| --- | --- |
| Database | `%LOCALAPPDATA%\SkySight AI\data\skysight.db` |
| Recordings / uploads | `%LOCALAPPDATA%\SkySight AI\data\recordings`, `...\data\uploads` |
| Weights / samples / config | `%LOCALAPPDATA%\SkySight AI\models`, `...\data\samples`, `...\config.yaml` |
| Logs | `%LOCALAPPDATA%\SkySight AI\logs\desktop.log` |

Override the data folder with `SKYSIGHT_HOME`. Start it without the window (`--no-window`), in your browser (`--browser`) or on a fixed port (`--port 8000`) if you need to debug it.

> The desktop window relies on WebView2, which ships with Windows 11 and current Windows 10. Camera capture is best in the browser build; sample clips, uploads, drone streams, recordings and the full session browser work everywhere.

---

## 🖥️ Command line

The same pipeline runs headlessly:

```powershell
# Bundled sample clip (auto-downloaded), saved to the database
python -m scripts.run_cli --source sample --max-frames 300 --save

# Webcam 0 with a preview window (press q to quit)
python -m scripts.run_cli --source 0 --profile webcam

# Recorded drone footage, aerial profile, export annotated video
python -m scripts.run_cli --source data/drone.mp4 --profile aerial --no-display --output out/drone.mp4

# Live drone / IP-camera stream
python -m scripts.run_cli --source rtsp://user:pass@192.168.1.10:8554/stream --profile aerial --no-display

# All options
python -m scripts.run_cli --help
```

Typical output:

```
Source  : people-detection.mp4  (768x432 @ 12.0 fps, file)
Profile : webcam | Device: CPU | ReID: OSNet (osnet_x0_25_msmt17, 565 layers)
Storage : sqlite (session dfcc7dff-...)
frame   150 |   4.9 fps | active  0 | IDs   3 | REID   2 | 213.6 ms

=== Session summary ===
  Frames processed  : 151  in 35.2s  (4.42 fps)
  Unique identities : 3
  Re-ID matches     : 2
```

---

## ⚙️ Configuration (`config.yaml`)

`defaults` are shared by all profiles; each profile overrides what it needs. Everything can also be changed from the dashboard sidebar or CLI flags.

| Setting | Default | Notes |
| --- | --- | --- |
| `model_path` | `yolo11n.pt` | Any Ultralytics model path (e.g. a fine-tuned drone detector). |
| `device` | `auto` | `auto` picks CUDA → MPS → CPU. |
| `conf`, `iou`, `imgsz` | `0.30`, `0.50`, `640` | Aerial profile: `0.20`, `0.50`, `1280`. |
| `reid.enabled` | `true` | Person re-identification. |
| `reid.model` | `osnet_x0_25_msmt17` | Also `osnet_x0_5/0_75/1_0_msmt17`, ImageNet variants. |
| `reid.threshold` | `0.55` | Cosine similarity needed to reuse an identity. |
| `reid.ttl_s` | `30.0` | How long a lost identity stays matchable. |
| `reid.ema` | `0.85` | Prototype update momentum. |
| `reid.classes` | `[person]` | Only these classes use appearance embeddings. |
| `reid.min_box_height` | `40` | Aerial profile: `14`. |
| `trajectory.max_points` | `80` | Aerial profile: `200`. |
| `trajectory.speed_window_s` | `1.0` | Window for px/s estimation. |
| `storage.every_n_frames` | `5` | Sampling rate for stored detections/trajectory points. |

**Aerial / drone tips:** use the `aerial` profile, prefer 1080p+ streams, and for very small objects consider a fine-tuned YOLO11 model trained on drone imagery (set `model_path` to your `best.pt`). GTX/RTX GPUs are strongly recommended for the 1280 inference size.

---

## 🗄️ Database

By default SkySight AI writes to **SQLite** (`data/skysight.db`) — zero setup. To use **Supabase PostgreSQL**:

1. Create a project at [supabase.com](https://supabase.com).
2. Open **SQL Editor** and run the contents of [`db/schema.sql`](db/schema.sql).
3. Copy `.env.example` to `.env` and fill in:
   ```env
   SUPABASE_URL=https://your-project-ref.supabase.co
   SUPABASE_KEY=your-anon-key
   ```
4. Restart the app. The sidebar and Database tab show `SUPABASE` as the active backend.

> **Security note:** `db/schema.sql` enables Row Level Security with permissive policies so the anon key works out of the box for a demo. For production use the `service_role` key on the backend only and tighten the policies.

### Schema

| Table | Contents |
| --- | --- |
| `sessions` | One row per run: source, camera type, model, device, frames processed, unique identities, Re-ID matches, average FPS. |
| `identities` | One row per persistent UUID: class, first/last seen, frames tracked, `segments` (ByteTrack tracks merged), `reid_hits`, distance, average speed, last bbox. |
| `detections` | Sampled detections: frame, timestamp, class, confidence, bbox, track ID, identity UUID. |
| `trajectories` | Sampled trajectory points: identity UUID, frame, timestamp, x/y, speed, bbox. |

Writes are queued and flushed in batches by a background thread, so database/network hiccups never stall the video loop.

---

## 📁 Project structure

```
├── app.py                  # Legacy Streamlit dashboard (still works)
├── desktop/app.py          # Desktop launcher: native window + local backend
├── skysight.spec           # PyInstaller spec for the Windows app
├── config.yaml             # Defaults + webcam / aerial profiles
├── requirements.txt
├── .env.example            # Supabase credentials template
├── db/
│   └── schema.sql          # Supabase PostgreSQL schema (tables, indexes, RLS)
├── frontend/               # React + TypeScript dashboard (Vite)
│   ├── src/pages/          # Live, Sessions, SessionDetail, About
│   ├── src/components/     # Layout, charts, trajectory map, video player
│   └── public/fonts/       # Bundled Inter / JetBrains Mono (offline)
├── server/
│   ├── main.py             # FastAPI app: REST, WebSocket, SPA, video/CSV
│   ├── live.py             # Live session engine (pull + browser-push)
│   └── recorder.py         # H.264 recorder (ffmpeg, OpenCV fallback)
├── scripts/
│   ├── run_web.py          # Start the web app
│   ├── run_cli.py          # Headless runner (webcam / file / stream / sample)
│   ├── vendor_fonts.py     # Refresh the bundled webfonts
│   └── make_icon.py        # Generate build/icon.ico
├── src/
│   ├── config.py           # Typed config loading, project/data roots
│   ├── osnet.py            # Self-contained OSNet backbone + weight download
│   ├── reid.py             # OSNet & colour embedders, IdentityGallery
│   ├── trajectory.py       # Trail smoothing, speed, distance
│   ├── tracker.py          # VisionPipeline: YOLO11n + ByteTrack + Re-ID
│   ├── storage.py          # StorageSink, Supabase & SQLite backends
│   ├── video_source.py     # Webcam / file / RTSP / sample clip helpers
│   └── viz.py              # Boxes, IDs, fading trails, HUD
├── tests/                  # pytest suite (re-ID gallery, trajectories, storage, pipeline)
├── models/weights/         # Auto-downloaded YOLO11n & OSNet weights (git-ignored)
├── data/                   # SQLite DB, sample clips, uploads (git-ignored)
└── out/                    # Exported annotated videos (git-ignored)
```

---

## 🧪 Tests

```powershell
python -m pytest -q
# 25 passed
```

The suite covers the identity gallery (re-association, TTL, active-track protection, EMA), trajectory math, SQLite storage round-trip and failure resilience, config profiles/overrides, and an end-to-end pipeline test using a scripted detector (no model download needed).

---

## ⚡ Performance notes

* **GPU:** install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/> (the plain `pip install torch` is CPU-only). SkySight AI logs the detected device in the sidebar and CLI; no code changes are needed.
* **Measured on CPU** (this machine, no NVIDIA GPU): YOLO11n at 640 px plus OSNet x0.25 re-ID runs at roughly **3–7 FPS** on 432p video. On an NVIDIA GPU expect real-time performance at 720p–1080p.
* To speed up CPU runs: disable Re-ID, lower `imgsz` to 480, or set `reid.model` to `osnet_x0_25_msmt17` (default).

---

## ☁️ Hosting it online

The FastAPI + React build serves the API and the dashboard from one process, so it runs anywhere that can execute `python -m scripts.run_web` (or the Dockerfile). The legacy Streamlit dashboard can still be hosted with the options below.

### Option A - Hugging Face Spaces (free, no GitHub needed)

Free CPU tier: 2 vCPU, 16 GB RAM. The included `scripts/deploy_hf.py` publishes the FastAPI app.

1. Create a free account at <https://huggingface.co/join>.
2. Create a **Write** token at <https://huggingface.co/settings/tokens>.
3. In the project folder:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install huggingface_hub
   $env:HF_TOKEN = "hf_your_token_here"
   .\.venv\Scripts\python.exe -m scripts.deploy_hf        # creates <you>/skysight-ai
   ```
4. The script prints the Space page (`https://huggingface.co/spaces/<you>/skysight-ai`) and the live app URL (`https://<you>-skysight-ai.hf.space`). The first build takes 2-5 minutes.
5. Add `SUPABASE_URL` and `SUPABASE_KEY` under **Space Settings -> Variables and secrets** (type: secret), then restart the Space.

You can also create the Space through the website (New Space -> SDK: Streamlit -> CPU basic) and upload the project files there instead of using the script.

### Option B - Streamlit Community Cloud (from GitHub)

1. Push this repo to GitHub (public or private).
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**.
3. Repository: your repo, Branch: `main`, Main file path: `app.py` (optionally pick Python 3.12 in Advanced settings).
4. Under **Advanced settings -> Secrets**, paste:
   ```toml
   SUPABASE_URL = "https://your-project-ref.supabase.co"
   SUPABASE_KEY = "your-anon-or-service-role-key"
   ```
5. Click **Deploy**. Your app gets a `https://<name>.streamlit.app` URL.

### Cloud notes

* **Webcam** on a hosted app would try to open the *server's* camera, which does not exist - use **Sample video**, **Video file** (upload) or a **public RTSP/HTTP stream** instead. (For visitors to use their own webcam you would add browser capture via `streamlit-webrtc`.)
* **Storage:** hosted filesystems are ephemeral. Configure Supabase secrets as above; otherwise sessions are lost when the app restarts.
* **Speed:** free tiers are CPU-only, so expect roughly 3-7 FPS on uploaded clips; a GPU host (or Streamlit Cloud with a GPU-enabled paid plan / a small cloud VM with CUDA) is needed for real-time video.
* `.streamlit/config.toml` raises the upload limit to 500 MB; `packages.txt` installs the OpenCV system libraries on Linux; `requirements.txt` pulls the CPU build of PyTorch.

---

## 🗺️ Ideas for the next iteration

* Multi-camera identity hand-over (shared gallery across sources / a drone + fixed camera).
* Zone rules and alerts: loitering, line crossing, crowd counting, people in restricted areas.
* Fine-tuned aerial person detector (e.g. VisDrone) and tiled inference for very small targets.
* Export analytics (CSV / heatmaps / PDF reports) and a REST/WebSocket API for the company product.
* Authentication + scoped RLS policies for multi-tenant deployments.

---

## 📜 Credits & licensing

* [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLO11n and ByteTrack implementation. Ultralytics YOLO is **AGPL-3.0**: for a commercial/closed-source product you need an Ultralytics Enterprise license.
* [TorchReID / OSNet](https://github.com/KaiyangZhou/deep-person-reid) (Kaiyang Zhou et al., MIT) — re-ID architecture and pre-trained weights (hosted in the official `kaiyangzhou/osnet` Hugging Face repository).
* Sample clips: [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) (MIT).
