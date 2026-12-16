import { Link } from "react-router-dom";
import {
  BrainCircuit,
  Camera,
  Cctv,
  Database,
  ExternalLink,
  GitBranch,
  Layers,
  MapPin,
  Play,
  Radio,
  ScanFace,
  Server,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { Badge, SectionCard } from "../components/ui";

const STEPS = [
  {
    title: "Detect",
    icon: ScanFace,
    body: "YOLO11n runs on every frame and returns class labels, confidence scores and bounding boxes.",
  },
  {
    title: "Track",
    icon: GitBranch,
    body: "ByteTrack associates detections across frames with motion + IoU, producing short-lived track IDs.",
  },
  {
    title: "Re-identify",
    icon: BrainCircuit,
    body: "OSNet embeds person crops into 512-d vectors. A gallery matches lost tracks to previous UUIDs with cosine similarity and an EMA prototype.",
  },
  {
    title: "Analyse",
    icon: MapPin,
    body: "Smoothed trails, speed (px/s) and distance feed the trajectory map, charts, storage and exports.",
  },
];

const STACK = [
  { name: "Python 3.12+", detail: "pipeline, API, tooling", icon: Layers },
  { name: "FastAPI + Uvicorn", detail: "REST + WebSocket API", icon: Server },
  { name: "React + TypeScript", detail: "this dashboard", icon: Sparkles },
  { name: "YOLO11n (Ultralytics)", detail: "object detection", icon: ScanFace },
  { name: "ByteTrack", detail: "multi-object tracking", icon: GitBranch },
  { name: "OSNet / TorchReID", detail: "person re-identification", icon: BrainCircuit },
  { name: "OpenCV + ffmpeg", detail: "video I/O and H.264 recording", icon: Camera },
  { name: "Supabase / SQLite", detail: "sessions, identities, trajectories", icon: Database },
];

export function AboutPage() {
  return (
    <div className="page about">
      <section className="about-hero">
        <div className="about-hero-text">
          <span className="eyebrow">Intelligent video monitoring</span>
          <h1>SkySight AI</h1>
          <p>
            A real-time video analytics platform that detects objects, tracks them, re-identifies people under persistent
            identities and turns their movement into interactive trajectories — on a webcam, a recorded clip or a drone
            stream.
          </p>
          <div className="about-actions">
            <Link className="btn btn-primary" to="/">
              <Play size={16} /> Start monitoring
            </Link>
            <a className="btn btn-ghost" href="https://github.com/somyakantasethi-lgtm/SkySight-AI" target="_blank" rel="noreferrer">
              <ExternalLink size={16} /> View on GitHub
            </a>
          </div>
          <div className="hero-chips">
            <span>YOLO11n</span>
            <span>ByteTrack</span>
            <span>OSNet x0.25</span>
            <span>Supabase</span>
            <span>FastAPI</span>
            <span>React</span>
          </div>
        </div>
        <div className="about-hero-visual" aria-hidden="true">
          <div className="orbit orbit-1" />
          <div className="orbit orbit-2" />
          <div className="orbit-core">
            <Cctv size={46} strokeWidth={1.2} />
          </div>
          <span className="orbit-tag tag-1">detection</span>
          <span className="orbit-tag tag-2">tracking</span>
          <span className="orbit-tag tag-3">re-id</span>
          <span className="orbit-tag tag-4">trajectory</span>
        </div>
      </section>

      <div className="step-grid">
        {STEPS.map(({ title, icon: Icon, body }, index) => (
          <article className="step-card" key={title}>
            <span className="step-index">0{index + 1}</span>
            <Icon size={22} />
            <h3>{title}</h3>
            <p>{body}</p>
          </article>
        ))}
      </div>

      <div className="about-grid">
        <SectionCard title="Built with" subtitle="A deliberately small, readable stack">
          <div className="stack-grid">
            {STACK.map(({ name, detail, icon: Icon }) => (
              <div className="stack-item" key={name}>
                <Icon size={18} />
                <div>
                  <strong>{name}</strong>
                  <span>{detail}</span>
                </div>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard title="Camera profiles" subtitle="Tuned in config.yaml">
          <div className="profile-list">
            <div className="profile-item">
              <Cctv size={18} />
              <div>
                <strong>Webcam / CCTV <Badge tone="accent">default</Badge></strong>
                <p>640 px inference, confidence 0.30, tuned for 720p close-range footage and live demos.</p>
              </div>
            </div>
            <div className="profile-item">
              <Radio size={18} />
              <div>
                <strong>Aerial / drone footage</strong>
                <p>1280 px inference, confidence 0.20, smaller minimum person height and longer trails for tiny targets.</p>
              </div>
            </div>
          </div>
          <div className="callout small-callout">
            <ShieldCheck size={17} />
            <p>
              Browser webcam frames never leave your machine unless you start a session; recordings and database rows stay on
              the server you run.
            </p>
          </div>
        </SectionCard>
      </div>

      <SectionCard title="Run it locally" subtitle="Two entry points, one pipeline">
        <div className="run-grid">
          <div className="run-card">
            <h4>Web app</h4>
            <pre>{`python -m scripts.run_web
# build the UI once:
cd frontend
npm install && npm run build`}</pre>
            <p>FastAPI serves the API, WebSocket stream and the built React dashboard on port 8000.</p>
          </div>
          <div className="run-card">
            <h4>Command line</h4>
            <pre>{`python -m scripts.run_cli \\
  --source sample --save
python -m scripts.run_cli \\
  --source rtsp://camera/stream \\
  --profile aerial`}</pre>
            <p>Headless runs reuse the same YOLO + ByteTrack + OSNet pipeline and storage layer.</p>
          </div>
        </div>
        <p className="muted small">
          Offline desktop build: <code>python -m PyInstaller skysight.spec</code> produces{" "}
          <code>dist\SkySight AI\SkySight AI.exe</code> — a native window with the bundled backend, models and
          SQLite database. The original Streamlit dashboard remains available with <code>streamlit run app.py</code>.
        </p>
      </SectionCard>

      <p className="about-foot">
        SkySight AI · built by somyakantasethi-lgtm · YOLO is AGPL-3.0, OSNet/TorchReID is MIT.
      </p>
    </div>
  );
}
