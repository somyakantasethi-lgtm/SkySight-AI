import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Camera,
  CircleStop,
  Cpu,
  Download,
  Film,
  Gauge,
  Layers,
  Play,
  Radio,
  RefreshCw,
  ScanFace,
  SlidersHorizontal,
  Upload,
  Users,
  Video,
  X,
} from "lucide-react";
import { api } from "../api";
import type {
  AppConfig,
  LiveIdentity,
  LiveMetrics,
  LiveSummary,
  Overview,
  StartResponse,
} from "../types";
import { formatBytes, formatDate, formatNumber, shortId } from "../format";
import { Badge, ErrorBanner, SectionCard, Spinner, StatCard } from "../components/ui";
import { ClassBars } from "../components/charts";

type SourceType = "sample" | "upload" | "stream" | "browser";

const SOURCES: { id: SourceType; label: string; icon: typeof Film; hint: string }[] = [
  { id: "sample", label: "Sample clip", icon: Film, hint: "Bundled demo footage" },
  { id: "upload", label: "Video file", icon: Upload, hint: "Upload a recording" },
  { id: "browser", label: "Camera", icon: Camera, hint: "Your browser webcam" },
  { id: "stream", label: "Drone stream", icon: Radio, hint: "RTSP / HTTP feed" },
];

export function LivePage() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [sourceType, setSourceType] = useState<SourceType>("sample");
  const [sample, setSample] = useState("");
  const [profile, setProfile] = useState("webcam");
  const [conf, setConf] = useState(0.3);
  const [imgsz, setImgsz] = useState(640);
  const [reidEnabled, setReidEnabled] = useState(true);
  const [reidModel, setReidModel] = useState("osnet_x0_25_msmt17");
  const [threshold, setThreshold] = useState(0.55);
  const [saveDb, setSaveDb] = useState(true);
  const [record, setRecord] = useState(true);
  const [showSpeed, setShowSpeed] = useState(false);
  const [streamUrl, setStreamUrl] = useState("");
  const [uploaded, setUploaded] = useState<{ name: string; path: string; size: number } | null>(null);
  const [uploading, setUploading] = useState(false);
  const [starting, setStarting] = useState(false);
  const [running, setRunning] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [startInfo, setStartInfo] = useState<StartResponse | null>(null);
  const [metrics, setMetrics] = useState<LiveMetrics | null>(null);
  const [summary, setSummary] = useState<LiveSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [frameReady, setFrameReady] = useState(false);
  const [cameraOn, setCameraOn] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  const imgRef = useRef<HTMLImageElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const camVideoRef = useRef<HTMLVideoElement | null>(null);
  const senderRef = useRef<number | null>(null);
  const sourceTypeRef = useRef<SourceType>("sample");
  const startedAtRef = useRef<number | null>(null);

  useEffect(() => {
    sourceTypeRef.current = sourceType;
  }, [sourceType]);

  useEffect(() => {
    let alive = true;
    api
      .config()
      .then((cfg) => {
        if (!alive) return;
        setConfig(cfg);
        setSample(cfg.default_sample);
        const base = cfg.profiles.find((item) => item.name === "webcam") ?? cfg.profiles[0];
        if (base) applyProfileDefaults(base.name, cfg);
      })
      .catch((err: Error) => alive && setError(err.message));
    refreshOverview();
    return () => {
      alive = false;
      teardown();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => {
      if (startedAtRef.current) setElapsed(Math.floor((Date.now() - startedAtRef.current) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [running]);

  function applyProfileDefaults(name: string, cfg = config) {
    setProfile(name);
    const base = cfg?.profiles.find((item) => item.name === name);
    if (!base) return;
    setConf(base.conf);
    setImgsz(base.imgsz);
    setReidEnabled(base.reid.enabled);
    setReidModel(base.reid.model);
    setThreshold(base.reid.threshold);
  }

  function refreshOverview() {
    api
      .overview()
      .then(setOverview)
      .catch(() => undefined);
  }

  function teardown() {
    if (senderRef.current !== null) {
      window.clearInterval(senderRef.current);
      senderRef.current = null;
    }
    camStreamRef.current?.getTracks().forEach((track) => track.stop());
    camStreamRef.current = null;
    camVideoRef.current = null;
    setCameraOn(false);
    wsRef.current?.close();
    wsRef.current = null;
  }

  async function startCamera(ws: WebSocket) {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("This browser cannot access a camera. Use HTTPS or localhost.");
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    camStreamRef.current = stream;
    const video = document.createElement("video");
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    camVideoRef.current = video;
    setCameraOn(true);

    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Could not create a canvas for the camera stream.");
    if (senderRef.current !== null) window.clearInterval(senderRef.current);
    senderRef.current = window.setInterval(() => {
      const videoEl = camVideoRef.current;
      if (!videoEl || !videoEl.videoWidth || ws.readyState !== WebSocket.OPEN) return;
      canvas.width = videoEl.videoWidth;
      canvas.height = videoEl.videoHeight;
      ctx.drawImage(videoEl, 0, 0);
      canvas.toBlob(
        (blob) => {
          if (blob && ws.readyState === WebSocket.OPEN) ws.send(blob);
        },
        "image/jpeg",
        0.72,
      );
    }, 140);
  }

  const handleEnded = useCallback((ended: LiveSummary) => {
    setSummary(ended);
    setRunning(false);
    setCameraOn(false);
    if (senderRef.current !== null) {
      window.clearInterval(senderRef.current);
      senderRef.current = null;
    }
    camStreamRef.current?.getTracks().forEach((track) => track.stop());
    camStreamRef.current = null;
    startedAtRef.current = null;
    refreshOverview();
  }, []);

  function connect(id: string) {
    const protocol = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${protocol}://${window.location.host}/ws/live/${id}`);
    ws.binaryType = "blob";
    wsRef.current = ws;

    ws.onopen = () => {
      if (sourceTypeRef.current === "browser") {
        startCamera(ws).catch((err: Error) => {
          setError(err.message);
          setRunning(false);
          ws.close();
        });
      }
    };

    ws.onmessage = (event) => {
      if (typeof event.data === "string") {
        try {
          const message = JSON.parse(event.data);
          if (message.type === "ended") {
            handleEnded(message as LiveSummary);
            return;
          }
          if (message.type === "error") {
            setError(message.message ?? "Live session error.");
            setRunning(false);
            return;
          }
          if (message.type === "metrics" || message.type === "hello") {
            setMetrics(message as LiveMetrics);
          }
        } catch {
          /* ignore malformed messages */
        }
        return;
      }
      const url = URL.createObjectURL(event.data as Blob);
      const image = imgRef.current;
      if (image) {
        const previous = image.dataset.blob;
        image.src = url;
        image.dataset.blob = url;
        if (previous) URL.revokeObjectURL(previous);
      }
      setFrameReady(true);
    };

    ws.onerror = () => {
      setError("Lost the live connection. Check that the SkySight backend is running.");
    };
    ws.onclose = () => {
      setRunning(false);
    };
  }

  async function handleStart() {
    setError(null);
    setSummary(null);
    setMetrics(null);
    setFrameReady(false);
    setElapsed(0);
    setStarting(true);
    try {
      let value: string | null = null;
      if (sourceType === "sample") value = sample || config?.default_sample || null;
      if (sourceType === "upload") {
        if (!uploaded) throw new Error("Upload a video file first.");
        value = uploaded.path;
      }
      if (sourceType === "stream") {
        if (!streamUrl.trim()) throw new Error("Enter an RTSP, RTMP or HTTP stream URL.");
        value = streamUrl.trim();
      }
      const response = await api.startLive({
        source: sourceType,
        value,
        profile,
        conf,
        imgsz,
        reid_enabled: reidEnabled,
        reid_model: reidModel,
        reid_threshold: threshold,
        save_db: saveDb,
        record,
        show_speed: showSpeed,
      });
      setSessionId(response.session_id);
      setStartInfo(response);
      setRunning(true);
      startedAtRef.current = Date.now();
      connect(response.session_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  }

  async function handleStop() {
    const id = sessionId;
    setRunning(false);
    if (senderRef.current !== null) {
      window.clearInterval(senderRef.current);
      senderRef.current = null;
    }
    camStreamRef.current?.getTracks().forEach((track) => track.stop());
    camStreamRef.current = null;
    setCameraOn(false);
    if (!id) return;
    try {
      const result = await api.stopLive(id);
      if (result.summary) setSummary(result.summary as LiveSummary);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
    refreshOverview();
  }

  async function handleUpload(file: File | null) {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const result = await api.upload(file);
      setUploaded({ name: result.name, path: result.path, size: result.size });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
    }
  }

  const classData = Object.entries(metrics?.class_counts ?? {})
    .map(([class_name, count]) => ({ class_name, count }))
    .sort((a, b) => b.count - a.count);
  const identities: LiveIdentity[] = metrics?.identities ?? [];
  const active = running || starting;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Live monitoring</h1>
          <p>Stream a source, watch YOLO11n + ByteTrack + OSNet annotate every frame, and capture the session.</p>
        </div>
        <div className="page-head-actions">
          <Badge tone={running ? "good" : "muted"}>{running ? (cameraOn ? "browser camera" : "live") : "idle"}</Badge>
          {running ? <span className="mono">{String(Math.floor(elapsed / 60)).padStart(2, "0")}:{String(elapsed % 60).padStart(2, "0")}</span> : null}
        </div>
      </div>

      {error ? <ErrorBanner message={error} onDismiss={() => setError(null)} /> : null}

      <div className="live-grid">
        <div className="live-main">
          <SectionCard
            className="video-card"
            title={
              <span className="title-with-dot">
                <span className={`status-dot ${running ? "on" : ""}`} />
                {metrics?.source ?? startInfo?.source ?? "No stream"}
              </span>
            }
            subtitle={
              metrics
                ? `${metrics.profile} profile · ${metrics.device_label ?? metrics.device} · ReID: ${metrics.embedder ?? "—"}`
                : "Pick a source and press Start to load the models."
            }
            actions={
              <>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={handleStart}
                  disabled={active || uploading}
                  title="Start a live session"
                >
                  {starting ? <Spinner /> : <Play size={16} />}
                  {starting ? "Loading models…" : "Start"}
                </button>
                <button type="button" className="btn btn-danger" onClick={handleStop} disabled={!running}>
                  <CircleStop size={16} /> Stop
                </button>
              </>
            }
            bodyClassName="video-body"
          >
            <div className={`video-stage${running ? " streaming" : ""}`}>
              <img
                ref={imgRef}
                alt="Annotated live stream"
                className={`video-frame${frameReady ? " visible" : ""}`}
                draggable={false}
              />
              {!frameReady ? (
                <div className="video-placeholder">
                  <div className="hero-orbit">
                    <ScanFace size={44} strokeWidth={1.3} />
                  </div>
                  <h2>Detect · Track · Re-identify</h2>
                  <p>
                    One persistent identity per person, motion trails, speed analytics and an annotated recording — all in
                    real time.
                  </p>
                  <div className="hero-chips">
                    <span>YOLO11n</span>
                    <span>ByteTrack</span>
                    <span>OSNet Re-ID</span>
                    <span>Supabase</span>
                  </div>
                </div>
              ) : null}
              {running ? (
                <div className="video-badges">
                  <span className="live-pill">● LIVE</span>
                  {metrics?.recording ? <span className="rec-pill">REC</span> : null}
                </div>
              ) : null}
            </div>

            <div className="video-meta">
              <div className="video-meta-left">
                <span>
                  <Cpu size={14} /> {metrics?.device_label ?? startInfo?.device_label ?? config?.device.label ?? "CPU"}
                </span>
                <span>
                  <Layers size={14} /> {metrics?.latency_ms ? `${metrics.latency_ms.toFixed(0)} ms / frame` : "no frames yet"}
                </span>
                <span>
                  <Gauge size={14} /> {metrics?.fps ? `${metrics.fps.toFixed(1)} FPS` : "—"}
                </span>
              </div>
              <div className="video-meta-right">
                {metrics?.storage && metrics.storage !== "off" ? <Badge tone="accent">{metrics.storage.toUpperCase()}</Badge> : <Badge>storage off</Badge>}
                {running && metrics?.recording ? <Badge tone="good">recording</Badge> : null}
              </div>
            </div>
          </SectionCard>

          <SectionCard
            title="Session source"
            subtitle="Choose what the pipeline looks at. Settings stay editable while a session is stopped."
            actions={
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setShowSettings((value) => !value)}>
                <SlidersHorizontal size={15} /> {showSettings ? "Hide settings" : "Pipeline settings"}
              </button>
            }
          >
            <div className="source-tabs">
              {SOURCES.map(({ id, label, icon: Icon, hint }) => (
                <button
                  key={id}
                  type="button"
                  className={`source-tab${sourceType === id ? " active" : ""}`}
                  onClick={() => setSourceType(id)}
                  disabled={active}
                >
                  <Icon size={18} />
                  <span>{label}</span>
                  <small>{hint}</small>
                </button>
              ))}
            </div>

            <div className="source-body">
              {sourceType === "sample" ? (
                <div className="field">
                  <label htmlFor="sample">Sample clip</label>
                  <select id="sample" value={sample} onChange={(event) => setSample(event.target.value)} disabled={active}>
                    {(config?.samples ?? []).map((clip) => (
                      <option key={clip.name} value={clip.name}>
                        {clip.name} — {clip.description}
                      </option>
                    ))}
                  </select>
                  <p className="field-hint">Clips are downloaded once into data/samples. Good for demos and testing.</p>
                </div>
              ) : null}

              {sourceType === "upload" ? (
                <div className="field">
                  {uploaded ? (
                    <div className="uploaded-file">
                      <Film size={18} />
                      <div>
                        <strong>{uploaded.name}</strong>
                        <span>{formatBytes(uploaded.size)}</span>
                      </div>
                      <button type="button" className="icon-btn" onClick={() => setUploaded(null)} disabled={active} title="Remove">
                        <X size={16} />
                      </button>
                    </div>
                  ) : (
                    <label className={`dropzone${uploading ? " busy" : ""}`}>
                      <input
                        type="file"
                        accept="video/mp4,video/quicktime,video/x-matroska,video/webm,.mp4,.mov,.mkv,.avi,.webm"
                        onChange={(event) => handleUpload(event.target.files?.[0] ?? null)}
                        disabled={active || uploading}
                      />
                      {uploading ? <Spinner label="Uploading…" /> : <><Upload size={22} /><span>Drop a clip or click to browse</span><small>MP4, MOV, MKV, WebM · up to 500 MB</small></>}
                    </label>
                  )}
                  <p className="field-hint">Recorded webcam or drone footage works well. The upload is stored on the server.</p>
                </div>
              ) : null}

              {sourceType === "browser" ? (
                <div className="field">
                  <div className="callout">
                    <Camera size={18} />
                    <div>
                      <strong>Stream your camera from this browser</strong>
                      <p>
                        Frames are captured locally and sent to the pipeline over WebSocket. Requires HTTPS or localhost, and
                        camera permission. No webcam is exposed when this app is hosted remotely.
                      </p>
                    </div>
                  </div>
                </div>
              ) : null}

              {sourceType === "stream" ? (
                <div className="field">
                  <label htmlFor="stream">Stream URL</label>
                  <input
                    id="stream"
                    type="text"
                    placeholder="rtsp://user:pass@192.168.1.10:8554/stream"
                    value={streamUrl}
                    onChange={(event) => setStreamUrl(event.target.value)}
                    disabled={active}
                  />
                  <p className="field-hint">RTSP/RTMP/UDP drone ground station or any HTTP video feed. Use the aerial profile for drones.</p>
                </div>
              ) : null}

              <div className="field-row">
                <div className="field">
                  <label htmlFor="profile">Camera profile</label>
                  <select id="profile" value={profile} onChange={(event) => applyProfileDefaults(event.target.value)} disabled={active}>
                    {(config?.profiles ?? []).map((item) => (
                      <option key={item.name} value={item.name}>
                        {item.name === "aerial" ? "Aerial / drone" : "Webcam / CCTV"}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label>Session output</label>
                  <div className="check-row">
                    <label className="check">
                      <input type="checkbox" checked={saveDb} onChange={(event) => setSaveDb(event.target.checked)} disabled={active} />
                      <span>Save to database</span>
                    </label>
                    <label className="check">
                      <input type="checkbox" checked={record} onChange={(event) => setRecord(event.target.checked)} disabled={active} />
                      <span>Record annotated video</span>
                    </label>
                  </div>
                </div>
              </div>

              {showSettings ? (
                <div className="settings-panel">
                  <div className="settings-grid">
                    <div className="field">
                      <label htmlFor="conf">
                        Detection confidence <span className="mono">{conf.toFixed(2)}</span>
                      </label>
                      <input id="conf" type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={(event) => setConf(Number(event.target.value))} disabled={active} />
                    </div>
                    <div className="field">
                      <label htmlFor="imgsz">Inference size <span className="mono">{imgsz}px</span></label>
                      <select id="imgsz" value={imgsz} onChange={(event) => setImgsz(Number(event.target.value))} disabled={active}>
                        {[320, 480, 640, 800, 960, 1280].map((size) => (
                          <option key={size} value={size}>{size} px</option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label>Person re-identification</label>
                      <label className="check">
                        <input type="checkbox" checked={reidEnabled} onChange={(event) => setReidEnabled(event.target.checked)} disabled={active} />
                        <span>OSNet embeddings + persistent UUIDs</span>
                      </label>
                    </div>
                    <div className="field">
                      <label htmlFor="reid">ReID model</label>
                      <select id="reid" value={reidModel} onChange={(event) => setReidModel(event.target.value)} disabled={active || !reidEnabled}>
                        {(config?.reid_models ?? []).map((model) => (
                          <option key={model} value={model}>{model}</option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label htmlFor="threshold">
                        Re-ID match threshold <span className="mono">{threshold.toFixed(2)}</span>
                      </label>
                      <input id="threshold" type="range" min={0.3} max={0.95} step={0.05} value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} disabled={active || !reidEnabled} />
                    </div>
                    <div className="field">
                      <label>Overlay</label>
                      <label className="check">
                        <input type="checkbox" checked={showSpeed} onChange={(event) => setShowSpeed(event.target.checked)} disabled={active} />
                        <span>Show speed in box labels</span>
                      </label>
                    </div>
                  </div>
                  <p className="field-hint">
                    Lower thresholds merge identities more aggressively. x0.25 is fastest on CPU; x1.0 is the most accurate on a GPU.
                  </p>
                </div>
              ) : null}
            </div>
          </SectionCard>

          {summary ? (
            <SectionCard title="Session complete" subtitle={summary.reason ?? "Session finished."}>
              <div className="summary-grid">
                <StatCard label="Frames" value={formatNumber(summary.frames_processed)} icon={Video} />
                <StatCard label="Identities" value={formatNumber(summary.total_identities)} icon={Users} tone="good" />
                <StatCard label="Re-ID matches" value={formatNumber(summary.reid_matches)} icon={RefreshCw} tone="accent" />
                <StatCard label="Avg FPS" value={formatNumber(summary.fps_avg, 1)} icon={Gauge} tone="muted" />
              </div>
              <div className="summary-actions">
                {summary.recording_url ? (
                  <>
                    <a className="btn btn-primary btn-sm" href={summary.recording_url} target="_blank" rel="noreferrer">
                      <Play size={15} /> Play recording
                    </a>
                    <a className="btn btn-ghost btn-sm" href={`${summary.recording_url}?download=1`} download>
                      <Download size={15} /> Download MP4
                    </a>
                  </>
                ) : null}
                {summary.session_id ? (
                  <Link className="btn btn-ghost btn-sm" to={`/sessions/${summary.session_id}`}>
                    <Layers size={15} /> Session details
                  </Link>
                ) : null}
                <button type="button" className="btn btn-ghost btn-sm" onClick={handleStart}>
                  <Play size={15} /> Run another
                </button>
              </div>
            </SectionCard>
          ) : null}
        </div>

        <aside className="live-side">
          <div className="stat-grid">
            <StatCard label="FPS" value={metrics ? metrics.fps.toFixed(1) : "—"} hint={metrics ? `${metrics.latency_ms.toFixed(0)} ms latency` : "frames per second"} icon={Gauge} />
            <StatCard label="Active objects" value={metrics ? metrics.active_objects : "—"} hint="in the current frame" icon={ScanFace} tone="accent" />
            <StatCard label="Identities" value={metrics ? metrics.total_identities : "—"} hint="persistent UUIDs" icon={Users} tone="good" />
            <StatCard label="Re-ID matches" value={metrics ? metrics.reid_matches : "—"} hint="track recovered" icon={RefreshCw} tone="warn" />
          </div>

          <SectionCard title="Detections by class" subtitle="Current frame">
            {classData.length ? <ClassBars data={classData} /> : <p className="muted small">No objects in the current frame.</p>}
          </SectionCard>

          <SectionCard
            title="Tracked identities"
            subtitle={identities.length ? `${identities.length} in this session` : "Waiting for detections"}
            bodyClassName="table-body"
          >
            {identities.length ? (
              <div className="table-scroll compact">
                <table>
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Class</th>
                      <th>State</th>
                      <th>Frames</th>
                      <th>ReID</th>
                      <th>Speed</th>
                    </tr>
                  </thead>
                  <tbody>
                    {identities.slice(0, 12).map((identity) => (
                      <tr key={identity.uuid}>
                        <td className="mono">{shortId(identity.id, 6)}</td>
                        <td>{identity.class}</td>
                        <td>
                          <Badge tone={identity.status === "active" ? "good" : "muted"}>{identity.status}</Badge>
                        </td>
                        <td className="mono">{identity.frames}</td>
                        <td className="mono">{identity.reid_hits}</td>
                        <td className="mono">{formatNumber(identity.speed_px_s, 0)} px/s</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="muted small">Start a session and people/objects will appear here with their persistent IDs.</p>
            )}
          </SectionCard>

          {!metrics ? (
            <SectionCard title="Workspace" subtitle="Everything stored locally or in Supabase">
              <div className="mini-stats">
                <div>
                  <span>Sessions</span>
                  <strong>{formatNumber(overview?.sessions ?? 0)}</strong>
                </div>
                <div>
                  <span>Identities</span>
                  <strong>{formatNumber(overview?.identities ?? 0)}</strong>
                </div>
                <div>
                  <span>Detections</span>
                  <strong>{formatNumber(overview?.detections ?? 0)}</strong>
                </div>
                <div>
                  <span>Recordings</span>
                  <strong>{formatNumber(overview?.recording_count ?? 0)}</strong>
                </div>
              </div>
              {overview?.latest_session ? (
                <p className="field-hint">
                  Latest session {shortId(overview.latest_session.id)} · {overview.latest_session.source} ·{" "}
                  {formatDate(overview.latest_session.started_at)}
                </p>
              ) : (
                <p className="field-hint">No sessions stored yet. Run the sample clip with “Save to database”.</p>
              )}
            </SectionCard>
          ) : null}
        </aside>
      </div>
    </div>
  );
}
