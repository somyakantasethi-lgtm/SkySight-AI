import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  ArrowLeft,
  Clock,
  Cpu,
  Database,
  Download,
  FileSpreadsheet,
  Film,
  Gauge,
  Layers,
  MapPin,
  RefreshCw,
  ScanFace,
  Users,
  Video,
} from "lucide-react";
import { api } from "../api";
import type { IdentityRow, SessionBundle } from "../types";
import { colorFor, formatBytes, formatDate, formatDuration, formatNumber, shortId } from "../format";
import { Badge, ErrorBanner, SectionCard, Spinner, StatCard } from "../components/ui";
import { ActivityChart, ClassChart } from "../components/charts";
import { TrajectoryMap } from "../components/TrajectoryMap";
import { VideoPlayer } from "../components/VideoPlayer";

export function SessionDetailPage() {
  const { id = "" } = useParams();
  const [bundle, setBundle] = useState<SessionBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());

  useEffect(() => {
    let alive = true;
    setLoading(true);
    api
      .session(id)
      .then((data) => {
        if (!alive) return;
        setBundle(data);
        setError(null);
      })
      .catch((err: Error) => alive && setError(err.message))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [id]);

  function toggle(identityId: string) {
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(identityId)) next.delete(identityId);
      else next.add(identityId);
      return next;
    });
  }

  if (loading) {
    return (
      <div className="page">
        <Spinner label="Loading session…" />
      </div>
    );
  }

  if (error || !bundle) {
    return (
      <div className="page">
        <ErrorBanner message={error ?? "Session not found."} />
        <Link className="btn btn-ghost" to="/sessions">
          <ArrowLeft size={16} /> Back to sessions
        </Link>
      </div>
    );
  }

  const { session, identities, class_counts, activity, trajectories, recording } = bundle;
  const averageSpeed = identities.length
    ? identities.reduce((sum, row) => sum + (row.avg_speed_px_s ?? 0), 0) / identities.length
    : 0;
  const totalDistance = identities.reduce((sum, row) => sum + (row.distance_px ?? 0), 0);
  const selectedRows = identities.filter((row) => selected.has(row.id));

  return (
    <div className="page">
      <div className="breadcrumb">
        <Link to="/sessions">
          <ArrowLeft size={15} /> Sessions
        </Link>
        <span>/</span>
        <span className="mono">{shortId(session.id)}</span>
      </div>

      <div className="detail-head">
        <div>
          <div className="detail-title">
            <span className="source-icon"><Film size={20} /></span>
            <h1>{session.source ?? "Session"}</h1>
            <Badge tone="accent">{session.camera_type ?? "webcam"}</Badge>
            {recording.available ? <Badge tone="good">recording</Badge> : null}
          </div>
          <p>
            {formatDate(session.started_at)} · {formatDuration(session.started_at, session.ended_at)} ·{" "}
            {session.device ?? "cpu"} · {bundle.backend.toUpperCase()}
          </p>
        </div>
        <div className="detail-actions">
          {recording.download_url ? (
            <a className="btn btn-primary btn-sm" href={recording.download_url} download>
              <Download size={15} /> Video
            </a>
          ) : null}
          <a className="btn btn-ghost btn-sm" href={api.exportUrl(session.id, "identities")} download>
            <FileSpreadsheet size={15} /> Identities CSV
          </a>
          <a className="btn btn-ghost btn-sm" href={api.exportUrl(session.id, "detections")} download>
            <FileSpreadsheet size={15} /> Detections CSV
          </a>
          <a className="btn btn-ghost btn-sm" href={api.exportUrl(session.id, "trajectories")} download>
            <FileSpreadsheet size={15} /> Trajectories CSV
          </a>
        </div>
      </div>

      <div className="stat-grid six">
        <StatCard label="Frames" value={formatNumber(session.frames_processed)} icon={Video} />
        <StatCard label="Identities" value={formatNumber(session.total_identities)} icon={Users} tone="good" />
        <StatCard label="Re-ID matches" value={formatNumber(session.reid_matches)} icon={RefreshCw} tone="accent" />
        <StatCard label="Avg FPS" value={formatNumber(session.fps_avg, 1)} icon={Gauge} tone="muted" />
        <StatCard label="Detections" value={formatNumber(bundle.detections_total)} icon={ScanFace} tone="warn" />
        <StatCard label="Trajectory points" value={formatNumber(bundle.trajectory_points)} icon={MapPin} tone="accent" />
      </div>

      <div className="detail-grid">
        <SectionCard title="Annotated recording" subtitle="H.264 MP4 with boxes, IDs, trails and HUD" className="span-7">
          <VideoPlayer recording={recording} title={session.source ?? "Session recording"} />
        </SectionCard>

        <SectionCard title="Session facts" className="span-5">
          <dl className="facts">
            <div><dt><Clock size={14} /> Started</dt><dd>{formatDate(session.started_at)}</dd></div>
            <div><dt><Clock size={14} /> Ended</dt><dd>{formatDate(session.ended_at)}</dd></div>
            <div><dt><Gauge size={14} /> Duration</dt><dd>{formatDuration(session.started_at, session.ended_at)}</dd></div>
            <div><dt><Cpu size={14} /> Device</dt><dd>{session.device ?? "—"}</dd></div>
            <div><dt><Layers size={14} /> Model</dt><dd className="mono">{session.model ?? "—"}</dd></div>
            <div><dt><Database size={14} /> Storage</dt><dd>{bundle.backend.toUpperCase()}</dd></div>
            <div><dt><Film size={14} /> Recording</dt><dd>{recording.available ? formatBytes(recording.bytes) : "not captured"}</dd></div>
            <div><dt><MapPin size={14} /> Distance walked</dt><dd>{formatNumber(totalDistance)} px</dd></div>
            <div><dt><Gauge size={14} /> Mean speed</dt><dd>{formatNumber(averageSpeed, 1)} px/s</dd></div>
            <div><dt><Users size={14} /> Active selection</dt><dd>{selected.size ? `${selected.size} highlighted` : "all identities"}</dd></div>
          </dl>
        </SectionCard>
      </div>

      <div className="chart-grid">
        <SectionCard title="Detections by class" subtitle="Sampled detections in this session">
          <ClassChart data={class_counts} />
        </SectionCard>
        <SectionCard title="Activity over time" subtitle="Detections per sampled frame">
          <ActivityChart data={activity} />
        </SectionCard>
      </div>

      <SectionCard
        title="Trajectory map"
        subtitle="Image-space paths for every identity. Click a trail or legend chip to isolate it."
        actions={
          selected.size ? (
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setSelected(new Set())}>
              Clear selection
            </button>
          ) : null
        }
      >
        <TrajectoryMap trajectories={trajectories} identities={identities} selected={selected} onToggle={toggle} />
      </SectionCard>

      <SectionCard
        title="Identities"
        subtitle={`${identities.length} persistent UUID${identities.length === 1 ? "" : "s"}${selectedRows.length ? ` · ${selectedRows.map((row) => shortId(row.id, 6)).join(", ")} highlighted` : ""}`}
        bodyClassName="table-body"
      >
        {identities.length ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Identity</th>
                  <th>Class</th>
                  <th>Frames</th>
                  <th>Segments</th>
                  <th>Re-ID</th>
                  <th>Distance</th>
                  <th>Avg speed</th>
                  <th>First</th>
                  <th>Last</th>
                </tr>
              </thead>
              <tbody>
                {identities.map((identity: IdentityRow) => {
                  const isSelected = selected.has(identity.id);
                  return (
                    <tr
                      key={identity.id}
                      className={`clickable${isSelected ? " selected-row" : ""}`}
                      onClick={() => toggle(identity.id)}
                    >
                      <td>
                        <span className="identity-cell">
                          <span className="traj-swatch" style={{ background: colorFor(identity.id) }} />
                          <span className="mono">{shortId(identity.id, 8)}</span>
                        </span>
                      </td>
                      <td>{identity.class_name}</td>
                      <td className="mono">{formatNumber(identity.frames_tracked)}</td>
                      <td className="mono">{identity.segments}</td>
                      <td className="mono">{identity.reid_hits ? <Badge tone="good">{identity.reid_hits}</Badge> : "—"}</td>
                      <td className="mono">{formatNumber(identity.distance_px)} px</td>
                      <td className="mono">{formatNumber(identity.avg_speed_px_s, 1)} px/s</td>
                      <td className="mono">#{identity.first_frame ?? "—"}</td>
                      <td className="mono">#{identity.last_frame ?? "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted">No identities were stored for this session.</p>
        )}
      </SectionCard>
    </div>
  );
}
