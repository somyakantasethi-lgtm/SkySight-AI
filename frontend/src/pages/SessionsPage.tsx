import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ChevronLeft, ChevronRight, Database, Film, Gauge, HardDrive, RefreshCw, Search, Users, Video } from "lucide-react";
import { api } from "../api";
import type { Overview, SessionsResponse } from "../types";
import { formatDate, formatDuration, formatNumber, shortId } from "../format";
import { EmptyState, ErrorBanner, SectionCard, Spinner, StatCard } from "../components/ui";

const PAGE_SIZE = 20;

export function SessionsPage() {
  const navigate = useNavigate();
  const [overview, setOverview] = useState<Overview | null>(null);
  const [data, setData] = useState<SessionsResponse | null>(null);
  const [query, setQuery] = useState("");
  const [debounced, setDebounced] = useState("");
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebounced(query.trim());
      setOffset(0);
    }, 280);
    return () => window.clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    Promise.all([api.sessions(PAGE_SIZE, offset, debounced), api.overview()])
      .then(([sessions, stats]) => {
        if (!alive) return;
        setData(sessions);
        setOverview(stats);
        setError(null);
      })
      .catch((err: Error) => alive && setError(err.message))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [offset, debounced]);

  const sessions = data?.sessions ?? [];
  const total = data?.total ?? 0;
  const page = Math.floor(offset / PAGE_SIZE) + 1;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Session history</h1>
          <p>Every stored run with its identities, trajectories, charts and annotated recording.</p>
        </div>
        <div className="page-head-actions">
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => {
              setOffset(0);
              setDebounced(query.trim());
              api.sessions(PAGE_SIZE, 0, query.trim()).then(setData).catch((err: Error) => setError(err.message));
              api.overview().then(setOverview).catch(() => undefined);
            }}
          >
            <RefreshCw size={15} /> Refresh
          </button>
          <Link className="btn btn-primary btn-sm" to="/">
            <Video size={15} /> New session
          </Link>
        </div>
      </div>

      {error ? <ErrorBanner message={error} /> : null}

      <div className="stat-grid four">
        <StatCard label="Sessions" value={formatNumber(overview?.sessions ?? total)} hint="stored runs" icon={Database} />
        <StatCard label="Identities" value={formatNumber(overview?.identities)} hint="persistent UUIDs" icon={Users} tone="good" />
        <StatCard label="Detections" value={formatNumber(overview?.detections)} hint="sampled rows" icon={Gauge} tone="accent" />
        <StatCard label="Recordings" value={formatNumber(overview?.recording_count)} hint={`${(overview?.backend ?? "sqlite").toUpperCase()} backend`} icon={HardDrive} tone="warn" />
      </div>

      <SectionCard
        title="Runs"
        subtitle={`${total} session${total === 1 ? "" : "s"} · page ${page} of ${pages}`}
        actions={
          <div className="search">
            <Search size={16} />
            <input
              type="search"
              placeholder="Search by source or session ID…"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </div>
        }
        bodyClassName="table-body"
      >
        {loading ? (
          <Spinner label="Loading sessions…" />
        ) : sessions.length ? (
          <>
            <div className="table-scroll">
              <table className="sessions-table">
                <thead>
                  <tr>
                    <th>Started</th>
                    <th>Source</th>
                    <th>Profile</th>
                    <th>Duration</th>
                    <th>Frames</th>
                    <th>Identities</th>
                    <th>Re-ID</th>
                    <th>FPS</th>
                    <th>Video</th>
                  </tr>
                </thead>
                <tbody>
                  {sessions.map((session) => (
                    <tr
                      key={session.id}
                      className="clickable"
                      onClick={() => navigate(`/sessions/${session.id}`)}
                      tabIndex={0}
                      onKeyDown={(event) => event.key === "Enter" && navigate(`/sessions/${session.id}`)}
                    >
                      <td>
                        <div className="cell-stack">
                          <strong>{formatDate(session.started_at)}</strong>
                          <span className="mono subtle">{shortId(session.id)}</span>
                        </div>
                      </td>
                      <td>
                        <div className="cell-stack">
                          <span>{session.source ?? "—"}</span>
                          <span className="subtle">{session.device ?? "—"}</span>
                        </div>
                      </td>
                      <td><span className="badge badge-muted">{session.camera_type ?? "—"}</span></td>
                      <td className="mono">{formatDuration(session.started_at, session.ended_at)}</td>
                      <td className="mono">{formatNumber(session.frames_processed)}</td>
                      <td className="mono">{formatNumber(session.total_identities)}</td>
                      <td className="mono">{formatNumber(session.reid_matches)}</td>
                      <td className="mono">{session.fps_avg ? session.fps_avg.toFixed(1) : "—"}</td>
                      <td>{session.recording ? <Film size={15} className="good" /> : <span className="subtle">—</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pager">
              <button type="button" className="btn btn-ghost btn-sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
                <ChevronLeft size={15} /> Prev
              </button>
              <span className="muted">
                {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
              </span>
              <button type="button" className="btn btn-ghost btn-sm" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>
                Next <ChevronRight size={15} />
              </button>
            </div>
          </>
        ) : (
          <EmptyState
            icon={<Database size={30} />}
            title={debounced ? "No matching sessions" : "No sessions stored yet"}
            body={
              debounced
                ? "Try a different source name or session ID."
                : "Run a live session with “Save to database” enabled, or run the CLI with --save."
            }
            action={
              <Link className="btn btn-primary btn-sm" to="/">
                <Video size={15} /> Start a session
              </Link>
            }
          />
        )}
      </SectionCard>
    </div>
  );
}
