import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { Activity, Cpu, Database, Github, Github as GithubIcon, Info, MonitorPlay, Server } from "lucide-react";
import { api } from "../api";
import type { AppConfig } from "../types";

const NAV = [
  { to: "/", label: "Live", icon: MonitorPlay, end: true },
  { to: "/sessions", label: "Sessions", icon: Database, end: false },
  { to: "/about", label: "About", icon: Info, end: false },
];

function BrandMark() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 40 40" width="34" height="34">
        <defs>
          <linearGradient id="bm" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#38bdf8" />
            <stop offset="1" stopColor="#818cf8" />
          </linearGradient>
        </defs>
        <circle cx="20" cy="20" r="13" fill="none" stroke="url(#bm)" strokeWidth="2.6" />
        <circle cx="20" cy="20" r="5.5" fill="url(#bm)" opacity="0.95" />
        <circle cx="20" cy="20" r="18" fill="none" stroke="url(#bm)" strokeWidth="0.8" opacity="0.35" />
      </svg>
    </span>
  );
}

export function Layout() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    api
      .config()
      .then((value) => alive && setConfig(value))
      .catch((err: Error) => alive && setError(err.message));
    return () => {
      alive = false;
    };
  }, []);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <BrandMark />
          <div className="brand-text">
            <strong>SkySight AI</strong>
            <span>Vision intelligence</span>
          </div>
        </div>

        <nav className="nav">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}>
              <Icon size={18} strokeWidth={1.9} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-card">
          <div className="sidebar-card-title">
            <Activity size={14} /> System
          </div>
          <div className="sidebar-row">
            <Cpu size={14} />
            <span>{config?.device.label ?? (error ? "offline" : "detecting…")}</span>
          </div>
          <div className="sidebar-row">
            <Server size={14} />
            <span>{(config?.backend ?? "—").toUpperCase()}</span>
          </div>
          <div className="sidebar-row">
            <Github size={14} />
            <a href="https://github.com/somyakantasethi-lgtm/SkySight-AI" target="_blank" rel="noreferrer">
              Source
            </a>
          </div>
        </div>

        <div className="sidebar-foot">
          <span>YOLO11n · ByteTrack · OSNet</span>
          <span>v{config?.app.version ?? "1.0.0"}</span>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div className="topbar-left">
            <span className="live-dot" />
            <span className="topbar-title">Real-time video intelligence</span>
          </div>
          <div className="topbar-right">
            <span className="chip">{config?.device.label ?? "CPU"}</span>
            <span className="chip chip-good">{config?.backend?.toUpperCase() ?? "SQLITE"}</span>
            <a className="icon-btn" href="https://github.com/somyakantasethi-lgtm/SkySight-AI" target="_blank" rel="noreferrer" title="GitHub repository">
              <GithubIcon size={17} />
            </a>
          </div>
          <nav className="mobile-nav">
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}>
                <Icon size={17} />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </header>

        <main className="content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
