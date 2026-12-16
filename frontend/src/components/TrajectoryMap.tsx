import { useMemo, useState } from "react";
import { MapPin } from "lucide-react";
import type { IdentityRow, TrajectoryPoint } from "../types";
import { colorFor, formatNumber, shortId } from "../format";

interface Props {
  trajectories: TrajectoryPoint[];
  identities: IdentityRow[];
  selected: Set<string>;
  onToggle: (id: string) => void;
}

interface Group {
  id: string;
  points: TrajectoryPoint[];
  className: string;
  color: string;
}

function niceStep(span: number): number {
  const raw = span / 8;
  const pow = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1))));
  const norm = raw / pow;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
  return step * pow;
}

export function TrajectoryMap({ trajectories, identities, selected, onToggle }: Props) {
  const [hovered, setHovered] = useState<string | null>(null);

  const groups = useMemo<Group[]>(() => {
    const classById = new Map(identities.map((row) => [row.id, row.class_name]));
    const buckets = new Map<string, TrajectoryPoint[]>();
    for (const point of trajectories) {
      const bucket = buckets.get(point.identity_id);
      if (bucket) bucket.push(point);
      else buckets.set(point.identity_id, [point]);
    }
    return [...buckets.entries()]
      .map(([id, points]) => ({
        id,
        points: points.sort((a, b) => a.frame_idx - b.frame_idx),
        className: classById.get(id) ?? "object",
        color: colorFor(id),
      }))
      .sort((a, b) => b.points.length - a.points.length)
      .slice(0, 80);
  }, [trajectories, identities]);

  const bounds = useMemo(() => {
    if (!groups.length) return null;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const group of groups) {
      for (const point of group.points) {
        minX = Math.min(minX, point.x);
        maxX = Math.max(maxX, point.x);
        minY = Math.min(minY, point.y);
        maxY = Math.max(maxY, point.y);
      }
    }
    const pad = Math.max(40, Math.max(maxX - minX, maxY - minY) * 0.06);
    return {
      x: minX - pad,
      y: minY - pad,
      width: Math.max(maxX - minX + pad * 2, 320),
      height: Math.max(maxY - minY + pad * 2, 220),
    };
  }, [groups]);

  if (!bounds) {
    return (
      <div className="empty-state compact">
        <MapPin size={26} />
        <h3>No trajectory points</h3>
        <p>Trajectory sampling is stored every few frames; this session has none.</p>
      </div>
    );
  }

  const gridStep = niceStep(Math.max(bounds.width, bounds.height));
  const gridLines: JSX.Element[] = [];
  for (let x = Math.ceil(bounds.x / gridStep) * gridStep; x <= bounds.x + bounds.width; x += gridStep) {
    gridLines.push(<line key={`gx-${x}`} x1={x} y1={bounds.y} x2={x} y2={bounds.y + bounds.height} />);
  }
  for (let y = Math.ceil(bounds.y / gridStep) * gridStep; y <= bounds.y + bounds.height; y += gridStep) {
    gridLines.push(<line key={`gy-${y}`} x1={bounds.x} y1={y} x2={bounds.x + bounds.width} y2={y} />);
  }

  const hoverGroup = groups.find((group) => group.id === hovered) ?? null;

  return (
    <div className="traj">
      <div className="traj-canvas" style={{ aspectRatio: `${bounds.width} / ${bounds.height}` }}>
        <svg viewBox={`${bounds.x} ${bounds.y} ${bounds.width} ${bounds.height}`} preserveAspectRatio="xMidYMid meet">
          <rect x={bounds.x} y={bounds.y} width={bounds.width} height={bounds.height} className="traj-bg" />
          <g className="traj-grid">{gridLines}</g>
          {groups.map((group) => {
            const active = selected.size === 0 || selected.has(group.id);
            const d = group.points.map((point, index) => `${index === 0 ? "M" : "L"}${point.x.toFixed(1)} ${point.y.toFixed(1)}`).join(" ");
            const first = group.points[0];
            const last = group.points[group.points.length - 1];
            return (
              <g
                key={group.id}
                className="traj-group"
                opacity={active ? 1 : 0.12}
                onMouseEnter={() => setHovered(group.id)}
                onMouseLeave={() => setHovered((current) => (current === group.id ? null : current))}
                onClick={() => onToggle(group.id)}
              >
                <path d={d} stroke={group.color} strokeWidth={7} fill="none" strokeOpacity={0.14} strokeLinecap="round" />
                <path
                  d={d}
                  stroke={group.color}
                  strokeWidth={hovered === group.id ? 2.8 : 2}
                  fill="none"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
                <circle cx={first.x} cy={first.y} r={4} fill="#0b1220" stroke={group.color} strokeWidth={1.8} vectorEffect="non-scaling-stroke" />
                <circle cx={last.x} cy={last.y} r={4.5} fill={group.color} stroke="#07101e" strokeWidth={1.4} vectorEffect="non-scaling-stroke" />
              </g>
            );
          })}
        </svg>

        {hoverGroup ? (
          <div className="traj-tooltip">
            <span className="traj-swatch" style={{ background: hoverGroup.color }} />
            <div>
              <strong>{shortId(hoverGroup.id, 6)}</strong>
              <span>
                {hoverGroup.className} · {hoverGroup.points.length} pts
              </span>
            </div>
          </div>
        ) : null}
      </div>

      <div className="traj-legend">
        {groups.slice(0, 16).map((group) => {
          const active = selected.size === 0 || selected.has(group.id);
          const identity = identities.find((row) => row.id === group.id);
          return (
            <button
              key={group.id}
              type="button"
              className={`legend-item${active ? "" : " dim"}`}
              onClick={() => onToggle(group.id)}
              onMouseEnter={() => setHovered(group.id)}
              onMouseLeave={() => setHovered(null)}
            >
              <span className="traj-swatch" style={{ background: group.color }} />
              <span className="legend-id">{shortId(group.id, 6)}</span>
              <span className="legend-meta">
                {group.className}
                {identity ? ` · ${formatNumber(identity.distance_px)} px` : ""}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
