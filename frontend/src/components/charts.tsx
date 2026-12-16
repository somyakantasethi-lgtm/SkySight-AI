import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ActivityPoint, ClassCount } from "../types";

const tooltipStyle = {
  background: "#0b1322",
  border: "1px solid #22304d",
  borderRadius: 10,
  color: "#e6edf7",
  fontSize: 12,
  boxShadow: "0 12px 30px rgba(0,0,0,.45)",
};

export function ClassBars({ data, max = 6 }: { data: ClassCount[]; max?: number }) {
  if (!data.length) return <p className="muted">No detections yet.</p>;
  const top = data.slice(0, max);
  const peak = Math.max(...top.map((row) => row.count), 1);
  return (
    <ul className="class-bars">
      {top.map((row, index) => (
        <li key={row.class_name}>
          <span className="class-name">{row.class_name}</span>
          <span className="class-track">
            <span
              className="class-fill"
              style={{
                width: `${Math.max(4, (row.count / peak) * 100)}%`,
                background: `linear-gradient(90deg, hsl(${(index * 68 + 196) % 360} 85% 60%), hsl(${
                  (index * 68 + 240) % 360
                } 85% 66%))`,
              }}
            />
          </span>
          <span className="class-count">{row.count}</span>
        </li>
      ))}
    </ul>
  );
}

export function ClassChart({ data }: { data: ClassCount[] }) {
  if (!data.length) return <p className="muted">No detections stored for this session.</p>;
  return (
    <ResponsiveContainer width="100%" height={230}>
      <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
        <defs>
          <linearGradient id="barFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#38bdf8" />
            <stop offset="100%" stopColor="#6366f1" />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1b2740" vertical={false} />
        <XAxis
          dataKey="class_name"
          tick={{ fill: "#8ea3c0", fontSize: 12 }}
          axisLine={false}
          tickLine={false}
          interval={0}
          angle={data.length > 6 ? -20 : 0}
          textAnchor={data.length > 6 ? "end" : "middle"}
          height={data.length > 6 ? 56 : 30}
        />
        <YAxis tick={{ fill: "#8ea3c0", fontSize: 12 }} axisLine={false} tickLine={false} allowDecimals={false} />
        <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(56,189,248,.07)" }} />
        <Bar dataKey="count" fill="url(#barFill)" radius={[7, 7, 0, 0]} maxBarSize={64} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ActivityChart({ data }: { data: ActivityPoint[] }) {
  if (!data.length) return <p className="muted">No per-frame activity stored for this session.</p>;
  return (
    <ResponsiveContainer width="100%" height={230}>
      <AreaChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
        <defs>
          <linearGradient id="activityFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#818cf8" stopOpacity={0.55} />
            <stop offset="100%" stopColor="#818cf8" stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1b2740" vertical={false} />
        <XAxis
          dataKey="frame_idx"
          tick={{ fill: "#8ea3c0", fontSize: 12 }}
          axisLine={false}
          tickLine={false}
          tickFormatter={(value: number) => `#${value}`}
        />
        <YAxis tick={{ fill: "#8ea3c0", fontSize: 12 }} axisLine={false} tickLine={false} allowDecimals={false} />
        <Tooltip
          contentStyle={tooltipStyle}
          labelFormatter={(value) => `Frame ${value}`}
          formatter={(value: number) => [`${value} detections`, ""]}
        />
        <Area
          type="monotone"
          dataKey="count"
          stroke="#a5b4fc"
          strokeWidth={2}
          fill="url(#activityFill)"
          dot={false}
          activeDot={{ r: 3.5, fill: "#c7d2fe" }}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}
