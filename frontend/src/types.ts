export interface Profile {
  name: string;
  conf: number;
  imgsz: number;
  model: string;
  reid: { enabled: boolean; model: string; threshold: number; ttl_s: number };
  trajectory: { max_points: number; speed_window_s: number };
}

export interface SampleClip {
  name: string;
  description: string;
}

export interface AppConfig {
  app: { name: string; version: string };
  device: { id: string; label: string };
  backend: string;
  samples: SampleClip[];
  default_sample: string;
  profiles: Profile[];
  reid_models: string[];
  active_session: string | null;
}

export interface Overview {
  backend: string;
  sessions: number;
  identities: number;
  detections: number;
  trajectories: number;
  latest_session: { id: string; source: string; started_at: string } | null;
  device: { id: string; label: string };
  active_session: string | null;
  recording_count: number;
}

export interface SessionRow {
  id: string;
  started_at: string;
  ended_at: string | null;
  source: string | null;
  camera_type: string | null;
  model: string | null;
  device: string | null;
  frames_processed: number;
  total_identities: number;
  reid_matches: number;
  fps_avg: number | null;
  recording?: boolean;
}

export interface IdentityRow {
  id: string;
  session_id: string;
  class_name: string;
  first_seen: string | null;
  last_seen: string | null;
  first_frame: number | null;
  last_frame: number | null;
  frames_tracked: number;
  segments: number;
  reid_hits: number;
  distance_px: number;
  avg_speed_px_s: number;
  last_bbox: [number, number, number, number] | null;
}

export interface ClassCount {
  class_name: string;
  count: number;
}

export interface ActivityPoint {
  frame_idx: number;
  count: number;
}

export interface TrajectoryPoint {
  identity_id: string;
  frame_idx: number;
  ts: string;
  x: number;
  y: number;
  speed_px_s: number;
  bbox: [number, number, number, number] | null;
}

export interface RecordingInfo {
  available: boolean;
  url: string | null;
  download_url: string | null;
  bytes: number;
}

export interface SessionBundle {
  session: SessionRow;
  identities: IdentityRow[];
  class_counts: ClassCount[];
  activity: ActivityPoint[];
  trajectories: TrajectoryPoint[];
  detections_total: number;
  trajectory_points: number;
  recording: RecordingInfo;
  backend: string;
}

export interface SessionsResponse {
  sessions: SessionRow[];
  total: number;
  limit: number;
  offset: number;
  backend: string;
}

export interface LiveIdentity {
  id: string;
  uuid: string;
  class: string;
  status: string;
  frames: number;
  reid_hits: number;
  speed_px_s: number;
  distance_px: number;
}

export interface LiveMetrics {
  type?: string;
  session_id?: string;
  source?: string;
  profile?: string;
  device?: string;
  device_label?: string;
  embedder?: string;
  storage?: string;
  recording?: boolean;
  recording_url?: string | null;
  status?: string;
  error?: string;
  frame_idx: number;
  fps: number;
  latency_ms: number;
  active_objects: number;
  total_identities: number;
  reid_matches: number;
  class_counts: Record<string, number>;
  identities?: LiveIdentity[];
}

export interface LiveSummary {
  type: "ended";
  session_id: string;
  source?: string | null;
  profile?: string;
  status?: string;
  error?: string | null;
  recording_url?: string | null;
  recording_frames?: number;
  frames_processed?: number;
  total_identities?: number;
  reid_matches?: number;
  fps_avg?: number;
  device?: string;
  embedder?: string;
  reason?: string;
}

export interface StartResponse {
  session_id: string;
  ws_url: string;
  source: string;
  profile: string;
  device: string;
  device_label: string;
  embedder: string;
  storage: string;
  push_mode: boolean;
}

export interface StartRequest {
  source: "sample" | "upload" | "stream" | "browser";
  value?: string | null;
  profile: string;
  conf?: number;
  imgsz?: number;
  reid_enabled?: boolean;
  reid_model?: string;
  reid_threshold?: number;
  save_db?: boolean;
  record?: boolean;
  show_speed?: boolean;
}
