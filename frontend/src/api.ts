import type {
  AppConfig,
  Overview,
  SessionBundle,
  SessionsResponse,
  StartRequest,
  StartResponse,
} from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep the status text */
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const api = {
  config: () => request<AppConfig>("/api/config"),
  overview: () => request<Overview>("/api/overview"),
  sessions: (limit = 50, offset = 0, q = "") =>
    request<SessionsResponse>(
      `/api/sessions?limit=${limit}&offset=${offset}${q ? `&q=${encodeURIComponent(q)}` : ""}`,
    ),
  session: (id: string) => request<SessionBundle>(`/api/sessions/${id}`),
  startLive: (body: StartRequest) =>
    request<StartResponse>("/api/live/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  stopLive: (sessionId?: string | null) =>
    request<{ stopped: boolean; summary: unknown }>("/api/live/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId ?? null }),
    }),
  upload: async (file: File): Promise<{ name: string; path: string; size: number; url: string }> => {
    const form = new FormData();
    form.append("file", file);
    const response = await fetch("/api/upload", { method: "POST", body: form });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const body = await response.json();
        if (body?.detail) detail = body.detail;
      } catch {
        /* ignore */
      }
      throw new Error(detail);
    }
    return response.json();
  },
  exportUrl: (sessionId: string, kind: "identities" | "detections" | "trajectories") =>
    `/api/sessions/${sessionId}/export/${kind}`,
};
