-- SkySight AI - Supabase / PostgreSQL schema
-- Run this in the Supabase SQL Editor (Dashboard -> SQL Editor -> New query).
-- Mirrors the local SQLite fallback schema in src/storage.py.

create extension if not exists "pgcrypto";

-- One row per pipeline run ----------------------------------------------------
create table if not exists public.sessions (
    id                uuid primary key,
    started_at        timestamptz not null default now(),
    ended_at          timestamptz,
    source            text,
    camera_type       text,          -- 'webcam' | 'aerial' | ...
    model             text,          -- e.g. 'yolo11n.pt'
    device            text,          -- e.g. 'cuda:0' | 'cpu'
    frames_processed  integer not null default 0,
    total_identities  integer not null default 0,
    reid_matches      integer not null default 0,
    fps_avg           real
);

-- One row per persistent UUID identity ----------------------------------------
create table if not exists public.identities (
    id                uuid primary key,
    session_id        uuid not null references public.sessions(id) on delete cascade,
    class_name        text not null,
    first_seen        timestamptz,
    last_seen         timestamptz,
    first_frame       integer,
    last_frame        integer,
    frames_tracked    integer not null default 0,
    segments          integer not null default 1,   -- ByteTrack tracks merged into this identity
    reid_hits         integer not null default 0,   -- times re-associated via OSNet embedding
    distance_px       real not null default 0,
    avg_speed_px_s    real not null default 0,
    last_bbox         jsonb                         -- [x1, y1, x2, y2]
);

-- Sampled detections ----------------------------------------------------------
create table if not exists public.detections (
    id           bigserial primary key,
    session_id   uuid not null references public.sessions(id) on delete cascade,
    identity_id  uuid,
    track_id     integer,
    frame_idx    integer not null,
    ts           timestamptz not null,
    class_name   text not null,
    confidence   real,
    bbox         jsonb                              -- [x1, y1, x2, y2]
);

-- Sampled trajectory points ---------------------------------------------------
create table if not exists public.trajectories (
    id            bigserial primary key,
    session_id    uuid not null references public.sessions(id) on delete cascade,
    identity_id   uuid not null,
    frame_idx     integer not null,
    ts            timestamptz not null,
    x             real,
    y             real,
    speed_px_s    real,
    bbox          jsonb
);

create index if not exists idx_identities_session     on public.identities (session_id);
create index if not exists idx_detections_session     on public.detections (session_id, frame_idx);
create index if not exists idx_detections_identity    on public.detections (identity_id);
create index if not exists idx_trajectories_identity  on public.trajectories (session_id, identity_id, frame_idx);

-- Row Level Security ----------------------------------------------------------
-- The policies below allow the anon/publishable key to read and write.
-- That keeps a student/demo project simple, but anyone with the key can modify
-- the tables. For production: use the service_role key on the backend only and
-- replace these policies with authenticated, scoped rules.
alter table public.sessions     enable row level security;
alter table public.identities   enable row level security;
alter table public.detections   enable row level security;
alter table public.trajectories enable row level security;

drop policy if exists "skysight_all_sessions"     on public.sessions;
drop policy if exists "skysight_all_identities"   on public.identities;
drop policy if exists "skysight_all_detections"   on public.detections;
drop policy if exists "skysight_all_trajectories" on public.trajectories;

create policy "skysight_all_sessions"
    on public.sessions for all using (true) with check (true);

create policy "skysight_all_identities"
    on public.identities for all using (true) with check (true);

create policy "skysight_all_detections"
    on public.detections for all using (true) with check (true);

create policy "skysight_all_trajectories"
    on public.trajectories for all using (true) with check (true);
