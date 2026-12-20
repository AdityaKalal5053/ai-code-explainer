-- ==============================================================================
-- AI Code Explainer — Supabase PostgreSQL Schema
-- Run this script once in Supabase Dashboard -> SQL Editor.
-- Security note: NEVER expose `service_role` keys in client apps or GitHub.
-- ==============================================================================

create extension if not exists pgcrypto;

-- 1. Optional lightweight profiles (supports anon/local-session ID or Supabase Auth)
create table if not exists public.profiles (
    id uuid primary key default gen_random_uuid(),
    session_token text unique not null,
    display_name text,
    preferred_mode text not null default 'beginner' check (preferred_mode in ('beginner', 'developer')),
    created_at timestamptz not null default now()
);

-- 2. Core code analysis history
create table if not exists public.code_analyses (
    id uuid primary key default gen_random_uuid(),
    profile_id uuid references public.profiles(id) on delete set null,
    title text not null,
    code_hash text not null,
    source_code text not null,
    detected_language text not null,
    language_confidence real,
    quality_score real check (quality_score >= 0 and quality_score <= 100),
    risk_level text check (risk_level in ('Low', 'Moderate', 'High')),
    learning_mode text not null default 'beginner' check (learning_mode in ('beginner', 'developer')),
    static_metrics jsonb not null default '{}'::jsonb,
    ml_details jsonb not null default '{}'::jsonb,
    dl_insights jsonb not null default '{}'::jsonb,
    genai_output jsonb,
    genai_model text,
    engines_run text[] not null default '{}',
    is_truncated_for_dl boolean not null default false,
    created_at timestamptz not null default now()
);

create index if not exists idx_analyses_created_at on public.code_analyses (created_at desc);
create index if not exists idx_analyses_language on public.code_analyses (detected_language);
create index if not exists idx_analyses_hash on public.code_analyses (code_hash);
create index if not exists idx_analyses_profile on public.code_analyses (profile_id);

-- 3. Semantic comparisons / clone checks (DL)
create table if not exists public.code_comparisons (
    id uuid primary key default gen_random_uuid(),
    profile_id uuid references public.profiles(id) on delete set null,
    snippet_a text not null,
    snippet_b text not null,
    similarity_score real not null check (similarity_score >= -1 and similarity_score <= 1),
    similarity_band text,
    model_name text not null,
    comparison_label text,
    created_at timestamptz not null default now()
);

-- 4. Stretch: Code conversions
create table if not exists public.code_conversions (
    id uuid primary key default gen_random_uuid(),
    analysis_id uuid references public.code_analyses(id) on delete set null,
    source_language text not null,
    target_language text not null,
    source_code text not null,
    converted_code text not null,
    semantic_similarity real,
    genai_model text not null,
    created_at timestamptz not null default now()
);

-- 5. Stretch: AI coding assistant chat sessions & messages
create table if not exists public.chat_sessions (
    id uuid primary key default gen_random_uuid(),
    analysis_id uuid references public.code_analyses(id) on delete set null,
    profile_id uuid references public.profiles(id) on delete set null,
    title text not null,
    created_at timestamptz not null default now()
);

create table if not exists public.chat_messages (
    id uuid primary key default gen_random_uuid(),
    session_id uuid not null references public.chat_sessions(id) on delete cascade,
    role text not null check (role in ('user', 'assistant')),
    content text not null,
    created_at timestamptz not null default now()
);

create index if not exists idx_chat_messages_session on public.chat_messages (session_id, created_at asc);

-- 6. Stretch: Interactive programming quiz attempts
create table if not exists public.quiz_attempts (
    id uuid primary key default gen_random_uuid(),
    analysis_id uuid references public.code_analyses(id) on delete set null,
    profile_id uuid references public.profiles(id) on delete set null,
    title text not null,
    language text not null,
    difficulty text not null check (difficulty in ('easy', 'medium', 'hard')),
    questions jsonb not null,
    user_answers jsonb not null,
    score integer not null check (score >= 0),
    total_questions integer not null check (total_questions > 0),
    created_at timestamptz not null default now()
);

-- 7. Optional user feedback on explanations
create table if not exists public.analysis_feedback (
    id uuid primary key default gen_random_uuid(),
    analysis_id uuid not null references public.code_analyses(id) on delete cascade,
    rating smallint not null check (rating in (-1, 1)),
    comment text,
    created_at timestamptz not null default now()
);

-- ==============================================================================
-- Row Level Security (RLS)
-- Enabled on every table.
--
-- Option A (Single-user demo / portfolio): Uncomment the permissive demo policies
-- below ONLY for a personal, non-sensitive demo instance.
--
-- Option B (Public multi-user deployment): Enable Supabase Auth (Email/GitHub)
-- and scope policies to `auth.uid() = profile_id`.
-- ==============================================================================

alter table public.profiles enable row level security;
alter table public.code_analyses enable row level security;
alter table public.code_comparisons enable row level security;
alter table public.code_conversions enable row level security;
alter table public.chat_sessions enable row level security;
alter table public.chat_messages enable row level security;
alter table public.quiz_attempts enable row level security;
alter table public.analysis_feedback enable row level security;

-- Example Option B policy template (uncomment when using Supabase Auth):
-- create policy "Users manage own analyses"
--   on public.code_analyses
--   for all
--   using (auth.uid() = profile_id)
--   with check (auth.uid() = profile_id);
