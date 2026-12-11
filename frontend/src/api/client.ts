// Purpose: provide typed, credential-aware REST calls to the FastAPI backend.

export type ExerciseRecord = {
  key: string;
  name: string;
  description: string;
  analysis_available?: boolean;
  option_choices?: Record<string, string[]>;
};

export type AnalysisRecord = {
  analysis_id: string;
  exercise_key: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  created_at: string;
  completed_at?: string | null;
  error_code?: string | null;
  total_reps?: number | null;
  overall_score?: number | null;
  repetitions: Array<{
    rep: number;
    score?: number | null;
    comments: string[];
    rule_scores: Record<string, number | null>;
    details: Record<string, unknown>;
  }>;
  mistakes: Array<{ code: string; message: string; occurrences: number }>;
  exercise_details: Record<string, unknown>;
};

export type ReportPoint = { text: string; evidence_ids: string[] };
export type WorkoutReport = {
  language: string;
  summary: ReportPoint;
  strengths: ReportPoint[];
  improvements: ReportPoint[];
  next_session_tips: ReportPoint[];
};
export type WorkoutReportResponse = {
  analysis_id: string;
  report: WorkoutReport;
  spoken_text: string;
};
export type DashboardRecord = {
  total_workouts: number;
  total_repetitions: number;
  weekly_activity: Array<{ date: string; workouts: number; repetitions: number }>;
  exercises: Array<{
    exercise_key: string;
    session_count: number;
    scored_session_count: number;
    average_score: number | null;
    score_history: Array<{ analysis_id: string; date: string; score: number }>;
  }>;
  common_mistakes: Array<{
    exercise_key: string;
    code: string;
    message: string;
    occurrences: number;
  }>;
  recent_sessions: Array<{
    analysis_id: string;
    exercise_key: string;
    created_at: string;
    total_reps: number | null;
    overall_score: number | null;
  }>;
};

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api/v1').replace(/\/$/, '');

export function liveSocketUrl(exerciseKey: string, options: Record<string, string> = {}): string {
  const url = new URL(`${API_BASE}/live/${encodeURIComponent(exerciseKey)}`, window.location.origin);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  url.search = new URLSearchParams(options).toString();
  return url.toString();
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const isForm = typeof FormData !== 'undefined' && init.body instanceof FormData;
  const response = await fetch(`${API_BASE}${path}`, {
    credentials: 'include',
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init.body && !isForm ? { 'Content-Type': 'application/json' } : {}),
      ...init.headers,
    },
  });

  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = typeof body.detail === 'string' ? body.detail : `Request failed (${response.status})`;
    const error = new Error(detail) as Error & { status?: number };
    error.status = response.status;
    throw error;
  }
  if (response.status === 204) return undefined as T;
  if (response.headers.get('content-type')?.includes('application/json')) return response.json() as Promise<T>;
  return response.blob() as Promise<T>;
}

export const api = {
  listExercises: () => request<{ items: ExerciseRecord[] }>('/exercises'),
  listAnalyses: (limit = 100) => request<{ items: AnalysisRecord[]; limit: number; offset: number }>(`/analyses?limit=${limit}`),
  getAnalysis: (analysisId: string) => request<AnalysisRecord>(`/analyses/${encodeURIComponent(analysisId)}`),
  getDashboard: (timezone: string) => request<DashboardRecord>(`/dashboard?tz=${encodeURIComponent(timezone)}`),
  createAnalysis: (file: File, exerciseKey: string, options: Record<string, string> = {}) => {
    const body = new FormData();
    body.set('video', file);
    body.set('exercise_key', exerciseKey);
    if (Object.keys(options).length) body.set('options', JSON.stringify(options));
    return request<AnalysisRecord>('/analyses', { method: 'POST', body });
  },
  createReport: (analysisId: string) => request<WorkoutReportResponse>(`/reports/${encodeURIComponent(analysisId)}`, { method: 'POST' }),
  createReportAudio: (analysisId: string, spokenText: string) => request<Blob>(`/reports/${encodeURIComponent(analysisId)}/audio`, { method: 'POST', headers: { Accept: 'audio/wav' }, body: JSON.stringify({ spoken_text: spokenText }) }),
  askAssistant: (question: string) => request<{ answer: string; based_on: string[] }>('/assistant', { method: 'POST', body: JSON.stringify({ question }) }),
};
