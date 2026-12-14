// Purpose: provide typed, credential-aware REST calls to the FastAPI backend.

export type ExerciseRecord = {
  key: string;
  name: string;
  description: string;
  analysis_available?: boolean;
  option_choices?: Record<string, string[]>;
};

export type AuthUser = {
  id: string;
  email: string;
  display_name: string;
};

type AuthResponse = {
  user: AuthUser;
  csrf_token: string;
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
let csrfToken: string | null = null;

const mutatingMethods = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

async function fetchCsrfToken(): Promise<string> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(`${API_BASE}/auth/csrf`, {
      credentials: 'include',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });
    if (!response.ok) {
      throw new Error(`Could not initialize request security (${response.status}).`);
    }
    const body = await response.json() as { csrf_token: string };
    csrfToken = body.csrf_token;
    return csrfToken;
  } catch (cause) {
    if (controller.signal.aborted) throw new Error('Backend did not respond while preparing the secure upload. Restart the backend and retry.');
    throw cause;
  } finally {
    window.clearTimeout(timeout);
  }
}
function responseError(body: unknown, status: number): Error & { status: number } {
  const detail = typeof body === 'object' && body !== null && 'detail' in body
    ? body.detail
    : undefined;
  const message = typeof detail === 'string'
    ? detail
    : Array.isArray(detail)
      ? detail.map(item => typeof item === 'object' && item !== null && 'msg' in item
        ? String(item.msg)
        : String(item)).join(' ')
      : `Request failed (${status})`;
  return Object.assign(new Error(message), { status });
}

export function liveSocketUrl(exerciseKey: string, options: Record<string, string> = {}): string {
  const url = new URL(`${API_BASE}/live/${encodeURIComponent(exerciseKey)}`, window.location.origin);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  url.search = new URLSearchParams(options).toString();
  return url.toString();
}

type LiveUploadState = {
  promise: Promise<string>;
  listeners: Set<(percent: number) => void>;
  progress: { value: number };
};

// React StrictMode runs the upload effect twice in development. Share one request
// for the same File so the server does not keep a second unused video copy.
const liveUploads = new WeakMap<File, LiveUploadState>();

async function sendLiveUpload(file: File, onProgress: (percent: number) => void): Promise<string> {
  const body = new FormData();
  body.set('video', file);
  const send = (token: string) => new Promise<string>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/analyses/live-upload`);
    xhr.withCredentials = true;
    xhr.timeout = 900000;
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.setRequestHeader('X-CSRF-Token', token);
    xhr.upload.onprogress = event => {
      const total = event.lengthComputable && event.total > 0 ? event.total : file.size;
      if (event.loaded > 0 && total > 0) onProgress(Math.min(99, Math.round(event.loaded / total * 100)));
    };
    xhr.onerror = () => reject(new Error('Video upload failed. Check your connection and try again.'));
    xhr.ontimeout = () => reject(new Error('Video upload timed out. Check the backend and try again.'));
    xhr.onabort = () => reject(new Error('Video upload was canceled.'));
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        let response: unknown;
        try { response = JSON.parse(xhr.responseText); } catch { response = null; }
        const uploadId = typeof response === 'object' && response !== null && 'upload_id' in response
          ? response.upload_id
          : undefined;
        if (typeof uploadId !== 'string' || !uploadId) {
          reject(new Error('The backend did not return an upload ID. Restart the backend and retry.'));
          return;
        }
        onProgress(100);
        resolve(uploadId);
        return;
      }
      let response: unknown = {};
      try { response = JSON.parse(xhr.responseText); } catch { /* use the HTTP status below */ }
      reject(responseError(response, xhr.status));
    };
    xhr.send(body);
    onProgress(0);
  });

  try {
    onProgress(-1);
    return await send(await fetchCsrfToken());
  } catch (cause) {
    const status = typeof cause === 'object' && cause !== null && 'status' in cause
      ? Number(cause.status)
      : 0;
    if (status !== 403) throw cause;
    onProgress(-1);
    return await send(await fetchCsrfToken());
  }
}

async function uploadLiveVideo(file: File, onProgress: (percent: number) => void): Promise<string> {
  let state = liveUploads.get(file);
  if (!state) {
    const listeners = new Set<(percent: number) => void>();
    const progress = { value: -1 };
    const promise = sendLiveUpload(file, percent => {
      progress.value = percent;
      listeners.forEach(listener => listener(percent));
    });
    state = { promise, listeners, progress };
    liveUploads.set(file, state);
    // Let a failed upload be retried with a fresh request.
    promise.catch(() => { if (liveUploads.get(file) === state) liveUploads.delete(file); });
  }
  state.listeners.add(onProgress);
  if (state.progress.value >= 0) onProgress(state.progress.value);
  try {
    return await state.promise;
  } finally {
    state.listeners.delete(onProgress);
  }
}
async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const isForm = typeof FormData !== 'undefined' && init.body instanceof FormData;
  const method = (init.method ?? 'GET').toUpperCase();
  const headers = new Headers(init.headers);
  headers.set('Accept', headers.get('Accept') ?? 'application/json');
  if (init.body && !isForm && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (mutatingMethods.has(method)) {
    headers.set('X-CSRF-Token', csrfToken ?? await fetchCsrfToken());
  }

  const response = await fetch(`${API_BASE}${path}`, {
    credentials: 'include',
    ...init,
    headers,
  });

  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw responseError(body, response.status);
  }
  if (response.status === 204) return undefined as T;
  if (response.headers.get('content-type')?.includes('application/json')) return response.json() as Promise<T>;
  return response.blob() as Promise<T>;
}

export const api = {
  bootstrapCsrf: () => fetchCsrfToken(),
  currentUser: () => request<AuthUser>('/auth/me'),
  register: async (displayName: string, email: string, password: string) => {
    const result = await request<AuthResponse>('/auth/register', {
      method: 'POST',
      body: JSON.stringify({ display_name: displayName, email, password }),
    });
    csrfToken = result.csrf_token;
    return result.user;
  },
  login: async (email: string, password: string) => {
    const result = await request<AuthResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
    csrfToken = result.csrf_token;
    return result.user;
  },
  googleLogin: async (credential: string) => {
    const result = await request<AuthResponse>('/auth/google', {
      method: 'POST',
      body: JSON.stringify({ credential }),
    });
    csrfToken = result.csrf_token;
    return result.user;
  },
  logout: async () => {
    await request<{ logged_out: boolean }>('/auth/logout', { method: 'POST' });
    csrfToken = null;
  },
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
  uploadLiveVideo,
  createReport: (analysisId: string) => request<WorkoutReportResponse>(`/reports/${encodeURIComponent(analysisId)}`, { method: 'POST' }),
  createReportAudio: async (analysisId: string, spokenText: string) => {
    // Gemini TTS is a single, non-streaming response. Stop an unexpectedly stalled
    // request so the report button cannot remain disabled forever.
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 55_000);
    try {
      return await request<Blob>(`/reports/${encodeURIComponent(analysisId)}/audio`, {
        method: 'POST',
        headers: { Accept: 'audio/wav' },
        body: JSON.stringify({ spoken_text: spokenText }),
        signal: controller.signal,
      });
    } catch (cause) {
      if (controller.signal.aborted) {
        throw new Error('Gemini audio took too long to respond. Check the backend window and try again.');
      }
      throw cause;
    } finally {
      window.clearTimeout(timeout);
    }
  },
  askAssistant: (question: string, history: { role: 'user' | 'assistant'; text: string }[] = []) => request<{ answer: string; based_on: string[] }>('/assistant', { method: 'POST', body: JSON.stringify({ question, history: history.slice(-8) }) }),
};
