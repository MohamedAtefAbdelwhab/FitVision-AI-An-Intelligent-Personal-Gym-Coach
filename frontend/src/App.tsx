import { useEffect, useLayoutEffect, useRef, useState, type FormEvent } from 'react';
import { createSample, exercises, samples, type Exercise, type Session } from './data';
import { Badge, Brand, Button, field, Icon, Orb, panel } from './ui';
import { Dashboard, Details, History, Library, Progress, Report } from './pages';
import { Analysis, Coach, Plan, Settings, type Message, type Profile } from './workflows';
import { api, type AnalysisRecord, type AuthUser, type DashboardRecord, type WorkoutReportResponse } from './api/client.ts';

type Page = 'dashboard' | 'library' | 'details' | 'analysis' | 'progress' | 'coach' | 'plan' | 'history' | 'report' | 'settings' | 'auth';
type Theme = 'light' | 'dark';
const THEME_STORAGE_KEY = 'fitvision-theme';
const PROFILE_STORAGE_PREFIX = 'fitvision-profile-v2:';
const LEGACY_PROFILE_STORAGE_KEY = 'fitvision-profile-v1';

function profileStorageKey(email?: string) {
  return `${PROFILE_STORAGE_PREFIX}${email?.trim().toLowerCase() || 'demo'}`;
}

function savedProfile(email?: string, displayName?: string): Profile {
  const fallback: Profile = { name: displayName || 'Alex Morgan', email: email || 'alex@example.com', goal: 'Improve exercise form', reminders: true, summaries: true, avatar: '' };
  try {
    let stored = localStorage.getItem(profileStorageKey(email));
    if (!stored) {
      const legacy = localStorage.getItem(LEGACY_PROFILE_STORAGE_KEY);
      const legacyProfile = legacy ? JSON.parse(legacy) as Partial<Profile> : null;
      const sameAccount = legacyProfile?.email?.trim().toLowerCase() === fallback.email.toLowerCase();
      if (sameAccount && legacy) {
        stored = legacy;
        localStorage.setItem(profileStorageKey(email), legacy);
      }
    }
    if (!stored) return fallback;
    const value = JSON.parse(stored) as Partial<Profile>;
    return { ...fallback, ...value, name: typeof value.name === 'string' ? value.name : fallback.name, email: email || (typeof value.email === 'string' ? value.email : fallback.email), avatar: typeof value.avatar === 'string' ? value.avatar : '' };
  } catch {
    return fallback;
  }
}

function savedTheme(): Theme {
  try {
    return localStorage.getItem(THEME_STORAGE_KEY) === 'light' ? 'light' : 'dark';
  } catch {
    return 'dark';
  }
}

function ThemeToggle({ theme, onToggle, className = '' }: { theme: Theme; onToggle: () => void; className?: string }) {
  const targetTheme = theme === 'dark' ? 'light' : 'dark';
  return <button
    type="button"
    aria-label={`Switch to ${targetTheme} mode`}
    title={`Switch to ${targetTheme} mode`}
    onClick={onToggle}
    className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-xl border border-stroke bg-card px-3 text-sm font-semibold text-accent hover:bg-raised ${className}`}
  >
    <Icon name={targetTheme === 'light' ? 'sun' : 'moon'} size={18} />
    <span className="hidden sm:inline">{targetTheme === 'light' ? 'Light mode' : 'Dark mode'}</span>
  </button>;
}

type GoogleCredentialResponse = { credential: string };
type GoogleIdentityApi = {
  initialize: (options: { client_id: string; callback: (response: GoogleCredentialResponse) => void }) => void;
  renderButton: (parent: HTMLElement, options: Record<string, string | number | boolean>) => void;
};
declare global {
  interface Window {
    google?: { accounts: { id: GoogleIdentityApi } };
  }
}

let googleScriptPromise: Promise<void> | null = null;
function loadGoogleIdentityScript(): Promise<void> {
  if (window.google?.accounts.id) return Promise.resolve();
  if (!googleScriptPromise) {
    googleScriptPromise = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = 'https://accounts.google.com/gsi/client';
      script.async = true;
      script.defer = true;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error('Google sign-in could not load. Check your internet connection and try again.'));
      document.head.appendChild(script);
    });
  }
  return googleScriptPromise;
}

const navigation = [
  ['dashboard', 'Dashboard', 'dashboard'], ['library', 'Exercise Library', 'dumbbell'], ['analysis', 'Analyze Workout', 'scan'], ['progress', 'My Progress', 'trend'], ['coach', 'AI Coach', 'sparkle'], ['history', 'Workout History', 'history'], ['settings', 'Profile & Settings', 'settings'],
] as const;
const extra: Partial<Record<Page, string>> = { details: 'Exercise Details', report: 'Workout Report', plan: 'Adaptive Plan' };

function pageForPath(pathname: string): Page {
  if (pathname.startsWith('/exercises/')) return 'details';
  if (pathname.startsWith('/reports/')) return 'report';
  const routes: Record<string, Page> = {
    '/': 'dashboard', '/exercises': 'library', '/analysis': 'analysis', '/progress': 'progress',
    '/assistant': 'coach', '/plan': 'plan', '/history': 'history', '/settings': 'settings', '/auth': 'auth',
  };
  return routes[pathname] ?? 'dashboard';
}

function sessionFromAnalysis(record: AnalysisRecord, report?: WorkoutReportResponse): Session | null {
  const exercise = exercises.find(item => item.key === record.exercise_key);
  if (!exercise) return null;
  const scores = record.repetitions.map(rep => rep.score).filter((score): score is number => typeof score === 'number');
  return {
    id: record.analysis_id,
    exercise,
    date: new Date(record.created_at),
    scores,
    totalReps: record.total_reps ?? record.repetitions.length,
    overallScore: record.overall_score ?? null,
    mistakes: record.mistakes,
    repDetails: record.repetitions,
    exerciseDetails: record.exercise_details,
    report,
  };
}

function Auth({
  onAuthenticated,
  onDemo,
  theme,
  onToggleTheme,
  startupError,
  onRetry,
}: {
  onAuthenticated: (user: AuthUser) => void;
  onDemo: () => void;
  theme: Theme;
  onToggleTheme: () => void;
  startupError?: string;
  onRetry: () => void;
}) {
  const [mode, setMode] = useState<'login' | 'signup' | 'reset'>('login');
  const [displayName, setDisplayName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState(startupError ?? '');
  const [submitting, setSubmitting] = useState(false);
  const [googleSubmitting, setGoogleSubmitting] = useState(false);
  const googleButtonRef = useRef<HTMLDivElement>(null);
  const onAuthenticatedRef = useRef(onAuthenticated);
  const googleSubmittingRef = useRef(false);
  onAuthenticatedRef.current = onAuthenticated;

  const googleClientId = import.meta.env.VITE_GOOGLE_CLIENT_ID as string | undefined;
  useEffect(() => {
    const container = googleButtonRef.current;
    if (mode === 'reset' || !googleClientId || !container) return;
    let active = true;
    let observer: ResizeObserver | null = null;
    let lastWidth = 0;

    const renderGoogleButton = () => {
      if (!active || !window.google?.accounts.id) return;
      const targetWidth = Math.min(400, Math.floor(container.getBoundingClientRect().width));
      if (!targetWidth || targetWidth === lastWidth) return;
      lastWidth = targetWidth;
      container.replaceChildren();
      window.google.accounts.id.renderButton(container, {
        type: 'standard', theme: 'outline', size: 'large', text: 'continue_with',
        shape: 'rectangular', width: targetWidth, logo_alignment: 'left',
      });
    };

    void loadGoogleIdentityScript().then(() => {
      if (!active || !window.google?.accounts.id) return;
      window.google.accounts.id.initialize({
        client_id: googleClientId,
        callback: response => {
          if (!response.credential || googleSubmittingRef.current) return;
          googleSubmittingRef.current = true;
          setGoogleSubmitting(true);
          setError('');
          setNotice('');
          void api.googleLogin(response.credential)
            .then(user => onAuthenticatedRef.current(user))
            .catch(cause => setError(cause instanceof Error ? cause.message : 'Google sign-in failed. Please try again.'))
            .finally(() => {
              googleSubmittingRef.current = false;
              setGoogleSubmitting(false);
            });
        },
      });
      renderGoogleButton();
      observer = new ResizeObserver(renderGoogleButton);
      observer.observe(container);
    }).catch(cause => {
      if (active) setError(cause instanceof Error ? cause.message : 'Google sign-in could not load.');
    });
    return () => {
      active = false;
      observer?.disconnect();
    };
  }, [googleClientId, mode]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError('');
    setNotice('');
    if (mode === 'reset') {
      setNotice('Password recovery is not available yet. No email was sent.');
      return;
    }

    setSubmitting(true);
    try {
      const user = mode === 'signup'
        ? await api.register(displayName, email, password)
        : await api.login(email, password);
      onAuthenticated(user);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Authentication failed. Please try again.');
    } finally {
      setSubmitting(false);
    }
  }
  return <main className="relative grid min-h-screen lg:grid-cols-[1.05fr_1fr]">
    <ThemeToggle theme={theme} onToggle={onToggleTheme} className="absolute top-4 right-4 z-20" />
    <div className="relative hidden min-h-full overflow-hidden border-r border-stroke bg-[#160d26] lg:flex lg:flex-col lg:justify-between lg:p-12">
      <img src="/fitvision-hero.png" alt="" className="absolute inset-0 h-full w-full object-cover object-[63%_center]" onError={event => { event.currentTarget.hidden = true; }} />
      <div className="absolute inset-0 bg-gradient-to-t from-[#090811] via-[#090811]/30 to-[#090811]/60" />
      <div className="relative"><Brand /></div>
      <div className="relative max-w-lg text-white"><Badge className="text-[#e9ddfa]"><Icon name="sparkle" size={13} /> THE INTELLIGENT WAY TO TRAIN</Badge><h2 className="mt-5 font-display text-6xl leading-[.98] font-bold">Better form.<br /><span className="text-[#d7b9ff]">Stronger you.</span></h2><p className="mt-5 text-base text-white/80">Review your technique, understand your progress, and know what to work on next.</p></div>
    </div>
    <div className="flex items-center justify-center px-6 py-12">
      <div className="w-full max-w-md">
        <div className="mb-8 lg:hidden"><Brand /></div>
        <Badge>FITVISION ACCOUNT</Badge>
        <h1 className="mt-4 font-display text-4xl font-semibold">{mode === 'login' ? 'Welcome back' : mode === 'signup' ? 'Create your account' : 'Forgot your password?'}</h1>
        <p className="mt-2 mb-6 text-muted">{mode === 'reset' ? 'Password recovery is not connected yet.' : 'Sign in to review your saved workout analysis.'}</p>
        <form onSubmit={submit} className="space-y-4">
          {mode === 'signup' && <label className="grid gap-2">Full name<input className={field} autoComplete="name" placeholder="Alex Morgan" value={displayName} onChange={event => setDisplayName(event.target.value)} required maxLength={80} /></label>}
          <label className="grid gap-2">Email address<input type="email" className={field} autoComplete="email" placeholder="you@example.com" value={email} onChange={event => setEmail(event.target.value)} required /></label>
          {mode !== 'reset' && <label className="grid gap-2">Password<input type="password" className={field} autoComplete={mode === 'signup' ? 'new-password' : 'current-password'} placeholder="At least 8 characters" value={password} onChange={event => setPassword(event.target.value)} required minLength={mode === 'signup' ? 8 : 1} maxLength={128} /></label>}
          {mode === 'login' && <div className="flex justify-end"><Button variant="ghost" onClick={() => { setError(''); setNotice(''); setMode('reset'); }}>Forgot password?</Button></div>}
          <div className="mx-auto w-full max-w-[400px]">
            <Button variant="primary" className="!h-10 !min-h-10 w-full" type="submit" disabled={submitting}>{submitting ? 'Please wait…' : mode === 'reset' ? 'Check recovery options' : mode === 'signup' ? 'Create account' : 'Sign in'}</Button>
          </div>
        </form>
        {error && <div className={`${panel} mt-4 p-3 text-sm text-warning`} role="alert">{error}{startupError && <Button className="mt-3 w-full" onClick={onRetry}>Retry connection</Button>}</div>}
        {notice && <p role="status" className={`${panel} mt-4 p-3 text-sm text-accent`}>{notice}</p>}
        {mode !== 'reset' && (googleClientId
          ? <div className={`mx-auto mt-3 flex h-10 w-full max-w-[400px] items-center justify-center overflow-hidden ${googleSubmitting ? 'pointer-events-none opacity-60' : ''}`} ref={googleButtonRef} aria-label="Continue with Google" />
          : <p className={`${panel} mt-3 p-3 text-center text-xs text-muted`}>Google sign-in needs the same OAuth Web client ID in frontend/.env.local (VITE_GOOGLE_CLIENT_ID) and backend/.env (GOOGLE_CLIENT_ID). Restart Vite and the backend after setting it.</p>)}
        <div className="mt-5 flex flex-wrap items-center justify-between text-muted">
          <Button variant="ghost" onClick={() => { setError(''); setNotice(''); setMode(mode === 'login' ? 'signup' : 'login'); }}>{mode === 'login' || mode === 'reset' ? 'Create an account' : 'Back to sign in'}</Button>
          <Button variant="ghost" onClick={onDemo}>Explore demo <Icon name="right" size={16} /></Button>
        </div>
        <p className="mt-4 text-center text-xs text-muted">Sessions use a secure, server-managed sign-in cookie.</p>
      </div>
    </div>
  </main>;
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(savedTheme);
  const [page, setPage] = useState<Page>(() => pageForPath(window.location.pathname));
  const [authStatus, setAuthStatus] = useState<'checking' | 'signed-in' | 'signed-out' | 'demo' | 'error'>('checking');
  const [currentUser, setCurrentUser] = useState<AuthUser | null>(null);
  const [authError, setAuthError] = useState('');
  const [accountDataLoading, setAccountDataLoading] = useState(false);
  const [openNav, setOpenNav] = useState(false);
  const [popup, setPopup] = useState<'notifications' | 'profile' | null>(null);
  const [unread, setUnread] = useState(true);
  const [selected, setSelected] = useState<Exercise>(exercises[0]);
  const [initial, setInitial] = useState<Exercise | null>(null);
  const [sessions, setSessions] = useState<Session[]>(samples);
  const [demoMode, setDemoMode] = useState(true);
  const [dashboard, setDashboard] = useState<DashboardRecord | null>(null);
  const [connectionNotice, setConnectionNotice] = useState('');
  const [autoPlayReportAudio, setAutoPlayReportAudio] = useState(false);
  const [report, setReport] = useState<Session>(samples[0]);
  const [range, setRange] = useState(7);
  const [profile, setProfile] = useState<Profile>(() => savedProfile());
  const [messages, setMessages] = useState<Message[]>([]);
  const [coachTimes, setCoachTimes] = useState(true);
  const [historyExercise, setHistoryExercise] = useState('All exercises');
  const [progressExercise, setProgressExercise] = useState('All exercises');
  const main = useRef<HTMLElement>(null);
  const hasMounted = useRef(false);
  const returnTo = useRef(window.location.pathname === '/auth' ? '/' : window.location.pathname);
  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // The theme still applies for this session when browser storage is unavailable.
    }
  }, [theme]);
  function toggleTheme() {
    setTheme(current => current === 'dark' ? 'light' : 'dark');
  }
  useEffect(() => { document.title = 'FitVision AI · Fitness Workspace'; }, []);
  useEffect(() => {
    let active = true;
    async function restoreSession() {
      try {
        if (!active) return;
        await api.bootstrapCsrf();
        const user = await api.currentUser();
        if (!active) return;
        setCurrentUser(user);
        setProfile(savedProfile(user.email, user.display_name));
        setSessions([]);
        setAccountDataLoading(true);
        setDemoMode(false);
        setAuthError('');
        setAuthStatus('signed-in');
        const destination = pageForPath(returnTo.current);
        if (window.location.pathname === '/auth') {
          window.history.replaceState({}, '', returnTo.current);
        }
        if (destination === 'auth') {
          setPage('dashboard');
          window.history.replaceState({}, '', '/');
        } else {
          setPage(destination);
        }
      } catch (cause) {
        if (!active) return;
        const status = typeof cause === 'object' && cause !== null && 'status' in cause
          ? Number(cause.status)
          : undefined;
        setCurrentUser(null);
        setDemoMode(false);
        if (status === 401) {
          setAuthStatus('signed-out');
          if (window.location.pathname !== '/auth') {
            returnTo.current = window.location.pathname;
            window.history.replaceState({}, '', '/auth');
          }
          setPage('auth');
          return;
        }
        setAuthError(cause instanceof Error ? cause.message : 'Could not connect to FitVision.');
        setAuthStatus('error');
        if (window.location.pathname !== '/auth') {
          returnTo.current = window.location.pathname;
          window.history.replaceState({}, '', '/auth');
        }
        setPage('auth');
      }
    }
    void restoreSession();
    return () => { active = false; };
  }, []);
  useEffect(() => {
    if (authStatus !== 'signed-in') return;
    let active = true;
    setAccountDataLoading(true);
    async function loadAccountData() {
      try {
        const [catalog, analyses, dashboardData] = await Promise.all([
          api.listExercises(),
          api.listAnalyses(100),
          api.getDashboard(Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'),
        ]);
        const supported = new Set(catalog.items.filter(item => item.analysis_available !== false).map(item => item.key));
        const loaded = analyses.items
          .filter(item => item.status === 'completed' && supported.has(item.exercise_key))
          .map(item => sessionFromAnalysis(item))
          .filter((item): item is Session => item !== null);
        if (!active) return;
        setSessions(loaded);
        setDashboard(dashboardData);
        setDemoMode(false);
        setConnectionNotice('');
        if (report.id.startsWith('sample-') && loaded.length) setReport(loaded[0]);
        const parts = window.location.pathname.split('/').filter(Boolean);
        if (parts[0] === 'exercises' && parts[1]) {
          const exercise = exercises.find(item => item.key === decodeURIComponent(parts[1]));
          if (exercise) setSelected(exercise);
        }
        if (parts[0] === 'reports' && parts[1]) {
          const savedReport = loaded.find(item => item.id === decodeURIComponent(parts[1]));
          if (savedReport) setReport(savedReport);
        }
      } catch (cause) {
        if (!active) return;
        setDashboard(null);
        setSessions([]);
        const status = typeof cause === 'object' && cause !== null && 'status' in cause
          ? Number(cause.status)
          : undefined;
        if (status === 401) {
          setCurrentUser(null);
          setAuthStatus('signed-out');
          returnTo.current = window.location.pathname;
          window.history.replaceState({}, '', '/auth');
          setPage('auth');
          return;
        }
        setConnectionNotice(cause instanceof Error ? cause.message : 'Could not load account data.');
      } finally {
        if (active) setAccountDataLoading(false);
      }
    }
    void loadAccountData();
    return () => { active = false; };
  }, [authStatus]);
  useEffect(() => {
    const handlePopState = () => {
      const parts = window.location.pathname.split('/').filter(Boolean);
      if (parts[0] === 'exercises' && parts[1]) {
        const exercise = exercises.find(item => item.key === decodeURIComponent(parts[1]));
        if (exercise) setSelected(exercise);
      }
      if (parts[0] === 'reports' && parts[1]) {
        const session = sessions.find(item => item.id === decodeURIComponent(parts[1]));
        if (session) setReport(session);
      }
      setPage(pageForPath(window.location.pathname));
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, [sessions]);
  useEffect(() => {
    if (page === 'auth' && (authStatus === 'signed-in' || authStatus === 'demo')) {
      window.history.replaceState({ page: 'dashboard' }, '', '/');
      setPage('dashboard');
    }
  }, [authStatus, page]);
  useEffect(() => {
    if (hasMounted.current) main.current?.focus();
    hasMounted.current = true;
  }, [page]);
  useEffect(() => {
    const dismiss = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        if (openNav) { setOpenNav(false); document.getElementById('nav-toggle')?.focus(); }
        if (popup) { setPopup(null); document.getElementById(`${popup}-toggle`)?.focus(); }
      }
    };
    window.addEventListener('keydown', dismiss);
    return () => window.removeEventListener('keydown', dismiss);
  }, [openNav, popup]);
  function go(next: Page, pathOverride?: string) {
    const paths: Record<Page, string> = { dashboard: '/', library: '/exercises', details: `/exercises/${selected.key}`, analysis: '/analysis', progress: '/progress', coach: '/assistant', plan: '/plan', history: '/history', report: `/reports/${report.id}`, settings: '/settings', auth: '/auth' };
    const path = pathOverride ?? paths[next];
    if (window.location.pathname !== path) window.history.pushState({ page: next }, '', path);
    setPage(next); setPopup(null); setOpenNav(false); window.scrollTo(0, 0);
  }
  function handleAuthenticated(user: AuthUser) {
    setCurrentUser(user);
    setProfile(savedProfile(user.email, user.display_name));
    setAuthError('');
    setSessions([]);
    setAccountDataLoading(true);
    setDemoMode(false);
    setAuthStatus('signed-in');
    const destination = pageForPath(returnTo.current);
    const target = destination === 'auth' ? 'dashboard' : destination;
    const targetPath = destination === 'auth' ? '/' : returnTo.current;
    window.history.replaceState({ page: target }, '', targetPath);
    setPage(target);
  }
  function enterDemo() {
    setCurrentUser(null);
    setProfile(savedProfile());
    setAuthError('');
    setDemoMode(true);
    setSessions(samples);
    setDashboard(null);
    setConnectionNotice('');
    setAuthStatus('demo');
    go('dashboard', '/');
  }
  async function signOut() {
    if (authStatus === 'signed-in') {
      try {
        await api.logout();
      } catch (cause) {
        setConnectionNotice(cause instanceof Error ? cause.message : 'Could not sign out. Please try again.');
        return;
      }
    }
    setCurrentUser(null);
    setSessions([]);
    setDashboard(null);
    setDemoMode(false);
    setConnectionNotice('');
    setAuthStatus('signed-out');
    returnTo.current = '/';
    go('auth');
  }
  function start(exercise: Exercise | null = null) { setInitial(exercise); go('analysis'); }
  function viewReport(session: Session) { setReport(session); go('report', `/reports/${encodeURIComponent(session.id)}`); }
  function finish(exercise: Exercise, analysis?: AnalysisRecord, aiReport?: WorkoutReportResponse) {
    if (!analysis) {
      const sample = createSample(exercise, new Date(), Date.now(), 10, 88);
      setAutoPlayReportAudio(false); setDemoMode(true); setSessions(current => [sample, ...current]); viewReport(sample); return;
    }
    const saved = sessionFromAnalysis(analysis, aiReport);
    if (!saved) { setConnectionNotice(`Unknown exercise key: ${analysis.exercise_key}`); return; }
    setAutoPlayReportAudio(true); setDemoMode(false); setConnectionNotice(''); setSessions(current => [saved, ...current.filter(item => item.id !== saved.id)]);
    setReport(saved); go('report', `/reports/${encodeURIComponent(saved.id)}`);
    void api.getDashboard('Africa/Cairo').then(setDashboard).catch(() => setDashboard(null));
  }
  async function finishLive(exercise: Exercise, analysis: AnalysisRecord) {
    try {
      const aiReport = await api.createReport(analysis.analysis_id);
      finish(exercise, analysis, aiReport);
    } catch {
      finish(exercise, analysis);
    }
  }
  async function askAssistant(question: string, history: Message[]) {
    const result = await api.askAssistant(question, history.map(message => ({ role: message.role === 'coach' ? 'assistant' : 'user', text: message.text })));
    return result.answer;
  }
  function saveProfile(next: Profile) {
    const saved = { ...next, email: currentUser?.email ?? next.email };
    setProfile(saved);
    try {
      localStorage.setItem(profileStorageKey(currentUser?.email), JSON.stringify(saved));
      return true;
    } catch {
      // Keep the updated profile available for this session if browser storage is full or disabled.
      return false;
    }
  }
  const initials = profile.name.trim().split(/\s+/).slice(0, 2).map(part => part[0]?.toUpperCase()).join('') || 'A';
  const avatar = (size = 'size-9') => <span className={`${size} relative grid shrink-0 place-items-center overflow-hidden rounded-full border border-[#b183f0]/45 bg-gradient-to-br from-[#7747b1] to-[#402064] text-xs font-bold text-white`}><span aria-hidden="true">{initials}</span>{profile.avatar && <img key={profile.avatar} src={profile.avatar} alt="" className="absolute inset-0 h-full w-full object-cover" onError={e => { e.currentTarget.hidden = true; }} />}</span>;
  if (authStatus === 'checking') return <main className="relative grid min-h-screen place-items-center bg-base px-6 text-center"><ThemeToggle theme={theme} onToggle={toggleTheme} className="absolute top-4 right-4" /><div><Brand /><p className="mt-5 text-muted" role="status">Checking your FitVision session…</p></div></main>;
  if (authStatus === 'signed-out' || authStatus === 'error' || page === 'auth') {
    return <Auth
      onAuthenticated={handleAuthenticated}
      onDemo={enterDemo}
      theme={theme}
      onToggleTheme={toggleTheme}
      startupError={authStatus === 'error' ? authError : undefined}
      onRetry={() => window.location.reload()}
    />;
  }
  if (authStatus === 'signed-in' && accountDataLoading) return <main className="relative grid min-h-screen place-items-center bg-base px-6 text-center"><ThemeToggle theme={theme} onToggle={toggleTheme} className="absolute top-4 right-4" /><div><Brand /><p className="mt-5 text-muted" role="status">Loading your workout history…</p></div></main>;
  const label = navigation.find(item => item[0] === page)?.[1] ?? extra[page];
  return <div className="min-h-screen lg:pl-[240px]">
    <a href="#main-content" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:bg-raised focus:p-3">Skip to content</a>
    {openNav && <button className="fixed inset-0 z-30 bg-black/65 lg:hidden" aria-label="Close navigation" onClick={() => setOpenNav(false)} />}
    <aside id="app-navigation" className={`${openNav ? 'flex' : 'hidden'} fixed inset-y-0 left-0 z-40 w-[240px] flex-col overflow-y-auto border-r border-stroke bg-shell lg:flex`}>
      <button onClick={() => go('dashboard')} className="mx-5 mt-5 mb-8 flex min-h-11 items-center self-start rounded-lg" aria-label="FitVision AI dashboard"><Brand /></button>
      <nav aria-label="Main navigation" className="px-3.5">
        <p className="mb-2 px-3 text-sm font-semibold text-muted">Workspace</p>
        <div className="grid gap-1">{navigation.map(([id, name, icon]) => {
          const active = page === id || (page === 'details' && id === 'library') || (page === 'report' && id === 'history');
          return <button key={id} aria-current={active ? 'page' : undefined} onClick={() => { if (id === 'analysis') start(); else { if (id === 'history') setHistoryExercise('All exercises'); if (id === 'progress') setProgressExercise('All exercises'); go(id); } }} className={`relative flex min-h-11 items-center gap-3 rounded-lg border px-3 text-left text-sm font-medium transition-colors ${active ? 'border-accent/35 bg-raised text-accent before:absolute before:inset-y-2 before:left-0 before:w-[3px] before:rounded-full before:bg-accent' : 'border-transparent text-muted hover:bg-raised hover:text-foreground'}`}><Icon name={icon} size={18} />{name}</button>;
        })}</div>
        <div className="my-5 border-t border-stroke/65" /><button onClick={() => go('plan')} aria-current={page === 'plan' ? 'page' : undefined} className={`flex min-h-11 w-full items-center gap-3 rounded-lg px-3 text-left font-medium ${page === 'plan' ? 'bg-raised text-accent' : 'text-muted hover:bg-raised hover:text-foreground'}`}><Icon name="calendar" size={18} /> Adaptive Plan</button>
      </nav>
      <div className="mt-auto p-4"><div className="rounded-xl border border-stroke bg-card p-3.5"><div className="flex items-center gap-2"><Icon name="sparkle" size={16} className="text-accent" /><span className="font-semibold">{demoMode ? 'FitVision Preview' : 'Your workspace'}</span></div><p className="mt-1 text-sm leading-relaxed text-muted">{demoMode ? 'Explore with sample data' : 'Your workout history stays on your account'}</p></div></div>
    </aside>
    <header className="relative z-20 flex h-[70px] items-center justify-between gap-3 border-b border-stroke bg-shell px-4 sm:px-7 lg:px-8">
      <div className="flex min-w-0 items-center gap-2.5 sm:gap-3"><Button id="nav-toggle" aria-label="Toggle navigation" aria-expanded={openNav} aria-controls="app-navigation" variant="ghost" className="!px-3 lg:hidden" onClick={() => setOpenNav(!openNav)} icon="menu" /><span className="hidden text-muted sm:inline">Workspace</span><span className="hidden text-muted sm:inline">/</span><span className="truncate font-semibold">{label}</span></div>
      <div className="flex shrink-0 items-center gap-1.5 sm:gap-3.5"><span className="hidden items-center gap-2 text-muted xl:flex"><Icon name="calendar" size={16} />{new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' })}</span><ThemeToggle theme={theme} onToggle={toggleTheme} /><button id="notifications-toggle" aria-label="Notifications" aria-expanded={popup === 'notifications'} onClick={() => { setPopup(popup === 'notifications' ? null : 'notifications'); setUnread(false); }} className="relative grid size-11 place-items-center rounded-xl border border-stroke bg-card text-foreground hover:bg-raised"><Icon name="bell" size={19} />{unread && <span className="absolute top-[9px] right-[10px] size-2 rounded-full bg-accent ring-2 ring-card" />}</button>
      <button id="profile-toggle" aria-label="Profile menu" aria-expanded={popup === 'profile'} onClick={() => setPopup(popup === 'profile' ? null : 'profile')} className="flex min-h-11 items-center gap-2 rounded-xl px-1.5 text-left hover:bg-raised">{avatar()}<span className="hidden max-w-35 truncate md:block">{profile.name}</span><Icon name="down" size={15} className="text-muted" /></button></div>
      {popup && <div className={`${panel} absolute top-[61px] right-4 z-30 w-[min(290px,calc(100vw-32px))] p-4 shadow-2xl sm:right-8`}>{popup === 'notifications' ? <><h2 className="font-semibold">Notifications</h2><p className="mt-2 text-muted">You’re all caught up. This preview does not send notifications.</p></> : <div className="grid gap-1"><p className="px-3 py-2 text-sm text-muted">{currentUser?.email ?? 'Demo account'}</p><Button variant="ghost" icon="user" onClick={() => go('settings')}>Profile & settings</Button><Button variant="ghost" icon="logout" onClick={() => void signOut()}>{authStatus === 'demo' ? 'Exit demo' : 'Sign out'}</Button></div>}</div>}
    </header>
    <main id="main-content" ref={main} tabIndex={-1} className="mx-auto max-w-[1536px] px-4 pt-6 pb-10 outline-none sm:px-7 lg:px-8">
      {connectionNotice && <div role="status" className="mx-auto mt-4 max-w-[1536px] px-4 sm:px-7 lg:px-8"><div className="rounded-xl border border-warning/30 bg-warning/5 p-3 text-sm text-muted">{demoMode ? 'Demo mode is showing sample data.' : 'Your account is signed in, but some account data could not be loaded.'} {connectionNotice}</div></div>}
      {page === 'dashboard' && <Dashboard name={profile.name} sessions={sessions} range={range} setRange={setRange} start={() => start()} coach={() => go('coach')} history={() => { setHistoryExercise('All exercises'); go('history'); }} open={viewReport} dashboard={dashboard} demo={demoMode} />}
      {page === 'library' && <Library open={exercise => { setSelected(exercise); go('details', `/exercises/${encodeURIComponent(exercise.key)}`); }} />}
      {page === 'details' && <Details exercise={selected} back={() => go('library')} start={() => start(selected)} />}
      {page === 'analysis' && <Analysis key={initial?.name ?? 'new'} initial={initial} complete={finish} liveComplete={finishLive} />}
      {page === 'report' && <Report key={report.id} session={report} demo={demoMode || report.id.startsWith('sample-')} autoPlayAudio={autoPlayReportAudio} audioConsumed={() => setAutoPlayReportAudio(false)} history={() => { setHistoryExercise(report.exercise.name); go('history'); }} progress={() => { setProgressExercise(report.exercise.name); go('progress'); }} />}
      {page === 'history' && <History sessions={sessions} initial={historyExercise} open={viewReport} demo={demoMode} />}
      {page === 'progress' && <Progress sessions={sessions} initial={progressExercise} open={viewReport} demo={demoMode} />}
      {page === 'coach' && <Coach sessions={sessions} messages={messages} setMessages={setMessages} times={coachTimes} setTimes={setCoachTimes} onAsk={demoMode ? undefined : askAssistant} demo={demoMode} />}
      {page === 'plan' && <Plan />}
      {page === 'settings' && <Settings profile={profile} save={saveProfile} logout={() => void signOut()} avatar={avatar('size-16')} demo={demoMode} />}
    </main>
  </div>;
}

