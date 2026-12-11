import { useEffect, useRef, useState, type FormEvent } from 'react';
import { createSample, exercises, samples, type Exercise, type Session } from './data';
import { Badge, Brand, Button, field, Icon, Orb, panel } from './ui';
import { Dashboard, Details, History, Library, Progress, Report } from './pages';
import { Analysis, Coach, Plan, Settings, type Message, type Profile } from './workflows';
import { api, type AnalysisRecord, type DashboardRecord, type WorkoutReportResponse } from './api/client.ts';

type Page = 'dashboard' | 'library' | 'details' | 'analysis' | 'progress' | 'coach' | 'plan' | 'history' | 'report' | 'settings' | 'auth';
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

function Auth({ enter }: { enter: () => void }) {
  const [mode, setMode] = useState<'login' | 'signup' | 'reset'>('login');
  const [notice, setNotice] = useState('');
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (mode === 'reset') setNotice('Password reset is not connected yet. No email was sent.');
    else setNotice('Real sign-in is waiting for the backend authentication API. Use “Explore demo” to preview the interface.');
  }
  return <main className="grid min-h-screen lg:grid-cols-[1.05fr_1fr]"><div className="relative hidden min-h-full overflow-hidden border-r border-stroke bg-[#160d26] lg:flex lg:flex-col lg:justify-between lg:p-12">
    <img src="/fitvision-hero.png" alt="" className="absolute inset-0 h-full w-full object-cover object-[63%_center]" onError={e => { e.currentTarget.hidden = true; }} /><div className="absolute inset-0 bg-gradient-to-t from-base via-base/30 to-base/60" /><div className="relative"><Brand /></div><div className="relative max-w-lg"><Badge><Icon name="sparkle" size={13} /> THE INTELLIGENT WAY TO TRAIN</Badge><h2 className="mt-5 font-display text-6xl leading-[.98] font-bold">Better form.<br /><span className="text-accent">Stronger you.</span></h2><p className="mt-5 text-base text-muted">Review your technique, understand your progress, and know what to work on next.</p></div>
  </div><div className="flex items-center justify-center px-6 py-12"><div className="w-full max-w-md"><div className="mb-8 lg:hidden"><Brand /></div><Badge>INTERACTIVE PREVIEW</Badge><h1 className="mt-4 font-display text-4xl font-semibold">{mode === 'login' ? 'Welcome back' : mode === 'signup' ? 'Create your account' : 'Forgot your password?'}</h1><p className="mt-2 mb-6 text-muted">This prototype does not create accounts or save credentials. Use example details to explore.</p>
  <form onSubmit={submit} className="space-y-4" key={mode}>{mode === 'signup' && <label className="grid gap-2">Full name<input className={field} autoComplete="name" placeholder="Alex Morgan" required /></label>}<label className="grid gap-2">Email address<input type="email" className={field} placeholder="alex@example.com" required /></label>{mode !== 'reset' && <label className="grid gap-2">Password<input type="password" className={field} placeholder="At least 8 characters" required minLength={8} /></label>}{mode === 'login' && <div className="flex flex-wrap items-center justify-between gap-2"><label className="flex min-h-11 items-center gap-2"><input type="checkbox" className="accent-violet-500" /> Remember me</label><Button variant="ghost" onClick={() => { setNotice(''); setMode('reset'); }}>Forgot password?</Button></div>}<Button variant="primary" className="w-full" type="submit">{mode === 'reset' ? 'Preview password reset' : mode === 'signup' ? 'Preview sign up' : 'Preview sign in'}</Button></form>
  {notice && <p role="status" className={`${panel} mt-4 p-3 text-accent`}>{notice}</p>}{mode !== 'reset' && <Button className="mt-3 w-full" onClick={() => setNotice('Google sign-in is not connected in this prototype.')}><span className="font-bold">G</span> Continue with Google</Button>}<div className="mt-5 flex flex-wrap items-center justify-between text-muted"><Button variant="ghost" onClick={() => { setNotice(''); setMode(mode === 'login' ? 'signup' : 'login'); }}>{mode === 'login' ? 'Create an account' : 'Back to sign in'}</Button><Button variant="ghost" onClick={enter}>Explore demo <Icon name="right" size={16} /></Button></div></div></div></main>;
}

export default function App() {
  const [page, setPage] = useState<Page>(() => pageForPath(window.location.pathname));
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
  const [profile, setProfile] = useState<Profile>({ name: 'Alex Morgan', email: 'alex@example.com', goal: 'Improve exercise form', reminders: true, summaries: true, avatar: '' });
  const [messages, setMessages] = useState<Message[]>([]);
  const [coachTimes, setCoachTimes] = useState(true);
  const [historyExercise, setHistoryExercise] = useState('All exercises');
  const [progressExercise, setProgressExercise] = useState('All exercises');
  const main = useRef<HTMLElement>(null);
  const hasMounted = useRef(false);
  useEffect(() => { document.title = 'FitVision AI · Fitness Workspace'; }, []);
  useEffect(() => {
    let active = true;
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
        setDemoMode(true);
        setDashboard(null);
        setConnectionNotice(cause instanceof Error ? cause.message : 'Backend is unavailable.');
      }
    }
    void loadAccountData();
    return () => { active = false; };
  }, []);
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
  async function askAssistant(question: string) {
    const result = await api.askAssistant(question);
    return result.answer;
  }
  const initials = profile.name.trim().split(/\s+/).slice(0, 2).map(part => part[0]?.toUpperCase()).join('') || 'A';
  const avatar = (size = 'size-9') => <span className={`${size} relative grid shrink-0 place-items-center overflow-hidden rounded-full border border-[#b183f0]/45 bg-gradient-to-br from-[#7747b1] to-[#402064] text-xs font-bold text-white`}><span aria-hidden="true">{initials}</span>{profile.avatar && <img key={profile.avatar} src={profile.avatar} alt="" className="absolute inset-0 h-full w-full object-cover" onError={e => { e.currentTarget.hidden = true; }} />}</span>;
  if (page === 'auth') return <Auth enter={() => go('dashboard')} />;
  const label = navigation.find(item => item[0] === page)?.[1] ?? extra[page];
  return <div className="min-h-screen lg:pl-[240px]">
    <a href="#main-content" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:bg-raised focus:p-3">Skip to content</a>
    {openNav && <button className="fixed inset-0 z-30 bg-black/65 lg:hidden" aria-label="Close navigation" onClick={() => setOpenNav(false)} />}
    <aside id="app-navigation" className={`${openNav ? 'flex' : 'hidden'} fixed inset-y-0 left-0 z-40 w-[240px] flex-col overflow-y-auto border-r border-[#252033] bg-[#100d19] lg:flex`}>
      <button onClick={() => go('dashboard')} className="mx-5 mt-5 mb-8 flex min-h-11 items-center self-start rounded-lg" aria-label="FitVision AI dashboard"><Brand /></button>
      <nav aria-label="Main navigation" className="px-3.5">
        <p className="mb-2 px-3 text-sm font-semibold text-muted">Workspace</p>
        <div className="grid gap-1">{navigation.map(([id, name, icon]) => {
          const active = page === id || (page === 'details' && id === 'library') || (page === 'report' && id === 'history');
          return <button key={id} aria-current={active ? 'page' : undefined} onClick={() => { if (id === 'analysis') start(); else { if (id === 'history') setHistoryExercise('All exercises'); if (id === 'progress') setProgressExercise('All exercises'); go(id); } }} className={`relative flex min-h-11 items-center gap-3 rounded-lg border px-3 text-left text-sm font-medium transition-colors ${active ? 'border-[#593780] bg-gradient-to-r from-[#35204d] to-[#271936] text-[#e4cdff] shadow-[0_0_18px_#8235de16] before:absolute before:inset-y-2 before:left-0 before:w-[3px] before:rounded-full before:bg-[#ba80ff]' : 'border-transparent text-muted hover:bg-raised hover:text-white'}`}><Icon name={icon} size={18} />{name}</button>;
        })}</div>
        <div className="my-5 border-t border-stroke/65" /><button onClick={() => go('plan')} aria-current={page === 'plan' ? 'page' : undefined} className={`flex min-h-11 w-full items-center gap-3 rounded-lg px-3 text-left font-medium ${page === 'plan' ? 'bg-raised text-accent' : 'text-muted hover:bg-raised hover:text-white'}`}><Icon name="calendar" size={18} /> Adaptive Plan</button>
      </nav>
      <div className="mt-auto p-4"><div className="rounded-xl border border-[#36264b] bg-gradient-to-br from-[#211632] to-[#171023] p-3.5"><div className="flex items-center gap-2"><Icon name="sparkle" size={16} className="text-accent" /><span className="font-semibold text-[#e5d3ff]">FitVision Preview</span></div><p className="mt-1 text-sm leading-relaxed text-muted">Explore with sample data</p></div></div>
    </aside>
    <header className="relative z-20 flex h-[70px] items-center justify-between gap-3 border-b border-[#252033] bg-[#0e0b16] px-4 sm:px-7 lg:px-8">
      <div className="flex min-w-0 items-center gap-2.5 sm:gap-3"><Button id="nav-toggle" aria-label="Toggle navigation" aria-expanded={openNav} aria-controls="app-navigation" variant="ghost" className="!px-3 lg:hidden" onClick={() => setOpenNav(!openNav)} icon="menu" /><span className="hidden text-muted sm:inline">Workspace</span><span className="hidden text-[#77638d] sm:inline">/</span><span className="truncate font-semibold">{label}</span></div>
      <div className="flex shrink-0 items-center gap-1.5 sm:gap-3.5"><span className="hidden items-center gap-2 text-muted xl:flex"><Icon name="calendar" size={16} />{new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' })}</span><button id="notifications-toggle" aria-label="Notifications" aria-expanded={popup === 'notifications'} onClick={() => { setPopup(popup === 'notifications' ? null : 'notifications'); setUnread(false); }} className="relative grid size-11 place-items-center rounded-xl border border-stroke bg-[#171120] text-[#d8c7ec] hover:bg-raised"><Icon name="bell" size={19} />{unread && <span className="absolute top-[9px] right-[10px] size-2 rounded-full bg-[#ad69fd] ring-2 ring-[#171120]" />}</button>
      <button id="profile-toggle" aria-label="Profile menu" aria-expanded={popup === 'profile'} onClick={() => setPopup(popup === 'profile' ? null : 'profile')} className="flex min-h-11 items-center gap-2 rounded-xl px-1.5 text-left hover:bg-raised">{avatar()}<span className="hidden max-w-35 truncate md:block">{profile.name}</span><Icon name="down" size={15} className="text-muted" /></button></div>
      {popup && <div className={`${panel} absolute top-[61px] right-4 z-30 w-[min(290px,calc(100vw-32px))] p-4 shadow-2xl sm:right-8`}>{popup === 'notifications' ? <><h2 className="font-semibold">Notifications</h2><p className="mt-2 text-muted">You’re all caught up. This preview does not send notifications.</p></> : <div className="grid gap-1"><Button variant="ghost" icon="user" onClick={() => go('settings')}>Profile & settings</Button><Button variant="ghost" icon="logout" onClick={() => go('auth')}>Open sign-in preview</Button></div>}</div>}
    </header>
    <main id="main-content" ref={main} tabIndex={-1} className="mx-auto max-w-[1536px] px-4 pt-6 pb-10 outline-none sm:px-7 lg:px-8">
      {connectionNotice && <div role="status" className="mx-auto mt-4 max-w-[1536px] px-4 sm:px-7 lg:px-8"><div className="rounded-xl border border-warning/30 bg-warning/5 p-3 text-sm text-muted">Live account data isn’t available, so preview data is shown. {connectionNotice} The backend login dependency must be connected before protected API calls can succeed.</div></div>}
      {page === 'dashboard' && <Dashboard name={profile.name} sessions={sessions} range={range} setRange={setRange} start={() => start()} coach={() => go('coach')} history={() => { setHistoryExercise('All exercises'); go('history'); }} open={viewReport} dashboard={dashboard} demo={demoMode} />}
      {page === 'library' && <Library open={exercise => { setSelected(exercise); go('details', `/exercises/${encodeURIComponent(exercise.key)}`); }} />}
      {page === 'details' && <Details exercise={selected} back={() => go('library')} start={() => start(selected)} />}
      {page === 'analysis' && <Analysis key={initial?.name ?? 'new'} initial={initial} complete={finish} liveComplete={finishLive} />}
      {page === 'report' && <Report key={report.id} session={report} demo={demoMode || report.id.startsWith('sample-')} autoPlayAudio={autoPlayReportAudio} audioConsumed={() => setAutoPlayReportAudio(false)} history={() => { setHistoryExercise(report.exercise.name); go('history'); }} progress={() => { setProgressExercise(report.exercise.name); go('progress'); }} />}
      {page === 'history' && <History sessions={sessions} initial={historyExercise} open={viewReport} demo={demoMode} />}
      {page === 'progress' && <Progress sessions={sessions} initial={progressExercise} open={viewReport} demo={demoMode} />}
      {page === 'coach' && <Coach sessions={sessions} messages={messages} setMessages={setMessages} times={coachTimes} setTimes={setCoachTimes} onAsk={demoMode ? undefined : askAssistant} demo={demoMode} />}
      {page === 'plan' && <Plan />}
      {page === 'settings' && <Settings profile={profile} save={setProfile} logout={() => go('auth')} avatar={avatar('size-16')} />}
    </main>
  </div>;
}
