import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { daysAgo, exercises, formatScore, mean, mistakes, type Exercise, type Session } from './data';
import { api, type DashboardRecord, type WorkoutReportResponse } from './api/client.ts';
import { ActivityChart, Badge, Button, Empty, ExerciseArt, field, Icon, Orb, PageTitle, panel, SessionsTable } from './ui';

function Stat({ icon, label, value, detail }: { icon: string; label: string; value: string | number; detail: string }) {
  return <div className={`${panel} flex min-w-0 flex-col gap-3 bg-card p-4 lg:p-5`}>
    <div className="flex min-w-0 items-center gap-2.5"><span className="grid size-9 shrink-0 place-items-center rounded-[9px] border border-accent/30 bg-raised text-accent"><Icon name={icon} size={18} /></span><p className="leading-tight text-muted">{label}</p></div>
    <div><p className="font-display text-[30px] leading-none font-semibold tracking-[-.03em]">{value}</p><p className="mt-2 leading-tight text-muted">{detail}</p></div>
  </div>;
}
function Overview({ sessions, dashboard }: { sessions: Session[]; dashboard?: DashboardRecord | null }) {
  const recent = sessions.filter(session => session.date >= daysAgo(7) && session.date.toDateString() !== daysAgo(7).toDateString());
  const activeDays = new Set(recent.map(session => session.date.toDateString())).size;
  return <div className="grid grid-cols-2 gap-3 sm:gap-4 xl:grid-cols-4">
    <Stat icon="dumbbell" label="Total workouts" value={dashboard?.total_workouts ?? sessions.length} detail="Completed sessions" />
    <Stat icon="repeat" label="Total repetitions" value={dashboard?.total_repetitions ?? sessions.reduce((count, s) => count + (s.totalReps ?? s.scores.length), 0)} detail="Across completed sessions" />
    <Stat icon="target" label="Avg. performance" value={`${Math.round(dashboard?.exercises.length ? mean(dashboard.exercises.map(row => row.average_score ?? 0)) : mean(sessions.map(s => s.overallScore ?? mean(s.scores))))}/100`} detail="Average form score" />
    <Stat icon="bars" label="Weekly activity" value={`${dashboard ? dashboard.weekly_activity.filter(day => day.workouts > 0).length : activeDays} / 7`} detail="Active days this week" />
  </div>;
}
function CoachCard({ coach }: { coach: () => void }) {
  return <section className={`${panel} relative isolate flex flex-col overflow-hidden border-stroke bg-gradient-to-br from-raised to-card p-5 sm:p-6`}>
    <div className="flex items-start justify-between gap-2"><div className="flex items-start gap-2.5"><Icon name="sparkle" size={19} className="mt-1 text-accent" /><div><h2 className="font-display text-[22px] leading-none font-semibold">AI Coach</h2><p className="mt-1.5 text-sm text-muted">Your personal training assistant</p></div></div><Badge tone="green"><span className="size-1.5 rounded-full bg-lime" /> Active</Badge></div>
    <Orb className="mx-auto -my-1 h-[122px] w-full max-w-[260px]" />
    <p className="mx-auto mb-3 max-w-[300px] text-center text-sm leading-relaxed text-muted">Get feedback on your form, discover insights, and make every rep count.</p>
    <Button className="mt-auto w-full border-accent/40 bg-raised" onClick={coach} icon="sparkle">Chat with AI Coach <Icon name="right" size={16} className="ml-auto" /></Button>
  </section>;
}
function Trend({ sessions }: { sessions: Session[] }) {
  const id = useId();
  const [active, setActive] = useState<number | null>(null);
  const recent = sessions.slice(0, 8).reverse();
  const points = recent.map((session, i) => [recent.length === 1 ? 160 : 16 + i * 288 / (recent.length - 1), 94 - (session.overallScore ?? mean(session.scores)) * .78]);
  const selected = active === null ? undefined : recent[active];
  return <section className={`${panel} min-w-0 p-5 sm:p-6`}><h2 className="font-display text-[22px] font-semibold">Performance trend</h2><p className="text-muted">Form scores from your latest sessions</p>{points.length ? <><svg role="img" aria-label="Line chart for recent performance scores" viewBox="0 0 320 104" className="mt-4 h-[125px] w-full overflow-visible"><defs><linearGradient id={id} x2="0" y2="1"><stop stopColor="#a85ef9" stopOpacity=".36" /><stop offset="1" stopColor="#a85ef9" stopOpacity="0" /></linearGradient></defs>{[16,36,56,76,96].map(y => <line key={y} x1="0" x2="320" y1={y} y2={y} stroke="var(--color-stroke)" />)}<polygon points={`${points[0][0]},96 ${points.map(point => point.join(',')).join(' ')} ${points.at(-1)![0]},96`} fill={`url(#${id})`} /><polyline points={points.map(point => point.join(',')).join(' ')} fill="none" stroke="var(--color-accent)" strokeWidth="2.5" strokeLinejoin="round" />{points.map(([x,y],i) => <circle key={i} cx={x} cy={y} r={i === active ? 5 : 3.5} fill="var(--color-accent)" stroke="var(--color-card)" />)}</svg><div className="flex flex-wrap gap-2" aria-label="Inspect individual scores">{recent.map((session, i) => { const score = session.overallScore ?? mean(session.scores); const displayScore = Math.round(score); return <button className={`min-h-11 whitespace-nowrap rounded-lg px-2 text-sm ${i === active ? 'bg-raised text-foreground' : 'text-muted hover:bg-raised'}`} type="button" key={session.id} aria-pressed={i === active} aria-label={`${session.exercise.name}, session ${i + 1}, ${displayScore} out of 100`} onClick={() => setActive(i)}>{displayScore}</button>; })}</div><p className="mt-1 min-h-5 text-sm text-accent" aria-live="polite">{selected ? `${selected.exercise.name} · ${selected.date.toLocaleDateString()} · ${Math.round(selected.overallScore ?? mean(selected.scores))}/100` : 'Oldest to newest · select a score to inspect'}</p></> : <p className="mt-5 text-muted">No scores in this range.</p>}</section>;
}
function Comparison({ sessions }: { sessions: Session[] }) {
  const rows = exercises.map(exercise => ({ exercise, sessions: sessions.filter(session => session.exercise.key === exercise.key) })).filter(row => row.sessions.length);
  return <section className={`${panel} p-5 sm:p-6`}><h2 className="font-display text-[22px] font-semibold">Exercise comparison</h2><p className="mb-4 text-muted">Average score by exercise</p><div className="space-y-3">{rows.length ? rows.map(({exercise, sessions: group}) => { const score = mean(group.map(session => session.overallScore ?? mean(session.scores))); return <div key={exercise.name} className="grid grid-cols-[88px_1fr_30px] items-center gap-2"><span>{exercise.name}</span><div className="h-1.5 rounded-full bg-raised"><div className="h-full rounded-full bg-gradient-to-r from-[#7132c4] to-[#c481ff]" style={{ width: `${score}%` }} /></div><span className="text-right text-accent">{score}</span></div>; }) : <p className="text-muted">No exercises in this range.</p>}</div></section>;
}
function Mistakes({ sessions }: { sessions: Session[] }) {
  const rows = mistakes(sessions).slice(0, 3);
  return <section className={`${panel} p-5 sm:p-6`}><h2 className="font-display text-[22px] font-semibold">Frequently detected mistakes</h2><p className="mb-4 text-muted">Patterns in the sample evaluations</p>{rows.length ? rows.map(({exercise, count}) => <div key={exercise.name} className="flex items-center gap-3 border-t border-stroke py-3"><Icon name="warning" size={17} className="text-warning" /><div><p className="font-medium">{exercise.mistake}</p><p className="text-muted">{exercise.name}</p></div><span className="ml-auto whitespace-nowrap text-warning">{count} reps</span></div>) : <p className="text-muted">No mistakes flagged in this range.</p>}</section>;
}
export function Dashboard({ name, sessions, range, setRange, start, coach, history, open, dashboard, demo }: { name: string; sessions: Session[]; range: number; setRange: (range: number) => void; start: () => void; coach: () => void; history: () => void; open: (session: Session) => void; dashboard?: DashboardRecord | null; demo?: boolean }) {
  return <>
    <section className="relative isolate mb-6 flex min-h-[225px] items-center overflow-hidden rounded-2xl border border-stroke bg-[radial-gradient(ellipse_at_right,#410f66,#140b22_60%)]">
      <img src="/fitvision-hero.png" alt="" onError={event => { event.currentTarget.hidden = true; }} className="absolute inset-y-0 right-0 h-full w-full object-cover object-[61%_20%] sm:object-[center_16%]" />
      <div className="absolute inset-0 bg-gradient-to-r from-[#11091f] via-[#11091f]/75 to-[#150822]/8 sm:via-[#11091f]/35" />
      <div className="relative z-10 max-w-[620px] p-5 text-white sm:px-8 sm:py-6"><Badge className="text-[#e9ddfa]"><Icon name="sparkle" size={13} /> YOUR AI FITNESS WORKSPACE</Badge>
        <h1 className="mt-2.5 font-display text-[35px] leading-[1.09] font-semibold tracking-[-.035em] sm:text-[46px]">Welcome back, <span className="text-[#d19bff]">{name.trim().split(/\s+/)[0] || 'Alex'}.</span></h1>
        <p className="mt-2 max-w-[370px] text-sm leading-relaxed text-[#ded2ec]">Better form. Stronger reps. Let’s make today count.</p>
        <p className="mt-2 text-sm text-white/75 xl:hidden">{new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' })}</p>
        <Button variant="primary" icon="scan" className="mt-4" onClick={start}>Analyze workout <Icon name="right" size={17} /></Button>
      </div>
    </section>
    <div className="mb-3 flex flex-wrap items-center justify-between gap-2"><h2 className="font-display text-[23px] font-semibold tracking-[-.015em]">Fitness overview</h2><Badge>{demo ? 'Sample data' : 'Your data'}</Badge></div>
    <Overview sessions={sessions} dashboard={dashboard} />
    <div className="my-5 grid gap-4 lg:grid-cols-[minmax(0,1.67fr)_minmax(0,1fr)]"><ActivityChart sessions={sessions} range={range} setRange={setRange} /><CoachCard coach={coach} /></div>
    <section className={`${panel} mb-5 min-w-0 p-4 sm:p-5`}><div className="mb-3 flex flex-wrap items-center justify-between gap-2"><div><h2 className="font-display text-[22px] font-semibold">Recent activity</h2><p className="text-muted">Your latest completed workout sessions</p></div><Button variant="ghost" onClick={history}>View history <Icon name="right" size={16} /></Button></div><SessionsTable sessions={sessions.slice(0, 4)} open={open} /></section>
    <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3"><Trend sessions={sessions} /><Comparison sessions={sessions} /><Mistakes sessions={sessions} /></div>
  </>;
}

export function Library({ open }: { open: (exercise: Exercise) => void }) {
  const [search, setSearch] = useState('');
  const [category, setCategory] = useState('All exercises');
  const all = exercises.filter(exercise => (category === 'All exercises' || category === exercise.category) && `${exercise.name} ${exercise.muscles}`.toLowerCase().includes(search.trim().toLowerCase()));
  return <><PageTitle title="Exercise library" description="Explore seven supported movements and learn how to record each one." /><div className="mb-5 flex flex-wrap justify-between gap-3"><div className="flex flex-wrap gap-2" aria-label="Exercise categories">{['All exercises', 'Upper body', 'Lower body', 'Core'].map(value => <Button key={value} variant={category === value ? 'primary' : 'secondary'} aria-pressed={category === value} onClick={() => setCategory(value)}>{value}</Button>)}</div><label className="relative w-full sm:w-64"><Icon name="search" size={17} className="absolute top-3.5 left-3 text-muted" /><input className={`${field} pl-9`} aria-label="Search exercises" placeholder="Search exercises…" value={search} onChange={e => setSearch(e.target.value)} /></label></div>
  {all.length ? <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">{all.map(exercise => <article key={exercise.name} className={`${panel} flex flex-col overflow-hidden`}><div className="h-36 border-b border-stroke bg-raised"><ExerciseArt index={exercises.indexOf(exercise)} /></div><div className="flex flex-1 flex-col items-start p-5"><Badge>{exercise.category}</Badge><h2 className="mt-2 font-display text-2xl font-semibold">{exercise.name}</h2><p className="mt-1 mb-3 text-muted">{exercise.description}</p><p className="mb-4 text-accent">{exercise.muscles}</p><Button variant="ghost" className="mt-auto !px-0" onClick={() => open(exercise)}>View details <Icon name="right" size={16} /></Button></div></article>)}</div> : <Empty title="No exercises found" text="Try another search term or category." />}</>;
}
export function Tutorial({ exercise }: { exercise: Exercise }) {
  const [show, setShow] = useState(false);
  const clips = ['dL9ZzqtQI5c', 'ykJmrZ5v0Oo', '3VcKaXpzqRo', 'qEwKCR5JCog', 'o1yPuXatVRs', 'hkDgozYBKpw', 'IODxDxX7oi4'];
  const clip = clips[exercises.indexOf(exercise)];
  return <div className="rounded-xl border border-stroke bg-raised p-4"><div className="flex items-center gap-2 font-semibold text-accent"><Icon name="play" size={17} /> Instructional video</div><p className="mt-2 mb-3 text-muted">Watch a form demonstration for {exercise.name} before recording.</p><div className="flex flex-wrap gap-2"><Button icon={show ? 'close' : 'play'} aria-expanded={show} onClick={() => setShow(!show)}>{show ? 'Hide video' : 'Load matching video'}</Button><a className="inline-flex min-h-11 items-center gap-2 rounded-lg px-3 font-semibold text-accent hover:bg-raised" href={`https://www.youtube.com/results?search_query=${encodeURIComponent(exercise.video)}`} target="_blank" rel="noreferrer">More tutorials <Icon name="external" size={15} /></a></div>{show && <iframe className="mt-3 aspect-video w-full rounded-lg border border-stroke bg-base" title={`${exercise.name} instructional video`} src={`https://www.youtube-nocookie.com/embed/${clip}`} allow="encrypted-media; picture-in-picture" allowFullScreen />}</div>;
}export function Details({ exercise, back, start }: { exercise: Exercise; back: () => void; start: () => void }) {
  return <><Button variant="ghost" icon="left" className="mb-3 !px-0" onClick={back}>Exercise library</Button><PageTitle title={exercise.name} description={exercise.description}><Button variant="primary" icon="scan" onClick={start}>Start analysis</Button></PageTitle><div className="grid gap-5 lg:grid-cols-[1fr_1.15fr]"><div className={`${panel} overflow-hidden`}><div className="h-64 bg-raised"><ExerciseArt index={exercises.indexOf(exercise)} /></div><div className="p-5"><Badge>{exercise.category}</Badge><h2 className="mt-3 font-display text-xl font-semibold">Target muscles</h2><p className="mt-1 text-muted">{exercise.muscles}</p></div></div><div className={`${panel} grid content-start gap-5 p-5 sm:p-6`}><div><h2 className="font-display text-2xl font-semibold">How to perform it</h2><ol className="mt-3 space-y-3">{exercise.steps.map((step, i) => <li key={step} className="flex items-center gap-3 text-muted"><span className="grid size-8 shrink-0 place-items-center rounded-lg bg-raised font-bold text-accent">{i+1}</span>{step}</li>)}</ol></div><div className="border-t border-stroke pt-4"><h2 className="font-display text-xl font-semibold">Common mistake: {exercise.mistake.toLowerCase()}</h2><p className="mt-1 text-muted">{exercise.correction}</p></div><Tutorial exercise={exercise} /></div></div></>;
}
export function History({ sessions, initial, open, demo = false }: { sessions: Session[]; initial: string; open: (session: Session) => void; demo?: boolean }) {
  const [exercise, setExercise] = useState(initial);
  const [query, setQuery] = useState('');
  const [date, setDate] = useState(0);
  const [performance, setPerformance] = useState('all');
  const cutoff = daysAgo(date - 1); cutoff.setHours(0,0,0,0);
  const shown = sessions.filter(session => { const score = session.overallScore ?? mean(session.scores); return (exercise === 'All exercises' || session.exercise.name === exercise) && session.exercise.name.toLowerCase().includes(query.trim().toLowerCase()) && (!date || session.date >= cutoff) && (performance === 'all' || (performance === 'strong' ? score >= 85 : score < 85)); });
  return <><PageTitle title="Workout history" description={demo ? 'Browse example sessions and their sample reports.' : 'Browse your saved analyses and open their reports.'} /><section className={`${panel} min-w-0 p-4 sm:p-6`}><div className="mb-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-4"><label className="grid gap-2">Search<input className={field} value={query} onChange={e => setQuery(e.target.value)} placeholder="Search by exercise…" /></label><ExerciseFilter value={exercise} change={setExercise} /><label className="grid gap-2">Date<select className={field} value={date} onChange={e => setDate(Number(e.target.value))}><option value={0}>Any date</option><option value={7}>Last 7 days</option><option value={28}>Last 28 days</option></select></label><label className="grid gap-2">Performance<select className={field} value={performance} onChange={e => setPerformance(e.target.value)}><option value="all">All scores</option><option value="strong">85 and above</option><option value="improve">Below 85</option></select></label></div><p className="mb-3 text-muted" aria-live="polite">{shown.length} {shown.length === 1 ? 'session' : 'sessions'}</p><SessionsTable sessions={shown} open={open} /></section></>;
}
function ExerciseFilter({ value, change }: { value: string; change: (name: string) => void }) {
  return <label className="grid gap-2">Exercise<select className={field} value={value} onChange={e => change(e.target.value)}><option>All exercises</option>{exercises.map(exercise => <option key={exercise.name}>{exercise.name}</option>)}</select></label>;
}
export function Progress({ sessions, initial, open, demo = false }: { sessions: Session[]; initial: string; open: (session: Session) => void; demo?: boolean }) {
  const [exercise, setExercise] = useState(initial);
  const [range, setRange] = useState(28);
  const cutoff = daysAgo(range - 1); cutoff.setHours(0,0,0,0);
  const shown = sessions.filter(session => (exercise === 'All exercises' || session.exercise.name === exercise) && session.date >= cutoff);
  const delta = shown.length > 1 ? (shown[0].totalReps ?? shown[0].scores.length) - (shown.at(-1)!.totalReps ?? shown.at(-1)!.scores.length) : null;
  return <><PageTitle title="My progress" description={demo ? 'Explore trends based on example sessions.' : 'Explore trends from your saved analyses.'}><Badge>{demo ? 'Sample data' : 'Your data'}</Badge></PageTitle><div className="mb-5 flex flex-wrap items-end gap-3"><div className="min-w-42"><ExerciseFilter value={exercise} change={setExercise} /></div><p className="min-h-11 content-center text-muted">{shown.length} sessions · Last {range} days</p></div><Overview sessions={shown} /><div className="my-5 grid gap-4 xl:grid-cols-2"><ActivityChart sessions={shown} range={range} setRange={setRange} /><Trend key={`${exercise}-${range}`} sessions={shown} /><Comparison sessions={shown} /><Mistakes sessions={shown} /></div><section className={`${panel} p-5`}><h2 className="font-display text-2xl font-semibold">Session comparison</h2><p className="mt-1 mb-4 text-muted">{delta === null ? 'At least two sessions are needed to compare repetition counts.' : `${delta > 0 ? '+' : ''}${delta} reps from the oldest to the newest session in this selection.`}</p><SessionsTable sessions={shown} open={open} /></section></>;
}
function AudioPlayer({ text }: { text: string }) {
  const words = useMemo(() => text.split(' '), [text]);
  const [speed, setSpeed] = useState(1);
  const [volume, setVolume] = useState(0.85);
  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState('');
  const duration = Math.max(1, Math.round(words.length / 2.45));
  const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${`${seconds % 60}`.padStart(2, '0')}`;
  useEffect(() => () => { if ('speechSynthesis' in window) window.speechSynthesis.cancel(); }, []);
  function stop() { if ('speechSynthesis' in window) window.speechSynthesis.cancel(); setPlaying(false); }
  function play() {
    if (!('speechSynthesis' in window)) { setError('Spoken preview is not available in this browser. The full text is above.'); return; }
    setError('');
    const start = cursor >= duration ? 0 : cursor;
    setCursor(start);
    const offset = Math.floor(start / duration * words.length);
    const speech = new SpeechSynthesisUtterance(words.slice(offset).join(' '));
    speech.rate = speed; speech.volume = volume;
    speech.onboundary = event => setCursor(Math.min(duration, Math.round((offset + speech.text.slice(0, event.charIndex).split(' ').length) / words.length * duration)));
    speech.onend = () => { setCursor(duration); setPlaying(false); };
    speech.onerror = event => { if (event.error !== 'interrupted' && event.error !== 'canceled') { setPlaying(false); setError('Couldn’t play the spoken preview. The full text is above.'); } };
    setPlaying(true); window.speechSynthesis.speak(speech);
  }
  return <div className="mt-5 rounded-xl border border-stroke bg-base p-4"><h3 className="flex items-center gap-2 font-semibold"><Icon name="volume" size={17} className="text-accent" /> Spoken report preview</h3><p className="mt-1 text-muted">Browser narration of this sample report. Duration is estimated.</p><div className="mt-3 flex flex-wrap items-center gap-3"><Button variant="primary" icon={playing ? 'pause' : 'play'} onClick={playing ? stop : play} aria-label={playing ? 'Pause narration' : 'Play narration'} /><input type="range" aria-label="Narration position" min={0} max={duration} value={cursor} onChange={e => { stop(); setCursor(Number(e.target.value)); }} className="min-h-11 min-w-24 flex-1 accent-[#b278ff]" /><span>{clock(cursor)} / {clock(duration)}</span><select aria-label="Playback speed" className={`${field} !w-auto`} value={speed} onChange={e => { stop(); setSpeed(Number(e.target.value)); }}>{[.75,1,1.25,1.5,2].map(rate => <option key={rate} value={rate}>{rate}×</option>)}</select><label className="flex min-h-11 items-center gap-2"><Icon name="volume" size={17} /><input type="range" min={0} max={1} step={.05} value={volume} className="h-11 w-20 accent-[#b278ff]" aria-label="Volume" onChange={e => { stop(); setVolume(Number(e.target.value)); }} /></label></div>{error && <p role="alert" className="mt-2 text-warning">{error}</p>}</div>;
}
function GeminiAudio({ analysisId, spokenText, autoPlay = false, onAutoPlayConsumed }: { analysisId: string; spokenText: string; autoPlay?: boolean; onAutoPlayConsumed?: () => void }) {
  const [source, setSource] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const audio = useRef<HTMLAudioElement>(null);
  const autoRequested = useRef(false);
  useEffect(() => () => { if (source) URL.revokeObjectURL(source); }, [source]);
  useEffect(() => {
    if (!autoPlay || autoRequested.current) return;
    autoRequested.current = true; onAutoPlayConsumed?.(); void generate();
  }, [autoPlay]);
  useEffect(() => {
    if (!source || !autoRequested.current) return;
    void audio.current?.play().catch(() => setError('Your browser blocked automatic playback. Press play below to hear the report.'));
  }, [source]);
  async function generate() {
    setLoading(true); setError('');
    try {
      const audio = await api.createReportAudio(analysisId, spokenText);
      setSource(URL.createObjectURL(audio));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not generate the spoken report.');
    } finally { setLoading(false); }
  }
  return <div className="mt-5 rounded-xl border border-stroke bg-base p-4"><h3 className="flex items-center gap-2 font-semibold"><Icon name="volume" size={17} className="text-accent" /> Gemini spoken report</h3><p className="mt-1 text-muted">Egyptian Arabic audio generated from the saved analysis.</p>{source ? <audio ref={audio} className="mt-3 w-full" controls src={source}>Your browser cannot play this audio.</audio> : <Button className="mt-3" variant="primary" icon="volume" disabled={loading} onClick={() => void generate()}>{loading ? 'Generating audio…' : autoRequested.current ? 'Try generating audio again' : 'Generate and play audio'}</Button>}{error && <p role="alert" className="mt-2 text-warning">{error}</p>}</div>;
}

export function Report({ session, history, progress, demo = false, autoPlayAudio = false, audioConsumed }: { session: Session; history: () => void; progress: () => void; demo?: boolean; autoPlayAudio?: boolean; audioConsumed?: () => void }) {
  const [report, setReport] = useState<WorkoutReportResponse | undefined>(session.report);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const reps = session.totalReps ?? session.scores.length;
  const average = session.overallScore ?? mean(session.scores);
  const scoreLabel = session.overallScore == null && !session.scores.length ? '—' : formatScore(average);
  const flagged = session.mistakes?.reduce((sum, item) => sum + item.occurrences, 0) ?? session.scores.filter(score => score < 85).length;
  const repetitionRows = session.repDetails?.length
    ? session.repDetails.map(rep => ({ rep: rep.rep, score: rep.score, comments: rep.comments }))
    : session.scores.map((score, index) => ({ rep: index + 1, score, comments: [] as string[] }));
  const belowNotebookThreshold = session.exercise.key === 'bent_over_row'
    ? repetitionRows.filter(row => typeof row.score === 'number' && row.score < 60).length
    : null;
  const sampleSummary = `This sample ${session.exercise.name} session shows ${reps} repetitions and a form score of ${average} out of 100. ${session.exercise.correction}`;
  useEffect(() => { setReport(session.report); }, [session.id, session.report]);
  async function generateReport() {
    setLoading(true); setError('');
    try { setReport(await api.createReport(session.id)); }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Could not generate the report.'); }
    finally { setLoading(false); }
  }
  const reportLines = report ? [report.report.summary, ...report.report.strengths, ...report.report.improvements, ...report.report.next_session_tips] : [];
  return <><PageTitle title={`${session.exercise.name} report`} description={`${demo ? 'Sample workout' : 'Analyzed workout'} · ${session.date.toLocaleDateString()}.`}><div className="flex flex-wrap gap-2"><Button icon="history" onClick={history}>Workout history</Button><Button icon="trend" onClick={progress}>My progress</Button></div></PageTitle><div className="grid gap-4 xl:grid-cols-2">
  <section className={`${panel} p-5 sm:p-6`}><h2 className="font-display text-2xl font-semibold">Overall performance</h2><div className="my-4 flex flex-wrap items-center gap-6 sm:gap-8"><div className="relative grid size-36 shrink-0 place-items-center" role="img" aria-label={`Overall score ${scoreLabel} out of 100`}><svg viewBox="0 0 120 120" className="absolute inset-0 h-full w-full -rotate-90"><circle cx="60" cy="60" r="49" fill="none" stroke="#322344" strokeWidth="8" /><circle cx="60" cy="60" r="49" fill="none" stroke="#bc80ff" strokeWidth="8" strokeLinecap="round" pathLength="100" strokeDasharray={`${average} 100`} /></svg><div className="text-center"><p className="font-display text-4xl font-semibold">{scoreLabel}</p><p className="text-muted">out of 100</p></div></div><div className="space-y-2"><Badge tone={average >= 85 ? 'green' : 'orange'}>{average >= 85 ? 'Strong form' : 'Room to improve'}</Badge><p><span className="font-semibold">{reps}</span> total repetitions</p><p><span className="font-semibold">{scoreLabel === '—' ? '—' : `${scoreLabel}/100`}</span> overall score</p>{belowNotebookThreshold !== null && <p><span className="font-semibold">{belowNotebookThreshold}</span> reps below 60%</p>}</div></div></section>
  <section className={`${panel} p-5 sm:p-6`}><h2 className="font-display text-2xl font-semibold">Detected mistakes</h2>{session.mistakes?.length ? <div className="mt-3 space-y-3">{session.mistakes.map(item => <div key={item.code} className="rounded-xl border border-warning/25 bg-warning/5 p-4"><div className="flex flex-wrap items-center justify-between gap-2"><span className="flex items-center gap-2 font-semibold"><Icon name="warning" size={17} className="text-warning" />{item.message}</span><Badge tone="orange">{item.occurrences} occurrences</Badge></div></div>)}</div> : belowNotebookThreshold !== null ? <p className="mt-3 text-muted">{belowNotebookThreshold ? `${belowNotebookThreshold} repetitions scored below the 60% notebook threshold. Review the repetition scores below.` : 'No repetitions scored below the 60% threshold.'}</p> : flagged ? <p className="mt-3 text-muted">Review the per-repetition scores and coaching cues below.</p> : <p className="mt-3 text-muted">No mistakes were recorded for this session.</p>}</section>
  <section className={`${panel} p-5 sm:p-6 xl:col-span-2`}><h2 className="font-display text-2xl font-semibold">Repetition breakdown</h2>{repetitionRows.length ? <div className="mt-3 grid gap-2 sm:grid-cols-2">{repetitionRows.map(row => <div key={row.rep} className="rounded-lg border border-stroke bg-base px-3 py-2"><div className="flex items-center justify-between gap-2"><span>Rep {row.rep}</span><span className={`font-semibold ${(row.score ?? 0) >= 85 ? 'text-lime' : 'text-warning'}`}>{row.score == null ? 'No score' : `${formatScore(row.score)}/100`}</span></div>{row.comments.length > 0 && <ul className="mt-2 list-disc pl-5 text-sm text-muted">{row.comments.map((comment, index) => <li key={index}>{comment}</li>)}</ul>}</div>)}</div> : <p className="mt-3 text-muted">This analysis did not include per-repetition scores.</p>}{session.exerciseDetails && Object.keys(session.exerciseDetails).length > 0 && <details className="mt-4 rounded-lg border border-stroke bg-base p-3"><summary className="cursor-pointer font-medium text-accent">Exercise-specific measurements</summary><pre className="mt-3 overflow-x-auto whitespace-pre-wrap break-words text-xs text-muted">{JSON.stringify(session.exerciseDetails, null, 2)}</pre></details>}</section>
  </div><section className={`${panel} mt-4 border-stroke p-5 sm:p-6`}><div className="flex flex-wrap items-center gap-3"><Icon name="sparkle" className="text-accent" /><h2 className="font-display text-2xl font-semibold">AI feedback</h2><Badge>{demo ? 'Sample feedback' : 'Gemini report'}</Badge></div>{report ? <div className="mt-3 max-w-3xl space-y-3">{reportLines.map((point, i) => <p key={`${point.evidence_ids.join('-')}-${i}`} className="leading-relaxed text-muted">{point.text}</p>)}</div> : demo ? <p className="mt-3 max-w-3xl leading-relaxed text-muted">{sampleSummary}</p> : <><p className="mt-3 text-muted">Generate an explanation grounded in this saved computer-vision analysis.</p><Button className="mt-3" variant="primary" disabled={loading} icon="sparkle" onClick={() => void generateReport()}>{loading ? 'Generating report…' : 'Generate Gemini report'}</Button>{error && <p role="alert" className="mt-2 text-warning">{error}</p>}</>}{demo ? <AudioPlayer text={sampleSummary} /> : report ? <GeminiAudio analysisId={session.id} spokenText={report.spoken_text} autoPlay={autoPlayAudio} onAutoPlayConsumed={audioConsumed} /> : <p className="mt-4 text-sm text-muted">Generate the report before creating its matching audio.</p>}</section></>;
}

