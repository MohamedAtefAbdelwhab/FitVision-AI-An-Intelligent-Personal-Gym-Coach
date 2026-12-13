import { useId, useState, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { dateLabel, daysAgo, formatScore, mean, type Session } from './data';

const paths: Record<string, string> = {
  logo: 'M3 12h4l3-7 4 14 3-7h4', dashboard: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  dumbbell: 'm6 6 12 12M3 9l6-6m6 18 6-6M2 6l4-4m12 20 4-4M4 10l6-6m4 16 6-6',
  scan: 'M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M7 12h10',
  trend: 'm3 17 6-6 4 4 7-8m-5 0h5v5', sparkle: 'M12 2l2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5L12 2ZM20 2v4m-2-2h4',
  history: 'M3 12a9 9 0 1 0 2.5-6.3L3 8m0-5v5h5m4-1v5l3 2',
  settings: 'M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7z M9 3h6l.6 3 2.3 1 2.6-.8 2 3.6-2 2.2v2l2 2.2-2 3.6-2.6-.8-2.3 1-.6 3H9l-.6-3-2.3-1-2.6.8-2-3.6 2-2.2v-2l-2-2.2 2-3.6 2.6.8 2.3-1z',
  calendar: 'M4 5h16a1 1 0 0 1 1 1v14H3V6a1 1 0 0 1 1-1zm2-2v4m12-4v4M3 10h18',
  bell: 'M18 8a6 6 0 1 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9m-8 12a2 2 0 0 0 4 0',
  down: 'm6 9 6 6 6-6', right: 'M4 12h15m-6-6 6 6-6 6', left: 'M20 12H5m6-6-6 6 6 6',
  repeat: 'M4 7h15m-4-4 4 4-4 4M20 17H5m4-4-4 4 4 4',
  target: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zm0-4a5 5 0 1 0 0-10 5 5 0 0 0 0 10zm0-5h.01',
  bars: 'M5 20v-5m5 5V9m5 11v-8m5 8V4', menu: 'M3 6h18M3 12h18M3 18h18',
  search: 'M10.5 18a7.5 7.5 0 1 0 0-15 7.5 7.5 0 0 0 0 15zm5.4-2.1L21 21',
  sun: 'M12 3v2m0 14v2M5.64 5.64l1.42 1.42m9.88 9.88 1.42 1.42M3 12h2m14 0h2M5.64 18.36l1.42-1.42m9.88-9.88 1.42-1.42M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z',
  moon: 'M20.9 13.1A8.5 8.5 0 0 1 10.9 3.1 8.5 8.5 0 1 0 20.9 13.1z',
  play: 'm8 4 13 8-13 8z', pause: 'M9 5H5v14h4zm10 0h-4v14h4z', upload: 'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
  video: 'M3 6h12v12H3z m12 4 6-4v12l-6-4', check: 'm4 12 5 5L20 6', close: 'm6 6 12 12M18 6 6 18',
  volume: 'M3 9h4l5-4v14l-5-4H3zm13 0c2 2 2 4 0 6m3-9c4 4 4 8 0 12',
  send: 'm22 2-7 20-4-9-9-4 20-7zm0 0L11 13', warning: 'M12 3 2 20h20L12 3zm0 6v4m0 3h.01',
  user: 'M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8zm-8 8c0-7 16-7 16 0', logout: 'M10 4H4v16h6m4-12 4 4-4 4m-7-4h11',
  external: 'M13 4h7v7m0-7-9 9m7 0v7H4V6h7', activity: 'M2 12h5l3-7 4 14 3-7h5', clock: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zm0-14v5l3 2',
};
export function Icon({ name, size = 20, className = '' }: { name: string; size?: number; className?: string }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" className={`shrink-0 ${className}`}><path d={paths[name] ?? paths.activity} /></svg>;
}
export function Brand() {
  return <div className="flex items-center gap-2.5 whitespace-nowrap"><span className="grid size-9 place-items-center rounded-[11px] border border-[#a171ff] bg-gradient-to-br from-[#9c55ff] to-[#6528c5] text-white shadow-[0_0_19px_#8b3dff55]"><Icon name="logo" size={23} /></span><span className="font-display text-[23px] font-semibold tracking-[-.045em]">FitVision <span className="text-accent">AI</span></span></div>;
}
export const panel = 'rounded-2xl border border-stroke bg-card';
export const field = 'min-h-11 w-full rounded-xl border border-stroke bg-base px-3.5 text-sm text-foreground placeholder:text-muted focus:border-accent';
export function Button({ icon, variant = 'secondary', className = '', children, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { icon?: string; variant?: 'primary' | 'secondary' | 'ghost' }) {
  return <button type="button" className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-[10px] px-4 text-sm font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${variant === 'primary' ? 'border border-[#ac76ff] bg-gradient-to-br from-[#8240e5] to-[#6424c7] text-white shadow-[0_3px_20px_#8b3dff38] hover:brightness-115' : variant === 'ghost' ? 'text-accent hover:bg-raised' : 'border border-stroke bg-card text-foreground hover:border-accent/60 hover:bg-raised'} ${className}`} {...props}>{icon && <Icon name={icon} size={17} />}{children}</button>;
}
export function Badge({ children, tone = 'purple', className = '' }: { children: ReactNode; tone?: 'purple' | 'green' | 'orange'; className?: string }) {
  return <span className={`inline-flex w-fit items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${tone === 'green' ? 'border-lime/20 bg-lime/10 text-lime' : tone === 'orange' ? 'border-warning/25 bg-warning/10 text-warning' : 'border-accent/20 bg-accent/10 text-accent'} ${className}`}>{children}</span>;
}
export function PageTitle({ title, description, children }: { title: string; description: string; children?: ReactNode }) {
  return <div className="mb-6 flex flex-wrap items-end justify-between gap-4"><div><h1 className="font-display text-4xl leading-tight font-semibold tracking-[-.035em]">{title}</h1><p className="mt-1.5 leading-relaxed text-muted">{description}</p></div>{children}</div>;
}
export function Empty({ title, text }: { title: string; text: string }) {
  return <div className={`${panel} grid justify-items-center gap-2 p-9 text-center`}><Icon name="search" className="text-accent" /><h3 className="font-display text-xl">{title}</h3><p className="text-muted">{text}</p></div>;
}
export function Orb({ className = '' }: { className?: string }) {
  const id = useId();
  return <svg aria-hidden="true" className={className} viewBox="0 0 240 142" fill="none">
    <defs><radialGradient id={`${id}glow`}><stop stopColor="#9e4bff" stopOpacity=".66" /><stop offset="1" stopColor="#6720be" stopOpacity="0" /></radialGradient><radialGradient id={`${id}core`} cx=".38" cy=".28" r=".75"><stop stopColor="#f5deff" /><stop offset=".23" stopColor="#ad60ff" /><stop offset=".61" stopColor="#6624c3" /><stop offset="1" stopColor="#26094e" /></radialGradient><linearGradient id={`${id}line`}><stop stopColor="#7b40cb" stopOpacity=".22" /><stop offset=".49" stopColor="#ead1ff" /><stop offset="1" stopColor="#a155ff" stopOpacity=".35" /></linearGradient><clipPath id={`${id}sphere`}><circle cx="120" cy="64" r="37" /></clipPath></defs>
    <ellipse cx="120" cy="66" rx="111" ry="69" fill={`url(#${id}glow)`} /><ellipse cx="120" cy="113" rx="61" ry="8" stroke="#9253f8" strokeOpacity=".43" /><ellipse cx="120" cy="113" rx="79" ry="13" stroke="#a664ff" strokeOpacity=".25" /><ellipse cx="120" cy="113" rx="100" ry="20" stroke="#a664ff" strokeOpacity=".14" />
    <circle cx="120" cy="64" r="37" fill={`url(#${id}core)`} stroke="#d0a0ff" /><g clipPath={`url(#${id}sphere)`}>{Array.from({ length: 11 }, (_, i) => <ellipse key={i} cx="120" cy="64" rx="37" ry={4 + i * 3.2} transform={`rotate(${i * 17} 120 64)`} stroke={`url(#${id}line)`} strokeWidth=".65" />)}<path d="M84 70q36-50 72 2m-60 21q6-62 53-55m-60 21q29 40 64-12" stroke="#e3b9ff" strokeWidth=".85" /></g>
    <ellipse cx="120" cy="64" rx="63" ry="18" transform="rotate(-22 120 64)" stroke={`url(#${id}line)`} /><ellipse cx="120" cy="64" rx="53" ry="13" transform="rotate(28 120 64)" stroke={`url(#${id}line)`} opacity=".6" />
    {[[53,48],[183,46],[159,23],[67,80],[195,77],[102,15],[145,107],[54,106],[172,97]].map(([x,y], i) => <circle key={i} cx={x} cy={y} r={i % 2 ? 1.3 : 1.9} fill={i % 2 ? '#ad6aff' : '#ead1ff'} />)}
  </svg>;
}
const poses = [
  [44,78,59,67,85,88,116,66,142,87,70,57,58,47],
  [132,37,114,48,83,70,122,76,118,112,110,76,94,95],
  [103,28,106,48,107,88,91,111,124,112,119,71,134,53],
  [143,56,126,67,87,73,63,83,38,93,128,84,148,101],
  [105,29,106,49,106,87,91,111,123,111,139,53,166,47],
  [118,39,105,54,88,83,119,88,122,113,132,63,158,62],
  [104,38,107,57,108,91,93,113,124,113,119,31,106,19],
];
const exerciseArtSources = [
  { id: 'dumbbell-side-bend', frames: ['hold'] },
  { id: 'biceps-curl', frames: ['start', 'end'] },
  { id: 'lateral-raises', frames: ['start', 'end'] },
  { id: 'dumbbell-shoulder-press', frames: ['start', 'end'] },
  { id: 'dumbbell-row', frames: ['start', 'end'] },
  { id: 'overhead-triceps-extension', frames: ['start', 'end'] },
  { id: 'push-up', frames: ['start', 'end'] },
];
const exerciseArtRoot = 'https://raw.githubusercontent.com/MarvinNazari/exercise-images/2786aefa4b36a08faeca8114e0d1eb0af3ef6732/images';
export function ExerciseArt({ index }: { index: number }) {
  const [failed, setFailed] = useState(false);
  const id = useId();
  if (index === 5) return <svg aria-hidden="true" viewBox="0 0 420 200" className="h-full w-full bg-gradient-to-br from-[#12111b] via-[#17121f] to-[#100e18]" fill="none">
    <defs><linearGradient id="pushdown-accent" x1="0" y1="0" x2="1" y2="1"><stop stopColor="#74d5ff" /><stop offset="1" stopColor="#bd83ff" /></linearGradient></defs>
    {[0, 1].map((panelIndex) => { const x = panelIndex * 210; const wristY = panelIndex === 0 ? 100 : 145; return <g key={panelIndex} transform={`translate(${x} 0)`}>
      {panelIndex === 1 && <path d="M0 0v200" stroke="white" strokeOpacity=".16" />}
      <path d="M25 20h18v160H25zm0 18h32M17 180h35" stroke="#71717f" strokeWidth="5" strokeLinecap="round" />
      <circle cx="59" cy="38" r="8" stroke="#9ca3af" strokeWidth="4" /><path d={`M59 38L109 ${wristY - 12}M98 ${wristY - 12}h22m-11 0v10`} stroke="url(#pushdown-accent)" strokeWidth="3" strokeLinecap="round" />
      <circle cx="143" cy="47" r="13" fill="#b9c2cf" /><path d="M137 62l-10 53 13 33 10-33-9-53m-5 14-22 15-14 0m33-15 17 14 7 14m-17 3-2 28-4 35m8-63 12 27 7 36" stroke="url(#pushdown-accent)" strokeWidth="9" strokeLinecap="round" strokeLinejoin="round" />
      <path d={`M117 93L108 ${wristY}`} stroke="#d6b9ff" strokeWidth="6" strokeLinecap="round" /><path d={`M99 ${wristY}h19`} stroke="#f1f5f9" strokeWidth="5" strokeLinecap="round" />
      <text x="105" y="192" textAnchor="middle" fill="#ddd1ed" fontSize="11" fontFamily="sans-serif">{panelIndex === 0 ? 'START · ELBOWS BENT' : 'FINISH · PRESS DOWN'}</text>
    </g>; })}
  </svg>;
  const source = exerciseArtSources[index] ?? exerciseArtSources[0];
  if (!failed) return <div aria-hidden="true" className={`relative grid h-full w-full ${source.frames.length === 1 ? 'grid-cols-1' : 'grid-cols-2'} overflow-hidden bg-gradient-to-br from-[#12111b] via-[#17121f] to-[#100e18]`}>
    <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_50%_60%,#8f45db38,transparent_68%)]" />
    {source.frames.map((frame, frameIndex) => <div key={frame} className={`relative min-w-0 overflow-hidden ${frameIndex > 0 ? 'border-l border-white/10' : ''}`}>
      <img loading="lazy" src={source.id === 'overhead-triceps-extension' ? `/triceps-${frame === 'start' ? 'start' : 'finish'}-styled.png` : `${exerciseArtRoot}/${source.id}/${frame}.webp`} alt="" className={`h-full w-full object-contain ${source.id === 'overhead-triceps-extension' ? '' : 'hue-rotate-[38deg] saturate-[1.12]'}`} onError={() => setFailed(true)} />
      <span className="absolute bottom-2 left-1/2 -translate-x-1/2 rounded-full border border-white/10 bg-black/55 px-2 py-0.5 text-[9px] font-semibold uppercase tracking-wider text-white/80">{source.frames.length === 1 ? 'Form guide' : frameIndex === 0 ? 'Start' : 'Finish'}</span>
    </div>)}
  </div>;
  const [hx,hy,sx,sy,bx,by,kx,ky,fx,fy,ex,ey,wx,wy] = poses[index] ?? poses[0];
  return <svg aria-hidden="true" viewBox="0 0 210 132" className="h-full w-full" fill="none"><defs><radialGradient id={id}><stop stopColor="#7e39d1" stopOpacity=".6" /><stop offset="1" stopColor="#391963" stopOpacity="0" /></radialGradient></defs><ellipse cx="104" cy="67" rx="101" ry="70" fill={`url(#${id})`} /><ellipse cx="107" cy="111" rx="72" ry="10" stroke="#9b65e0" strokeOpacity=".28" /><circle cx="106" cy="65" r="52" stroke="#a973fc" strokeOpacity=".25" strokeDasharray="4 6" /><path d="M21 103h168M105 9v109" stroke="#8e5bcb" strokeOpacity=".2" /><path d={`M${sx} ${sy}L${bx} ${by} ${kx} ${ky} ${fx} ${fy} M${bx} ${by}l-9 21-12 4 M${sx} ${sy}L${ex} ${ey} ${wx} ${wy}`} stroke="#5e2d99" strokeWidth="16" strokeLinecap="round" strokeLinejoin="round" /><path d={`M${sx} ${sy}L${bx} ${by} ${kx} ${ky} ${fx} ${fy} M${sx} ${sy}L${ex} ${ey} ${wx} ${wy}`} stroke="#c99bff" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" /><circle cx={hx} cy={hy} r="9" fill="#ac69f3" stroke="#efdbff" strokeWidth="2" />{[[sx,sy],[bx,by],[kx,ky],[ex,ey],[wx,wy]].map(([x,y],i) => <circle key={i} cx={x} cy={y} r="3.5" fill="#eddbff" />)}</svg>;
}
export function SessionsTable({ sessions, open }: { sessions: Session[]; open: (session: Session) => void }) {
  return sessions.length ? <div className="w-full overflow-x-auto rounded-xl"><table className="w-full min-w-[650px] text-left text-sm"><thead className="bg-shell text-muted"><tr>{['Exercise','Date','Repetitions','Score','Status','Report'].map(label => <th scope="col" key={label} className="px-4 py-3 font-medium">{label}</th>)}</tr></thead><tbody>{sessions.map(session => { const score = session.overallScore ?? mean(session.scores); return <tr key={session.id} className="border-b border-stroke/70 last:border-b-0"><td className="px-4 py-2 font-semibold"><span className="flex items-center gap-2"><Icon name="dumbbell" size={16} className="text-accent" />{session.exercise.name}</span></td><td className="px-4 py-2 text-muted">{dateLabel(session.date)}</td><td className="px-4 py-2">{session.totalReps ?? session.scores.length} reps</td><td className="px-4 py-2 font-semibold text-accent">{session.overallScore == null && !session.scores.length ? '—' : formatScore(score)}<span className="font-normal text-muted">{session.overallScore == null && !session.scores.length ? '' : '/100'}</span></td><td className="px-4 py-2"><Badge tone="green">Completed</Badge></td><td className="px-2 py-2"><Button variant="ghost" onClick={() => open(session)}>View report <Icon name="right" size={15} /></Button></td></tr>; })}</tbody></table></div> : <Empty title="No matching workouts" text="Try a different exercise or date range." />;
}
export function ActivityChart({ sessions, range, setRange }: { sessions: Session[]; range: number; setRange: (range: number) => void }) {
  const [active, setActive] = useState<number | null>(null);
  const days = Array.from({ length: 7 }, (_, i) => {
    const end = daysAgo((6 - i) * (range / 7)); end.setHours(23,59,59,999);
    const start = daysAgo((7 - i) * (range / 7) - 1); start.setHours(0,0,0,0);
    const count = sessions.filter(session => session.date >= start && session.date <= end).length;
    return { count, label: range === 7 ? end.toLocaleDateString('en-US', { weekday: 'short' }) : end.toLocaleDateString('en-US', { day: 'numeric', month: 'numeric' }), title: dateLabel(end) };
  });
  const max = Math.max(4, Math.ceil(Math.max(...days.map(day => day.count)) / 4) * 4);
  return <section className={`${panel} min-w-0 p-5 sm:p-6`}>
    <div className="flex flex-wrap items-start justify-between gap-3"><div><h2 className="font-display text-[22px] leading-tight font-semibold">Workout activity</h2><p className="mt-1 text-sm text-muted">Your training frequency at a glance</p></div><select aria-label="Workout activity period" className="min-h-11 rounded-lg border border-stroke bg-base px-3 text-sm text-foreground" value={range} onChange={e => { setActive(null); setRange(Number(e.target.value)); }}><option value={7}>Last 7 days</option><option value={28}>Last 28 days</option></select></div>
    <div className="relative mt-5 h-[159px] pb-7 pl-7">
      <div className="pointer-events-none absolute inset-y-0 right-0 left-0 mb-7 flex flex-col justify-between">{[max, max*0.75, max*0.5, max*0.25, 0].map(value => <div key={value} className="relative border-t border-stroke/75"><span className="absolute -top-[9px] left-0 bg-card pr-2 text-xs text-muted">{Number.isInteger(value) ? value : value.toFixed(1)}</span></div>)}</div>
      <div className="relative grid h-full grid-cols-7 gap-1 sm:gap-2">{days.map((day, i) => <button type="button" key={day.title} aria-label={`${day.title}: ${day.count} workouts`} aria-pressed={active === i} onClick={() => setActive(active === i ? null : i)} className="group relative flex min-w-0 items-end justify-center rounded-sm"><span className={`w-[62%] max-w-[48px] rounded-t-[5px] transition-all group-hover:brightness-125 ${day.count ? 'border-x border-t border-[#b777ff]/70 bg-gradient-to-t from-[#58219b] to-[#ae64f6] shadow-[0_0_16px_#9b4bff29]' : 'bg-stroke'}`} style={{ height: day.count ? `${day.count / max * 100}%` : '3px' }} /><span className="absolute top-full mt-2 whitespace-nowrap text-xs text-muted">{day.label}</span>{active === i && <span className="absolute z-10 bottom-[45%] max-w-[110px] rounded-md border border-accent/30 bg-raised px-2 py-1 text-xs text-foreground">{day.count} workouts</span>}</button>)}</div>
    </div>
    <div className="mt-3 flex items-center gap-2 text-sm text-muted"><span className="size-2 rounded-full bg-[#ad69fb]" /> Workouts {range === 28 && '· four-day groups'}</div>
  </section>;
}


