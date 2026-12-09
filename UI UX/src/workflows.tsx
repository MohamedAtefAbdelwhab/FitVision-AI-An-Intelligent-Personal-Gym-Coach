import { useEffect, useRef, useState, type Dispatch, type FormEvent, type ReactNode, type SetStateAction } from 'react';
import { coachReply, exercises, questions, type Exercise, type Session } from './data';
import { Tutorial } from './pages';
import { Badge, Button, ExerciseArt, field, Icon, Orb, PageTitle, panel } from './ui';

const analysisSteps = ['Choose exercise', 'Recording guide', 'Add video', 'Sample processing'];
const processingSteps = ['Video processing', 'Pose detection', 'Movement analysis', 'Repetition evaluation', 'Report generation'];
export function Analysis({ initial, complete }: { initial: Exercise | null; complete: (exercise: Exercise) => void }) {
  const [step, setStep] = useState(initial ? 1 : 0);
  const [exercise, setExercise] = useState<Exercise | null>(initial);
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState('');
  const [error, setError] = useState('');
  const [demo, setDemo] = useState(false);
  const [drag, setDrag] = useState(false);
  const [progress, setProgress] = useState(0);
  const [recording, setRecording] = useState(false);
  const [cameraPending, setCameraPending] = useState(false);
  const camera = useRef<HTMLVideoElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const cameraRequest = useRef(0);
  useEffect(() => {
    if (!file) { setUrl(''); return; }
    const nextUrl = URL.createObjectURL(file);
    setUrl(nextUrl);
    return () => URL.revokeObjectURL(nextUrl);
  }, [file]);
  useEffect(() => {
    if (step !== 3) return;
    const timer = window.setInterval(() => setProgress(value => Math.min(100, value + 5)), 165);
    return () => window.clearInterval(timer);
  }, [step]);
  useEffect(() => { if (recording && camera.current) camera.current.srcObject = stream.current; }, [recording]);
  useEffect(() => () => {
    cameraRequest.current++;
    if (recorder.current?.state === 'recording') { recorder.current.onstop = null; recorder.current.stop(); }
    stream.current?.getTracks().forEach(track => track.stop());
  }, []);
  function changeStep(next: number) { setStep(next); setError(''); requestAnimationFrame(() => heading.current?.focus()); }
  function useFile(next: File | undefined) {
    if (!next) return;
    if (!(next.type.startsWith('video/') || (!next.type && /\.(mp4|mov|webm)$/i.test(next.name)))) { setError('Choose a supported video file, such as MP4, MOV, or WebM.'); return; }
    if (next.size > 100 * 1024 * 1024) { setError('This preview accepts videos up to 100 MB.'); return; }
    if (!next.size) { setError('This video file is empty. Choose another file.'); return; }
    setError(''); setDemo(false); setFile(next);
  }
  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia || !('MediaRecorder' in window)) { setError('Camera recording is unavailable here. Select a video from your device instead.'); return; }
    setError('');
    setCameraPending(true);
    const request = ++cameraRequest.current;
    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (request !== cameraRequest.current) { media.getTracks().forEach(track => track.stop()); return; }
      stream.current = media;
      const active = new MediaRecorder(media);
      const chunks: Blob[] = [];
      active.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      active.onstop = () => {
        media.getTracks().forEach(track => track.stop());
        stream.current = null;
        setRecording(false);
        const type = active.mimeType || 'video/webm';
        useFile(new File(chunks, `camera-recording.${type.includes('mp4') ? 'mp4' : 'webm'}`, { type }));
      };
      active.onerror = () => { media.getTracks().forEach(track => track.stop()); setRecording(false); setError('Recording stopped unexpectedly. Try uploading a video instead.'); };
      recorder.current = active; active.start(); setRecording(true);
    } catch {
      stream.current?.getTracks().forEach(track => track.stop());
      if (request === cameraRequest.current) setError('Couldn’t access the camera. Check browser permissions or choose a local video.');
    } finally {
      if (request === cameraRequest.current) setCameraPending(false);
    }
  }
  const stage = Math.floor(progress / 20);
  return <><PageTitle title="Analyze workout" description="Preview the form review flow for one exercise at a time." /><ol className="mb-5 grid grid-cols-2 gap-2 sm:grid-cols-4">{analysisSteps.map((label, i) => <li key={label} aria-current={step === i ? 'step' : undefined} className={`flex min-h-14 items-center gap-2 rounded-xl border px-3 font-medium ${step === i ? 'border-[#8050b7] bg-[#322047] text-white' : 'border-stroke bg-card text-muted'}`}><span className="grid size-7 shrink-0 place-items-center rounded-lg bg-raised text-accent">{step > i ? <Icon name="check" size={15} /> : i+1}</span>{label}</li>)}</ol>
    <section className={`${panel} p-4 sm:p-6`}>
      <h2 tabIndex={-1} ref={heading} className="font-display text-2xl font-semibold outline-none">{step === 0 ? 'Choose an exercise' : step === 1 ? `How to record ${exercise?.name}` : step === 2 ? 'Add your workout video' : progress === 100 ? 'Sample report ready' : 'Previewing analysis steps'}</h2>
      {step === 0 && <><p className="mt-1 text-muted">Select the movement you want to review.</p><div className="my-5 grid gap-2 sm:grid-cols-2 xl:grid-cols-3" role="group" aria-label="Supported exercises">{exercises.map(item => <Button key={item.name} className="justify-start" variant={item === exercise ? 'primary' : 'secondary'} icon="dumbbell" aria-pressed={item === exercise} onClick={() => setExercise(item)}>{item.name}</Button>)}</div><Button variant="primary" disabled={!exercise} onClick={() => changeStep(1)}>Continue <Icon name="right" size={17} /></Button></>}
      {step === 1 && exercise && <><p className="mt-1 text-muted">{exercise.description}</p><div className="my-5 grid gap-4 lg:grid-cols-2"><div className="rounded-xl border border-stroke bg-base p-4"><h3 className="font-semibold">Camera positioning</h3><ul className="mt-2 list-disc space-y-2 pl-5 text-muted"><li>Use a stable camera in a well-lit area.</li><li>Film from the side or a three-quarter angle so your joints remain visible.</li><li>Keep your whole body in frame, including your hands and feet.</li><li>Record one exercise with a clear start and finish.</li></ul></div><Tutorial exercise={exercise} /></div><div className="flex flex-wrap gap-2"><Button icon="left" onClick={() => changeStep(0)}>Back</Button><Button variant="primary" onClick={() => changeStep(2)}>Continue to video <Icon name="right" size={17} /></Button></div></>}
      {step === 2 && <><p className="mt-1 text-muted">Your footage stays in your browser. No upload or real analysis occurs in this preview.</p>
        <div className="my-5 grid gap-4 lg:grid-cols-2"><div className={`grid content-center justify-items-center gap-3 rounded-xl border border-dashed p-5 text-center ${drag ? 'border-accent bg-raised' : 'border-[#725098] bg-[#1c132c]'}`} onDragOver={e => { e.preventDefault(); if (!recording && !cameraPending) setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={e => { e.preventDefault(); setDrag(false); if (!recording && !cameraPending) useFile(e.dataTransfer.files[0]); }}>
          <span className="grid size-12 place-items-center rounded-xl bg-raised text-accent"><Icon name="upload" /></span><p className="font-semibold">Drag and drop a video</p><p className="text-muted">MP4, MOV or WebM · up to 100 MB</p>
          <div className="flex flex-wrap justify-center gap-2"><label className={`relative inline-flex min-h-11 items-center justify-center rounded-lg border border-stroke bg-[#2a1a3e] px-4 font-semibold text-accent focus-within:outline-2 focus-within:outline-accent ${recording || cameraPending ? 'opacity-50' : 'cursor-pointer'}`}>Choose file<input type="file" accept="video/*,.mov,.webm,.mp4" aria-label="Choose workout video" disabled={recording || cameraPending} className="sr-only" onChange={e => { useFile(e.target.files?.[0]); e.target.value = ''; }} /></label><Button icon="video" disabled={cameraPending} onClick={() => { if (recording) recorder.current?.stop(); else void startCamera(); }}>{recording ? 'Stop recording' : cameraPending ? 'Opening camera…' : 'Record with camera'}</Button></div>
          <Button variant="ghost" disabled={recording || cameraPending} onClick={() => { setFile(null); setDemo(true); setError(''); }}>Use sample session instead</Button>
        </div><div className="flex min-w-0 flex-col items-center justify-center gap-3 overflow-hidden rounded-xl border border-stroke bg-base p-3">{recording ? <><video ref={camera} autoPlay playsInline muted className="max-h-56 w-full rounded-lg" /><Badge tone="orange">Recording</Badge></> : url && file ? <><video key={url} src={url} controls playsInline className="max-h-56 w-full rounded-lg" onError={() => setError('This browser can’t preview the video format. Try MP4 or WebM.')} /><span className="max-w-full break-all text-center text-muted">{file.name} · {(file.size / 1024 / 1024).toFixed(2)} MB</span><div className="flex flex-wrap items-center justify-center gap-2"><Badge>Loaded locally · 100%</Badge><Button variant="ghost" onClick={() => { setFile(null); setError(''); }}>Remove video</Button></div></> : demo && exercise ? <div className="text-center"><div className="h-36"><ExerciseArt index={exercises.indexOf(exercise)} /></div><Badge>Sample session selected</Badge></div> : <p className="p-4 text-center text-muted">Your video preview will appear here.</p>}</div></div>
        {error && <p className="mb-4 text-warning" role="alert">{error}</p>}<div className="flex flex-wrap gap-2"><Button icon="left" disabled={recording || cameraPending} onClick={() => changeStep(1)}>Back</Button><Button variant="primary" icon="scan" disabled={(!file && !demo) || recording || cameraPending} onClick={() => { setProgress(0); changeStep(3); }}>Submit for analysis preview</Button></div>
      </>}
      {step === 3 && exercise && <><p className="mt-1 text-muted">{exercise.name} · Simulated steps for the computer vision pipeline. Results are sample data and are not based on your video.</p><div className="my-5 grid gap-4 md:grid-cols-2"><div className="flex min-h-52 items-center justify-center rounded-xl border border-stroke bg-base p-3">{url ? <video src={url} controls playsInline aria-label="Local workout video" className="max-h-60 w-full rounded-xl" /> : <Orb className="h-44 w-full max-w-sm" />}</div><div className="rounded-xl border border-stroke bg-base p-4"><div className="mb-2 flex justify-between"><span>Simulation progress</span><span className="text-accent">{progress}%</span></div><progress aria-label="Simulation progress" value={progress} max={100} className="mb-3 h-2 w-full overflow-hidden rounded-full bg-raised [&::-webkit-progress-bar]:bg-raised [&::-webkit-progress-value]:bg-[#a664fd] [&::-moz-progress-bar]:bg-[#a664fd]" /><ol className="space-y-3">{processingSteps.map((item, i) => <li key={item} className={`flex items-center gap-2 ${i > stage ? 'text-muted' : 'text-accent'}`}><Icon name={i < stage ? 'check' : i === stage ? 'activity' : 'clock'} size={16} />{item}<span className="ml-auto text-sm">{i < stage ? 'Done' : i === stage ? 'In progress' : 'Waiting'}</span></li>)}</ol></div></div><div className="flex flex-wrap gap-2"><Button icon="left" onClick={() => changeStep(2)}>Back to video</Button><Button variant="primary" disabled={progress < 100} onClick={() => complete(exercise)}>View sample report <Icon name="right" size={16} /></Button></div></>}
    </section></>;
}

export type Message = { id: number; role: 'user' | 'coach'; text: string; time: Date };
const timeLabel = (date: Date) => date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
function Dialog({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} onCancel={event => { event.preventDefault(); close(); }} aria-label={title} className={`${panel} m-auto w-[min(420px,calc(100vw-24px))] p-5 text-white shadow-2xl backdrop:bg-black/70`}><div className="mb-3 flex items-center justify-between gap-3"><h2 className="font-display text-2xl font-semibold">{title}</h2><Button variant="ghost" icon="close" aria-label="Close dialog" onClick={close} /></div>{children}</dialog>;
}
export function Coach({ sessions, messages, setMessages, times, setTimes }: { sessions: Session[]; messages: Message[]; setMessages: Dispatch<SetStateAction<Message[]>>; times: boolean; setTimes: (value: boolean) => void }) {
  const [draft, setDraft] = useState('');
  const [typing, setTyping] = useState(false);
  const [settings, setSettings] = useState(false);
  const timer = useRef<number | null>(null);
  const chat = useRef<HTMLDivElement>(null);
  const settingsButton = useRef<HTMLButtonElement>(null);
  useEffect(() => { if (chat.current) chat.current.scrollTop = chat.current.scrollHeight; }, [messages.length, typing]);
  useEffect(() => () => {
    if (timer.current) window.clearTimeout(timer.current);
  }, []);
  function send(text: string) {
    const trimmed = text.trim();
    if (!trimmed || typing) return;
    const id = Date.now();
    setMessages(current => [...current, { id, role: 'user', text: trimmed, time: new Date() }]);
    setDraft(''); setTyping(true);
    timer.current = window.setTimeout(() => {
      setMessages(current => [...current, { id: id + 1, role: 'coach', text: coachReply(trimmed, sessions), time: new Date() }]);
      timer.current = null; setTyping(false);
    }, 600);
  }
  function closeSettings() { setSettings(false); requestAnimationFrame(() => settingsButton.current?.focus()); }
  return <><PageTitle title="AI fitness coach" description="Explore your sample workouts with a coach that can compare scores and spot patterns." /><section className={`${panel} mx-auto max-w-5xl overflow-hidden`}><header className="flex flex-wrap items-center gap-3 border-b border-stroke bg-[#201530] px-4 py-3 sm:px-6"><span className="grid size-11 shrink-0 place-items-center rounded-xl border border-[#6d4799] bg-[#392253] text-accent"><Icon name="sparkle" /></span><div className="mr-auto"><h2 className="font-display text-xl font-semibold">FitVision Coach</h2><Badge tone="green"><span className="size-1.5 rounded-full bg-lime" /> Online preview</Badge></div><button ref={settingsButton} className="grid size-11 place-items-center rounded-xl border border-stroke text-accent hover:bg-raised" aria-label="Conversation settings" aria-haspopup="dialog" onClick={() => setSettings(true)}><Icon name="settings" /></button></header>
    <div ref={chat} role="log" aria-label="Coach conversation" className="h-[min(46vh,460px)] min-h-56 space-y-4 overflow-y-auto p-4 sm:p-6"><div className="flex items-start gap-2"><span className="grid size-8 shrink-0 place-items-center rounded-lg bg-raised text-accent"><Icon name="sparkle" size={16} /></span><div className="max-w-[min(85%,620px)] rounded-2xl rounded-tl-sm border border-[#4e326d] bg-[#251739] px-4 py-3"><p>Hi! I can compare your sample workout scores, explain common form mistakes, and suggest what to practice next. What would you like to review?</p><p className="mt-2 text-muted">Replies are generated locally from sample data, not a connected AI service.</p></div></div>
    {messages.map(message => <div key={message.id} className={`flex items-start gap-2 ${message.role === 'user' ? 'justify-end' : ''}`}>{message.role === 'coach' && <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-raised text-accent"><Icon name="sparkle" size={16} /></span>}<div className={`max-w-[min(85%,620px)] rounded-2xl border px-4 py-3 ${message.role === 'user' ? 'rounded-tr-sm border-stroke bg-[#161321]' : 'rounded-tl-sm border-[#4e326d] bg-[#251739]'}`}><span className="sr-only">{message.role === 'user' ? 'You: ' : 'FitVision Coach: '}</span><p className="break-words leading-relaxed">{message.text}</p>{times && <p className="mt-1 text-muted">{timeLabel(message.time)}</p>}</div></div>)}
    {typing && <p className="animate-pulse pl-10 text-accent">Coach is preparing a reply…</p>}</div>
    <div className="border-t border-stroke p-4 sm:p-5"><div className="mb-3 flex flex-wrap gap-2">{questions.map(question => <Button key={question} disabled={typing} onClick={() => send(question)}>{question}</Button>)}</div><form className="flex gap-2" onSubmit={event => { event.preventDefault(); send(draft); }}><input className={field} value={draft} onChange={event => setDraft(event.target.value)} aria-label="Message FitVision Coach" placeholder="Ask about your training…" maxLength={500} /><Button type="submit" icon="send" variant="primary" disabled={typing || !draft.trim()} aria-label="Send message" /></form></div></section>
    {settings && <Dialog title="Conversation settings" close={closeSettings}><label className="flex min-h-11 items-center gap-3"><input type="checkbox" checked={times} onChange={e => setTimes(e.target.checked)} className="accent-violet-500" /> Show message timestamps</label><Button className="mt-3" disabled={typing || !messages.length} icon="history" onClick={() => { setMessages([]); closeSettings(); }}>Clear preview conversation</Button></Dialog>}</>;
}

export function Plan() {
  const [applied, setApplied] = useState(false);
  const rows = [
    { title: 'Original plan', body: 'Squat strength session', time: '5:30 PM · 35 min', detail: '3 working sets at moderate intensity, followed by mobility.', icon: 'calendar', style: 'border-[#65438c] bg-[#251736]', tone: 'purple', status: 'Original' },
    { title: 'AI adjustment', body: 'Reduce load and focus on knee tracking', time: 'Before today’s session', detail: 'Example reason: the previous Squat session flagged knee tracking and the user reported fatigue.', icon: 'sparkle', style: 'border-warning/35 bg-[#241b26]', tone: 'orange', status: 'Suggestion' },
    { title: 'Updated plan', body: 'Technique-first Squat session', time: '5:30 PM · 25 min', detail: '2 sets of slow bodyweight squats at light intensity, followed by mobility.', icon: 'check', style: 'border-lime/30 bg-[#1b2224]', tone: 'green', status: applied ? 'Accepted in preview' : 'Awaiting review' },
  ] as const;
  return <><PageTitle title="Adaptive fitness plan" description="A timeline concept for training adjustments based on recent sessions and your feedback."><Badge>Future feature</Badge></PageTitle><div className="relative max-w-3xl space-y-4 before:absolute before:top-8 before:bottom-10 before:left-[19px] before:w-px before:bg-stroke">{rows.map(row => <section key={row.title} className="relative flex items-start gap-3 sm:gap-4"><span className={`grid size-10 shrink-0 place-items-center rounded-xl border ${row.style}`}><Icon name={row.icon} size={18} className={row.tone === 'green' ? 'text-lime' : row.tone === 'orange' ? 'text-warning' : 'text-accent'} /></span><div className={`${panel} min-w-0 flex-1 p-4 sm:p-5 ${row.style}`}><div className="flex flex-wrap items-center justify-between gap-2"><h2 className="font-display text-xl font-semibold">{row.title}</h2><Badge tone={row.tone}>{row.status}</Badge></div><p className="mt-2 text-muted">{row.time}</p><p className="mt-1 font-semibold">{row.body}</p><p className="mt-1 leading-relaxed text-muted">{row.detail}</p></div></section>)}</div><div className="mt-5 ml-[52px] flex flex-wrap items-center gap-3"><Button variant="primary" onClick={() => setApplied(!applied)}>{applied ? 'Undo preview adjustment' : 'Accept preview adjustment'}</Button><p role="status" className="text-muted">{applied ? 'Accepted for this view only.' : 'No changes are made to a real training plan.'}</p></div></>;
}

export type Profile = { name: string; email: string; goal: string; reminders: boolean; summaries: boolean; avatar: string };
export function Settings({ profile, save, logout, avatar }: { profile: Profile; save: (profile: Profile) => void; logout: () => void; avatar: ReactNode }) {
  const [draft, setDraft] = useState(profile);
  const [notice, setNotice] = useState('');
  const [security, setSecurity] = useState(false);
  const securityButton = useRef<HTMLButtonElement>(null);
  function submit(event: FormEvent<HTMLFormElement>) { event.preventDefault(); if (!draft.name.trim()) { setNotice('Enter a name before saving.'); return; } save({ ...draft, name: draft.name.trim() }); setNotice('Changes applied for this preview session only.'); }
  function selectAvatar(file: File | undefined) {
    if (!file) return;
    if (!file.type.startsWith('image/') || file.size > 2 * 1024 * 1024) { setNotice('Choose an image under 2 MB.'); return; }
    const reader = new FileReader();
    reader.onload = () => { setDraft(value => ({ ...value, avatar: String(reader.result) })); setNotice('Picture selected. Save preview changes to apply it.'); };
    reader.onerror = () => setNotice('This image could not be read. Try a different file.');
    reader.readAsDataURL(file);
  }
  return <><PageTitle title="Profile & settings" description="Update your demo profile, fitness preferences, and notification settings." /><form onSubmit={submit} className="grid max-w-5xl gap-4 xl:grid-cols-2">
  <section className={`${panel} p-5 sm:p-6`}><h2 className="font-display text-2xl font-semibold">Personal information</h2><div className="my-4 flex flex-wrap items-center gap-4">{draft.avatar && draft.avatar !== profile.avatar ? <img src={draft.avatar} className="size-16 rounded-full object-cover" alt="Selected profile picture" onError={event => { event.currentTarget.hidden = true; setNotice('Could not preview this image.'); }} /> : avatar}<label className="relative inline-flex min-h-11 cursor-pointer items-center rounded-lg border border-stroke bg-raised px-3 font-semibold text-accent focus-within:outline-2 focus-within:outline-accent">Choose profile picture<input type="file" accept="image/*" className="sr-only" aria-label="Choose profile picture" onChange={e => selectAvatar(e.target.files?.[0])} /></label></div><div className="grid gap-4"><label className="grid gap-2">Full name<input className={field} value={draft.name} onChange={e => setDraft({ ...draft, name: e.target.value })} required maxLength={60} /></label><label className="grid gap-2">Email address<input className={field} type="email" value={draft.email} onChange={e => setDraft({ ...draft, email: e.target.value })} required /></label></div></section>
  <section className={`${panel} p-5 sm:p-6`}><h2 className="font-display text-2xl font-semibold">Fitness preferences</h2><label className="my-4 grid gap-2">Primary goal<select className={field} value={draft.goal} onChange={e => setDraft({ ...draft, goal: e.target.value })}>{['Improve exercise form', 'Build strength', 'Train consistently'].map(goal => <option key={goal}>{goal}</option>)}</select></label><h2 className="font-display text-2xl font-semibold">Notifications</h2>{([['reminders','Workout reminders'],['summaries','Weekly progress summaries']] as const).map(([key,label]) => <label key={key} className="flex min-h-11 items-center gap-3"><input type="checkbox" checked={draft[key]} className="size-4 accent-violet-500" onChange={e => setDraft({ ...draft, [key]: e.target.checked })} />{label}</label>)}</section>
  <section className={`${panel} p-5 sm:p-6 xl:col-span-2`}><h2 className="font-display text-2xl font-semibold">Account & security</h2><p className="mt-1 mb-3 text-muted">This preview is not connected to an account or notification service.</p><div className="flex flex-wrap gap-2"><button ref={securityButton} type="button" aria-haspopup="dialog" className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-stroke bg-raised px-4 font-semibold text-accent" onClick={() => setSecurity(true)}><Icon name="settings" size={16} /> Security settings</button><Button icon="logout" onClick={logout}>Log out to demo sign-in</Button></div></section>
  <div className="flex flex-wrap items-center gap-3 xl:col-span-2"><Button type="submit" variant="primary" icon="check">Save preview changes</Button><p role="status" className="text-accent">{notice}</p></div>
  </form>{security && <Dialog title="Security settings" close={() => { setSecurity(false); requestAnimationFrame(() => securityButton.current?.focus()); }}><p className="text-muted">Password changes, sign-in methods, and active sessions aren’t available in the UI prototype. No account or credentials are stored.</p></Dialog>}</>;
}
