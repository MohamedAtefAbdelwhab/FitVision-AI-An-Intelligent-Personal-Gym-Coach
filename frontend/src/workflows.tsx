import { useEffect, useRef, useState, type Dispatch, type FormEvent, type ReactNode, type SetStateAction } from 'react';
import { coachReply, exercises, questions, type Exercise, type Session } from './data';
import { api, liveSocketUrl, type AnalysisRecord, type ExerciseRecord, type WorkoutReportResponse } from './api/client.ts';
import { Tutorial } from './pages';
import { Badge, Button, ExerciseArt, field, Icon, Orb, PageTitle, panel } from './ui';

const analysisSteps = ['Choose exercise', 'Recording guide', 'Choose input', 'Analyze workout'];
const processingSteps = ['Video processing', 'Pose detection', 'Movement analysis', 'Repetition evaluation', 'Report generation'];
type LiveResult = Omit<AnalysisRecord, 'status' | 'created_at'> & { status?: 'completed'; created_at?: string };

function LiveCamera({ exercise, options, complete, upload }: { exercise: Exercise; options: Record<string, string>; complete: (exercise: Exercise, result: AnalysisRecord) => void; upload?: File | null }) {
  const [media, setMedia] = useState<MediaStream | null>(null);
  const [active, setActive] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [cvWaitSeconds, setCvWaitSeconds] = useState(0);
  const [finishing, setFinishing] = useState(false);
  const [frameUrl, setFrameUrl] = useState('');
  const [status, setStatus] = useState('Camera feedback will appear here while you exercise.');
  const [error, setError] = useState('');
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadAttempt, setUploadAttempt] = useState(0);
  const [cameraDevices, setCameraDevices] = useState<MediaDeviceInfo[]>([]);
  const [cameraId, setCameraId] = useState('');
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const socket = useRef<WebSocket | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const interval = useRef<number | null>(null);
  const frameBusy = useRef(false);
  const videoFrameCallback = useRef<number | null>(null);
  const resumeUploadedVideo = useRef<(() => void) | null>(null);
  const stopVideoPlayback = useRef(false);
  const frameUrlRef = useRef('');
  const uploadUrl = useRef('');

  useEffect(() => {
    if (!video.current || !media) return;
    video.current.srcObject = media;
    void video.current.play().catch(() => setError('Allow camera playback in the browser to start live feedback.'));
  }, [media]);
  useEffect(() => {
    if (!upload || media) return;
    uploadUrl.current = URL.createObjectURL(upload);
    if (video.current) video.current.src = uploadUrl.current;
    return () => { if (uploadUrl.current) URL.revokeObjectURL(uploadUrl.current); uploadUrl.current = ''; };
  }, [upload, media]);
  useEffect(() => {
    if (!connecting) return;
    const timer = window.setInterval(() => setCvWaitSeconds(value => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [connecting]);
  useEffect(() => {
    if (!upload) { setUploading(false); return; }
    let mounted = true;
    setUploading(true); setUploadProgress(0); setError('');
    void api.uploadLiveVideo(upload, value => { if (mounted) setUploadProgress(value); })
      .then(() => { if (mounted) { setUploadedFile(upload); setStatus('Video fully uploaded. Start when you are ready for second-by-second feedback.'); } })
      .catch(cause => { if (mounted) setError(cause instanceof Error ? cause.message : 'Could not upload the video.'); })
      .finally(() => { if (mounted) setUploading(false); });
    return () => { mounted = false; };
  }, [upload, uploadAttempt]);
  useEffect(() => {
    if (upload || !navigator.mediaDevices?.enumerateDevices) return;
    let mounted = true;
    const refreshCameras = async () => {
      try {
        const inputs = (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === 'videoinput');
        if (mounted) {
          setCameraDevices(inputs);
          setCameraId(current => inputs.some(device => device.deviceId === current) ? current : inputs[0]?.deviceId ?? '');
        }
      } catch { if (mounted) setCameraDevices([]); }
    };
    void refreshCameras();
    navigator.mediaDevices.addEventListener?.('devicechange', refreshCameras);
    return () => { mounted = false; navigator.mediaDevices.removeEventListener?.('devicechange', refreshCameras); };
  }, [upload]);
  useEffect(() => () => {
    if (interval.current !== null) window.clearInterval(interval.current);
    if (videoFrameCallback.current !== null && video.current) {
      const source = video.current as HTMLVideoElement & { cancelVideoFrameCallback?: (handle: number) => void };
      source.cancelVideoFrameCallback?.(videoFrameCallback.current);
    }
    socket.current?.close();
    stream.current?.getTracks().forEach(track => track.stop());
    if (frameUrlRef.current) URL.revokeObjectURL(frameUrlRef.current);
  }, []);

  async function start() {
    setError(''); setStatus('Requesting camera access…');
    if (!navigator.mediaDevices?.getUserMedia) { setError('Camera access requires HTTPS or localhost in a supported browser.'); return; }
    try {
      const cameraStream = await navigator.mediaDevices.getUserMedia({ video: { ...(cameraId ? { deviceId: { exact: cameraId } } : { facingMode: 'user' }), width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      stream.current = cameraStream; setMedia(cameraStream);
      void navigator.mediaDevices.enumerateDevices().then(devices => setCameraDevices(devices.filter(device => device.kind === 'videoinput'))).catch(() => undefined);
      const ws = new WebSocket(liveSocketUrl(exercise.key, options));
      socket.current = ws; ws.binaryType = 'blob';
      ws.onopen = () => {
        setActive(true); setStatus('Live form feedback is running. Finish the set when you are done.');
        interval.current = window.setInterval(() => {
          const source = video.current, target = canvas.current;
          if (!source || !target || ws.readyState !== WebSocket.OPEN || frameBusy.current || source.videoWidth === 0 || ws.bufferedAmount > 1_000_000) return;
          frameBusy.current = true;
          const width = Math.min(640, source.videoWidth);
          target.width = width; target.height = Math.round(width * source.videoHeight / source.videoWidth);
          target.getContext('2d')?.drawImage(source, 0, 0, target.width, target.height);
          target.toBlob(blob => {
            if (blob && blob.size <= 900_000 && ws.readyState === WebSocket.OPEN) void blob.arrayBuffer().then(bytes => ws.send(bytes)).finally(() => { frameBusy.current = false; });
            else frameBusy.current = false;
          }, 'image/jpeg', 0.72);
        }, 100);
      };
      ws.onmessage = event => {
        if (typeof event.data === 'string') {
          const payload = JSON.parse(event.data) as LiveResult & { type?: string; error_code?: string; message?: string };
          if (payload.type === 'ready') return;
          if (payload.error_code) { setError(payload.message || `Live analysis ended (${payload.error_code}).`); setFinishing(false); setActive(false); return; }
          const record: AnalysisRecord = {
            ...payload, status: 'completed', created_at: payload.created_at || new Date().toISOString(),
            repetitions: payload.repetitions || [], mistakes: payload.mistakes || [], exercise_details: payload.exercise_details || {},
          };
          setStatus('Set complete. Opening your results…'); complete(exercise, record); return;
        }
        const nextUrl = URL.createObjectURL(event.data as Blob);
        if (frameUrlRef.current) URL.revokeObjectURL(frameUrlRef.current);
        frameUrlRef.current = nextUrl; setFrameUrl(nextUrl);
      };
      ws.onerror = () => setError('Could not connect to live analysis. Check that the backend and sign-in service are ready.');
      ws.onclose = event => {
        if (interval.current !== null) { window.clearInterval(interval.current); interval.current = null; }
        setActive(false);
        if (event.code !== 1000 && !finishing) setError('Live connection closed. The backend may still be waiting for authentication.');
        cameraStream.getTracks().forEach(track => track.stop()); stream.current = null; setMedia(null);
      };
    } catch (cause) {
      stream.current?.getTracks().forEach(track => track.stop()); stream.current = null; setMedia(null);
      setError(cause instanceof Error ? cause.message : 'Could not start the live camera.');
    }
  }

  async function startUploadedVideo() {
    const source = video.current;
    if (!upload || !source || uploadedFile !== upload || uploading) return;
    setError(''); setStatus('Preparing video from the beginning…'); setCvWaitSeconds(0); setConnecting(true);
    const startPlayback = (ws: WebSocket) => {
      setConnecting(false); setActive(true);
      setStatus('CV is ready. Processing every video frame; playback may pause while it catches up.');
      const frameVideo = source as HTMLVideoElement & {
        requestVideoFrameCallback?: (callback: (now: number, metadata: unknown) => void) => number;
        cancelVideoFrameCallback?: (handle: number) => void;
      };
      const sendCurrentFrame = () => {
        const target = canvas.current;
        if (!target || ws.readyState !== WebSocket.OPEN || frameBusy.current || source.ended || source.videoWidth === 0) return;
        source.pause();
        frameBusy.current = true;
        const width = Math.min(640, source.videoWidth);
        target.width = width; target.height = Math.round(width * source.videoHeight / source.videoWidth);
        target.getContext('2d')?.drawImage(source, 0, 0, target.width, target.height);
        target.toBlob(blob => {
          if (!blob || blob.size > 900_000 || ws.readyState !== WebSocket.OPEN) {
            frameBusy.current = false;
            stopVideoPlayback.current = true;
            setActive(false);
            setError('A video frame could not be sent completely. Try a lower-resolution video.');
            ws.close();
            return;
          }
          void blob.arrayBuffer().then(bytes => {
            if (ws.readyState === WebSocket.OPEN) ws.send(bytes);
            else { frameBusy.current = false; stopVideoPlayback.current = true; }
          }).catch(() => {
            frameBusy.current = false;
            stopVideoPlayback.current = true;
            setError('A video frame could not be sent. Please retry the analysis.');
            ws.close();
          });
        }, 'image/jpeg', 0.72);
      };
      const scheduleNextFrame = () => {
        if (stopVideoPlayback.current || source.ended || ws.readyState !== WebSocket.OPEN) return;
        if (frameVideo.requestVideoFrameCallback) {
          videoFrameCallback.current = frameVideo.requestVideoFrameCallback(() => {
            videoFrameCallback.current = null;
            sendCurrentFrame();
          });
          return;
        }
        const previousTime = source.currentTime;
        const waitForVideoFrame = () => {
          if (stopVideoPlayback.current || source.ended || ws.readyState !== WebSocket.OPEN) {
            interval.current = null;
            return;
          }
          if (source.currentTime > previousTime + 0.0001) {
            interval.current = null;
            sendCurrentFrame();
            return;
          }
          interval.current = window.setTimeout(waitForVideoFrame, 16);
        };
        interval.current = window.setTimeout(waitForVideoFrame, 16);
      };
      const resume = () => {
        if (stopVideoPlayback.current || source.ended || ws.readyState !== WebSocket.OPEN) return;
        void source.play().then(scheduleNextFrame).catch(() => {
          stopVideoPlayback.current = true;
          setError('Could not continue video playback during analysis.');
          ws.close();
        });
      };
      resumeUploadedVideo.current = resume;
      source.onended = () => {
        stopVideoPlayback.current = true;
        resumeUploadedVideo.current = null;
        if (videoFrameCallback.current !== null) {
          frameVideo.cancelVideoFrameCallback?.(videoFrameCallback.current);
          videoFrameCallback.current = null;
        }
        if (interval.current !== null) { window.clearInterval(interval.current); interval.current = null; }
        if (ws.readyState === WebSocket.OPEN) { setActive(false); setFinishing(true); setStatus('Video finished. Waiting for the remaining CV analysis…'); ws.send('stop'); }
      };
      void source.play().then(scheduleNextFrame).catch(() => { setError('Could not start video playback.'); ws.close(); });
    };
    try {
      stopVideoPlayback.current = false;
      frameBusy.current = false;
      source.pause();
      if (source.currentTime > 0) {
        await new Promise<void>((resolve, reject) => {
          const timeout = window.setTimeout(() => reject(new Error('Could not seek to the beginning of the video.')), 5000);
          source.addEventListener('seeked', () => { window.clearTimeout(timeout); resolve(); }, { once: true });
          source.currentTime = 0;
        });
      } else source.currentTime = 0;
      setStatus('Starting MediaPipe and loading the exercise model…');
      const ws = new WebSocket(liveSocketUrl(exercise.key, options));
      socket.current = ws; ws.binaryType = 'blob';
      ws.onopen = () => { setCvWaitSeconds(0); setStatus('Waiting for the CV model to finish loading…'); };
      ws.onmessage = event => {
        if (typeof event.data === 'string') {
          const payload = JSON.parse(event.data) as LiveResult & { type?: string; error_code?: string; message?: string };
          if (payload.type === 'ready') { startPlayback(ws); return; }
          if (payload.error_code) { setError(payload.message || `Video analysis ended (${payload.error_code}).`); setConnecting(false); setActive(false); setFinishing(false); return; }
          const record: AnalysisRecord = { ...payload, status: 'completed', created_at: payload.created_at || new Date().toISOString(), repetitions: payload.repetitions || [], mistakes: payload.mistakes || [], exercise_details: payload.exercise_details || {} };
          setStatus('Video analysis complete. Opening your results…'); complete(exercise, record); return;
        }
        const nextUrl = URL.createObjectURL(event.data as Blob);
        if (frameUrlRef.current) URL.revokeObjectURL(frameUrlRef.current);
        frameUrlRef.current = nextUrl; setFrameUrl(nextUrl);
        frameBusy.current = false;
        resumeUploadedVideo.current?.();
      };
      ws.onerror = () => { stopVideoPlayback.current = true; source.pause(); setConnecting(false); setError('Could not connect to live video analysis. Check that the backend and sign-in service are ready.'); };
      ws.onclose = () => {
        stopVideoPlayback.current = true; source.pause(); source.onended = null; resumeUploadedVideo.current = null;
        if (videoFrameCallback.current !== null) {
          const frameVideo = source as HTMLVideoElement & { cancelVideoFrameCallback?: (handle: number) => void };
          frameVideo.cancelVideoFrameCallback?.(videoFrameCallback.current);
          videoFrameCallback.current = null;
        }
        if (interval.current !== null) { window.clearInterval(interval.current); interval.current = null; }
        setConnecting(false); setActive(false); setFinishing(false);
      };
    } catch (cause) { setConnecting(false); setError(cause instanceof Error ? cause.message : 'Could not prepare the video.'); }
  }
  function finishSet() {
    const ws = socket.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (interval.current !== null) { window.clearInterval(interval.current); interval.current = null; }
    if (upload) {
      stopVideoPlayback.current = true; video.current?.pause(); resumeUploadedVideo.current = null;
      if (videoFrameCallback.current !== null && video.current) {
        const source = video.current as HTMLVideoElement & { cancelVideoFrameCallback?: (handle: number) => void };
        source.cancelVideoFrameCallback?.(videoFrameCallback.current);
        videoFrameCallback.current = null;
      }
    }
    setActive(false); setFinishing(true); setStatus('Finishing the set and calculating your final scores…'); ws.send('stop');
  }

  return <section className={`${panel} mt-4 p-4 sm:p-5`}>
    <div className="flex flex-wrap items-center justify-between gap-3"><div><h3 className="font-display text-xl font-semibold">{upload ? 'Live video analysis' : 'Live camera coaching'}</h3><p className="mt-1 text-sm text-muted">Python analyzes frames and returns the annotated view with live form feedback.</p></div>
      {!active && !finishing && (upload ? <Button variant="primary" icon={connecting ? 'activity' : uploading ? 'upload' : 'scan'} disabled={connecting || uploadedFile !== upload || uploading} onClick={() => void startUploadedVideo()}>{connecting ? 'Connecting…' : uploading ? uploadProgress < 0 ? 'Connecting securely…' : `Uploading video… ${uploadProgress}%` : uploadedFile === upload ? 'Analyze video live' : 'Upload video to continue'}</Button> : <Button variant="primary" icon="video" onClick={() => void start()}>Start live session</Button>)}
      {active && <Button variant="primary" icon="check" onClick={finishSet}>Finish set</Button>}{finishing && <Badge tone="orange">Finishing…</Badge>}
    </div>
    {!upload && !media && cameraDevices.length > 0 && <label className="mt-4 grid max-w-sm gap-1 text-sm">Camera index / device<select className={field} value={cameraId} onChange={event => setCameraId(event.target.value)}>{cameraDevices.map((device, index) => <option key={device.deviceId} value={device.deviceId}>{device.label || `Camera ${index}`}</option>)}</select></label>}
    {(media || upload) && <div className="mt-4 grid gap-3 lg:grid-cols-2 [&>div]:min-h-0"><div className="h-[min(48vh,360px)] min-h-[220px] overflow-hidden rounded-xl border border-stroke bg-black"><p className="border-b border-stroke px-3 py-2 text-sm font-medium text-muted">{upload ? 'Workout video' : 'Camera preview'}</p><video ref={video} src={upload ? uploadUrl.current || undefined : undefined} autoPlay={!!media} controls={!!upload && !active && !connecting} playsInline muted className="h-full max-h-full min-h-0 w-full object-contain" /></div><div className="h-[min(48vh,360px)] min-h-[220px] overflow-hidden rounded-xl border border-stroke bg-black"><p className="border-b border-stroke px-3 py-2 text-sm font-medium text-muted">Live Python coach feedback</p><canvas ref={canvas} className="hidden" />{frameUrl ? <img src={frameUrl} alt="Live computer-vision feedback with repetition and form annotations" className="h-full max-h-full min-h-0 w-full object-contain" /> : <div className="grid min-h-48 place-items-center p-6 text-center text-sm text-muted">Annotated pose, repetition count, form score, and coaching cues will appear here when analysis starts.</div>}</div></div>}
    {upload && uploadedFile !== upload && uploadProgress >= 0 && <progress aria-label="Video upload progress" value={uploadProgress} max={100} className="mt-3 h-2 w-full overflow-hidden rounded-full bg-raised [&::-webkit-progress-bar]:bg-raised [&::-webkit-progress-value]:bg-[#a664fd] [&::-moz-progress-bar]:bg-[#a664fd]" />}
    <p className="mt-3 text-sm text-muted" role="status">{upload && uploadedFile !== upload ? uploadProgress < 0 ? 'Connecting securely to the backend…' : `Uploading the complete video before analysis starts: ${uploadProgress}%` : status}{upload && connecting && status.startsWith('Waiting for the CV model') ? ` (${cvWaitSeconds}s)` : ''}</p>{error && <div className="mt-2 flex flex-wrap items-center gap-3"><p role="alert" className="text-warning">{error}</p>{upload && !uploading && uploadedFile !== upload && <Button variant="secondary" icon="refresh" onClick={() => setUploadAttempt(value => value + 1)}>Retry upload</Button>}</div>}
  </section>;
}

export function Analysis({ initial, complete, liveComplete }: { initial: Exercise | null; complete: (exercise: Exercise, analysis?: AnalysisRecord, report?: WorkoutReportResponse) => void; liveComplete: (exercise: Exercise, result: AnalysisRecord) => void }) {
  const [step, setStep] = useState(initial ? 1 : 0);
  const [exercise, setExercise] = useState<Exercise | null>(initial);
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState('');
  const [error, setError] = useState('');
  const [demo, setDemo] = useState(false);
  const [drag, setDrag] = useState(false);
  const [progress, setProgress] = useState(0);
  const [analysisStatus, setAnalysisStatus] = useState('');
  const [analysisElapsed, setAnalysisElapsed] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [analysisId, setAnalysisId] = useState('');
  const [exerciseChoices, setExerciseChoices] = useState<Record<string, string[]>>({});
  const [exerciseOptions, setExerciseOptions] = useState<Record<string, string>>({});
  const [inputSource, setInputSource] = useState<'webcam' | 'video'>('webcam');
  const [recording, setRecording] = useState(false);
  const [cameraPending, setCameraPending] = useState(false);
  const camera = useRef<HTMLVideoElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const cameraRequest = useRef(0);
  useEffect(() => {
    let active = true;
    void api.listExercises().then(catalog => {
      if (!active) return;
      const item = catalog.items.find((entry: ExerciseRecord) => entry.key === exercise?.key);
      const choices = item?.option_choices ?? {};
      setExerciseChoices(choices);
      setExerciseOptions(Object.fromEntries(Object.entries(choices).map(([key, values]) => [key, values[0] ?? ''])));
    }).catch(() => { if (active) { setExerciseChoices({}); setExerciseOptions({}); } });
    return () => { active = false; };
  }, [exercise?.key]);
  useEffect(() => {
    if (!file) { setUrl(''); return; }
    const nextUrl = URL.createObjectURL(file);
    setUrl(nextUrl);
    return () => URL.revokeObjectURL(nextUrl);
  }, [file]);
  useEffect(() => {
    if (step !== 3 || !demo) return;
    const timer = window.setInterval(() => setProgress(value => Math.min(100, value + 5)), 165);
    return () => window.clearInterval(timer);
  }, [step, demo]);
  useEffect(() => {
    if (step !== 3 || !isSubmitting || demo) return;
    const timer = window.setInterval(() => setAnalysisElapsed(value => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [step, isSubmitting, demo]);
  useEffect(() => { if (recording && camera.current) camera.current.srcObject = stream.current; }, [recording]);
  useEffect(() => () => {
    cameraRequest.current++;
    if (recorder.current?.state === 'recording') { recorder.current.onstop = null; recorder.current.stop(); }
    stream.current?.getTracks().forEach(track => track.stop());
  }, []);
  function changeStep(next: number) { setStep(next); setError(''); requestAnimationFrame(() => heading.current?.focus()); }
  async function submitVideo() {
    if (!exercise || !file || isSubmitting) return;
    setError('');
    setDemo(false);
    setAnalysisElapsed(0);
    setIsSubmitting(true);
    setAnalysisStatus('Uploading video…');
    changeStep(3);
    try {
      let result = await api.createAnalysis(file, exercise.key, exerciseOptions);
      setAnalysisId(result.analysis_id);
      for (let attempt = 0; result.status !== 'completed' && result.status !== 'failed' && attempt < 300; attempt++) {
        setAnalysisStatus(result.status === 'queued'
          ? attempt >= 5
            ? 'Still queued. Check that the analysis worker is running in a separate backend terminal.'
            : 'Video uploaded. Waiting for the analysis worker…'
          : 'Analyzing the workout video…');
        await new Promise(resolve => window.setTimeout(resolve, 2000));
        result = await api.getAnalysis(result.analysis_id);
      }
      if (result.status === 'failed') throw new Error(`Analysis failed${result.error_code ? ` (${result.error_code})` : ''}. Try a different video or camera angle.`);
      if (result.status !== 'completed') throw new Error('Analysis is taking longer than expected. You can open this workout again from history when it finishes.');
      setAnalysisStatus('Generating your evidence-based report…');
      try {
        const report = await api.createReport(result.analysis_id);
        complete(exercise, result, report);
      } catch {
        // Preserve the completed CV result; the report screen can retry Gemini separately.
        complete(exercise, result);
      }
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : 'The workout could not be analyzed.';
      setError(message);
      setAnalysisStatus('');
    } finally {
      setIsSubmitting(false);
    }
  }
  function useFile(next: File | undefined) {
    if (!next) return;
    if (!(next.type.startsWith('video/') || (!next.type && /\.(mp4|mov|webm)$/i.test(next.name)))) { setError('Choose a supported video file, such as MP4, MOV, or WebM.'); return; }
    if (next.size > 150 * 1024 * 1024) { setError('Videos must be 150 MB or smaller.'); return; }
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
  return <><PageTitle title="Analyze workout" description="Use your webcam or upload one exercise video for computer-vision feedback." /><ol className="mb-5 grid grid-cols-2 gap-2 sm:grid-cols-4">{analysisSteps.map((label, i) => <li key={label} aria-current={step === i ? 'step' : undefined} className={`flex min-h-14 items-center gap-2 rounded-xl border px-3 font-medium ${step === i ? 'border-accent/50 bg-raised text-foreground' : 'border-stroke bg-card text-muted'}`}><span className="grid size-7 shrink-0 place-items-center rounded-lg bg-raised text-accent">{step > i ? <Icon name="check" size={15} /> : i+1}</span>{label}</li>)}</ol>
    <section className={`${panel} p-4 sm:p-6`}>
      <h2 tabIndex={-1} ref={heading} className="font-display text-2xl font-semibold outline-none">{step === 0 ? 'Choose an exercise' : step === 1 ? `How to record ${exercise?.name}` : step === 2 ? 'Choose input source' : demo && progress === 100 ? 'Sample report ready' : analysisStatus || (demo ? 'Previewing sample analysis' : 'Analysis status')}</h2>
      {step === 0 && <><p className="mt-1 text-muted">Select the movement you want to review.</p><div className="my-5 grid gap-2 sm:grid-cols-2 xl:grid-cols-3" role="group" aria-label="Supported exercises">{exercises.map(item => <Button key={item.name} className="justify-start" variant={item === exercise ? 'primary' : 'secondary'} icon="dumbbell" aria-pressed={item === exercise} onClick={() => setExercise(item)}>{item.name}</Button>)}</div><Button variant="primary" disabled={!exercise} onClick={() => changeStep(1)}>Continue <Icon name="right" size={17} /></Button></>}
      {step === 1 && exercise && <><p className="mt-1 text-muted">{exercise.description}</p><div className="my-5 grid gap-4 lg:grid-cols-2"><div className="rounded-xl border border-stroke bg-base p-4"><h3 className="font-semibold">Camera positioning</h3><ul className="mt-2 list-disc space-y-2 pl-5 text-muted"><li>Use a stable camera in a well-lit area.</li><li>Film from the recommended angle and keep the joints being analyzed visible.</li><li>Keep your whole body in frame, including your hands and feet.</li><li>Record one exercise with a clear start and finish.</li></ul>{Object.entries(exerciseChoices).length > 0 && <div className="mt-4"><h4 className="mb-2 font-semibold">Exercise setup</h4><div className="grid gap-3 sm:grid-cols-2">{Object.entries(exerciseChoices).map(([key, values]) => { const labels: Record<string, string> = { view: 'Camera view', style: 'Row style', arm: 'Arm to score' }; const ordered = key === 'view' ? ['side', 'diagonal', 'front'] : values; return <label key={key} className="grid gap-1 text-sm">{labels[key] ?? key.replaceAll('_', ' ')}<select className={field} value={exerciseOptions[key] ?? values[0] ?? ''} onChange={event => setExerciseOptions(current => ({ ...current, [key]: event.target.value }))}>{ordered.map(value => <option key={value} value={value}>{value.replaceAll('-', ' ')}</option>)}</select></label>; })}</div></div>}</div><Tutorial exercise={exercise} /></div><div className="flex flex-wrap gap-2"><Button icon="left" onClick={() => changeStep(0)}>Back</Button><Button variant="primary" onClick={() => changeStep(2)}>Continue to input <Icon name="right" size={17} /></Button></div></>}
      {step === 2 && <><p className="mt-1 text-muted">Choose webcam for live coaching or a video file for upload. Live feedback uses the same Python exercise coach as the camera preview.</p>
        <div className="my-4 grid gap-3 sm:grid-cols-2" role="group" aria-label="Input source"><Button variant={inputSource === 'webcam' ? 'primary' : 'secondary'} icon="video" aria-pressed={inputSource === 'webcam'} onClick={() => setInputSource('webcam')}>Webcam</Button><Button variant={inputSource === 'video' ? 'primary' : 'secondary'} icon="upload" aria-pressed={inputSource === 'video'} onClick={() => setInputSource('video')}>Video file</Button></div>
        {exercise && inputSource === 'webcam' && <LiveCamera exercise={exercise} options={exerciseOptions} complete={liveComplete} />}
        {inputSource === 'video' && <>
        {exercise && file && <LiveCamera exercise={exercise} options={exerciseOptions} complete={liveComplete} upload={file} />}
        <div className="my-5 grid gap-4 lg:grid-cols-2"><div className={`grid content-center justify-items-center gap-3 rounded-xl border border-dashed p-5 text-center ${drag ? 'border-accent bg-raised' : 'border-accent/50 bg-card'}`} onDragOver={e => { e.preventDefault(); if (!recording && !cameraPending) setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={e => { e.preventDefault(); setDrag(false); if (!recording && !cameraPending) useFile(e.dataTransfer.files[0]); }}>
          <span className="grid size-12 place-items-center rounded-xl bg-raised text-accent"><Icon name="upload" /></span><p className="font-semibold">Drag and drop a video</p><p className="text-muted">MP4, MOV or WebM · up to 150 MB</p>
          <div className="flex flex-wrap justify-center gap-2"><label className={`relative inline-flex min-h-11 items-center justify-center rounded-lg border border-stroke bg-raised px-4 font-semibold text-accent focus-within:outline-2 focus-within:outline-accent ${recording || cameraPending ? 'opacity-50' : 'cursor-pointer'}`}>Choose file<input type="file" accept="video/*,.mov,.webm,.mp4" aria-label="Choose workout video" disabled={recording || cameraPending} className="sr-only" onChange={e => { useFile(e.target.files?.[0]); e.target.value = ''; }} /></label><Button icon="video" disabled={cameraPending} onClick={() => { if (recording) recorder.current?.stop(); else void startCamera(); }}>{recording ? 'Stop recording' : cameraPending ? 'Opening camera…' : 'Record with camera'}</Button></div>
          <Button variant="ghost" disabled={recording || cameraPending} onClick={() => { setFile(null); setDemo(true); setError(''); }}>Explore sample session</Button>
        </div><div className="flex min-w-0 flex-col items-center justify-center gap-3 overflow-hidden rounded-xl border border-stroke bg-base p-3">{recording ? <><video ref={camera} autoPlay playsInline muted className="max-h-56 w-full rounded-lg" /><Badge tone="orange">Recording</Badge></> : url && file ? <><span className="font-semibold">Selected video</span><span className="max-w-full break-all text-center text-muted">{file.name} · {(file.size / 1024 / 1024).toFixed(2)} MB</span><div className="flex flex-wrap items-center justify-center gap-2"><Badge>Loaded locally · 100%</Badge><Button variant="ghost" onClick={() => { setFile(null); setError(''); }}>Remove video</Button></div><p className="text-center text-sm text-muted">Preview and live analysis appear above.</p></> : demo && exercise ? <div className="text-center"><div className="h-36"><ExerciseArt index={exercises.indexOf(exercise)} /></div><Badge>Sample session selected</Badge></div> : <p className="p-4 text-center text-muted">Your video preview will appear here.</p>}</div></div>
        {error && <p className="mb-4 text-warning" role="alert">{error}</p>}<div className="flex flex-wrap gap-2"><Button icon="left" disabled={recording || cameraPending || isSubmitting} onClick={() => changeStep(1)}>Back</Button>{demo && <Button variant="primary" icon="scan" disabled={recording || cameraPending || isSubmitting} onClick={() => { setProgress(0); setAnalysisStatus(''); changeStep(3); }}>Run sample preview</Button>}{file && <Button variant="secondary" icon="scan" disabled={recording || cameraPending || isSubmitting} onClick={() => void submitVideo()}>Use standard upload analysis</Button>}</div>
        </>}
      </>}
      {step === 3 && exercise && <><p className="mt-1 text-muted">{demo ? 'This sample is illustrative and is not based on your video.' : analysisId ? `Analysis ID: ${analysisId}` : 'Your upload is being sent to the backend.'}</p><div className="my-5 grid gap-4 md:grid-cols-2"><div className="flex min-h-52 items-center justify-center rounded-xl border border-stroke bg-base p-3">{url ? <video src={url} controls playsInline aria-label="Local workout video" className="max-h-60 w-full rounded-xl" /> : <Orb className="h-44 w-full max-w-sm" />}</div><div className="rounded-xl border border-stroke bg-base p-4">{demo ? <><div className="mb-2 flex justify-between"><span>Sample progress</span><span className="text-accent">{progress}%</span></div><progress aria-label="Sample progress" value={progress} max={100} className="mb-3 h-2 w-full overflow-hidden rounded-full bg-raised [&::-webkit-progress-bar]:bg-raised [&::-webkit-progress-value]:bg-[#a664fd] [&::-moz-progress-bar]:bg-[#a664fd]" /><ol className="space-y-3">{processingSteps.map((item, i) => <li key={item} className={`flex items-center gap-2 ${i > stage ? 'text-muted' : 'text-accent'}`}><Icon name={i < stage ? 'check' : i === stage ? 'activity' : 'clock'} size={16} />{item}<span className="ml-auto text-sm">{i < stage ? 'Done' : i === stage ? 'In progress' : 'Waiting'}</span></li>)}</ol></> : <div role="status" className="flex min-h-40 flex-col items-center justify-center gap-3 text-center"><span className="size-8 animate-spin rounded-full border-2 border-accent border-t-transparent" /><p>{analysisStatus || 'Waiting for the backend…'}</p>{isSubmitting && <p className="text-sm text-muted">Elapsed: {Math.floor(analysisElapsed / 60)}:{String(analysisElapsed % 60).padStart(2, '0')}</p>}{isSubmitting && <p className="text-sm text-muted">Keep this page open while the worker processes the video.</p>}</div>}</div></div>{error && <p className="mb-4 text-warning" role="alert">{error}</p>}<div className="flex flex-wrap gap-2"><Button icon="left" disabled={isSubmitting} onClick={() => changeStep(2)}>Back to video</Button>{demo && <Button variant="primary" disabled={progress < 100} onClick={() => complete(exercise)}>View sample report <Icon name="right" size={16} /></Button>}{error && !demo && file && <Button variant="primary" icon="refresh" disabled={isSubmitting} onClick={() => void submitVideo()}>Try upload again</Button>}</div></>}
    </section></>;
}

export type Message = { id: number; role: 'user' | 'coach'; text: string; time: Date };
const timeLabel = (date: Date) => date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
function Dialog({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} onCancel={event => { event.preventDefault(); close(); }} aria-label={title} className={`${panel} m-auto w-[min(420px,calc(100vw-24px))] p-5 text-foreground shadow-2xl backdrop:bg-black/70`}><div className="mb-3 flex items-center justify-between gap-3"><h2 className="font-display text-2xl font-semibold">{title}</h2><Button variant="ghost" icon="close" aria-label="Close dialog" onClick={close} /></div>{children}</dialog>;
}
export function Coach({ sessions, messages, setMessages, times, setTimes, onAsk, demo = false }: { sessions: Session[]; messages: Message[]; setMessages: Dispatch<SetStateAction<Message[]>>; times: boolean; setTimes: (value: boolean) => void; onAsk?: (question: string, history: Message[]) => Promise<string>; demo?: boolean }) {
  const [draft, setDraft] = useState('');
  const [typing, setTyping] = useState(false);
  const [settings, setSettings] = useState(false);
  const chat = useRef<HTMLDivElement>(null);
  const settingsButton = useRef<HTMLButtonElement>(null);
  useEffect(() => { if (chat.current) chat.current.scrollTop = chat.current.scrollHeight; }, [messages.length, typing]);
  async function send(text: string) {
    const trimmed = text.trim();
    if (!trimmed || typing) return;
    const id = Date.now();
    setMessages(current => [...current, { id, role: 'user', text: trimmed, time: new Date() }]);
    setDraft(''); setTyping(true);
    try {
      const answer = onAsk ? await onAsk(trimmed, messages.slice(-8)) : coachReply(trimmed, sessions);
      setMessages(current => [...current, { id: id + 1, role: 'coach', text: answer, time: new Date() }]);
    } catch (cause) {
      setMessages(current => [...current, { id: id + 1, role: 'coach', text: cause instanceof Error ? cause.message : 'The assistant is unavailable right now.', time: new Date() }]);
    } finally {
      setTyping(false);
    }
  }
  function closeSettings() { setSettings(false); requestAnimationFrame(() => settingsButton.current?.focus()); }
  return <><PageTitle title="AI fitness coach" description={demo ? 'Explore the coach with sample workouts.' : 'Ask Gemini about training and your saved workout history.'} /><section className={`${panel} mx-auto max-w-5xl overflow-hidden`}><header className="flex flex-wrap items-center gap-3 border-b border-stroke bg-shell px-4 py-3 sm:px-6"><span className="grid size-11 shrink-0 place-items-center rounded-xl border border-accent/35 bg-raised text-accent"><Icon name="sparkle" /></span><div className="mr-auto"><h2 className="font-display text-xl font-semibold">FitVision Coach</h2><Badge tone={demo ? 'orange' : 'green'}><span className={`size-1.5 rounded-full ${demo ? 'bg-warning' : 'bg-lime'}`} /> {demo ? 'Preview mode' : 'Gemini connected'}</Badge></div><button ref={settingsButton} className="grid size-11 place-items-center rounded-xl border border-stroke text-accent hover:bg-raised" aria-label="Conversation settings" aria-haspopup="dialog" onClick={() => setSettings(true)}><Icon name="settings" /></button></header>
    <div ref={chat} role="log" aria-label="Coach conversation" className="h-[min(46vh,460px)] min-h-56 space-y-4 overflow-y-auto p-4 sm:p-6"><div className="flex items-start gap-2"><span className="grid size-8 shrink-0 place-items-center rounded-lg bg-raised text-accent"><Icon name="sparkle" size={16} /></span><div className="max-w-[min(85%,620px)] rounded-2xl rounded-tl-sm border border-stroke bg-raised px-4 py-3"><p>أهلاً! أقدر أساعدك في أسئلة التمرين وأراجع تقدمك من جلساتك المسجلة.</p>{demo && <p className="mt-2 text-muted">الردود في وضع المعاينة مبنية على بيانات تجريبية.</p>}</div></div>
    {messages.map(message => <div key={message.id} className={`flex items-start gap-2 ${message.role === 'user' ? 'justify-end' : ''}`}>{message.role === 'coach' && <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-raised text-accent"><Icon name="sparkle" size={16} /></span>}<div className={`max-w-[min(85%,620px)] rounded-2xl border px-4 py-3 ${message.role === 'user' ? 'rounded-tr-sm border-stroke bg-card' : 'rounded-tl-sm border-stroke bg-raised'}`}><span className="sr-only">{message.role === 'user' ? 'You: ' : 'FitVision Coach: '}</span><p className="break-words leading-relaxed">{message.text}</p>{times && <p className="mt-1 text-muted">{timeLabel(message.time)}</p>}</div></div>)}
    {typing && <p className="animate-pulse pl-10 text-accent">Coach is preparing a reply…</p>}</div>
    <div className="border-t border-stroke p-4 sm:p-5"><div className="mb-3 flex flex-wrap gap-2">{questions.map(question => <Button key={question} disabled={typing} onClick={() => void send(question)}>{question}</Button>)}</div><form className="flex gap-2" onSubmit={event => { event.preventDefault(); void send(draft); }}><input className={field} value={draft} onChange={event => setDraft(event.target.value)} aria-label="Message FitVision Coach" placeholder="Ask your coach about training…" maxLength={500} /><Button type="submit" icon="send" variant="primary" disabled={typing || !draft.trim()} aria-label="Send message" /></form></div></section>
    {settings && <Dialog title="Conversation settings" close={closeSettings}><label className="flex min-h-11 items-center gap-3"><input type="checkbox" checked={times} onChange={e => setTimes(e.target.checked)} className="accent-violet-500" /> Show message timestamps</label><Button className="mt-3" disabled={typing || !messages.length} icon="history" onClick={() => { setMessages([]); closeSettings(); }}>Clear preview conversation</Button></Dialog>}</>;
}

export function Plan() {
  const [applied, setApplied] = useState(false);
  const rows = [
    { title: 'Original plan', body: 'Squat strength session', time: '5:30 PM · 35 min', detail: '3 working sets at moderate intensity, followed by mobility.', icon: 'calendar', style: 'border-stroke bg-raised', tone: 'purple', status: 'Original' },
    { title: 'AI adjustment', body: 'Reduce load and focus on knee tracking', time: 'Before today’s session', detail: 'Example reason: the previous Squat session flagged knee tracking and the user reported fatigue.', icon: 'sparkle', style: 'border-warning/35 bg-warning/5', tone: 'orange', status: 'Suggestion' },
    { title: 'Updated plan', body: 'Technique-first Squat session', time: '5:30 PM · 25 min', detail: '2 sets of slow bodyweight squats at light intensity, followed by mobility.', icon: 'check', style: 'border-lime/30 bg-lime/10', tone: 'green', status: applied ? 'Accepted in preview' : 'Awaiting review' },
  ] as const;
  return <><PageTitle title="Adaptive fitness plan" description="A timeline concept for training adjustments based on recent sessions and your feedback."><Badge>Future feature</Badge></PageTitle><div className="relative max-w-3xl space-y-4 before:absolute before:top-8 before:bottom-10 before:left-[19px] before:w-px before:bg-stroke">{rows.map(row => <section key={row.title} className="relative flex items-start gap-3 sm:gap-4"><span className={`grid size-10 shrink-0 place-items-center rounded-xl border ${row.style}`}><Icon name={row.icon} size={18} className={row.tone === 'green' ? 'text-lime' : row.tone === 'orange' ? 'text-warning' : 'text-accent'} /></span><div className={`${panel} min-w-0 flex-1 p-4 sm:p-5 ${row.style}`}><div className="flex flex-wrap items-center justify-between gap-2"><h2 className="font-display text-xl font-semibold">{row.title}</h2><Badge tone={row.tone}>{row.status}</Badge></div><p className="mt-2 text-muted">{row.time}</p><p className="mt-1 font-semibold">{row.body}</p><p className="mt-1 leading-relaxed text-muted">{row.detail}</p></div></section>)}</div><div className="mt-5 ml-[52px] flex flex-wrap items-center gap-3"><Button variant="primary" onClick={() => setApplied(!applied)}>{applied ? 'Undo preview adjustment' : 'Accept preview adjustment'}</Button><p role="status" className="text-muted">{applied ? 'Accepted for this view only.' : 'No changes are made to a real training plan.'}</p></div></>;
}

export type Profile = { name: string; email: string; goal: string; reminders: boolean; summaries: boolean; avatar: string };
export function Settings({ profile, save, logout, avatar, demo = false }: { profile: Profile; save: (profile: Profile) => boolean; logout: () => void; avatar: ReactNode; demo?: boolean }) {
  const [draft, setDraft] = useState(profile);
  const [notice, setNotice] = useState('');
  const [security, setSecurity] = useState(false);
  const securityButton = useRef<HTMLButtonElement>(null);
  function submit(event: FormEvent<HTMLFormElement>) { event.preventDefault(); if (!draft.name.trim()) { setNotice('Enter a name before saving.'); return; } const saved = save({ ...draft, name: draft.name.trim() }); setNotice(saved ? 'Profile saved in this browser for this account.' : 'Changes apply only until you close this page because browser storage is unavailable.'); }
  async function selectAvatar(file: File | undefined) {
    if (!file) return;
    if (!file.type.startsWith('image/') || file.size > 8 * 1024 * 1024) { setNotice('Choose an image under 8 MB.'); return; }
    const source = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = source;
      await image.decode();
      const scale = Math.min(1, 480 / Math.max(image.naturalWidth, image.naturalHeight));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Image preview is unavailable.');
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      setDraft(value => ({ ...value, avatar: canvas.toDataURL('image/jpeg', 0.78) }));
      setNotice('Picture selected. Save to keep it on this device.');
    } catch {
      setNotice('This image could not be opened. Try another JPG, PNG, or WebP image.');
    } finally {
      URL.revokeObjectURL(source);
    }
  }
  return <><PageTitle title="Profile & settings" description="Manage your profile and FitVision account preferences." /><form onSubmit={submit} className="grid max-w-5xl gap-4 xl:grid-cols-2">
  <section className={`${panel} p-5 sm:p-6`}><h2 className="font-display text-2xl font-semibold">Personal information</h2><div className="my-4 flex flex-wrap items-center gap-4">{draft.avatar ? <img src={draft.avatar} className="size-16 rounded-full object-cover" alt="Selected profile picture" /> : avatar}<label className="relative inline-flex min-h-11 cursor-pointer items-center rounded-lg border border-stroke bg-raised px-3 font-semibold text-accent focus-within:outline-2 focus-within:outline-accent">Choose profile picture<input type="file" accept="image/*" className="sr-only" aria-label="Choose profile picture" onChange={e => { void selectAvatar(e.target.files?.[0]); e.currentTarget.value = ''; }} /></label><span className="text-sm text-muted">Saved in this browser only</span></div><div className="grid gap-4"><label className="grid gap-2">Full name<input className={field} value={draft.name} onChange={e => setDraft({ ...draft, name: e.target.value })} required maxLength={60} /></label><label className="grid gap-2">Email address<input className={field} type="email" value={draft.email} onChange={e => setDraft({ ...draft, email: e.target.value })} required /></label></div></section>
  <section className={`${panel} p-5 sm:p-6`}><h2 className="font-display text-2xl font-semibold">Fitness preferences</h2><label className="my-4 grid gap-2">Primary goal<select className={field} value={draft.goal} onChange={e => setDraft({ ...draft, goal: e.target.value })}>{['Improve exercise form', 'Build strength', 'Train consistently'].map(goal => <option key={goal}>{goal}</option>)}</select></label><h2 className="font-display text-2xl font-semibold">Notifications</h2>{([['reminders','Workout reminders'],['summaries','Weekly progress summaries']] as const).map(([key,label]) => <label key={key} className="flex min-h-11 items-center gap-3"><input type="checkbox" checked={draft[key]} className="size-4 accent-violet-500" onChange={e => setDraft({ ...draft, [key]: e.target.checked })} />{label}</label>)}</section>
  <section className={`${panel} p-5 sm:p-6 xl:col-span-2`}><h2 className="font-display text-2xl font-semibold">Account & security</h2><p className="mt-1 mb-3 text-muted">{demo ? 'You are exploring sample data without an account.' : 'Profile changes are saved in this browser. Password and account security settings are not available yet.'}</p><div className="flex flex-wrap gap-2"><button ref={securityButton} type="button" aria-haspopup="dialog" className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-stroke bg-raised px-4 font-semibold text-accent" onClick={() => setSecurity(true)}><Icon name="settings" size={16} /> Security settings</button><Button icon="logout" onClick={logout}>{demo ? 'Return to sign in' : 'Sign out'}</Button></div></section>
  <div className="flex flex-wrap items-center gap-3 xl:col-span-2"><Button type="submit" variant="primary" icon="check">Save changes</Button><p role="status" className="text-accent">{notice}</p></div>
  </form>{security && <Dialog title="Security settings" close={() => { setSecurity(false); requestAnimationFrame(() => securityButton.current?.focus()); }}><p className="text-muted">{demo ? 'This preview has no signed-in account.' : 'Your session is managed securely by FitVision. Password changes, Google linking, and active-session management are not available in the UI yet.'}</p></Dialog>}</>;
}


