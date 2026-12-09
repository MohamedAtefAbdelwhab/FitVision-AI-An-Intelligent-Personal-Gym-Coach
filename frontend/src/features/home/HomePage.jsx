// Purpose: show the initial dashboard placeholder and explain the primary app workflow.
export function HomePage() {
  return (
    <section className="space-y-5">
      <p className="text-sm font-semibold uppercase tracking-widest text-cyan-300">Your personal gym coach</p>
      <h1 className="max-w-2xl text-4xl font-bold">Train with feedback based on your movement.</h1>
      <p className="max-w-2xl text-slate-300">Choose an exercise, review its instructions, and submit a video for a saved form report.</p>
      <a className="inline-block rounded-lg bg-cyan-400 px-5 py-3 font-semibold text-slate-950" href="/exercises">Browse exercises</a>
    </section>
  )
}
