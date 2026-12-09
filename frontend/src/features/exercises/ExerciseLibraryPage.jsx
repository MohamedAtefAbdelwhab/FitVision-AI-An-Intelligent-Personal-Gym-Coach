// Purpose: fetch and display the enabled exercise catalog returned by the backend.
import { useEffect, useState } from 'react'
import { apiRequest } from '../../api/client.js'

export function ExerciseLibraryPage() {
  const [exercises, setExercises] = useState([])
  const [error, setError] = useState('')

  useEffect(() => {
    apiRequest('/exercises')
      .then((result) => setExercises(result.items || []))
      .catch((cause) => setError(cause.message))
  }, [])

  return (
    <section>
      <h1 className="mb-2 text-3xl font-bold">Exercise library</h1>
      <p className="mb-6 text-slate-300">Review instructions and the demonstration before starting an analysis.</p>
      {error && <p role="alert" className="text-amber-300">{error}</p>}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {exercises.map((exercise) => (
          <article key={exercise.key} className="rounded-xl border border-slate-800 bg-slate-900 p-5">
            <h2 className="text-xl font-semibold">{exercise.name}</h2>
            <p className="mt-2 text-sm text-slate-300">{exercise.description}</p>
            {exercise.instructional_video_url && <a className="mt-4 inline-block text-cyan-300" href={exercise.instructional_video_url}>Watch instructions</a>}
          </article>
        ))}
      </div>
      {!error && exercises.length === 0 && <p className="mt-6 text-slate-400">Loading exercise catalog…</p>}
    </section>
  )
}
