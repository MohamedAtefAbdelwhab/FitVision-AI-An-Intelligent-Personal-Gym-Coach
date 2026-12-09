// Purpose: define top-level page routes and the shared FitVision navigation shell.
import { Link, Route, Routes } from 'react-router-dom'
import { ExerciseLibraryPage } from './features/exercises/ExerciseLibraryPage.jsx'
import { HomePage } from './features/home/HomePage.jsx'

export default function App() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 px-6 py-4">
        <nav className="mx-auto flex max-w-6xl items-center justify-between">
          <Link className="text-xl font-bold text-cyan-300" to="/">FitVision</Link>
          <div className="flex gap-5 text-sm text-slate-300">
            <Link to="/exercises">Exercises</Link>
            <Link to="/assistant">Assistant</Link>
          </div>
        </nav>
      </header>
      <main className="mx-auto max-w-6xl px-6 py-10">
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/exercises" element={<ExerciseLibraryPage />} />
          <Route path="*" element={<p>Page coming soon.</p>} />
        </Routes>
      </main>
    </div>
  )
}
