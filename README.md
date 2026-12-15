<div align="center">

<img src="frontend/public/fitvision-hero.png" alt="FitVision AI" width="100%" />

# FitVision AI

### An intelligent personal gym coach that watches your form, counts your reps, and tells you how to fix them.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React_19-20232A?logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-7C3AED)
![Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?logo=googlegemini&logoColor=white)

[Features](#-features) · [Exercises](#-supported-exercises) · [How it works](#-how-it-works) · [Quick start](#-quick-start) · [API](#-api-overview)

</div>

---

## Overview

FitVision AI turns an ordinary camera into a form coach. Record a set or train live in front of your webcam, and the app uses **computer vision (MediaPipe Pose)** to track your joints, **count real repetitions**, score each rep, and point out exactly what went wrong, such as elbows drifting, torso swinging, or a half-range curl.

The exercise logic is **rule-based and explainable**: every score comes from measurable joint angles, not a black box. An optional **Gemini-powered assistant** then explains your saved results in plain language and can read a short report aloud. It never invents numbers; it only explains what the vision pipeline measured.

> **Privacy by design:** uploaded videos are deleted as soon as the analysis finishes, and live sessions are never recorded. Only the numeric results are stored.

## ✨ Features

| | |
|---|---|
| 🎯 **Strict rep counting** | A rep is counted only when it passes range-of-motion and form gates, so half-reps and swinging don't inflate your numbers. |
| 📹 **Two ways to train** | Upload a recorded video, or use the live webcam mode with an annotated skeleton and on-screen cues. |
| 📊 **Per-rep scoring** | Each rep gets a form score plus the rules that cost you points (range, stability, tempo, posture). |
| 🧠 **AI assistant** | Gemini explains your results, answers training questions, and writes post-workout reports from your stored data. |
| 🔊 **Spoken reports** | Optional text-to-speech for your workout summary. |
| 📈 **Progress dashboard** | History and trends across exercises and sessions. |
| 🔐 **Secure accounts** | Email/password and Google sign-in, Argon2 password hashing, revocable server-side sessions, and CSRF protection. |
| ⚙️ **Background processing** | Uploads are queued and processed by a separate worker, so the API stays responsive. |

## 🏋️ Supported exercises

| Exercise | Focus |
|---|---|
| Biceps Curl | Biceps, brachialis |
| Dumbbell Lateral Raise | Deltoids, upper traps |
| Dumbbell Shoulder Press | Deltoids, triceps |
| Bent-Over Dumbbell Row | Lats, rhomboids, rear deltoids |
| Triceps Pushdown | Triceps |
| Push-up | Chest, triceps, anterior deltoids |
| Abs Side Bend | Obliques |

Each exercise keeps its **own independent scoring rules**. The backend wraps them behind one common result format, so new exercises can be added without touching the others.

### 📸 Camera tips for accurate results

- Keep your **whole body visible**, or at least shoulders, hips and the working arm. Step back from a laptop webcam.
- Film **curls, triceps and push-ups from the side**, and **lateral raises and presses from the front**.
- At the start of a set, **stand still for 2 to 3 seconds** with your arms relaxed. The coach uses this moment to learn your natural posture.
- Use good lighting and a plain background.

## 🧩 How it works

```mermaid
flowchart LR
    U[Browser<br/>React + TypeScript] -->|REST + cookies| API[FastAPI]
    U -->|WebSocket<br/>JPEG frames| API
    API --> DB[(PostgreSQL)]
    API -->|queue job| DB
    W[Background worker] -->|claims job| DB
    W --> CV[Exercise adapters<br/>MediaPipe Pose]
    API -->|live session| CV
    CV -->|common result format| DB
    API -.->|stored results only| G[Gemini]
```

1. **Upload path:** the browser sends a video to the API, which saves a queued job. The worker picks it up, runs the exercise adapter, stores the result, and deletes the video.
2. **Live path:** the browser streams webcam frames over a WebSocket. A per-session process analyses them and streams back annotated frames, then saves the final result.
3. **AI path:** Gemini only receives the stored results of the signed-in user, never raw video.

All exercises return the same envelope (`total_reps`, `overall_score`, per-rep details, grouped mistakes and exercise-specific details), which keeps the API, dashboard and assistant independent of any single exercise.

## 🚀 Quick start

### Prerequisites

- **Python 3.10+** (3.12 recommended)
- **Node.js 20.19+** (or 22.12+)
- **PostgreSQL 15+**
- A webcam (for live mode)

### 1. Clone

```bash
git clone https://github.com/MohamedAtefAbdelwhab/FitVision-AI-An-Intelligent-Personal-Gym-Coach.git
cd FitVision-AI-An-Intelligent-Personal-Gym-Coach
```

### 2. Create the database

```sql
CREATE USER fitvision WITH PASSWORD 'change-me';
CREATE DATABASE fitvision OWNER fitvision;
```

### 3. Backend

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python -c "import secrets; print(secrets.token_hex(32))"   # paste into CSRF_SECRET
.\.venv\Scripts\python -m alembic upgrade head
```

macOS / Linux: use `python3 -m venv .venv`, `source .venv/bin/activate`, and `cp .env.example .env`.

### 4. Run the three processes

Open three terminals:

```powershell
# 1. API  (http://127.0.0.1:8000, docs at /docs)
cd backend
.\.venv\Scripts\python -m uvicorn app.main:app --reload

# 2. Worker  (processes uploaded videos, keep it running)
cd backend
.\.venv\Scripts\python -m app.jobs.worker

# 3. Frontend  (http://localhost:5173)
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**, create an account, and start training. On Windows, `start-local.ps1` can launch everything for you.

> **Important:** if an upload stays on "queued", the worker (terminal 2) isn't running.

### Configuration

Copy `backend/.env.example` to `backend/.env`. Never commit it.

| Variable | Required | Purpose |
|---|---|---|
| `DATABASE_URL` | ✅ | PostgreSQL connection string |
| `CSRF_SECRET` | ✅ | 64-character random secret for CSRF protection |
| `GOOGLE_CLIENT_ID` | optional | Enables Google sign-in (backend verification) |
| `GEMINI_API_KEY` | optional | Enables the AI assistant, reports and spoken reports |
| `FRONTEND_ORIGIN` | ✅ | Allowed browser origin (default `http://localhost:5173`) |
| `COOKIE_SECURE` | production | Must be `true` behind HTTPS |
| `MAX_UPLOAD_MB` | optional | Upload size limit (default 150) |

For Google sign-in, set the **same OAuth Web client ID** in `backend/.env` (`GOOGLE_CLIENT_ID`) and `frontend/.env.local` (`VITE_GOOGLE_CLIENT_ID`), and add `http://localhost:5173` as an authorized JavaScript origin in Google Cloud. Restart both servers afterwards.

### Try an exercise without the website

```bash
cd backend
python app/cv/exercises/biceps_curl/legacy.py
```

Every exercise script can also run standalone with a webcam or video file, which is handy for tuning rules.

## 🔌 API overview

Interactive docs: `http://127.0.0.1:8000/docs`

| Area | Endpoints |
|---|---|
| Auth | `GET /auth/csrf` · `POST /auth/register` · `POST /auth/login` · `POST /auth/google` · `POST /auth/logout` · `GET /auth/me` |
| Exercises | `GET /exercises` |
| Analyses | `POST /analyses` · `GET /analyses` · `GET /analyses/{id}` · `DELETE /analyses/{id}` |
| Live | `WS /live/{exercise_key}` |
| Dashboard | `GET /dashboard` |
| AI | assistant, report and text-to-speech endpoints |

All routes are prefixed with `/api/v1`. Private data is always scoped to the signed-in user on the server.

## 🗂️ Project structure

```text
.
├── backend/
│   ├── app/
│   │   ├── api/            REST + WebSocket routes
│   │   ├── core/           settings, security helpers
│   │   ├── cv/             exercise adapters, registry, live runtime
│   │   │   └── exercises/  one package per exercise (independent scoring)
│   │   ├── db/ models/     SQLAlchemy base and tables
│   │   ├── integrations/   Gemini text + speech
│   │   ├── jobs/           background worker
│   │   ├── schemas/        request/response models
│   │   └── services/       auth, analysis, dashboard, reports, assistant
│   ├── alembic/            database migrations
│   └── tests/
├── frontend/               React 19 + Vite + Tailwind CSS v4
├── docs/                   architecture, auth/data notes, team split
└── start-local.ps1         one-command local launcher (Windows)
```

## 🧪 Testing

```bash
cd backend && python -m pytest        # backend tests
cd frontend && npm run build          # type-check and production build
```

## 🛠️ Troubleshooting

| Symptom | Fix |
|---|---|
| Upload stays on *queued* | Start the worker: `python -m app.jobs.worker` |
| `connection refused` on port 5432 | PostgreSQL isn't running. Start the service. |
| `npm` / `psql` not recognized | Install it, then open a **new** terminal so the PATH refreshes. |
| Sign-up fails with a CSRF error | `CSRF_SECRET` in `backend/.env` is empty. |
| Google button shows a setup notice | Set `VITE_GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_ID`, then restart both servers. |
| Reps are missed or miscounted | Check the camera angle, show your whole body, and hold still for a moment at the start. |

## 🗺️ Roadmap

- [ ] Account settings: link Google to an existing account, change password, manage sessions
- [ ] Password recovery
- [ ] Mobile-friendly layout / installable app
- [ ] More exercises (squat, lunge, deadlift)
- [ ] Docker setup and CI pipeline
- [ ] Stronger limits on sign-in attempts

## ⚠️ Disclaimer

FitVision AI gives general technique feedback and is **not medical advice**. Stop if you feel pain, and consult a qualified professional for injuries or health conditions.

---

<div align="center">

Built as a graduation project. Every rep counts. 💜

</div>
