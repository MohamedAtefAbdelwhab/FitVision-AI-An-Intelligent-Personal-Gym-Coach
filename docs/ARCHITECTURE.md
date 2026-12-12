# FitVision Architecture

This document describes the checked-in project as it exists on the local `ramez/lateral-raises` branch. It separates working code from planned integration so the architecture is useful during development rather than describing an ideal system as if it were already finished.

## 1. Product at a glance

FitVision is a React application and Python API for reviewing exercise technique. Exercise-specific computer-vision scripts produce measurable results; backend services store and present those results. Gemini can explain saved results, but it does not inspect the video or decide the repetition count.

The current source has two analysis paths:

1. **Video upload:** browser → FastAPI → temporary video + PostgreSQL analysis/queue row → background worker → exercise adapter → saved result. The worker removes the temporary video after processing.
2. **Live camera:** browser sends JPEG frames over a WebSocket → live session/child process → annotated frames and final result → PostgreSQL. The video itself is not stored.

These paths use the same PostgreSQL database as authentication. The local SQLite file from the earlier prototype is retained as a backup and is no longer the active store.

## 2. Repository map

```text
repository/
├── backend/                 Python API, CV integration, auth foundation, worker
├── frontend/                React + TypeScript application
├── docs/                    Architecture, auth/data notes, team ownership
├── UI UX/                   Separate UI/UX design artifact; not imported by frontend code
├── requirements.txt         Root-level Python dependency entry point (inspect before use)
└── README.md                Repository overview
```

### Backend file map

```text
backend/
├── .env.example             Names and examples for backend environment settings
├── requirements.txt         Backend Python dependencies
├── alembic.ini              Alembic migration configuration
├── alembic/
│   ├── env.py               Connects Alembic to app settings and SQLAlchemy metadata
│   ├── script.py.mako       Template used to create migration files
│   └── versions/
│       └── 20261211_0001_auth_foundation.py  Creates user/session/OAuth tables
└── app/
    ├── main.py              Creates FastAPI app, CORS policy, health check, API mount
    ├── api/
    │   ├── dependencies.py  Shared current-user and CSRF dependencies
    │   └── v1/
    │       ├── router.py    Registers version 1 route groups
    │       └── routes/
    │           ├── auth.py       Register, login, Google, session, logout endpoints
    │           ├── exercises.py  Exercise catalog and adapter availability
    │           ├── analyses.py  Upload, list, fetch, delete analysis endpoints
    │           ├── live.py      WebSocket endpoint for webcam frame streaming
    │           ├── dashboard.py User dashboard endpoint
    │           └── ai.py        Reports, report audio, fitness assistant endpoints
    ├── core/
    │   ├── config.py        Reads and validates environment configuration
    │   └── security.py      Signs and verifies CSRF tokens
    ├── db/
    │   ├── base.py          SQLAlchemy declarative model base
    │   └── session.py       PostgreSQL engine and request-scoped DB sessions
    ├── models/
    │   ├── user.py          User/account record
    │   ├── auth_session.py  Revocable server-side browser session
    │   └── oauth_account.py External identity link, currently Google
    ├── schemas/
    │   ├── auth.py          Auth request/response validation
    │   ├── ai.py            Structured report and evidence contracts
    │   └── assistant.py     Assistant response and context contracts
    ├── services/
    │   ├── auth_service.py      Password, Google identity, and session rules
    │   ├── analysis_service.py  Coordinates analysis store and adapter
    │   ├── analysis_store.py    PostgreSQL result persistence and durable MVP queue
    │   ├── dashboard_service.py Aggregates saved results for dashboard
    │   ├── report_service.py    Converts stored analysis facts into a report
    │   └── assistant_service.py Answers questions using supplied user-scoped facts
    ├── jobs/
    │   └── worker.py        Claims PostgreSQL queue rows and processes uploaded videos
    ├── integrations/
    │   ├── gemini.py        Backend-only Gemini structured text client
    │   └── gemini_tts.py    Backend-only report speech generation
    └── cv/
        ├── contracts.py     Shared typed result and analysis-error structures
        ├── base.py          Shared adapter behavior and child-process execution
        ├── registry.py      Maps exercise keys to adapters
        ├── runner.py        Child process entry point; isolates legacy CV scripts
        ├── live.py          Live-mode bridge used by the child process
        ├── live_session.py  Starts/stops live child process and passes frames/results
        ├── notebook.py      Notebook/source utility; not the API request path
        └── exercises/       One folder per exercise; each adapter wraps its own rules
```

Each `cv/exercises/<exercise>/adapter.py` connects one exercise to the shared adapter contract. `legacy.py` (or, for shoulder press, its helper modules) contains the exercise's original logic. Keep exercise-specific rules in that exercise folder; don't replace them with a generic scorer. The push-up source is named `legcy.py` in this branch, so check its adapter/import before renaming it.

### Frontend file map

```text
frontend/
├── package.json            Vite/React scripts and dependencies
├── vite.config.ts          Vite development proxy and React/Tailwind plugins
├── vite.config.js          Additional Vite config file; check which config the CLI loads
├── index.html              Browser entry document
├── public/                 Static icon and hero image
└── src/
    ├── main.tsx            Mounts the React application
    ├── App.tsx              Page state, navigation, loading API data, demo fallback
    ├── api/client.ts        Typed HTTP requests and live WebSocket URL construction
    ├── data.ts              Exercise/sample/demo data
    ├── pages.tsx            Dashboard, library, history, progress, report page views
    ├── workflows.tsx        Analysis, coach, plan, and settings interactions
    ├── ui.tsx               Shared visual components and UI helpers
    ├── styles.css           Application style layer
    ├── index.css            Global/base styles
    └── vite-env.d.ts        Vite TypeScript environment declarations
```

The sign-in screen in `App.tsx` is still a UI preview. It explicitly does not call the auth API. `api/client.ts` also does not yet bootstrap/send CSRF tokens, so the UI is not an authenticated client yet.

## 3. Request and processing flow

### Upload analysis

1. `frontend/src/workflows.tsx` gathers a video and exercise choice.
2. `frontend/src/api/client.ts` sends multipart form data to `POST /api/v1/analyses`.
3. `routes/analyses.py` validates exercise key, extension/content type, nonempty file, and configured size cap, then writes a random-named temporary file.
4. `AnalysisService` validates exercise options and asks `PostgresAnalysisStore` to save a queued row and local video path.
5. `worker.py` claims a queued row, calls the registered adapter, then saves a normalized result.
6. `base.py` invokes `runner.py` in a separate Python process. The adapter preserves each legacy script's native assessment and maps it to `ExerciseResult`.
7. The worker deletes the uploaded video on completion/failure. A crashed worker is handled by stale-job recovery.
8. Frontend polls analysis status and can request report/dashboard/assistant data.

The MVP queue is the `analyses` table, not a separate broker or job table: one uploaded analysis creates one queued row. Workers claim rows with PostgreSQL `FOR UPDATE SKIP LOCKED`, so concurrent workers can take different jobs. Start the worker separately from the API (`python -m app.jobs.worker` from `backend/`). A broker or separate job table may be appropriate later if retries, scheduling, or multiple job types become requirements.

### Live camera

1. The browser opens `liveSocketUrl(...)` and sends JPEG frames as binary WebSocket messages.
2. `routes/live.py` checks the exercise/session, forwards frames to `LiveSession`, and sends annotated frames back.
3. `cv/live_session.py` manages the child process; `cv/live.py`/`runner.py` adapt a legacy camera loop to WebSocket frames.
4. On stop, the final result is saved to PostgreSQL without video content.

### Gemini report and assistant

The AI routes load completed analysis/history through backend services. `report_service.py` builds an evidence-bounded prompt and validates cited evidence IDs in the response schema. `assistant_service.py` receives a bounded history list from its caller and rejects references to IDs it was not given. `gemini.py` and `gemini_tts.py` own provider calls; API keys stay on the backend. This is explanatory text/audio after analysis, not real-time CV coaching.

## 4. Authentication and ownership boundary

The auth slice is implemented separately from the analysis data store:

- Passwords are hashed using Argon2; raw passwords are not persisted.
- Google ID tokens are verified server-side against the configured client ID. Provider tokens are not stored.
- Browser auth uses an opaque random `HttpOnly` session cookie. PostgreSQL stores a digest so sessions can be revoked.
- Mutating browser auth routes require a signed double-submit CSRF cookie/header pair.
- Alembic has an initial migration for users, auth sessions, and OAuth accounts.

**Integration status:** HTTP analysis, dashboard, and AI routes use shared `api.dependencies.get_current_user`; upload/delete/report/audio/assistant mutations require CSRF validation. The live WebSocket resolves the same session cookie and checks browser `Origin` against `FRONTEND_ORIGIN`. Analyses now reference PostgreSQL users with a UUID foreign key. The frontend bootstraps CSRF, restores a session with `/auth/me`, supports email/password and Google sign-in, attaches CSRF to mutation requests, and calls logout. Google Identity Services sends an ID token to the backend, which validates the signature and configured audience before issuing FitVision's own session cookie. Local Google sign-in still requires the same Web client ID in frontend/backend environment files and the frontend origin to be registered in Google Cloud. The local PostgreSQL database and migrations are applied on the current development machine. Password recovery is not connected, and the account/profile editing screen remains a local preview. Do not accept a user ID supplied by the browser as proof of ownership.

## 5. DBMS: PostgreSQL and the legacy SQLite file

A **DBMS** is the software that stores and manages database records. SQLite and PostgreSQL are both relational DBMSs and both use SQL; they have different deployment and concurrency models.

| | SQLite | PostgreSQL |
|---|---|---|
| Runs as | Embedded library; data usually lives in one local file | Separate database server/service |
| Good fit | Small local prototypes, single-user tools, demos, simple tests | Multi-user web apps, concurrent API/worker access, shared server/managed hosting |
| Setup | Very easy; Python includes SQLite support | Requires local PostgreSQL or a hosted instance and a connection string |
| Concurrent writes | Can serialize writers; file and deployment placement matter | Designed for concurrent clients and transactions |
| Hosting/multiple app instances | Sharing one local file across instances is awkward and often unsafe | Clients connect to a shared server; managed options include Neon |

**Why PostgreSQL was chosen for auth:** this app is intended to have accounts, multiple users, sessions, analyses and background processing. A shared server DB gives the API and worker one consistent data source, supports concurrent requests better, and maps to a later managed PostgreSQL service. It also matches the checked-in SQLAlchemy/Alembic auth foundation. PostgreSQL is not automatically more secure or always necessary; configuration, permissions, backups, migrations, and query design still matter.

**Why SQLite existed:** `analysis_store.py` originally used a local SQLite file as a quick persistence/queue implementation for the CV integration. That file is not the active application database now. On this workstation, its two completed rows were copied once to PostgreSQL; the source file remains as a backup and is ignored by Git. Fresh checkouts without that legacy file do not need a data-copy step.

**Current state:** the active backend uses PostgreSQL for users, sessions, analyses, dashboard facts, and the MVP queue. SQLAlchemy and Alembic own schema mapping and changes. `PostgresAnalysisStore` is the repository boundary so routes, worker, and dashboard share one database contract. Neon remains a possible hosted PostgreSQL deployment, not a different DBMS.

### Analysis record and queue lifecycle

| Field/group | Purpose |
|---|---|
| `id`, `user_id` | UUID record identity and foreign key to the account that owns it |
| `exercise_key`, `source_type` | Exercise and `upload`, `live`, or `unknown` legacy source |
| `status`, `video_path`, `started_at`, `completed_at`, `error_code` | Worker lifecycle and temporary upload location |
| `options`, `result` | PostgreSQL JSONB for exercise-specific input/output while common status and ownership stay typed |

An uploaded row moves through `queued → processing → completed` or `failed`. The worker selects one queued row in a transaction with `FOR UPDATE SKIP LOCKED`, updates it to `processing`, and commits; this prevents two workers from claiming the same row. Completed live sessions are inserted directly as `completed` and have no video path. On success or failure, the upload path is cleared from the row and the worker deletes the temporary file. The MVP has no retries: a stale processing row becomes failed during recovery.

## 6. What is implemented vs. next

| Area | Present in this branch | Still needed |
|---|---|---|
| Exercise CV | Exercise folders, adapters, registry, shared result envelope, child-process runner | Validate each adapter against representative videos; confirm availability and output correctness |
| Upload worker | Temporary upload checks, PostgreSQL queue, worker, stale-job recovery, cleanup | Resource limits, end-to-end verification, retry policy |
| Live | WebSocket frame/result plumbing, cookie identity, configured-Origin check, PostgreSQL persistence | Browser-to-API integration and camera validation |
| Authentication | PostgreSQL models/migration, email/password and Google backend endpoints, sessions/CSRF, shared private-route dependency; frontend email/password flow | Google UI, password recovery, rate limits, verification/recovery policy, deployment setup |
| Analyses/dashboard | PostgreSQL model/store and user-scoped routes/dashboard | Verify ownership and queue behavior under concurrent workers |
| Gemini | Report, TTS, assistant services/routes | Configure key/models; persist report/audio as needed; verify API compatibility and generated output |
| Frontend | React UI, demo mode, API client, email/password auth and CSRF session handling | Google UI, persisted profile editing, live browser flow validation, remaining account UX |

## 7. Local system requirements

For the current source, run the API and upload worker in separate terminals from `backend/`. The frontend runs separately from `frontend/`. Local authentication requires PostgreSQL plus `DATABASE_URL`, `CSRF_SECRET`, and optionally `GOOGLE_CLIENT_ID`; apply Alembic migrations before calling DB-backed auth routes. Gemini features require `GEMINI_API_KEY`. Local webcam/video functionality also depends on OpenCV/MediaPipe compatibility with the Python and operating system in use.

The exact setup commands and environment variable names should be kept in `README.md` and `.env.example`; do not commit real credentials or uploaded videos.

## 8. Development rules

1. Keep API routes thin: validate/authorize, call a service, return a response schema.
2. Keep persistence behind a repository/store boundary; never embed SQL in routes or CV routines.
3. Scope every private read/write to the authenticated user from the server session.
4. Never permanently store raw uploaded exercise videos for this MVP; process in temporary storage and remove them on success/failure.
5. Keep Gemini grounded in server-loaded facts; it must not create exercise measurements.
6. Preserve each exercise's own rules and keep adapters narrow.
7. Add schema changes as Alembic migrations; do not create tables implicitly at API startup.
8. Keep this document synchronized with shipped code, and label proposed components as proposed.
