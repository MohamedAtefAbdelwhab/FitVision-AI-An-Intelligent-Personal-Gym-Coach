# FitVision AI – Frontend

React 19 + Vite + Tailwind CSS v4 frontend for the FitVision exercise-analysis API.

## Start locally

The frontend expects FastAPI at `http://127.0.0.1:8000`. The Vite dev server forwards `/api` HTTP and WebSocket requests to that backend, so keep the API running in a separate terminal.

From `frontend/`:

```bash
npm ci
npm run dev
```

Open `http://localhost:5173`. For a production bundle, run `npm run build`; output is written to the ignored `dist/` folder.

The backend must have its local `.env`, PostgreSQL service, and Alembic migrations configured before account registration or sign-in can succeed. On page load, the app bootstraps a CSRF token and checks `/api/v1/auth/me`. If the browser has no valid session, it shows the account screen. Use **Explore demo** to view sample data without signing in.

Email/password registration, login, Google sign-in, session restoration, and logout are connected. To enable Google's button locally, copy `.env.example` to `.env.local` and set `VITE_GOOGLE_CLIENT_ID` to the OAuth **Web application client ID** from Google Cloud. Restart Vite after changing this file. The same client ID must be set as `GOOGLE_CLIENT_ID` in `backend/.env`; only the backend verifies Google's signed identity token. Configure the Google OAuth consent screen and add `http://localhost:5173` as an authorized JavaScript origin. Do not add a client secret to the frontend. Password recovery, profile persistence, and notification settings are not connected yet. The session cookie is HttpOnly; the API client keeps the CSRF token in memory and sends it with state-changing requests.
