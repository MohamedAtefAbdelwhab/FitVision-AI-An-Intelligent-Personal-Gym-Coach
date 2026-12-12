# Authentication and Data Foundation

This document describes the first database and authentication slice for FitVision.

## Authentication design

- Email/password accounts use Argon2id hashes. Plain passwords are never saved.
- Google sign-in accepts a Google Identity Services ID token and verifies its signature, issuer, expiry, and audience on the backend. Provider access tokens are not stored.
- The browser receives a random opaque session token in an `HttpOnly`, `SameSite=Lax` cookie. The database stores only its SHA-256 digest, expiry, and revocation time. The token is not a JWT and cannot be used after the session expires or is revoked.
- State-changing browser requests must send the CSRF value from `fitvision_csrf` in `X-CSRF-Token`. Fetch this value first from `GET /api/v1/auth/csrf`.
- A verified Google identity with an email already used by a password account is not silently attached. Sign into that account and explicitly call the Google-link route.
- Private application routes should depend on `get_current_user`; they must never accept a client-provided user ID as proof of ownership.

## Routes

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/auth/csrf` | Set and return the CSRF token before browser login/register requests. |
| `POST` | `/api/v1/auth/register` | Create a password account and start a session. |
| `POST` | `/api/v1/auth/login` | Verify email/password and start a session. |
| `POST` | `/api/v1/auth/google` | Verify a Google ID token and sign in or create an account. |
| `POST` | `/api/v1/auth/google/link` | Link a verified Google account to the authenticated account. |
| `GET` | `/api/v1/auth/me` | Return the current user's public profile. |
| `POST` | `/api/v1/auth/logout` | Revoke the current session and clear both cookies. |

All mutation routes require the CSRF cookie/header pair. Login errors intentionally use a generic message for unknown email and wrong password.

## Database foundation

- `users`: normalized unique email, display name, optional password hash, active status, timestamps.
- `auth_sessions`: user ownership, token digest, expiry, and revocation.
- `oauth_accounts`: provider subject linked to a user; no provider token material.
- `analyses`: user-owned result, exercise/source, temporary upload path, JSONB options/result, and processing state. A queued upload row is also its MVP worker job.

Use Alembic migrations. Do not call `Base.metadata.create_all()` in application startup. Analysis results and the MVP upload queue now use PostgreSQL. The analysis row stores its `source_type` (`live`, `upload`, or `unknown` for legacy rows) and JSONB result, never a permanent video blob. Upload workers may store a temporary file path while processing, then clear the path and delete the file in both success and failure paths. Live mode persists only its final analysis summary.

## Local setup

From `backend/`:

1. Copy `.env.example` to `.env` and set `DATABASE_URL` for a PostgreSQL database.
2. Install `requirements.txt` in the backend virtual environment.
3. Set `CSRF_SECRET` to the output of `python -c "import secrets; print(secrets.token_hex(32))"`.
4. Set `GOOGLE_CLIENT_ID` to the web client ID configured in Google Identity Services when enabling Google sign-in.
5. Run `alembic upgrade head`.
6. Start the API with `uvicorn app.main:app --reload`.

For local HTTP development, `COOKIE_SECURE=false` is needed. Set it to `true` behind HTTPS in deployment. Keep `FRONTEND_ORIGIN` restricted to the actual frontend origin and use a strong database credential. Deployments also need request rate limits for register/login/Google verification, HTTPS, secret management, and monitoring for failed database operations.

Set `APP_ENV=production` for deployment. Production startup rejects an insecure cookie configuration or a missing/short CSRF signing secret. Email verification and password recovery are outside this first auth slice and should be added before opening self-registration to the public.

## Frontend integration notes

The React API client in `frontend/src/api/client.ts` uses credentialed requests (`credentials: "include"`). On startup it calls `/api/v1/auth/csrf`, then `/api/v1/auth/me` to restore the signed-in state. Register/login/Google-login response CSRF tokens are held in memory and added to mutating requests; the session cookie remains HttpOnly and is never read by JavaScript. The Google Identity Services button returns an ID token to the frontend, which posts it to `/api/v1/auth/google`; the backend verifies it against `GOOGLE_CLIENT_ID` before creating its own session. Logout calls the backend to revoke the server-side session.

The UI connects email/password registration/login and Google sign-in. For local Google setup, copy `frontend/.env.example` to `frontend/.env.local`, set `VITE_GOOGLE_CLIENT_ID` to the Google OAuth Web application client ID, and use the same value for `GOOGLE_CLIENT_ID` in `backend/.env`. Add `http://localhost:5173` as an authorized JavaScript origin in Google Cloud, then restart the frontend. Never put a Google client secret in frontend configuration. Password recovery is not connected; profile edits, notification settings, and password changes remain local preview behavior. Vite forwards `/api` and WebSocket traffic to the local FastAPI server on `127.0.0.1:8000`.
