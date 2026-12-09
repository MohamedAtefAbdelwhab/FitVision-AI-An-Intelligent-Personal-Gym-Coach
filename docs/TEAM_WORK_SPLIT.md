# FitVision team work split

Purpose: assign clear file ownership across the seven-person team and avoid conflicting edits.

## Frontend

| Owner | Responsibility | Files |
|---|---|---|
| **Nour** | UI/UX design owner: Figma screens, palette, typography, spacing, reusable visual language, responsive states. Share the Figma specification before page implementation. | Figma design file; `frontend/src/styles.css`; `frontend/src/components/` (design system and reusable visual components); review styling in feature pages with Hassan. |
| **Hassan** | Implement frontend feature pages from Nour's Figma/design system. | `frontend/src/features/exercises/`; `frontend/src/features/analyses/`; `frontend/src/features/dashboard/`; `frontend/src/features/assistant/`. |
| **Sayed** | Final frontend assembly after Nour and Hassan deliver: routing, auth screens/session flow, API client, page wiring and integration review. | `frontend/src/App.jsx`; `frontend/src/api/client.js`; `frontend/src/components/Navigation.jsx`; `frontend/src/features/auth/`. |

## Backend

| Owner | Responsibility | Files |
|---|---|---|
| **You** | Gemini integration, grounded post-workout report, personalized assistant, and Gemini TTS for spoken reports. Gemini receives stored CV facts/user-scoped summaries from backend services only. Check Egyptian dialect pronunciation with report samples. | `backend/app/integrations/gemini.py` (new); `backend/app/integrations/gemini_tts.py` (new); `backend/app/services/report_service.py` and `assistant_service.py` (new); `backend/app/api/v1/routes/reports.py` and `assistant.py` (new); AI Pydantic schemas (new). |
| **Ramez** | Database foundation and authentication: SQLAlchemy, migrations, password login, Google sign-in, current-user dependency. | `backend/app/db/`; `backend/app/models/`; `backend/app/schemas/auth.py`; `backend/app/services/auth_service.py`; `backend/app/api/v1/routes/auth.py`; migration files. |
| **Wissam** | Existing CV integration and background video processing. Preserve each routine's independent scoring and return the native details through a common result envelope. | `backend/app/cv/contracts.py`; `backend/app/cv/registry.py`; `backend/app/cv/exercises/*/adapter.py`; `backend/app/services/analysis_service.py` (new); `backend/app/jobs/worker.py` (new); `backend/app/api/v1/routes/analyses.py` (new). |
| **Gamal** | Exercise catalog and REST endpoints for analysis/dashboard; coordinate request/response schemas with Hassan and Wissam. | `backend/app/api/v1/routes/exercises.py`; `backend/app/api/v1/routes/dashboard.py` (new); `backend/app/services/dashboard_service.py` (new); `backend/app/schemas/analysis.py` and `dashboard.py` (new). |

## Integration agreements

1. Agree on the analysis response envelope before parallel page/API implementation: `analysis_id`, `exercise_key`, `status`, repetition totals, score fields when provided, and `exercise_details` for the exercise-specific report.
2. The CV owner supplies actual stored analysis facts to the report service. Gemini may explain those facts but must not invent scores, repetitions, or detected mistakes.
3. Every private analysis/history query is scoped to the authenticated user by the backend; the browser and Gemini do not choose the user ID.
4. Nour hands off Figma plus color/type/spacing tokens; Hassan builds feature screens to match; Sayed wires routes and API behavior after those pieces are ready.
5. Put a brief purpose comment at the top of each new source file. Coordinate shared files such as `router.py` before editing; nominate one integrator to register all route modules after owners add them.

## Pending exercise code

Classmates should add the original Push-up files under `backend/app/cv/exercises/push_up/` and Tricep files under `backend/app/cv/exercises/tricep/`. Keep the main entry file named `legacy.py`; place helper modules beside it, include run/dependency notes, and coordinate with Wissam before enabling the adapter in `backend/app/cv/registry.py`.
