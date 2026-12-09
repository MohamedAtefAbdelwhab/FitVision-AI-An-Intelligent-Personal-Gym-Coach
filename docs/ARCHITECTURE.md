# FitVision architecture implementation notes

Purpose: this document describes how the scaffold maps the approved architecture to source folders and where remaining exercise code belongs.

## Exercise inventory

Known source implementations:

| Exercise | Source in GitHub | Destination in this application |
|---|---|---|
| Abs Side Bend | `ABS_SIDE_ROW.py` on `main` | `backend/app/cv/exercises/abs_side_bend/legacy.py` |
| Biceps Curl | `Biceps_curl.py` on `main` | `backend/app/cv/exercises/biceps_curl/legacy.py` |
| Dumbbell Lateral Raise | `lateral_raises.py` on `main` | `backend/app/cv/exercises/lateral_raise/legacy.py` |
| Dumbbell Shoulder Press | `shoulder/coach.py`, `pose.py`, `main.py` on `main` | `backend/app/cv/exercises/shoulder_press/` |
| Bent-Over Dumbbell Row | `bent_over_row.py` on `mohamed/bent-over-row` | `backend/app/cv/exercises/bent_over_row/legacy.py` |

The `mohamed/bent-over-row` branch has its own small tree, so import the file through review; do not use it as a replacement for `main`. The source scripts are not copied into this scaffold yet. Add them unchanged first, then add a narrow adapter. Several are interactive scripts: adapt input paths and headless execution without replacing their evaluation/scoring rules.

Pending exercise slots: `tricep/` and `push_up/`. The team has confirmed these two names. The existing inventory contains both Lateral Raise and Shoulder Press as separate movements, so confirm the final catalog count if the seven-exercise limit is strict.

## Processing flow

React sends a single-exercise video upload to FastAPI. FastAPI validates ownership and input, stores a temporary file, creates an analysis and job record, and returns `202`. A separate worker command in the same backend package claims jobs from PostgreSQL. It calls the selected exercise adapter, stores the native result details and normalized summary, removes the temporary video, then generates a grounded text report via Gemini. TTS is an optional provider integration. Frontend polls analysis status and reads the saved report.

## Security boundaries

All private API queries are scoped to the authenticated user. Gemini is called by the backend and only receives compact CV facts or user-authorized history summaries. The model has no SQL connection. Secrets remain in backend environment variables. Uploads are temporary and never served publicly.

## Database model direction

Use SQLAlchemy models and migrations for users, exercises, analyses, jobs, rep details, reports, audio metadata, and assistant conversations. Keep frequently queried totals in typed columns; use JSONB only for exercise-specific breakdowns. Dashboard statistics are computed from stored records.
