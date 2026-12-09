# FitVision architecture implementation notes

Purpose: describe the approved application architecture, current CV source locations, and integration boundaries.

## Exercise inventory

Known source implementations:

| Exercise | Source in GitHub | Destination in this application |
|---|---|---|
| Abs Side Bend | `ABS_SIDE_ROW.py` on `main` | `backend/app/cv/exercises/abs_side_bend/legacy.py` |
| Biceps Curl | `Biceps_curl.py` on `main` | `backend/app/cv/exercises/biceps_curl/legacy.py` |
| Dumbbell Lateral Raise | `lateral_raises.py` on `main` | `backend/app/cv/exercises/lateral_raise/legacy.py` |
| Dumbbell Shoulder Press | `shoulder/coach.py`, `pose.py`, `main.py` on `main` | `backend/app/cv/exercises/shoulder_press/` |
| Bent-Over Dumbbell Row | `bent_over_row.py` on `mohamed/bent-over-row` | `backend/app/cv/exercises/bent_over_row/legacy.py` |

The five source implementations have been moved into their destination folders on `main`; the Bent-Over Row source came from `mohamed/bent-over-row`. Do not replace their scoring rules with a generic algorithm. Several scripts are interactive; the CV integration owner should add a narrow file-input/headless seam and map the original result to the common envelope. Keep each exercise's specific breakdown intact.

Pending exercise slots: `tricep/` and `push_up/`. The team has confirmed these two names. The existing inventory contains both Lateral Raise and Shoulder Press as separate movements, so confirm the final catalog count if the seven-exercise limit is strict.

## Processing flow

React sends a single-exercise video upload to FastAPI. FastAPI validates ownership and input, stores a temporary file, creates an analysis and job record, and returns `202`. A separate worker command in the same backend package claims jobs from PostgreSQL. It calls the selected exercise adapter, stores the native result details and normalized summary, removes the temporary video, then generates a grounded Egyptian Arabic text report via Gemini. The backend can send that text to Gemini TTS to synthesize report audio; this does not require a separate speech vendor for the MVP. Store the audio privately and expose it through an authenticated playback endpoint. Confirm Egyptian dialect quality with sample reports before locking voice settings. If TTS fails, keep the text report available. Frontend polls analysis status and reads the saved report/audio.

## Security boundaries

All private API queries are scoped to the authenticated user. Gemini is called by the backend and only receives compact CV facts or user-authorized history summaries. The model has no SQL connection. Secrets remain in backend environment variables. Uploads are temporary and never served publicly.

## AI report and speech

Gemini explains only the stored CV findings; it cannot add repetitions, scores, or mistakes. Keep the factual CV payload separate from generated explanation. Gemini TTS speaks the saved report text; audio generation does not re-analyze the exercise video. TTS language support includes Arabic (Egypt), but dialect pronunciation must be checked with actual samples before final acceptance.

## Database model direction

Use SQLAlchemy models and migrations for users, exercises, analyses, jobs, rep details, reports, audio metadata, and assistant conversations. Keep frequently queried totals in typed columns; use JSONB only for exercise-specific breakdowns. Dashboard statistics are computed from stored records.

## Team ownership

See [`TEAM_WORK_SPLIT.md`](TEAM_WORK_SPLIT.md) for the seven-person ownership plan. Nour owns Figma, the visual design system, colors, and responsive design; Hassan implements feature pages from that design; Sayed handles final frontend assembly and API integration.
