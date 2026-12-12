"""Purpose: process queued analyses outside the API process.

Run from backend/:  python -m app.jobs.worker
"""
import logging
import time
from pathlib import Path

from app.cv.base import TIMEOUT_SECONDS
from app.cv.contracts import AnalysisError
from app.cv.registry import get_adapter
from app.services.analysis_store import PostgresAnalysisStore

POLL_SECONDS = 2
log = logging.getLogger("fitvision.worker")


def _remove_video(job: dict) -> None:
    if job["video_path"]:
        Path(job["video_path"]).unlink(missing_ok=True)


def recover_stale(store: PostgresAnalysisStore) -> None:
    for job in store.stale(TIMEOUT_SECONDS + 60):
        store.fail(job["id"], "worker_interrupted")
        _remove_video(job)


def process_one(store: PostgresAnalysisStore) -> bool:
    """Handle at most one job. Returns False when the queue is empty."""
    job = store.claim_next()
    if job is None:
        return False
    try:
        adapter = get_adapter(job["exercise_key"])
        if adapter is None:
            raise AnalysisError("exercise_unavailable")
        # PostgreSQL JSONB is already decoded as a Python dict by SQLAlchemy.
        result = adapter.analyze(Path(job["video_path"]), job["options"] or {})
        store.complete(job["id"], result.model_dump(mode="json"))
        log.info("analysis %s completed: %s reps", job["id"], result.total_reps)
    except AnalysisError as exc:
        log.error("analysis %s failed (%s): %s", job["id"], exc.code, exc)
        store.fail(job["id"], exc.code)
    except Exception:
        log.exception("analysis %s crashed", job["id"])
        store.fail(job["id"], "analysis_failed")
    # Not in "finally": if the worker is stopped mid-job the video is kept until recovery.
    _remove_video(job)
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = PostgresAnalysisStore()
    log.info("worker started")
    while True:
        recover_stale(store)
        if not process_one(store):
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
