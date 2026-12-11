"""Purpose: WebSocket for live webcam analysis.

Connect to /live/{exercise_key}?view=..&arm=..  Send JPEG frames as binary messages and the
text "stop" to finish. Receive annotated JPEG frames, then one JSON result. Only the result is kept.
"""
import asyncio
import json
import time

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect, WebSocketException

from app.cv.live_session import LiveSession
from app.services.analysis_store import SqliteAnalysisStore

router = APIRouter()
MAX_SECONDS = 600
MAX_FRAME_BYTES = 1_000_000


def get_live_user() -> str:
    """Return the user id. Rejects everyone until real authentication is connected."""
    raise WebSocketException(code=1008, reason="Authentication is not configured")


def get_live_store() -> SqliteAnalysisStore:
    return SqliteAnalysisStore()


@router.websocket("/{exercise_key}")
async def live_analysis(websocket: WebSocket, exercise_key: str,
                        user_id: str = Depends(get_live_user),
                        store: SqliteAnalysisStore = Depends(get_live_store)) -> None:
    try:
        session = LiveSession(exercise_key, dict(websocket.query_params))
    except ValueError as exc:
        raise WebSocketException(code=1008, reason=str(exc)[:100]) from exc
    await websocket.accept()

    async def forward_frames() -> None:
        started = time.monotonic()
        while time.monotonic() - started < MAX_SECONDS:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if message.get("text") == "stop":
                break
            data = message.get("bytes")
            if data and len(data) <= MAX_FRAME_BYTES:
                await asyncio.to_thread(session.send, data)
        await asyncio.to_thread(session.stop)

    async def forward_results() -> None:
        while True:
            kind, data = await asyncio.to_thread(session.receive)
            if kind == "F":
                await websocket.send_bytes(data)
                continue
            result = json.loads(data)
            if "error_code" not in result:
                result["analysis_id"] = await asyncio.to_thread(
                    store.save_completed, user_id, exercise_key, session.options, result)
            await websocket.send_json(result)
            return

    incoming = asyncio.create_task(forward_frames())
    outgoing = asyncio.create_task(forward_results())
    try:
        done, _ = await asyncio.wait({incoming, outgoing}, return_when=asyncio.FIRST_COMPLETED)
        if incoming in done:
            incoming.result()  # raises if the browser left
        await outgoing
        await websocket.close()
    except (WebSocketDisconnect, OSError):
        pass
    finally:
        incoming.cancel()
        session.close()  # kills the child, which also releases a waiting reader thread
        outgoing.cancel()
