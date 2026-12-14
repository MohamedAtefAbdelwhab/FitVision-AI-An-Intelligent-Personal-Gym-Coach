"""Purpose: WebSocket for webcam coaching or server-side uploaded-video analysis.

Webcam sessions send JPEG frames. Uploaded-video sessions pass an opaque upload_id;
both stream annotated JPEG frames and then the persisted result.
"""
import asyncio
import json
import time

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect, WebSocketException

from app.api.dependencies import get_current_websocket_user
from app.cv.live_session import LiveSession
from app.models import User
from app.services.analysis_store import PostgresAnalysisStore
from app.services.live_uploads import UploadClaim, claim_upload, cleanup_expired_uploads

router = APIRouter()
MAX_SECONDS = 600
MAX_FRAME_BYTES = 1_000_000


def get_live_store() -> PostgresAnalysisStore:
    return PostgresAnalysisStore()


@router.websocket("/{exercise_key}")
async def live_analysis(websocket: WebSocket, exercise_key: str,
                        user: User = Depends(get_current_websocket_user),
                        store: PostgresAnalysisStore = Depends(get_live_store)) -> None:
    claim: UploadClaim | None = None
    try:
        options = dict(websocket.query_params)
        upload_id = options.pop("upload_id", None)
        if upload_id:
            cleanup_expired_uploads()
            claim = claim_upload(upload_id, str(user.id))
        session = LiveSession(exercise_key, options, video_path=claim.video_path if claim else None)
    except ValueError as exc:
        if claim is not None:
            claim.close()
        raise WebSocketException(code=1008, reason=str(exc)[:100]) from exc
    except OSError as exc:
        if claim is not None:
            claim.close()
        raise WebSocketException(code=1011, reason="Could not start the analysis worker.") from exc
    await websocket.accept()

    async def forward_frames() -> None:
        started = time.monotonic()
        if session.video_path is not None:
            while time.monotonic() - started < MAX_SECONDS:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect()
                if message.get("text") == "stop":
                    await asyncio.to_thread(session.stop)
                    return
            await asyncio.to_thread(session.stop)
            return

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
            if kind == "K":
                await websocket.send_json({"type": "ready"})
                continue
            result = json.loads(data)
            if "error_code" not in result:
                result["analysis_id"] = await asyncio.to_thread(
                    store.save_completed, str(user.id), exercise_key, session.options, result)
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
        if claim is not None:
            claim.close()
