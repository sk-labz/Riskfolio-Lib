from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from dashboard.backend.app.services.streaming_engine import engine

router = APIRouter()


@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """WebSocket endpoint for real-time risk measure updates."""
    await websocket.accept()
    engine.register_client(websocket)
    try:
        while True:
            # Keep connection alive; listen for client messages
            data = await websocket.receive_text()
            # Client can send commands like pause/resume
            if data == "pause":
                engine.pause_streaming()
            elif data == "resume":
                engine.resume_streaming()
    except WebSocketDisconnect:
        engine.unregister_client(websocket)
    except Exception:
        engine.unregister_client(websocket)
