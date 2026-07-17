"""WebSocket endpoint for live log streaming from the running simulation."""

import asyncio
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from api.simulation import get_runner

router = APIRouter(tags=["logs"])


@router.get("/api/sim/logs")
async def get_log_lines():
    """Return buffered log lines for the current run (for page refresh recovery)."""
    runner = get_runner()
    return {"lines": runner.get_log_lines()}

@router.websocket("/ws/sim/logs")
async def websocket_logs(ws: WebSocket):
    """Stream live simulation logs over WebSocket.

    Events sent as JSON:
    - {"type": "log", "text": "..."} — raw log line
    - {"type": "progress", "sim_time_us": N, "progress_percent": N, "elapsed_sec": N}
    - {"type": "error", "text": "..."}
    - {"type": "status", "status": "completed|failed|cancelled", "run_id": "...", ...}
    """
    await ws.accept()
    runner = get_runner()
    queue = runner.subscribe()

    # Send any buffered log lines from the current run
    for line in runner.get_log_lines():
        try:
            await ws.send_json({"type": "log", "text": line})
        except Exception:
            runner.unsubscribe(queue)
            return

    # Send current status
    if runner.current_run:
        try:
            await ws.send_json({
                "type": "progress",
                "sim_time_us": runner.current_run.sim_time_us,
                "progress_percent": round(runner.current_run.progress_percent, 1),
                "elapsed_sec": round(runner.current_run.elapsed_sec, 1),
            })
        except Exception:
            runner.unsubscribe(queue)
            return

    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30)
                await ws.send_json(event)
            except asyncio.TimeoutError:
                # Send keepalive ping
                try:
                    await ws.send_json({"type": "ping"})
                except Exception:
                    break
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        runner.unsubscribe(queue)
