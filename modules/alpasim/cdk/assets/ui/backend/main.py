"""AlpaSim UI — FastAPI backend.

Run with: uvicorn main:app --host 127.0.0.1 --port 8080
(DCV-only posture: bind loopback; reached from the browser inside the DCV desktop.)
"""

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Ensure backend package is on sys.path (for imports like `from services...`)
sys.path.insert(0, str(Path(__file__).parent))

from api import scenes, scenes_bbox, simulation, logs, sync

app = FastAPI(title="AlpaSim UI", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routers
app.include_router(scenes.router, prefix="/api")
app.include_router(scenes_bbox.router, prefix="/api")
app.include_router(simulation.router, prefix="/api")
app.include_router(sync.router, prefix="/api")
app.include_router(logs.router)

@app.get("/api/health")
async def health():
    return {"status": "ok"}

# Mount frontend static files (must be last — catches all unmatched routes)
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

# Disable caching for frontend files (prevents stale JS/HTML after updates)
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware

class NoCacheMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if request.url.path.endswith(('.js', '.html', '.css')):
            response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return response

app.add_middleware(NoCacheMiddleware)
