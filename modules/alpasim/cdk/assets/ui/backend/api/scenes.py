"""Scene and asset listing endpoints."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from services.scene_service import list_scenes, get_scene_meta, list_assets, get_preview_url, get_preview_video_stream, generate_viewer, get_asset_thumbnail as fetch_asset_thumbnail

router = APIRouter(tags=["scenes"])


@router.get("/scenes")
async def get_scenes():
    """List all local USDZ scenes."""
    scenes = list_scenes()
    return [
        {
            "scene_id": s.scene_id,
            "size_bytes": s.size_bytes,
            "size_mb": round(s.size_bytes / (1024 * 1024), 1),
            "track_count": s.track_count,
        }
        for s in scenes
    ]


@router.get("/scenes/{scene_id}/meta")
async def get_scene_metadata(scene_id: str):
    """Get metadata for a single scene."""
    meta = get_scene_meta(scene_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Scene '{scene_id}' not found")
    return {
        "scene_id": meta.scene_id,
        "size_bytes": meta.size_bytes,
        "size_mb": round(meta.size_bytes / (1024 * 1024), 1),
        "track_count": meta.track_count,
    }


@router.get("/scenes/{scene_id}/assets")
async def get_scene_assets(scene_id: str):
    """List assets (traffic objects) for a scene."""
    assets = list_assets(scene_id)
    return [
        {
            "track_id": a.track_id,
            "scene_id": a.scene_id,
            "class_label": a.class_label,
            "ply_count": len(a.ply_files),
            "ply_files": a.ply_files,
            "dimensions_m": a.dimensions_m,
            "swappable": a.swappable,
            "displacement_m": a.displacement_m,
        }
        for a in assets
    ]


@router.get("/scenes/{scene_id}/preview")
async def get_scene_preview(scene_id: str):
    """Check if a preview video exists for this scene."""
    url = get_preview_url(scene_id)
    if not url:
        raise HTTPException(status_code=404, detail="No preview video found for this scene")
    return {"url": url}


@router.get("/scenes/{scene_id}/preview.mp4")
async def stream_scene_preview(scene_id: str):
    """Stream the preview video directly (proxied from S3)."""
    stream, content_length = get_preview_video_stream(scene_id)
    if not stream:
        raise HTTPException(status_code=404, detail="No preview video found")
    headers = {"Content-Length": str(content_length)} if content_length else {}
    return StreamingResponse(stream, media_type="video/mp4", headers=headers)


@router.get("/scenes/{scene_id}/assets/{track_id}/viewer")
async def get_asset_viewer(scene_id: str, track_id: str):
    """Generate and return a 3D HTML viewer for a PLY asset."""
    html_path = generate_viewer(scene_id, track_id)
    if not html_path:
        raise HTTPException(
            status_code=404,
            detail=f"Could not generate viewer for {scene_id}/{track_id}",
        )
    return FileResponse(str(html_path), media_type="text/html")


@router.get("/scenes/{scene_id}/assets/{track_id}/thumbnail")
async def get_asset_thumbnail(scene_id: str, track_id: str):
    """Proxy the multiview/10.png thumbnail from S3."""
    stream, content_length = fetch_asset_thumbnail(scene_id, track_id)
    if not stream:
        raise HTTPException(status_code=404, detail="No thumbnail found")
    headers = {"Cache-Control": "public, max-age=86400"}
    if content_length:
        headers["Content-Length"] = str(content_length)
    return StreamingResponse(stream, media_type="image/png", headers=headers)
