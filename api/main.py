"""FastAPI backend for the Ministry of Education Maximum-Coverage Social Listening & Generative AI Platform."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analyzer.issue_clustering import cluster_issues
from analyzer.ollama_client import check_ollama_status
from config import load_sources_config, settings
from database import (
    get_channel_report,
    get_issues_summary,
    get_stats,
    init_db,
    list_checkpoints,
    query_comments,
)
from pipeline.collector_runner import pipeline_state, run_parallel_pipeline
from utils.logger import get_logger, log_event

logger = get_logger("social_listening.api")

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(
    title="O'zbekiston Ta'lim va ilm-fan vazirligi — Social Listening API",
    version="3.0.0",
    description="Maximum Coverage & High-Speed Social Listening + Lokal AI (Ollama qwen2.5:3b) platformasi.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class ScanRequest(BaseModel):
    dry_run: bool = False
    mode: str = "historical"  # "historical" | "incremental"
    days_back: int = 10
    sources: Optional[List[str]] = None  # ["telegram"] or ["rss", "youtube", "telegram"]
    platforms: Optional[List[str]] = None  # backward-compatible alias
    max_items_per_source: int = 300
    analyze_limit: int = 200
    use_prefilter: bool = True
    use_cache: bool = True
    batch_size: int = 1


def _normalize_requested_sources(body: Optional[ScanRequest]) -> List[str]:
    raw = (body.sources or body.platforms) if body else None
    if not raw:
        return ["rss", "youtube", "telegram"]
    normalized: List[str] = []
    for item in raw:
        key = item.strip().lower()
        if key == "news":
            key = "rss"
        if key in ("rss", "youtube", "telegram") and key not in normalized:
            normalized.append(key)
    return normalized or ["rss", "youtube", "telegram"]


@app.on_event("startup")
def _on_startup() -> None:
    init_db()
    if not get_issues_summary(limit=1):
        cluster_issues()
    ollama = check_ollama_status()
    log_event(
        logger,
        "API startup complete",
        ollama_status=ollama.get("status"),
        active_model=settings.ollama_model,
        prompt_version=settings.prompt_version,
        gpu_processor=ollama.get("gpu_processor"),
        last_latency_ms=ollama.get("last_latency_ms"),
    )


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    ollama = check_ollama_status()
    payload = {
        "status": "ok",
        "ollama_status": ollama.get("status", "offline"),
        "active_model": settings.ollama_model,
        "prompt_version": settings.prompt_version,
        "gpu_processor": ollama.get("gpu_processor", "unavailable"),
        "vram_profile": ollama.get("vram_profile", settings.ollama_num_ctx_profile),
        "last_latency_ms": ollama.get("last_latency_ms"),
        "ollama": ollama,
        "scan": pipeline_state.snapshot(),
    }
    log_event(
        logger,
        "Health check served",
        ollama_status=payload["ollama_status"],
        active_model=payload["active_model"],
        prompt_version=payload["prompt_version"],
        gpu_processor=payload["gpu_processor"],
        last_latency_ms=payload["last_latency_ms"],
    )
    return payload


@app.get("/api/metrics/live")
def api_live_metrics() -> Dict[str, Any]:
    """Real-time / near-real-time collection, AI analysis, speed, and source checkpoint telemetry."""
    stats = get_stats()
    snap = pipeline_state.snapshot()
    all_sources = load_sources_config(enabled_only=True)
    tg_channels = [s for s in all_sources if s.get("source_type") == "telegram" and s.get("entity_kind", "channel") == "channel"]
    tg_groups = [s for s in all_sources if s.get("source_type") == "telegram" and s.get("entity_kind") == "group"]
    last_res = snap.get("last_result") or {}

    return {
        "running": snap["running"],
        "phase": snap["phase"],
        "days_back": snap.get("days_back", 10),
        "cutoff_date": snap.get("cutoff_date"),
        "posts_checked": snap.get("posts_checked", 0),
        "comments_checked": snap.get("comments_checked", 0),
        "active_sources": len(all_sources),
        "active_channels": len(tg_channels),
        "active_groups": len(tg_groups),
        "collected_posts": stats["total_contents"],
        "collected_comments": stats["total_comments"],
        "positive_hidden": stats.get("positive_hidden", 0),
        "newly_collected": last_res.get("inserted", 0),
        "duplicate_skipped": last_res.get("duplicates_skipped", 0),
        "pending_ai": stats["unanalyzed_comments"],
        "analyzed_comments": stats["analyzed_comments"],
        "prefiltered_comments": stats["prefiltered_comments"],
        "cache_hit_comments": stats["cache_hit_comments"],
        "llm_calls_saved": stats["prefiltered_comments"] + stats["cache_hit_comments"],
        "failed_items": snap["failed_items"],
        "current_source": snap["current_source"],
        "current_channel": snap["current_channel"],
        "current_post_id": snap.get("current_post_id"),
        "current_post_date": snap.get("current_post_date"),
        "current_post_url": snap["current_post_url"],
        "current_comment_link": snap.get("current_comment_link"),
        "current_ai_task": snap["current_ai_task"],
        "collection_speed_ipm": snap["collection_speed_ipm"],
        "analysis_speed_cpm": snap["analysis_speed_cpm"],
        "live_steps": snap.get("live_steps", []),
        "platforms": stats["platforms"],
        "checkpoints": list_checkpoints(),
    }


@app.get("/api/issues")
def api_issues(limit: int = Query(default=15, ge=1, le=50), refresh: bool = Query(default=False)) -> Dict[str, Any]:
    if refresh:
        cluster_issues()
    items = get_issues_summary(limit=limit)
    return {"total": len(items), "items": items}


@app.get("/api/stats")
def api_stats() -> Dict[str, Any]:
    stats = get_stats()
    stats["ollama"] = check_ollama_status()
    return stats


@app.get("/api/report/channel")
def api_channel_report(channel: str = Query(default="OTM_Minbari", description="Telegram channel username")) -> Dict[str, Any]:
    return get_channel_report(channel=channel)


@app.get("/api/comments")
def api_comments(
    platform: Optional[str] = Query(default=None, description="youtube | telegram | news"),
    source: Optional[str] = Query(default=None, description="Alias for platform (e.g. telegram)"),
    channel: Optional[str] = Query(default=None, description="Channel filter (e.g. OTM_Minbari)"),
    sentiment: Optional[str] = Query(default=None, description="negative | neutral"),
    urgency: Optional[str] = Query(default=None, description="high | medium | low"),
    category: Optional[str] = Query(default=None),
    region: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    exclude_positive: bool = Query(default=True, description="Ijobiy izohlarni yashirish (default: True)"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    effective_platform = platform or source
    return query_comments(
        platform=effective_platform,
        channel=channel,
        sentiment=sentiment,
        urgency=urgency,
        category=category,
        region=region,
        search=search,
        exclude_positive=exclude_positive,
        limit=limit,
        offset=offset,
    )


@app.post("/api/scan")
def api_scan(background_tasks: BackgroundTasks, body: Optional[ScanRequest] = None) -> Dict[str, Any]:
    snap = pipeline_state.snapshot()
    if snap["running"]:
        return {
            "status": "already_running",
            "message": "Parallel skanerlash va AI tahlil jarayoni allaqachon ishlamoqda.",
            "scan": snap,
        }

    req = body or ScanRequest()
    target_sources = _normalize_requested_sources(req)
    max_items = max(1, min(req.max_items_per_source, 500))
    analyze_limit = max(1, min(req.analyze_limit, 500))
    days_back = max(1, min(req.days_back, 60))
    mode = req.mode if req.mode in ("incremental", "historical") else "historical"

    if req.dry_run:
        result = run_parallel_pipeline(
            target_sources=target_sources,
            dry_run=True,
            mode=mode,
            days_back=days_back,
            max_items_per_source=max_items,
            analyze_limit=analyze_limit,
            use_prefilter=req.use_prefilter,
            use_cache=req.use_cache,
            batch_size=req.batch_size,
        )
        return {
            "status": "dry_run_completed",
            "message": "Dry-run tekshiruvi yakunlandi (bazaga yozilmadi).",
            "result": result,
        }

    background_tasks.add_task(
        run_parallel_pipeline,
        target_sources,
        False,
        mode,
        days_back,
        max_items,
        analyze_limit,
        req.use_prefilter,
        req.use_cache,
        req.batch_size,
    )
    return {
        "status": "started",
        "message": f"Oxirgi {days_back} kunlik skanerlash (eng oxirgi postdan yuqoriga) va AI tahlil ishga tushirildi.",
        "sources": target_sources,
        "mode": mode,
        "days_back": days_back,
        "max_items_per_source": max_items,
    }


@app.get("/api/scan/status")
def api_scan_status() -> Dict[str, Any]:
    return pipeline_state.snapshot()
