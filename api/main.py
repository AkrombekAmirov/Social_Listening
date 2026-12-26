"""FastAPI backend for the Ministry of Education Social Listening & Sentiment Analysis platform."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analyzer.ollama_client import analyze_pending_comments, check_ollama_status
from collectors.news_collector import collect_news
from collectors.telegram_collector import collect_telegram
from collectors.youtube_collector import collect_youtube
from config import settings
from database import get_stats, init_db, query_comments
from utils.logger import get_logger, log_event

logger = get_logger("social_listening.api")

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(
    title="O'zbekiston Ta'lim va ilm-fan vazirligi — Social Listening API",
    version="1.0.0",
    description="Ijtimoiy tarmoqlardagi ta'limga oid izohlarni yig'ish va lokal AI (Ollama) orqali tahlil qilish platformasi.",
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


# In-memory background scan state tracker
scan_state: Dict[str, Any] = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "last_result": None,
    "error": None,
}


class ScanRequest(BaseModel):
    platforms: Optional[List[str]] = None  # ["youtube", "news", "telegram"]
    analyze_limit: int = 50


@app.on_event("startup")
def _on_startup() -> None:
    init_db()
    ollama = check_ollama_status()
    log_event(
        logger,
        "API startup complete",
        ollama_status=ollama.get("status"),
        active_model=settings.ollama_model,
        prompt_version=settings.prompt_version,
        gpu_processor=ollama.get("gpu_processor"),
    )


def _run_scan_job(platforms: List[str], analyze_limit: int) -> None:
    scan_state["running"] = True
    scan_state["started_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    scan_state["error"] = None
    results: Dict[str, Any] = {"collectors": {}, "analysis": None}

    try:
        if "youtube" in platforms:
            results["collectors"]["youtube"] = collect_youtube(max_videos_per_query=2, max_comments_per_video=15)
        if "news" in platforms:
            results["collectors"]["news"] = collect_news(max_items_per_feed=8)
        if "telegram" in platforms:
            results["collectors"]["telegram"] = collect_telegram(posts_per_channel=5, comments_per_post=10, interactive=False)

        results["analysis"] = analyze_pending_comments(limit=analyze_limit)
        scan_state["last_result"] = results
        log_event(logger, "Background scan completed", platforms=platforms, analysis=results["analysis"])
    except Exception as exc:
        logger.exception("Background scan failed")
        scan_state["error"] = str(exc)
    finally:
        scan_state["running"] = False
        scan_state["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    return FileResponse(str(index_file))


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
        "scan": scan_state,
    }
    log_event(
        logger,
        "Health check served",
        ollama_status=payload["ollama_status"],
        active_model=payload["active_model"],
        prompt_version=payload["prompt_version"],
        gpu_processor=payload["gpu_processor"],
        vram_profile=payload["vram_profile"],
        last_latency_ms=payload["last_latency_ms"],
    )
    return payload


@app.get("/api/stats")
def api_stats() -> Dict[str, Any]:
    stats = get_stats()
    stats["ollama"] = check_ollama_status()
    return stats


@app.get("/api/comments")
def api_comments(
    platform: Optional[str] = Query(default=None, description="youtube | telegram | news"),
    sentiment: Optional[str] = Query(default=None, description="positive | neutral | negative"),
    urgency: Optional[str] = Query(default=None, description="high | medium | low"),
    category: Optional[str] = Query(default=None),
    region: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    return query_comments(
        platform=platform,
        sentiment=sentiment,
        urgency=urgency,
        category=category,
        region=region,
        search=search,
        limit=limit,
        offset=offset,
    )


@app.post("/api/scan")
def api_scan(background_tasks: BackgroundTasks, body: Optional[ScanRequest] = None) -> Dict[str, Any]:
    if scan_state["running"]:
        return {
            "status": "already_running",
            "message": "Skanerlash va AI tahlil jarayoni allaqachon ishlamoqda.",
            "scan": scan_state,
        }

    platforms = (body.platforms if body and body.platforms else ["youtube", "news", "telegram"])
    analyze_limit = body.analyze_limit if body else 50
    background_tasks.add_task(_run_scan_job, platforms, analyze_limit)

    return {
        "status": "started",
        "message": "Yig'ish va AI tahlil jarayoni fon rejimida ishga tushirildi.",
        "platforms": platforms,
    }


@app.get("/api/scan/status")
def api_scan_status() -> Dict[str, Any]:
    return scan_state
