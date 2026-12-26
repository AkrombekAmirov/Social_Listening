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
    dry_run: bool = False
    sources: Optional[List[str]] = None  # ["rss", "youtube", "telegram"]
    platforms: Optional[List[str]] = None  # backward-compatible alias for sources
    max_items_per_source: int = 10
    analyze_limit: int = 30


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


def _execute_scan(
    target_sources: List[str],
    dry_run: bool,
    max_items_per_source: int,
    analyze_limit: int,
) -> Dict[str, Any]:
    scan_state["running"] = True
    scan_state["started_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    scan_state["error"] = None

    by_source: Dict[str, Any] = {}
    all_errors: List[str] = []
    total_fetched = 0
    total_inserted = 0
    total_dups = 0
    analysis_result: Optional[Dict[str, Any]] = None

    try:
        if "rss" in target_sources:
            res = collect_news(max_items_per_feed=max_items_per_source, dry_run=dry_run)
            by_source["rss"] = res
            total_fetched += int(res.get("fetched", 0))
            total_inserted += int(res.get("inserted", 0))
            total_dups += int(res.get("duplicates_skipped", 0))
            all_errors.extend(res.get("errors", []))

        if "youtube" in target_sources:
            res = collect_youtube(
                max_videos_per_query=2,
                max_items_per_source=max_items_per_source,
                dry_run=dry_run,
            )
            by_source["youtube"] = res
            total_fetched += int(res.get("fetched", 0))
            total_inserted += int(res.get("inserted", 0))
            total_dups += int(res.get("duplicates_skipped", 0))
            all_errors.extend(res.get("errors", []))

        if "telegram" in target_sources:
            res = collect_telegram(
                posts_per_channel=3,
                max_items_per_source=max_items_per_source,
                dry_run=dry_run,
                interactive_auth=False,
            )
            by_source["telegram"] = res
            total_fetched += int(res.get("fetched", 0))
            total_inserted += int(res.get("inserted", 0))
            total_dups += int(res.get("duplicates_skipped", 0))
            all_errors.extend(res.get("errors", []))

        if not dry_run:
            # Always run sequential (concurrency=1) balanced 4 GB VRAM analysis
            analysis_result = analyze_pending_comments(
                limit=analyze_limit,
                vram_profile="balanced",
            )

        ollama_now = check_ollama_status()
        summary = {
            "dry_run": dry_run,
            "sources": target_sources,
            "fetched": total_fetched,
            "inserted": total_inserted,
            "duplicates_skipped": total_dups,
            "analyzed": int(analysis_result.get("processed", 0)) if analysis_result else 0,
            "fallback_used": int(analysis_result.get("fallback_analyzed", 0)) if analysis_result else 0,
            "errors": all_errors,
            "last_latency_ms": ollama_now.get("last_latency_ms"),
            "gpu_processor": ollama_now.get("gpu_processor"),
            "alerts": analysis_result.get("alerts") if analysis_result else None,
            "by_source": by_source,
            "analysis": analysis_result,
        }
        scan_state["last_result"] = summary
        log_event(
            logger,
            "Scan pipeline completed",
            dry_run=dry_run,
            sources=target_sources,
            fetched=total_fetched,
            inserted=total_inserted,
            duplicates_skipped=total_dups,
            analyzed=summary["analyzed"],
            fallback_used=summary["fallback_used"],
            last_latency_ms=summary["last_latency_ms"],
            gpu_processor=summary["gpu_processor"],
        )
        return summary
    except Exception as exc:
        logger.exception("Scan pipeline failed")
        scan_state["error"] = str(exc)
        raise
    finally:
        scan_state["running"] = False
        scan_state["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
        last_latency_ms=ollama.get("last_latency_ms"),
    )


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

    req = body or ScanRequest()
    target_sources = _normalize_requested_sources(req)
    max_items = max(1, min(req.max_items_per_source, 25))
    analyze_limit = max(1, min(req.analyze_limit, 100))

    if req.dry_run:
        result = _execute_scan(
            target_sources=target_sources,
            dry_run=True,
            max_items_per_source=max_items,
            analyze_limit=analyze_limit,
        )
        return {
            "status": "dry_run_completed",
            "message": "Dry-run tekshiruvi yakunlandi (bazaga yozilmadi).",
            "result": result,
        }

    background_tasks.add_task(_execute_scan, target_sources, False, max_items, analyze_limit)
    return {
        "status": "started",
        "message": "Yig'ish va AI tahlil jarayoni fon rejimida ishga tushirildi.",
        "sources": target_sources,
        "max_items_per_source": max_items,
    }


@app.get("/api/scan/status")
def api_scan_status() -> Dict[str, Any]:
    return scan_state
