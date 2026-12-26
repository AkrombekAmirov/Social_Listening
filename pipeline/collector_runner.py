"""Parallel Multi-Source Collection & Sequential GPU Analysis Pipeline with Live Telemetry."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from analyzer.ollama_client import analyze_pending_comments, check_ollama_status
from collectors.news_collector import collect_news
from collectors.telegram_collector import collect_telegram
from collectors.youtube_collector import collect_youtube
from utils.logger import get_logger, log_event

logger = get_logger("social_listening.pipeline")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LivePipelineState:
    """Thread-safe live telemetry state exposed to /api/metrics/live and /api/scan/status."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.data: Dict[str, Any] = {
            "running": False,
            "phase": "idle",  # idle | collecting | analyzing | done | error
            "started_at": None,
            "finished_at": None,
            "days_back": 10,
            "cutoff_date": None,
            "posts_checked": 0,
            "comments_checked": 0,
            "current_source": None,
            "current_channel": None,
            "current_post_id": None,
            "current_post_date": None,
            "current_post_url": None,
            "current_comment_link": None,
            "current_ai_task": None,
            "collection_speed_ipm": 0.0,
            "analysis_speed_cpm": 0.0,
            "failed_items": 0,
            "live_steps": [],
            "last_result": None,
            "error": None,
        }

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            step_msg = kwargs.pop("step_message", None)
            self.data.update(kwargs)
            if step_msg:
                steps: List[Dict[str, str]] = list(self.data.get("live_steps") or [])
                steps.append(
                    {
                        "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                        "message": str(step_msg),
                        "url": kwargs.get("current_post_url") or self.data.get("current_post_url") or "",
                    }
                )
                self.data["live_steps"] = steps[-60:]

    def clear_steps(self) -> None:
        with self._lock:
            self.data["live_steps"] = []
            self.data["posts_checked"] = 0
            self.data["comments_checked"] = 0

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self.data)
            snap["live_steps"] = list(self.data.get("live_steps") or [])
            return snap


pipeline_state = LivePipelineState()


def run_parallel_pipeline(
    target_sources: List[str],
    dry_run: bool = False,
    mode: str = "historical",
    days_back: int = 10,
    max_items_per_source: int = 300,
    analyze_limit: int = 200,
    use_prefilter: bool = True,
    use_cache: bool = True,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """Run enabled collectors in parallel, then run sequential 4 GB VRAM AI analysis with live step-by-step progress."""
    t_total = time.perf_counter()
    pipeline_state.clear_steps()
    pipeline_state.update(
        running=True,
        phase="collecting",
        started_at=_utc_now_iso(),
        finished_at=None,
        days_back=days_back,
        current_source=", ".join(target_sources),
        current_channel=None,
        current_post_id=None,
        current_post_date=None,
        current_post_url=None,
        current_comment_link=None,
        current_ai_task=None,
        error=None,
        step_message=f"Skanerlash boshlandi (oxirgi {days_back} kunlik, eng oxirgi postdan yuqoriga qarab)...",
    )

    def _on_collect_progress(info: Dict[str, Any]) -> None:
        filtered = {k: v for k, v in info.items() if v is not None}
        if filtered:
            pipeline_state.update(**filtered)

    def _on_ai_progress(info: Dict[str, Any]) -> None:
        pipeline_state.update(
            current_ai_task=info.get("current_ai_task"),
            analysis_speed_cpm=info.get("analysis_speed_cpm", 0.0),
            step_message=f"AI tahlil: {info.get('current_ai_task')} ({info.get('analysis_speed_cpm', 0)} izoh/min)",
        )

    by_source: Dict[str, Any] = {}
    all_errors: List[str] = []
    total_fetched = 0
    total_inserted = 0
    total_dups = 0

    try:
        t_collect0 = time.perf_counter()
        tasks: Dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=min(3, max(1, len(target_sources)))) as pool:
            if "rss" in target_sources:
                tasks["rss"] = pool.submit(
                    collect_news,
                    max_items_per_feed=max_items_per_source,
                    dry_run=dry_run,
                    progress_callback=_on_collect_progress,
                )
            if "youtube" in target_sources:
                tasks["youtube"] = pool.submit(
                    collect_youtube,
                    max_videos_per_query=2,
                    max_items_per_source=max_items_per_source,
                    dry_run=dry_run,
                    progress_callback=_on_collect_progress,
                )
            if "telegram" in target_sources:
                tasks["telegram"] = pool.submit(
                    collect_telegram,
                    posts_per_channel=100,
                    max_items_per_source=max_items_per_source,
                    mode=mode,
                    days_back=days_back,
                    include_replies=True,
                    dry_run=dry_run,
                    interactive_auth=False,
                    progress_callback=_on_collect_progress,
                )

            for src_name, fut in tasks.items():
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {
                        "platform": src_name,
                        "status": "error",
                        "fetched": 0,
                        "inserted": 0,
                        "duplicates_skipped": 0,
                        "errors": [str(exc)],
                    }
                by_source[src_name] = res
                total_fetched += int(res.get("fetched", 0))
                total_inserted += int(res.get("inserted", 0))
                total_dups += int(res.get("duplicates_skipped", 0))
                all_errors.extend(res.get("errors", []))

        collect_sec = max(0.01, time.perf_counter() - t_collect0)
        collect_ipm = round((total_fetched / collect_sec) * 60.0, 1)
        pipeline_state.update(
            collection_speed_ipm=collect_ipm,
            failed_items=len(all_errors),
        )

        analysis_result: Optional[Dict[str, Any]] = None
        if not dry_run:
            pipeline_state.update(phase="analyzing", current_ai_task="Prefilter + Cache + Qwen2.5:3b (100% GPU)")
            analysis_result = analyze_pending_comments(
                limit=analyze_limit,
                vram_profile="balanced",
                use_prefilter=use_prefilter,
                use_cache=use_cache,
                batch_size=batch_size,
                progress_callback=_on_ai_progress,
            )

        total_sec = round(time.perf_counter() - t_total, 3)
        ollama_now = check_ollama_status()
        summary = {
            "dry_run": dry_run,
            "mode": mode,
            "sources": target_sources,
            "fetched": total_fetched,
            "inserted": total_inserted,
            "duplicates_skipped": total_dups,
            "analyzed": int(analysis_result.get("processed", 0)) if analysis_result else 0,
            "prefiltered": int(analysis_result.get("prefiltered", 0)) if analysis_result else 0,
            "cache_hits": int(analysis_result.get("cache_hits", 0)) if analysis_result else 0,
            "llm_calls_saved": int(analysis_result.get("llm_calls_saved", 0)) if analysis_result else 0,
            "fallback_used": int(analysis_result.get("fallback_analyzed", 0)) if analysis_result else 0,
            "errors": all_errors,
            "collection_duration_sec": round(collect_sec, 3),
            "total_duration_sec": total_sec,
            "collection_speed_ipm": collect_ipm,
            "analysis_speed_cpm": float(analysis_result.get("analysis_speed_cpm", 0.0)) if analysis_result else 0.0,
            "last_latency_ms": ollama_now.get("last_latency_ms"),
            "gpu_processor": ollama_now.get("gpu_processor"),
            "alerts": analysis_result.get("alerts") if analysis_result else None,
            "issues": analysis_result.get("issues") if analysis_result else None,
            "by_source": by_source,
            "analysis": analysis_result,
        }
        pipeline_state.update(
            phase="done",
            last_result=summary,
            analysis_speed_cpm=summary["analysis_speed_cpm"],
            current_ai_task=None,
        )
        log_event(
            logger,
            "Parallel pipeline completed",
            dry_run=dry_run,
            mode=mode,
            fetched=total_fetched,
            inserted=total_inserted,
            duplicates_skipped=total_dups,
            analyzed=summary["analyzed"],
            llm_calls_saved=summary["llm_calls_saved"],
            collection_speed_ipm=collect_ipm,
            analysis_speed_cpm=summary["analysis_speed_cpm"],
            total_duration_sec=total_sec,
        )
        return summary
    except Exception as exc:
        logger.exception("Parallel pipeline failed")
        pipeline_state.update(phase="error", error=str(exc))
        raise
    finally:
        pipeline_state.update(running=False, finished_at=_utc_now_iso())
