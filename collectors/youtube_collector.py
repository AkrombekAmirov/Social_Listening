"""High-speed YouTube Data API v3 collector with connection pooling, replies collection, checkpoints, and batch SQLite writes."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter

from config import load_sources_config, settings
from database import (
    init_db,
    insert_comments_batch,
    record_collection_log,
    upsert_checkpoint,
    upsert_content,
    upsert_source,
)
from utils.logger import get_logger, log_event, mask_secret

logger = get_logger("social_listening.collectors.youtube")

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _create_pooled_session() -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=1)
    session.mount("https://", adapter)
    return session


def _fetch_video_comments_and_replies(
    session: requests.Session,
    video_id: str,
    api_key: str,
    max_results: int = 10,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Fetch top-level comments AND inline replies (part='snippet,replies' — zero extra quota cost)."""
    try:
        resp = session.get(
            YOUTUBE_COMMENTS_URL,
            params={
                "part": "snippet,replies",
                "videoId": video_id,
                "maxResults": max_results,
                "order": "time",
                "textFormat": "plainText",
                "key": api_key,
            },
            timeout=15,
        )
        if resp.status_code == 403 and "commentsDisabled" in resp.text:
            return [], None
        if resp.status_code != 200:
            return [], f"YouTube comments HTTP {resp.status_code} for {video_id}"

        collected: List[Dict[str, Any]] = []
        for thread in resp.json().get("items", []):
            top = thread.get("snippet", {}).get("topLevelComment", {})
            c_id = top.get("id")
            c_snip = top.get("snippet", {})
            text = (c_snip.get("textDisplay") or "").strip()
            if text:
                collected.append(
                    {
                        "external_id": c_id,
                        "parent_comment_id": None,
                        "author": c_snip.get("authorDisplayName") or "YouTube foydalanuvchisi",
                        "text": text,
                        "published_at": c_snip.get("publishedAt"),
                        "edited_at": c_snip.get("updatedAt") if c_snip.get("updatedAt") != c_snip.get("publishedAt") else None,
                    }
                )
            # Collect inline replies attached to this comment thread
            for rep in thread.get("replies", {}).get("comments", []):
                r_id = rep.get("id")
                r_snip = rep.get("snippet", {})
                r_text = (r_snip.get("textDisplay") or "").strip()
                if r_text:
                    collected.append(
                        {
                            "external_id": r_id,
                            "parent_comment_id": c_id,
                            "author": r_snip.get("authorDisplayName") or "YouTube foydalanuvchisi",
                            "text": r_text,
                            "published_at": r_snip.get("publishedAt"),
                            "edited_at": r_snip.get("updatedAt") if r_snip.get("updatedAt") != r_snip.get("publishedAt") else None,
                        }
                    )
        return collected, None
    except requests.RequestException as exc:
        return [], f"YouTube comments network error for {video_id}: {exc}"


def collect_youtube(
    queries: Optional[List[str]] = None,
    max_videos_per_query: int = 2,
    max_items_per_source: int = 10,
    api_key: Optional[str] = None,
    dry_run: bool = False,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Search YouTube education videos and collect comments + replies concurrently with pooled HTTP and batch SQLite writes."""
    t_all = time.perf_counter()
    started_at = _utc_now_iso()
    if not dry_run:
        init_db()

    key = (api_key or settings.youtube_api_key or "").strip()
    if not key or key == "your_youtube_api_key_here":
        log_event(logger, "YouTube collector skipped: YOUTUBE_API_KEY missing", level="warning")
        return {
            "platform": "youtube",
            "status": "skipped",
            "dry_run": dry_run,
            "reason": "YOUTUBE_API_KEY missing",
            "fetched": 0,
            "inserted": 0,
            "duplicates_skipped": 0,
            "duration_sec": 0.0,
            "items_per_min": 0.0,
            "errors": [],
        }

    if queries is None:
        sources = load_sources_config("youtube", enabled_only=True)
        target_queries = [
            {
                "name": s.get("name", s["identifier"]),
                "query": s["identifier"],
                "max_comments": min(int(s.get("max_items", max_items_per_source)), max_items_per_source),
            }
            for s in sources
        ]
    else:
        target_queries = [{"name": q, "query": q, "max_comments": max_items_per_source} for q in queries]

    videos_found = 0
    fetched = 0
    inserted = 0
    duplicates_skipped = 0
    replies_found = 0
    errors: List[str] = []
    sample_videos: List[Dict[str, str]] = []

    session = _create_pooled_session()
    try:
        # Step 1: Discover videos across queries
        discovered: List[Dict[str, Any]] = []
        seen_video_ids: set[str] = set()

        for src in target_queries:
            query = src["query"]
            max_comments = max(1, int(src["max_comments"]))
            per_video_comments = max(2, max_comments // max(1, max_videos_per_query))
            source_id = (
                None
                if dry_run
                else upsert_source(platform="youtube", name=src["name"], handle_or_url=f"youtube:search:{query}", is_active=True)
            )
            if progress_callback:
                progress_callback({"current_source": "youtube", "current_channel": src["name"], "current_post_url": None})

            try:
                resp = session.get(
                    YOUTUBE_SEARCH_URL,
                    params={
                        "part": "snippet",
                        "q": query,
                        "type": "video",
                        "order": "relevance",
                        "maxResults": max_videos_per_query,
                        "relevanceLanguage": "uz",
                        "key": key,
                    },
                    timeout=15,
                )
                if resp.status_code != 200:
                    msg = f"YouTube search HTTP {resp.status_code} for '{query}' (key={mask_secret(key)})"
                    errors.append(msg)
                    if not dry_run:
                        upsert_checkpoint(f"youtube:{query}", "youtube", scan_status="error", title=src["name"], increment_error=True)
                    continue

                for item in resp.json().get("items", []):
                    video_id = item.get("id", {}).get("videoId")
                    snippet = item.get("snippet", {})
                    if not video_id or video_id in seen_video_ids:
                        continue
                    seen_video_ids.add(video_id)
                    video_url = f"https://www.youtube.com/watch?v={video_id}"
                    embed_url = f"https://www.youtube.com/embed/{video_id}"
                    discovered.append(
                        {
                            "video_id": video_id,
                            "title": snippet.get("title", "YouTube Video"),
                            "channel_title": snippet.get("channelTitle", ""),
                            "channel_id": snippet.get("channelId", ""),
                            "published_at": snippet.get("publishedAt"),
                            "url": video_url,
                            "embed_url": embed_url,
                            "source_id": source_id,
                            "source_key": f"youtube:{query}",
                            "max_comments": per_video_comments,
                        }
                    )
                    videos_found += 1
                    if len(sample_videos) < 3:
                        sample_videos.append({"video_id": video_id, "title": snippet.get("title", "")[:100], "embed_url": embed_url})
            except requests.RequestException as exc:
                errors.append(f"YouTube network error for '{query}': {exc}")

        # Step 2: Fetch comments + replies concurrently across discovered videos
        if discovered:
            with ThreadPoolExecutor(max_workers=min(4, len(discovered))) as pool:
                fut_map = {
                    pool.submit(_fetch_video_comments_and_replies, session, v["video_id"], key, v["max_comments"]): v
                    for v in discovered
                }
                for fut in as_completed(fut_map):
                    v = fut_map[fut]
                    comments_list, c_err = fut.result()
                    if c_err:
                        errors.append(c_err)
                        continue

                    if progress_callback:
                        progress_callback({"current_source": "youtube", "current_channel": v["channel_title"] or "YouTube", "current_post_url": v["url"]})

                    fetched += len(comments_list)
                    replies_found += sum(1 for x in comments_list if x.get("parent_comment_id"))

                    if not dry_run:
                        content_id = upsert_content(
                            platform="youtube",
                            external_id=v["video_id"],
                            title=v["title"],
                            url=v["url"],
                            embed_url=v["embed_url"],
                            published_at=v["published_at"],
                            source_id=v["source_id"],
                        )
                        batch_rows = [{**c, "content_id": content_id} for c in comments_list]
                        v_ins, v_dups = insert_comments_batch(batch_rows)
                        inserted += v_ins
                        duplicates_skipped += v_dups
                        upsert_checkpoint(
                            v["source_key"],
                            "youtube",
                            scan_status="ok",
                            channel_id=v["channel_id"],
                            title=v["channel_title"] or v["title"][:80],
                            accessibility="public",
                            mark_success=True,
                        )
    finally:
        session.close()

    duration_sec = round(time.perf_counter() - t_all, 3)
    rate_cpm = round((fetched / max(0.01, duration_sec)) * 60.0, 1)
    if not dry_run:
        record_collection_log(
            source_key="youtube:all",
            platform="youtube",
            mode="incremental",
            fetched=fetched,
            inserted=inserted,
            duplicates_skipped=duplicates_skipped,
            comments_count=fetched,
            error_count=len(errors),
            duration_sec=duration_sec,
            started_at=started_at,
            finished_at=_utc_now_iso(),
            details={"videos_found": videos_found, "replies_found": replies_found},
        )

    result = {
        "platform": "youtube",
        "status": "ok" if (not errors or fetched > 0 or videos_found > 0) else "error",
        "dry_run": dry_run,
        "api_key_masked": mask_secret(key),
        "videos_found": videos_found,
        "replies_found": replies_found,
        "fetched": fetched,
        "inserted": inserted,
        "duplicates_skipped": duplicates_skipped,
        "duration_sec": duration_sec,
        "items_per_min": rate_cpm,
        "errors": errors,
        "sample_videos": sample_videos,
    }
    log_event(
        logger,
        "YouTube parallel collection finished",
        dry_run=dry_run,
        videos_found=videos_found,
        replies_found=replies_found,
        fetched=fetched,
        inserted=inserted,
        duplicates_skipped=duplicates_skipped,
        duration_sec=duration_sec,
        items_per_min=rate_cpm,
        error_count=len(errors),
    )
    return result


if __name__ == "__main__":
    print(collect_youtube(max_videos_per_query=2, max_items_per_source=10, dry_run=True))
