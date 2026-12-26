"""YouTube Data API v3 collector with quota caps, embed_url integrity, dry-run, and deduplication."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

from config import load_sources_config, settings
from database import init_db, insert_comment, upsert_content, upsert_source
from utils.logger import get_logger, log_event, mask_secret

logger = get_logger("social_listening.collectors.youtube")

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"


def collect_youtube(
    queries: Optional[List[str]] = None,
    max_videos_per_query: int = 2,
    max_items_per_source: int = 10,
    api_key: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Search YouTube for education videos and collect top-level comments safely within API quota."""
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
    errors: List[str] = []
    sample_videos: List[Dict[str, str]] = []

    for src in target_queries:
        query = src["query"]
        max_comments = max(1, int(src["max_comments"]))
        per_video_comments = max(1, max_comments // max(1, max_videos_per_query))
        source_id = (
            None
            if dry_run
            else upsert_source(
                platform="youtube",
                name=src["name"],
                handle_or_url=f"youtube:search:{query}",
                is_active=True,
            )
        )

        try:
            resp = requests.get(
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
                log_event(logger, msg, level="warning", status_code=resp.status_code)
                continue

            for item in resp.json().get("items", []):
                video_id = item.get("id", {}).get("videoId")
                snippet = item.get("snippet", {})
                if not video_id:
                    continue

                title = snippet.get("title", "YouTube Video")
                published_at = snippet.get("publishedAt")
                video_url = f"https://www.youtube.com/watch?v={video_id}"
                embed_url = f"https://www.youtube.com/embed/{video_id}"
                videos_found += 1

                if len(sample_videos) < 3:
                    sample_videos.append({"video_id": video_id, "title": title[:100], "embed_url": embed_url})

                content_id = (
                    None
                    if dry_run
                    else upsert_content(
                        platform="youtube",
                        external_id=video_id,
                        title=title,
                        url=video_url,
                        embed_url=embed_url,
                        published_at=published_at,
                        source_id=source_id,
                    )
                )

                c_fetched, c_inserted, c_dups, c_err = _fetch_video_comments(
                    video_id=video_id,
                    content_id=content_id,
                    api_key=key,
                    max_results=per_video_comments,
                    dry_run=dry_run,
                )
                fetched += c_fetched
                inserted += c_inserted
                duplicates_skipped += c_dups
                if c_err:
                    errors.append(c_err)
        except requests.RequestException as exc:
            msg = f"YouTube network error for '{query}': {exc}"
            errors.append(msg)
            log_event(logger, msg, level="warning")

    result = {
        "platform": "youtube",
        "status": "ok" if (not errors or fetched > 0 or videos_found > 0) else "error",
        "dry_run": dry_run,
        "api_key_masked": mask_secret(key),
        "videos_found": videos_found,
        "fetched": fetched,
        "inserted": inserted,
        "duplicates_skipped": duplicates_skipped,
        "errors": errors,
        "sample_videos": sample_videos,
    }
    log_event(
        logger,
        "YouTube collection finished",
        dry_run=dry_run,
        videos_found=videos_found,
        fetched=fetched,
        inserted=inserted,
        duplicates_skipped=duplicates_skipped,
        error_count=len(errors),
    )
    return result


def _fetch_video_comments(
    video_id: str,
    content_id: Optional[int],
    api_key: str,
    max_results: int = 5,
    dry_run: bool = False,
) -> tuple[int, int, int, Optional[str]]:
    try:
        resp = requests.get(
            YOUTUBE_COMMENTS_URL,
            params={
                "part": "snippet",
                "videoId": video_id,
                "maxResults": max_results,
                "order": "time",
                "textFormat": "plainText",
                "key": api_key,
            },
            timeout=15,
        )
        if resp.status_code == 403 and "commentsDisabled" in resp.text:
            return 0, 0, 0, None
        if resp.status_code != 200:
            return 0, 0, 0, f"YouTube comments HTTP {resp.status_code} for {video_id}"

        c_fetched = 0
        c_inserted = 0
        c_dups = 0
        for thread in resp.json().get("items", []):
            top = thread.get("snippet", {}).get("topLevelComment", {})
            c_id = top.get("id")
            c_snip = top.get("snippet", {})
            text = (c_snip.get("textDisplay") or "").strip()
            if not text:
                continue
            author = c_snip.get("authorDisplayName") or "YouTube foydalanuvchisi"
            published_at = c_snip.get("publishedAt")
            c_fetched += 1

            if dry_run or content_id is None:
                continue

            row_id = insert_comment(
                content_id=content_id,
                external_id=c_id,
                author=author,
                text=text,
                published_at=published_at,
            )
            if row_id is not None:
                c_inserted += 1
            else:
                c_dups += 1
        return c_fetched, c_inserted, c_dups, None
    except requests.RequestException as exc:
        return 0, 0, 0, f"YouTube comments network error for {video_id}: {exc}"


if __name__ == "__main__":
    print(collect_youtube(max_videos_per_query=1, max_items_per_source=5, dry_run=True))
