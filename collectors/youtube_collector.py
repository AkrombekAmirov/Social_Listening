"""YouTube Data API v3 collector for Uzbekistan education videos and comments."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import requests

from config import settings
from database import init_db, insert_comment, upsert_content, upsert_source

logger = logging.getLogger(__name__)

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"


def collect_youtube(
    queries: Optional[List[str]] = None,
    max_videos_per_query: int = 3,
    max_comments_per_video: int = 20,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Search YouTube for education videos and collect their top-level comments."""
    init_db()
    key = (api_key or settings.youtube_api_key or "").strip()
    if not key or key == "your_youtube_api_key_here":
        logger.warning("YOUTUBE_API_KEY is not configured; skipping YouTube collection.")
        return {"platform": "youtube", "status": "skipped", "reason": "YOUTUBE_API_KEY missing", "videos": 0, "comments": 0}

    search_queries = queries or settings.youtube_queries
    videos_added = 0
    comments_added = 0
    errors: List[str] = []

    for query in search_queries:
        source_id = upsert_source(
            platform="youtube",
            name=f"YouTube qidiruv: {query}",
            handle_or_url=f"youtube:search:{query}",
            is_active=True,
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
                msg = f"Search HTTP {resp.status_code} for '{query}': {resp.text[:200]}"
                logger.warning(msg)
                errors.append(msg)
                continue

            items = resp.json().get("items", [])
            for item in items:
                video_id = item.get("id", {}).get("videoId")
                snippet = item.get("snippet", {})
                if not video_id:
                    continue

                title = snippet.get("title", "YouTube Video")
                published_at = snippet.get("publishedAt")
                video_url = f"https://www.youtube.com/watch?v={video_id}"
                embed_url = f"https://www.youtube.com/embed/{video_id}"

                content_id = upsert_content(
                    platform="youtube",
                    external_id=video_id,
                    title=title,
                    url=video_url,
                    embed_url=embed_url,
                    published_at=published_at,
                    source_id=source_id,
                )
                videos_added += 1

                # Fetch comment threads for this video
                c_added, c_err = _fetch_video_comments(
                    video_id=video_id,
                    content_id=content_id,
                    api_key=key,
                    max_results=max_comments_per_video,
                )
                comments_added += c_added
                if c_err:
                    errors.append(c_err)
        except requests.RequestException as exc:
            msg = f"YouTube network error for '{query}': {exc}"
            logger.warning(msg)
            errors.append(msg)

    return {
        "platform": "youtube",
        "status": "ok" if not errors or comments_added > 0 else "error",
        "videos": videos_added,
        "comments": comments_added,
        "errors": errors,
    }


def _fetch_video_comments(
    video_id: str,
    content_id: int,
    api_key: str,
    max_results: int = 20,
) -> tuple[int, Optional[str]]:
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
            return 0, None
        if resp.status_code != 200:
            return 0, f"Comments HTTP {resp.status_code} for video {video_id}: {resp.text[:160]}"

        added = 0
        for thread in resp.json().get("items", []):
            top = thread.get("snippet", {}).get("topLevelComment", {})
            c_id = top.get("id")
            c_snip = top.get("snippet", {})
            text = (c_snip.get("textDisplay") or "").strip()
            author = c_snip.get("authorDisplayName") or "YouTube foydalanuvchisi"
            published_at = c_snip.get("publishedAt")

            if insert_comment(
                content_id=content_id,
                external_id=c_id,
                author=author,
                text=text,
                published_at=published_at,
            ):
                added += 1
        return added, None
    except requests.RequestException as exc:
        return 0, f"YouTube comments network error for {video_id}: {exc}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(collect_youtube())
