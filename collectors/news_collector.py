"""Uzbekistan education news collector using RSS feeds and BeautifulSoup."""

from __future__ import annotations

import hashlib
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

import requests
from bs4 import BeautifulSoup

from config import settings
from database import init_db, insert_comment, upsert_content, upsert_source

logger = logging.getLogger(__name__)

EDUCATION_KEYWORDS = (
    "ta'lim",
    "talim",
    "maktab",
    "o'qituvchi",
    "oqituvchi",
    "ustoz",
    "darslik",
    "otm",
    "universitet",
    "talaba",
    "imtihon",
    "dtm",
    "vazirlik",
    "bog'cha",
    "bogcha",
    "kollej",
    "litsey",
    "образован",
    "школ",
    "учител",
    "университет",
    "студент",
    "учебник",
    "экзамен",
    "таълим",
    "мактаб",
    "ўқитувчи",
    "дарслик",
)

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SocialListeningBot/1.0",
}


def _parse_rss_date(raw: Optional[str]) -> str:
    if not raw:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        dt = parsedate_to_datetime(raw)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_education_related(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in EDUCATION_KEYWORDS)


def _strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    return " ".join(soup.get_text(" ", strip=True).split())


def collect_news(
    feeds: Optional[List[Dict[str, str]]] = None,
    max_items_per_feed: int = 10,
) -> Dict[str, Any]:
    """Fetch education-related news items from Uzbek RSS feeds."""
    init_db()
    target_feeds = feeds or settings.news_rss_feeds
    articles_added = 0
    entries_added = 0
    errors: List[str] = []

    for feed in target_feeds:
        name = feed.get("name", "Yangiliklar")
        url = feed.get("url", "")
        if not url:
            continue

        source_id = upsert_source(
            platform="news",
            name=name,
            handle_or_url=url,
            is_active=True,
        )

        try:
            resp = requests.get(url, headers=REQUEST_HEADERS, timeout=15)
            if resp.status_code != 200:
                errors.append(f"{name} RSS HTTP {resp.status_code}")
                continue

            root = ET.fromstring(resp.content)
            items = root.findall(".//item")[: max_items_per_feed * 3]
            matched = 0

            for item in items:
                if matched >= max_items_per_feed:
                    break
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc_raw = item.findtext("description") or ""
                desc = _strip_html(desc_raw)
                pub_date = _parse_rss_date(item.findtext("pubDate"))

                combined = f"{title} {desc}"
                if not title or not link or not _is_education_related(combined):
                    continue

                ext_id = hashlib.sha256(link.encode("utf-8")).hexdigest()[:16]
                content_id = upsert_content(
                    platform="news",
                    external_id=ext_id,
                    title=title,
                    url=link,
                    embed_url=None,
                    published_at=pub_date,
                    source_id=source_id,
                )
                articles_added += 1
                matched += 1

                snippet = desc if len(desc) >= 25 else title
                if insert_comment(
                    content_id=content_id,
                    external_id=f"news_{ext_id}",
                    author=f"{name} tahririyati",
                    text=f"{title}. {snippet}" if snippet != title else title,
                    published_at=pub_date,
                ):
                    entries_added += 1

        except Exception as exc:
            msg = f"News collector error for {name}: {exc}"
            logger.warning(msg)
            errors.append(msg)

    return {
        "platform": "news",
        "status": "ok" if not errors or entries_added > 0 else "error",
        "articles": articles_added,
        "comments": entries_added,
        "errors": errors,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(collect_news())
