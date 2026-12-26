"""Uzbekistan education news collector supporting RSS 2.0 and Atom feeds with dry-run, timeout, and deduplication."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

import requests
from bs4 import BeautifulSoup

from config import load_sources_config
from database import init_db, insert_comment, upsert_content, upsert_source
from utils.logger import get_logger, log_event

logger = get_logger("social_listening.collectors.rss")

EDUCATION_KEYWORDS = (
    "ta'lim", "talim", "maktab", "o'qituvchi", "oqituvchi", "ustoz",
    "darslik", "otm", "universitet", "talaba", "imtihon", "dtm",
    "vazirlik", "bog'cha", "bogcha", "kollej", "litsey", "abituriyent",
    "образован", "школ", "учител", "университет", "студент", "учебник", "экзамен",
    "таълим", "мактаб", "ўқитувчи", "дарслик",
)

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SocialListeningBot/2.0",
}


def _parse_date(raw: Optional[str]) -> str:
    if not raw:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        dt = parsedate_to_datetime(raw)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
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


def _iter_feed_entries(root: ET.Element) -> List[Dict[str, str]]:
    """Parse both RSS 2.0 (<item>) and Atom (<entry>) XML elements cleanly."""
    entries: List[Dict[str, str]] = []

    # RSS 2.0 items
    rss_items = root.findall(".//item")
    if rss_items:
        for item in rss_items:
            entries.append(
                {
                    "title": (item.findtext("title") or "").strip(),
                    "link": (item.findtext("link") or "").strip(),
                    "description": _strip_html(item.findtext("description") or ""),
                    "published_at": _parse_date(item.findtext("pubDate")),
                }
            )
        return entries

    # Atom entries (handle XML namespaces)
    ns_entries = root.findall(".//{http://www.w3.org/2005/Atom}entry") or root.findall(".//entry")
    for entry in ns_entries:
        title = (
            entry.findtext("{http://www.w3.org/2005/Atom}title")
            or entry.findtext("title")
            or ""
        ).strip()
        link_el = entry.find("{http://www.w3.org/2005/Atom}link") or entry.find("link")
        link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
        summary = _strip_html(
            entry.findtext("{http://www.w3.org/2005/Atom}summary")
            or entry.findtext("{http://www.w3.org/2005/Atom}content")
            or entry.findtext("summary")
            or ""
        )
        pub = (
            entry.findtext("{http://www.w3.org/2005/Atom}published")
            or entry.findtext("{http://www.w3.org/2005/Atom}updated")
            or entry.findtext("updated")
        )
        entries.append(
            {
                "title": title,
                "link": link,
                "description": summary,
                "published_at": _parse_date(pub),
            }
        )
    return entries


def collect_news(
    feeds: Optional[List[Dict[str, Any]]] = None,
    max_items_per_feed: int = 10,
    dry_run: bool = False,
    timeout: int = 15,
) -> Dict[str, Any]:
    """Fetch education-related news items from Uzbek RSS/Atom feeds with rate-limiting and deduplication."""
    if not dry_run:
        init_db()

    if feeds is None:
        sources = load_sources_config("rss", enabled_only=True)
        target_feeds = [
            {
                "name": s.get("name", "RSS"),
                "url": s["identifier"],
                "max_items": min(int(s.get("max_items", max_items_per_feed)), max_items_per_feed),
            }
            for s in sources
        ]
    else:
        target_feeds = feeds

    fetched = 0
    inserted = 0
    duplicates_skipped = 0
    errors: List[str] = []
    feed_reports: List[Dict[str, Any]] = []

    for feed in target_feeds:
        name = feed.get("name", "Yangiliklar")
        url = feed.get("url", "")
        cap = int(feed.get("max_items", max_items_per_feed))
        if not url:
            continue

        source_id = (
            None
            if dry_run
            else upsert_source(platform="news", name=name, handle_or_url=url, is_active=True)
        )
        feed_matched = 0

        try:
            resp = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                msg = f"{name} RSS HTTP {resp.status_code}"
                errors.append(msg)
                feed_reports.append({"name": name, "status": "error", "error": msg})
                continue

            root = ET.fromstring(resp.content)
            raw_entries = _iter_feed_entries(root)

            for entry in raw_entries:
                if feed_matched >= cap:
                    break
                title = entry["title"]
                link = entry["link"]
                desc = entry["description"]
                pub_date = entry["published_at"]

                if not title or not link or not _is_education_related(f"{title} {desc}"):
                    continue

                feed_matched += 1
                fetched += 1

                if dry_run:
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
                snippet = desc if len(desc) >= 25 else title
                body_text = f"{title}. {snippet}" if snippet != title else title
                row_id = insert_comment(
                    content_id=content_id,
                    external_id=f"news_{ext_id}",
                    author=f"{name} tahririyati",
                    text=body_text,
                    published_at=pub_date,
                )
                if row_id is not None:
                    inserted += 1
                else:
                    duplicates_skipped += 1

            feed_reports.append(
                {
                    "name": name,
                    "status": "ok",
                    "total_feed_items": len(raw_entries),
                    "education_matched": feed_matched,
                }
            )
        except Exception as exc:
            msg = f"RSS error ({name}): {exc}"
            errors.append(msg)
            feed_reports.append({"name": name, "status": "error", "error": str(exc)})

    result = {
        "platform": "rss",
        "status": "ok" if (not errors or fetched > 0) else "error",
        "dry_run": dry_run,
        "fetched": fetched,
        "inserted": inserted,
        "duplicates_skipped": duplicates_skipped,
        "errors": errors,
        "feeds": feed_reports,
    }
    log_event(
        logger,
        "RSS/News collection finished",
        dry_run=dry_run,
        fetched=fetched,
        inserted=inserted,
        duplicates_skipped=duplicates_skipped,
        error_count=len(errors),
    )
    return result


if __name__ == "__main__":
    print(collect_news(max_items_per_feed=5, dry_run=True))
