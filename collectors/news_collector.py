"""High-speed RSS/Atom education news collector with HTTP connection pooling, checkpoints, and batch SQLite inserts."""

from __future__ import annotations

import hashlib
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, List, Optional

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

from config import load_sources_config
from database import (
    init_db,
    insert_comments_batch,
    record_collection_log,
    upsert_checkpoint,
    upsert_content,
    upsert_source,
)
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
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SocialListeningBot/3.0",
}


def _create_pooled_session() -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=1)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(REQUEST_HEADERS)
    return session


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_date(raw: Optional[str]) -> str:
    if not raw:
        return _utc_now_iso()
    try:
        return parsedate_to_datetime(raw).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return _utc_now_iso()


def _is_education_related(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in EDUCATION_KEYWORDS)


def _strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    return " ".join(soup.get_text(" ", strip=True).split())


def _iter_feed_entries(root: ET.Element) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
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

    ns_entries = root.findall(".//{http://www.w3.org/2005/Atom}entry") or root.findall(".//entry")
    for entry in ns_entries:
        title = (entry.findtext("{http://www.w3.org/2005/Atom}title") or entry.findtext("title") or "").strip()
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
        entries.append({"title": title, "link": link, "description": summary, "published_at": _parse_date(pub)})
    return entries


def _fetch_single_feed(session: requests.Session, feed: Dict[str, Any], timeout: int) -> Dict[str, Any]:
    name = feed.get("name", "Yangiliklar")
    url = feed.get("url", "")
    cap = int(feed.get("max_items", 10))
    t0 = time.perf_counter()
    started_at = _utc_now_iso()
    try:
        resp = session.get(url, timeout=timeout)
        if resp.status_code != 200:
            return {"name": name, "url": url, "status": "error", "error": f"{name} RSS HTTP {resp.status_code}", "entries": [], "duration_sec": time.perf_counter() - t0, "started_at": started_at}
        root = ET.fromstring(resp.content)
        raw_entries = _iter_feed_entries(root)
        matched = [
            e for e in raw_entries
            if e["title"] and e["link"] and _is_education_related(f"{e['title']} {e['description']}")
        ][:cap]
        return {
            "name": name,
            "url": url,
            "status": "ok",
            "total_feed_items": len(raw_entries),
            "entries": matched,
            "duration_sec": time.perf_counter() - t0,
            "started_at": started_at,
        }
    except Exception as exc:
        return {"name": name, "url": url, "status": "error", "error": f"RSS error ({name}): {exc}", "entries": [], "duration_sec": time.perf_counter() - t0, "started_at": started_at}


def collect_news(
    feeds: Optional[List[Dict[str, Any]]] = None,
    max_items_per_feed: int = 10,
    dry_run: bool = False,
    timeout: int = 12,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Fetch education-related news items concurrently across RSS/Atom feeds with batch SQLite inserts."""
    t_all = time.perf_counter()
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

    session = _create_pooled_session()
    try:
        max_workers = min(4, max(1, len(target_feeds)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_single_feed, session, feed, timeout) for feed in target_feeds if feed.get("url")]
            for fut in as_completed(futs):
                res = fut.result()
                name = res["name"]
                url = res["url"]
                source_key = f"rss:{url}"
                if progress_callback:
                    progress_callback({"current_source": "rss", "current_channel": name, "current_post_url": url})

                if res["status"] != "ok":
                    errors.append(res["error"])
                    feed_reports.append({"name": name, "status": "error", "error": res["error"]})
                    if not dry_run:
                        upsert_checkpoint(source_key, "rss", scan_status="error", title=name, increment_error=True)
                    continue

                entries = res["entries"]
                fetched += len(entries)
                f_ins = 0
                f_dups = 0

                if not dry_run:
                    source_id = upsert_source(platform="news", name=name, handle_or_url=url, is_active=True)
                    batch_rows: List[Dict[str, Any]] = []
                    for entry in entries:
                        ext_id = hashlib.sha256(entry["link"].encode("utf-8")).hexdigest()[:16]
                        content_id = upsert_content(
                            platform="news",
                            external_id=ext_id,
                            title=entry["title"],
                            url=entry["link"],
                            embed_url=None,
                            published_at=entry["published_at"],
                            source_id=source_id,
                        )
                        snippet = entry["description"] if len(entry["description"]) >= 25 else entry["title"]
                        body_text = f"{entry['title']}. {snippet}" if snippet != entry["title"] else entry["title"]
                        batch_rows.append(
                            {
                                "content_id": content_id,
                                "external_id": f"news_{ext_id}",
                                "author": f"{name} tahririyati",
                                "text": body_text,
                                "published_at": entry["published_at"],
                            }
                        )
                    f_ins, f_dups = insert_comments_batch(batch_rows)
                    inserted += f_ins
                    duplicates_skipped += f_dups
                    upsert_checkpoint(source_key, "rss", scan_status="ok", title=name, accessibility="public", mark_success=True)
                    record_collection_log(
                        source_key=source_key,
                        platform="rss",
                        mode="incremental",
                        fetched=len(entries),
                        inserted=f_ins,
                        duplicates_skipped=f_dups,
                        comments_count=len(entries),
                        error_count=0,
                        duration_sec=res["duration_sec"],
                        started_at=res["started_at"],
                        finished_at=_utc_now_iso(),
                    )

                feed_reports.append(
                    {
                        "name": name,
                        "status": "ok",
                        "total_feed_items": res["total_feed_items"],
                        "education_matched": len(entries),
                        "inserted": f_ins,
                        "duplicates_skipped": f_dups,
                    }
                )
    finally:
        session.close()

    duration_sec = round(time.perf_counter() - t_all, 3)
    rate_ipm = round((fetched / max(0.01, duration_sec)) * 60.0, 1)
    result = {
        "platform": "rss",
        "status": "ok" if (not errors or fetched > 0) else "error",
        "dry_run": dry_run,
        "fetched": fetched,
        "inserted": inserted,
        "duplicates_skipped": duplicates_skipped,
        "duration_sec": duration_sec,
        "items_per_min": rate_ipm,
        "errors": errors,
        "feeds": feed_reports,
    }
    log_event(
        logger,
        "RSS/News parallel collection finished",
        dry_run=dry_run,
        fetched=fetched,
        inserted=inserted,
        duplicates_skipped=duplicates_skipped,
        duration_sec=duration_sec,
        items_per_min=rate_ipm,
        error_count=len(errors),
    )
    return result


if __name__ == "__main__":
    print(collect_news(max_items_per_feed=5, dry_run=True))
