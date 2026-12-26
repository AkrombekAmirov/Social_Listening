"""SQLite database schema, nondestructive migrations, checkpoints, AI cache, issue clusters, and batch writes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from config import settings

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL,
    name TEXT NOT NULL,
    handle_or_url TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(platform, handle_or_url)
);

CREATE TABLE IF NOT EXISTS contents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER,
    platform TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    embed_url TEXT,
    published_at TEXT,
    content_hash TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE SET NULL,
    UNIQUE(platform, external_id)
);

CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_id INTEGER NOT NULL,
    external_id TEXT,
    parent_comment_id TEXT,
    author TEXT NOT NULL DEFAULT 'Anonim',
    text TEXT NOT NULL,
    published_at TEXT,
    edited_at TEXT,
    sentiment TEXT,
    urgency TEXT,
    category TEXT,
    intent_type TEXT,
    region TEXT,
    summary_uz TEXT,
    evidence_quote TEXT,
    confidence REAL,
    model_name TEXT,
    prompt_version TEXT,
    latency_ms REAL,
    is_analyzed INTEGER NOT NULL DEFAULT 0,
    is_prefiltered INTEGER NOT NULL DEFAULT 0,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    analyzed_at TEXT,
    analysis_source TEXT,
    content_hash TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (content_id) REFERENCES contents(id) ON DELETE CASCADE,
    UNIQUE(content_id, external_id)
);

CREATE TABLE IF NOT EXISTS collection_checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT NOT NULL UNIQUE,
    platform TEXT NOT NULL,
    entity_kind TEXT,
    channel_id TEXT,
    username TEXT,
    title TEXT,
    accessibility TEXT,
    discussion_group_id TEXT,
    last_message_id INTEGER,
    last_scanned_at TEXT,
    next_cursor TEXT,
    scan_status TEXT NOT NULL DEFAULT 'idle',
    last_success_at TEXT,
    error_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS collection_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT NOT NULL,
    platform TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'incremental',
    fetched INTEGER NOT NULL DEFAULT 0,
    inserted INTEGER NOT NULL DEFAULT 0,
    duplicates_skipped INTEGER NOT NULL DEFAULT 0,
    comments_count INTEGER NOT NULL DEFAULT 0,
    error_count INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    details_json TEXT
);

CREATE TABLE IF NOT EXISTS analysis_cache (
    cache_key TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    urgency TEXT NOT NULL,
    category TEXT NOT NULL,
    intent_type TEXT,
    region TEXT,
    summary_uz TEXT NOT NULL,
    evidence_quote TEXT NOT NULL,
    confidence REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS issues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_key TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    title_uz TEXT NOT NULL,
    top_keywords TEXT,
    comment_count INTEGER NOT NULL DEFAULT 0,
    source_count INTEGER NOT NULL DEFAULT 0,
    region_count INTEGER NOT NULL DEFAULT 0,
    high_urgency_count INTEGER NOT NULL DEFAULT 0,
    is_emerging INTEGER NOT NULL DEFAULT 0,
    is_multi_source INTEGER NOT NULL DEFAULT 0,
    first_seen_at TEXT,
    last_seen_at TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS issue_comments (
    issue_id INTEGER NOT NULL,
    comment_id INTEGER NOT NULL,
    similarity REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (issue_id, comment_id),
    FOREIGN KEY (issue_id) REFERENCES issues(id) ON DELETE CASCADE,
    FOREIGN KEY (comment_id) REFERENCES comments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_contents_platform ON contents(platform);
CREATE INDEX IF NOT EXISTS idx_comments_content_id ON comments(content_id);
CREATE INDEX IF NOT EXISTS idx_comments_is_analyzed ON comments(is_analyzed);
CREATE INDEX IF NOT EXISTS idx_comments_sentiment ON comments(sentiment);
CREATE INDEX IF NOT EXISTS idx_comments_urgency ON comments(urgency);
CREATE INDEX IF NOT EXISTS idx_comments_category ON comments(category);
CREATE INDEX IF NOT EXISTS idx_comments_published_at ON comments(published_at);
CREATE INDEX IF NOT EXISTS idx_checkpoints_platform ON collection_checkpoints(platform);
CREATE INDEX IF NOT EXISTS idx_collection_logs_platform ON collection_logs(platform);
CREATE INDEX IF NOT EXISTS idx_issues_count ON issues(comment_count DESC);
"""

MIGRATION_COLUMNS = {
    "evidence_quote": "TEXT",
    "confidence": "REAL",
    "model_name": "TEXT",
    "prompt_version": "TEXT",
    "latency_ms": "REAL",
    "content_hash": "TEXT",
    "intent_type": "TEXT",
    "parent_comment_id": "TEXT",
    "parent_post_id": "TEXT",
    "thread_id": "TEXT",
    "permalink": "TEXT",
    "is_prefiltered": "INTEGER NOT NULL DEFAULT 0",
    "cache_hit": "INTEGER NOT NULL DEFAULT 0",
    "edited_at": "TEXT",
}

CONTENTS_MIGRATION_COLUMNS = {
    "content_hash": "TEXT",
    "body_text": "TEXT",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_text(text: Optional[str]) -> str:
    return " ".join((text or "").strip().lower().split())


def compute_content_hash(*parts: Optional[str]) -> str:
    """Deterministic SHA-256 hash over normalized text parts for deduplication & caching."""
    normalized = "|".join(normalize_text(p) for p in parts)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def compute_text_hash(text: Optional[str]) -> str:
    """Normalized text-only hash used for cross-source AI analysis caching."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:32]


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    path = db_path or settings.db_path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    """Initialize schema and safely apply nondestructive migrations preserving all existing rows."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(comments)").fetchall()
        }
        for col_name, col_type in MIGRATION_COLUMNS.items():
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE comments ADD COLUMN {col_name} {col_type}")

        existing_content_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(contents)").fetchall()
        }
        for col_name, col_type in CONTENTS_MIGRATION_COLUMNS.items():
            if col_name not in existing_content_cols:
                conn.execute(f"ALTER TABLE contents ADD COLUMN {col_name} {col_type}")

        missing_hashes = conn.execute(
            "SELECT id, content_id, text FROM comments WHERE content_hash IS NULL"
        ).fetchall()
        for row in missing_hashes:
            h = compute_content_hash(str(row["content_id"]), row["text"])
            conn.execute("UPDATE comments SET content_hash = ? WHERE id = ?", (h, row["id"]))

        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_comments_content_hash ON comments(content_id, content_hash)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_contents_hash ON contents(platform, content_hash)"
        )


def upsert_source(
    platform: str,
    name: str,
    handle_or_url: str,
    is_active: bool = True,
    db_path: Optional[str] = None,
) -> int:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sources (platform, name, handle_or_url, is_active)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(platform, handle_or_url)
            DO UPDATE SET name = excluded.name, is_active = excluded.is_active
            """,
            (platform.lower(), name, handle_or_url, 1 if is_active else 0),
        )
        row = conn.execute(
            "SELECT id FROM sources WHERE platform = ? AND handle_or_url = ?",
            (platform.lower(), handle_or_url),
        ).fetchone()
        return int(row["id"])


def upsert_content(
    platform: str,
    external_id: str,
    title: str,
    url: str,
    embed_url: Optional[str] = None,
    published_at: Optional[str] = None,
    source_id: Optional[int] = None,
    body_text: Optional[str] = None,
    db_path: Optional[str] = None,
) -> int:
    c_hash = compute_content_hash(platform.lower(), url, title)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO contents (source_id, platform, external_id, title, url, embed_url, published_at, content_hash, body_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(platform, external_id)
            DO UPDATE SET
                title = excluded.title,
                url = excluded.url,
                embed_url = COALESCE(excluded.embed_url, contents.embed_url),
                published_at = COALESCE(excluded.published_at, contents.published_at),
                source_id = COALESCE(excluded.source_id, contents.source_id),
                content_hash = COALESCE(excluded.content_hash, contents.content_hash),
                body_text = COALESCE(excluded.body_text, contents.body_text)
            """,
            (source_id, platform.lower(), external_id, title, url, embed_url, published_at, c_hash, body_text),
        )
        row = conn.execute(
            "SELECT id FROM contents WHERE platform = ? AND external_id = ?",
            (platform.lower(), external_id),
        ).fetchone()
        return int(row["id"])


def insert_comment(
    content_id: int,
    text: str,
    author: str = "Anonim",
    external_id: Optional[str] = None,
    parent_comment_id: Optional[str] = None,
    published_at: Optional[str] = None,
    edited_at: Optional[str] = None,
    sentiment: Optional[str] = None,
    urgency: Optional[str] = None,
    category: Optional[str] = None,
    intent_type: Optional[str] = None,
    region: Optional[str] = None,
    summary_uz: Optional[str] = None,
    is_analyzed: int = 0,
    analysis_source: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Optional[int]:
    """Insert a comment if not already present (by content_id+external_id OR content_id+content_hash)."""
    text_clean = (text or "").strip()
    if not text_clean:
        return None

    c_hash = compute_content_hash(str(content_id), text_clean)
    analyzed_at = _utc_now_iso() if is_analyzed else None
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO comments (
                content_id, external_id, parent_comment_id, author, text, published_at, edited_at,
                sentiment, urgency, category, intent_type, region, summary_uz,
                is_analyzed, analyzed_at, analysis_source, content_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content_id,
                external_id,
                parent_comment_id,
                author or "Anonim",
                text_clean,
                published_at or _utc_now_iso(),
                edited_at,
                sentiment,
                urgency,
                category,
                intent_type,
                region,
                summary_uz,
                is_analyzed,
                analyzed_at,
                analysis_source,
                c_hash,
            ),
        )
        return cur.lastrowid if cur.rowcount > 0 else None


def insert_comments_batch(
    rows: List[Dict[str, Any]],
    db_path: Optional[str] = None,
) -> Tuple[int, int]:
    """High-speed single-transaction batch insert with deduplication. Returns (inserted, duplicates_skipped)."""
    if not rows:
        return 0, 0

    inserted = 0
    duplicates_skipped = 0
    now_iso = _utc_now_iso()

    with get_connection(db_path) as conn:
        for item in rows:
            text_clean = (item.get("text") or "").strip()
            if not text_clean:
                continue
            content_id = int(item["content_id"])
            c_hash = compute_content_hash(str(content_id), text_clean)
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO comments (
                    content_id, external_id, parent_comment_id, parent_post_id, thread_id, permalink,
                    author, text, published_at, edited_at, content_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    content_id,
                    item.get("external_id"),
                    item.get("parent_comment_id"),
                    item.get("parent_post_id"),
                    item.get("thread_id"),
                    item.get("permalink"),
                    item.get("author") or "Anonim",
                    text_clean,
                    item.get("published_at") or now_iso,
                    item.get("edited_at"),
                    c_hash,
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
            else:
                # If an edited message with same external_id changed text, update it and re-queue for analysis
                ext_id = item.get("external_id")
                edited_at = item.get("edited_at")
                if ext_id and edited_at:
                    upd = conn.execute(
                        """
                        UPDATE comments
                        SET text = ?, edited_at = ?, content_hash = ?, is_analyzed = 0
                        WHERE content_id = ? AND external_id = ? AND content_hash != ?
                        """,
                        (text_clean, edited_at, c_hash, content_id, ext_id, c_hash),
                    )
                    if upd.rowcount > 0:
                        inserted += 1
                        continue
                duplicates_skipped += 1

    return inserted, duplicates_skipped


# --- Checkpoints & Collection Logs ---

def get_checkpoint(source_key: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM collection_checkpoints WHERE source_key = ?", (source_key,)
        ).fetchone()
        return dict(row) if row else None


def upsert_checkpoint(
    source_key: str,
    platform: str,
    scan_status: str = "ok",
    entity_kind: Optional[str] = None,
    channel_id: Optional[str] = None,
    username: Optional[str] = None,
    title: Optional[str] = None,
    accessibility: Optional[str] = None,
    discussion_group_id: Optional[str] = None,
    last_message_id: Optional[int] = None,
    next_cursor: Optional[str] = None,
    increment_error: bool = False,
    mark_success: bool = False,
    db_path: Optional[str] = None,
) -> None:
    now_iso = _utc_now_iso()
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT error_count, last_message_id, last_success_at FROM collection_checkpoints WHERE source_key = ?",
            (source_key,),
        ).fetchone()
        err_cnt = (int(existing["error_count"]) + 1) if (existing and increment_error) else (
            0 if mark_success else (int(existing["error_count"]) if existing else (1 if increment_error else 0))
        )
        best_msg_id = last_message_id
        if existing and existing["last_message_id"] is not None:
            if best_msg_id is None or best_msg_id < int(existing["last_message_id"]):
                best_msg_id = int(existing["last_message_id"])
        success_ts = now_iso if mark_success else (existing["last_success_at"] if existing else None)

        conn.execute(
            """
            INSERT INTO collection_checkpoints (
                source_key, platform, entity_kind, channel_id, username, title,
                accessibility, discussion_group_id, last_message_id, last_scanned_at,
                next_cursor, scan_status, last_success_at, error_count, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_key) DO UPDATE SET
                entity_kind = COALESCE(excluded.entity_kind, collection_checkpoints.entity_kind),
                channel_id = COALESCE(excluded.channel_id, collection_checkpoints.channel_id),
                username = COALESCE(excluded.username, collection_checkpoints.username),
                title = COALESCE(excluded.title, collection_checkpoints.title),
                accessibility = COALESCE(excluded.accessibility, collection_checkpoints.accessibility),
                discussion_group_id = COALESCE(excluded.discussion_group_id, collection_checkpoints.discussion_group_id),
                last_message_id = COALESCE(excluded.last_message_id, collection_checkpoints.last_message_id),
                last_scanned_at = excluded.last_scanned_at,
                next_cursor = COALESCE(excluded.next_cursor, collection_checkpoints.next_cursor),
                scan_status = excluded.scan_status,
                last_success_at = COALESCE(excluded.last_success_at, collection_checkpoints.last_success_at),
                error_count = excluded.error_count,
                updated_at = excluded.updated_at
            """,
            (
                source_key,
                platform.lower(),
                entity_kind,
                channel_id,
                username,
                title,
                accessibility,
                discussion_group_id,
                best_msg_id,
                now_iso,
                next_cursor,
                scan_status,
                success_ts,
                err_cnt,
                now_iso,
            ),
        )


def list_checkpoints(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM collection_checkpoints ORDER BY platform, source_key"
        ).fetchall()
        return [dict(r) for r in rows]


def record_collection_log(
    source_key: str,
    platform: str,
    mode: str,
    fetched: int,
    inserted: int,
    duplicates_skipped: int,
    comments_count: int,
    error_count: int,
    duration_sec: float,
    started_at: str,
    finished_at: str,
    details: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO collection_logs (
                source_key, platform, mode, fetched, inserted, duplicates_skipped,
                comments_count, error_count, duration_sec, started_at, finished_at, details_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_key,
                platform.lower(),
                mode,
                fetched,
                inserted,
                duplicates_skipped,
                comments_count,
                error_count,
                round(duration_sec, 3),
                started_at,
                finished_at,
                json.dumps(details or {}, ensure_ascii=False),
            ),
        )


# --- AI Analysis Cache ---

def build_cache_key(text_hash: str, model_name: str, prompt_version: str, schema_version: str) -> str:
    return f"{text_hash}|{model_name}|{prompt_version}|{schema_version}"


def get_cached_analysis(
    text_hash: str,
    model_name: str,
    prompt_version: str,
    schema_version: str,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    key = build_cache_key(text_hash, model_name, prompt_version, schema_version)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM analysis_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        return dict(row) if row else None


def put_cached_analysis(
    text_hash: str,
    model_name: str,
    prompt_version: str,
    schema_version: str,
    result: Dict[str, Any],
    db_path: Optional[str] = None,
) -> None:
    key = build_cache_key(text_hash, model_name, prompt_version, schema_version)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO analysis_cache (
                cache_key, content_hash, model_name, prompt_version, schema_version,
                sentiment, urgency, category, intent_type, region,
                summary_uz, evidence_quote, confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                text_hash,
                model_name,
                prompt_version,
                schema_version,
                result["sentiment"],
                result["urgency"],
                result["category"],
                result.get("intent_type", "other"),
                result.get("region"),
                result["summary_uz"],
                result["evidence_quote"],
                float(result.get("confidence", 0.7)),
            ),
        )


# --- Analysis Queries & Updates ---

def get_latest_latency_ms(db_path: Optional[str] = None) -> Optional[float]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT latency_ms FROM comments WHERE latency_ms IS NOT NULL ORDER BY analyzed_at DESC, id DESC LIMIT 1"
        ).fetchone()
        return float(row["latency_ms"]) if row and row["latency_ms"] is not None else None


def get_comments_for_reanalysis(
    mode: str = "fallback",
    target_prompt_version: Optional[str] = None,
    limit: int = 100,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if mode == "fallback":
        where_sql = "WHERE c.model_name = 'fallback-rules' OR c.analysis_source = 'fallback' OR c.is_analyzed = 0"
        params: List[Any] = [limit]
    elif mode == "outdated_prompt" and target_prompt_version:
        where_sql = "WHERE c.model_name = 'fallback-rules' OR c.prompt_version IS NULL OR c.prompt_version != ?"
        params = [target_prompt_version, limit]
    else:
        where_sql = ""
        params = [limit]

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT c.id, c.text, c.author, c.published_at,
                   ct.title AS content_title, ct.platform
            FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            {where_sql}
            ORDER BY c.id ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]


def get_unanalyzed_comments(limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.text, c.author, c.published_at,
                   ct.title AS content_title, ct.platform, ct.url AS content_url
            FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            WHERE c.is_analyzed = 0
            ORDER BY c.id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def update_comment_analysis(
    comment_id: int,
    sentiment: str,
    urgency: str,
    category: str,
    region: Optional[str],
    summary_uz: str,
    analysis_source: str = "ollama",
    evidence_quote: Optional[str] = None,
    confidence: Optional[float] = None,
    model_name: Optional[str] = None,
    prompt_version: Optional[str] = None,
    latency_ms: Optional[float] = None,
    intent_type: Optional[str] = None,
    is_prefiltered: bool = False,
    cache_hit: bool = False,
    db_path: Optional[str] = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE comments
            SET sentiment = ?,
                urgency = ?,
                category = ?,
                intent_type = ?,
                region = ?,
                summary_uz = ?,
                evidence_quote = ?,
                confidence = ?,
                model_name = ?,
                prompt_version = ?,
                latency_ms = ?,
                is_analyzed = 1,
                is_prefiltered = ?,
                cache_hit = ?,
                analyzed_at = ?,
                analysis_source = ?
            WHERE id = ?
            """,
            (
                sentiment,
                urgency,
                category,
                intent_type,
                region,
                summary_uz,
                evidence_quote,
                confidence,
                model_name,
                prompt_version,
                latency_ms,
                1 if is_prefiltered else 0,
                1 if cache_hit else 0,
                _utc_now_iso(),
                analysis_source,
                comment_id,
            ),
        )


def get_issues_summary(limit: int = 20, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM issues
            ORDER BY high_urgency_count DESC, comment_count DESC, last_seen_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def clear_all_monitoring_data(keep_cache: bool = True, db_path: Optional[str] = None) -> Dict[str, int]:
    """Wipe all old demo/legacy comments, contents, sources, issues, and checkpoints cleanly."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        old_comments = conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
        old_contents = conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0]
        conn.execute("DELETE FROM issue_comments")
        conn.execute("DELETE FROM issues")
        conn.execute("DELETE FROM comments")
        conn.execute("DELETE FROM contents")
        conn.execute("DELETE FROM sources")
        conn.execute("DELETE FROM collection_checkpoints")
        conn.execute("DELETE FROM collection_logs")
        if not keep_cache:
            conn.execute("DELETE FROM analysis_cache")
        return {"deleted_comments": old_comments, "deleted_contents": old_contents}


def get_stats(exclude_positive: bool = True, db_path: Optional[str] = None) -> Dict[str, Any]:
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    pos_clause = "AND (sentiment IS NULL OR sentiment != 'positive')" if exclude_positive else ""
    c_pos_clause = "AND (c.sentiment IS NULL OR c.sentiment != 'positive')" if exclude_positive else ""
    with get_connection(db_path) as conn:
        total_raw = conn.execute("SELECT COUNT(*) AS cnt FROM comments").fetchone()["cnt"]
        total = conn.execute(f"SELECT COUNT(*) AS cnt FROM comments WHERE 1=1 {pos_clause}").fetchone()["cnt"]
        positive_hidden = conn.execute("SELECT COUNT(*) AS cnt FROM comments WHERE sentiment = 'positive'").fetchone()["cnt"]
        total_contents = conn.execute("SELECT COUNT(*) AS cnt FROM contents").fetchone()["cnt"]
        analyzed = conn.execute(f"SELECT COUNT(*) AS cnt FROM comments WHERE is_analyzed = 1 {pos_clause}").fetchone()["cnt"]
        prefiltered = conn.execute("SELECT COUNT(*) AS cnt FROM comments WHERE is_prefiltered = 1").fetchone()["cnt"]
        cache_hits = conn.execute("SELECT COUNT(*) AS cnt FROM comments WHERE cache_hit = 1").fetchone()["cnt"]
        high_urgency = conn.execute(f"SELECT COUNT(*) AS cnt FROM comments WHERE urgency = 'high' {pos_clause}").fetchone()["cnt"]
        today_count = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM comments WHERE (published_at LIKE ? OR created_at LIKE ?) {pos_clause}",
            (f"{today_prefix}%", f"{today_prefix}%"),
        ).fetchone()["cnt"]

        sentiments = {"positive": 0, "neutral": 0, "negative": 0}
        for row in conn.execute(
            "SELECT sentiment, COUNT(*) AS cnt FROM comments WHERE sentiment IS NOT NULL GROUP BY sentiment"
        ):
            if row["sentiment"] in sentiments:
                sentiments[row["sentiment"]] = row["cnt"]
        if exclude_positive:
            sentiments["positive"] = 0

        categories = [
            {"category": row["category"], "count": row["cnt"]}
            for row in conn.execute(
                f"""
                SELECT COALESCE(category, 'boshqa') AS category, COUNT(*) AS cnt
                FROM comments
                WHERE is_analyzed = 1 {pos_clause}
                GROUP BY COALESCE(category, 'boshqa')
                ORDER BY cnt DESC
                """
            )
        ]

        regions = [
            {"region": row["region"], "count": row["cnt"]}
            for row in conn.execute(
                f"""
                SELECT region, COUNT(*) AS cnt
                FROM comments
                WHERE region IS NOT NULL AND TRIM(region) != '' {pos_clause}
                GROUP BY region
                ORDER BY cnt DESC
                LIMIT 15
                """
            )
        ]

        platforms = [
            {"platform": row["platform"], "count": row["cnt"]}
            for row in conn.execute(
                f"""
                SELECT ct.platform, COUNT(*) AS cnt
                FROM comments c
                JOIN contents ct ON ct.id = c.content_id
                WHERE 1=1 {c_pos_clause}
                GROUP BY ct.platform
                ORDER BY cnt DESC
                """
            )
        ]

        return {
            "total_contents": total_contents,
            "total_comments": total,
            "total_raw_comments": total_raw,
            "positive_hidden": positive_hidden,
            "analyzed_comments": analyzed,
            "unanalyzed_comments": max(0, total - analyzed),
            "prefiltered_comments": prefiltered,
            "cache_hit_comments": cache_hits,
            "high_urgency": high_urgency,
            "today_comments": today_count,
            "sentiments": sentiments,
            "categories": categories,
            "regions": regions,
            "platforms": platforms,
        }


def query_comments(
    platform: Optional[str] = None,
    channel: Optional[str] = None,
    sentiment: Optional[str] = None,
    urgency: Optional[str] = None,
    category: Optional[str] = None,
    region: Optional[str] = None,
    search: Optional[str] = None,
    exclude_positive: bool = True,
    limit: int = 100,
    offset: int = 0,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    clauses: List[str] = []
    params: List[Any] = []

    if exclude_positive and (sentiment or "").lower() != "positive":
        clauses.append("(c.sentiment IS NULL OR c.sentiment != 'positive')")
    if platform:
        clauses.append("ct.platform = ?")
        params.append(platform.lower())
    if channel:
        clean_ch = channel.lstrip("@").strip()
        like_ch = f"%{clean_ch}%"
        clauses.append("(LOWER(ct.external_id) LIKE LOWER(?) OR LOWER(ct.url) LIKE LOWER(?) OR LOWER(COALESCE(s.handle_or_url, '')) LIKE LOWER(?))")
        params.extend([f"{clean_ch}_%", like_ch, like_ch])
    if sentiment:
        clauses.append("c.sentiment = ?")
        params.append(sentiment.lower())
    if urgency:
        clauses.append("c.urgency = ?")
        params.append(urgency.lower())
    if category:
        clauses.append("c.category = ?")
        params.append(category.lower())
    if region:
        clauses.append("LOWER(c.region) = LOWER(?)")
        params.append(region.strip())
    if search:
        like = f"%{search.strip()}%"
        clauses.append("(c.text LIKE ? OR c.summary_uz LIKE ? OR c.author LIKE ? OR ct.title LIKE ?)")
        params.extend([like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_connection(db_path) as conn:
        total = conn.execute(
            f"""
            SELECT COUNT(*) AS cnt
            FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            LEFT JOIN sources s ON s.id = ct.source_id
            {where_sql}
            """,
            params,
        ).fetchone()["cnt"]

        rows = conn.execute(
            f"""
            SELECT
                c.id,
                c.content_id,
                c.parent_comment_id,
                c.parent_post_id,
                c.thread_id,
                c.permalink,
                c.author,
                c.text,
                c.published_at,
                c.edited_at,
                c.sentiment,
                c.urgency,
                c.category,
                c.intent_type,
                c.region,
                c.summary_uz,
                c.evidence_quote,
                c.confidence,
                c.model_name,
                c.prompt_version,
                c.latency_ms,
                c.is_analyzed,
                c.is_prefiltered,
                c.cache_hit,
                c.analyzed_at,
                c.analysis_source,
                ct.platform,
                ct.external_id AS content_external_id,
                ct.title AS content_title,
                ct.body_text AS parent_post_text,
                ct.url AS content_url,
                ct.embed_url AS content_embed_url,
                ct.published_at AS content_published_at,
                s.name AS source_name
            FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            LEFT JOIN sources s ON s.id = ct.source_id
            {where_sql}
            ORDER BY
                CASE c.urgency WHEN 'high' THEN 0 WHEN 'medium' THEN 1 WHEN 'low' THEN 2 ELSE 3 END,
                c.published_at DESC,
                c.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [dict(r) for r in rows],
        }


def get_channel_report(channel: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Generate focused analytics report for a specific Telegram channel (e.g. OTM_Minbari)."""
    clean_ch = channel.lstrip("@").strip()
    like_ch = f"%{clean_ch}%"
    prefix_ch = f"{clean_ch}_%"
    with get_connection(db_path) as conn:
        posts_fetched = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM contents ct
            LEFT JOIN sources s ON s.id = ct.source_id
            WHERE ct.platform = 'telegram'
              AND (LOWER(ct.external_id) LIKE LOWER(?) OR LOWER(ct.url) LIKE LOWER(?) OR LOWER(COALESCE(s.handle_or_url, '')) LIKE LOWER(?))
            """,
            (prefix_ch, like_ch, like_ch),
        ).fetchone()["cnt"]

        comments_fetched = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            LEFT JOIN sources s ON s.id = ct.source_id
            WHERE ct.platform = 'telegram'
              AND (LOWER(ct.external_id) LIKE LOWER(?) OR LOWER(ct.url) LIKE LOWER(?) OR LOWER(COALESCE(s.handle_or_url, '')) LIKE LOWER(?))
            """,
            (prefix_ch, like_ch, like_ch),
        ).fetchone()["cnt"]

        signal_comments = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            LEFT JOIN sources s ON s.id = ct.source_id
            WHERE ct.platform = 'telegram'
              AND c.is_analyzed = 1 AND c.is_prefiltered = 0
              AND (LOWER(ct.external_id) LIKE LOWER(?) OR LOWER(ct.url) LIKE LOWER(?) OR LOWER(COALESCE(s.handle_or_url, '')) LIKE LOWER(?))
            """,
            (prefix_ch, like_ch, like_ch),
        ).fetchone()["cnt"]

        high_urgency_count = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            LEFT JOIN sources s ON s.id = ct.source_id
            WHERE ct.platform = 'telegram'
              AND c.urgency = 'high'
              AND (LOWER(ct.external_id) LIKE LOWER(?) OR LOWER(ct.url) LIKE LOWER(?) OR LOWER(COALESCE(s.handle_or_url, '')) LIKE LOWER(?))
            """,
            (prefix_ch, like_ch, like_ch),
        ).fetchone()["cnt"]

        top_3_rows = conn.execute(
            """
            SELECT c.category, COUNT(*) AS cnt,
                   SUM(CASE WHEN c.urgency = 'high' THEN 1 ELSE 0 END) AS high_cnt,
                   MAX(c.summary_uz) AS sample_summary
            FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            LEFT JOIN sources s ON s.id = ct.source_id
            WHERE ct.platform = 'telegram'
              AND c.is_analyzed = 1 AND c.is_prefiltered = 0
              AND (c.sentiment = 'negative' OR c.urgency = 'high')
              AND (LOWER(ct.external_id) LIKE LOWER(?) OR LOWER(ct.url) LIKE LOWER(?) OR LOWER(COALESCE(s.handle_or_url, '')) LIKE LOWER(?))
            GROUP BY c.category
            ORDER BY high_cnt DESC, cnt DESC
            LIMIT 3
            """,
            (prefix_ch, like_ch, like_ch),
        ).fetchall()

        return {
            "channel": f"@{clean_ch}",
            "posts_fetched": posts_fetched,
            "comments_fetched": comments_fetched,
            "signal_comments": signal_comments,
            "skipped_trivial": max(0, comments_fetched - signal_comments),
            "high_urgency_count": high_urgency_count,
            "top_3_issues": [dict(r) for r in top_3_rows],
        }
