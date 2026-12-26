"""SQLite database schema and data-access layer (structured for easy PostgreSQL migration)."""

from __future__ import annotations

import hashlib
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
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE SET NULL,
    UNIQUE(platform, external_id)
);

CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_id INTEGER NOT NULL,
    external_id TEXT,
    author TEXT NOT NULL DEFAULT 'Anonim',
    text TEXT NOT NULL,
    published_at TEXT,
    sentiment TEXT,
    urgency TEXT,
    category TEXT,
    region TEXT,
    summary_uz TEXT,
    is_analyzed INTEGER NOT NULL DEFAULT 0,
    analyzed_at TEXT,
    analysis_source TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (content_id) REFERENCES contents(id) ON DELETE CASCADE,
    UNIQUE(content_id, external_id)
);

CREATE INDEX IF NOT EXISTS idx_contents_platform ON contents(platform);
CREATE INDEX IF NOT EXISTS idx_comments_content_id ON comments(content_id);
CREATE INDEX IF NOT EXISTS idx_comments_is_analyzed ON comments(is_analyzed);
CREATE INDEX IF NOT EXISTS idx_comments_sentiment ON comments(sentiment);
CREATE INDEX IF NOT EXISTS idx_comments_urgency ON comments(urgency);
CREATE INDEX IF NOT EXISTS idx_comments_category ON comments(category);
CREATE INDEX IF NOT EXISTS idx_comments_published_at ON comments(published_at);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    path = db_path or settings.db_path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


MIGRATION_COLUMNS = {
    "evidence_quote": "TEXT",
    "confidence": "REAL",
    "model_name": "TEXT",
    "prompt_version": "TEXT",
    "latency_ms": "REAL",
    "content_hash": "TEXT",
}

CONTENTS_MIGRATION_COLUMNS = {
    "content_hash": "TEXT",
}


def compute_content_hash(*parts: Optional[str]) -> str:
    """Deterministic SHA-256 hash over normalized text parts for deduplication."""
    normalized = "|".join(" ".join((p or "").lower().split()) for p in parts)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def init_db(db_path: Optional[str] = None) -> None:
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

        # Backfill content_hash for any existing comments that don't have one yet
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
    db_path: Optional[str] = None,
) -> int:
    c_hash = compute_content_hash(platform.lower(), url, title)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO contents (source_id, platform, external_id, title, url, embed_url, published_at, content_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(platform, external_id)
            DO UPDATE SET
                title = excluded.title,
                url = excluded.url,
                embed_url = COALESCE(excluded.embed_url, contents.embed_url),
                published_at = COALESCE(excluded.published_at, contents.published_at),
                source_id = COALESCE(excluded.source_id, contents.source_id),
                content_hash = COALESCE(excluded.content_hash, contents.content_hash)
            """,
            (source_id, platform.lower(), external_id, title, url, embed_url, published_at, c_hash),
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
    published_at: Optional[str] = None,
    sentiment: Optional[str] = None,
    urgency: Optional[str] = None,
    category: Optional[str] = None,
    region: Optional[str] = None,
    summary_uz: Optional[str] = None,
    is_analyzed: int = 0,
    analysis_source: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Optional[int]:
    """Insert a comment if not already present (by content_id + external_id OR content_hash). Returns row id or None if duplicate."""
    text_clean = (text or "").strip()
    if not text_clean:
        return None

    c_hash = compute_content_hash(str(content_id), text_clean)
    analyzed_at = _utc_now_iso() if is_analyzed else None
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO comments (
                content_id, external_id, author, text, published_at,
                sentiment, urgency, category, region, summary_uz,
                is_analyzed, analyzed_at, analysis_source, content_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content_id,
                external_id,
                author or "Anonim",
                text_clean,
                published_at or _utc_now_iso(),
                sentiment,
                urgency,
                category,
                region,
                summary_uz,
                is_analyzed,
                analyzed_at,
                analysis_source,
                c_hash,
            ),
        )
        return cur.lastrowid if cur.rowcount > 0 else None


def get_latest_latency_ms(db_path: Optional[str] = None) -> Optional[float]:
    """Return the most recent analyzed comment latency_ms from SQLite."""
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
    """Select comments eligible for safe sequential reanalysis without deleting any rows."""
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
                   ct.title AS content_title, ct.platform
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
    db_path: Optional[str] = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE comments
            SET sentiment = ?,
                urgency = ?,
                category = ?,
                region = ?,
                summary_uz = ?,
                evidence_quote = ?,
                confidence = ?,
                model_name = ?,
                prompt_version = ?,
                latency_ms = ?,
                is_analyzed = 1,
                analyzed_at = ?,
                analysis_source = ?
            WHERE id = ?
            """,
            (
                sentiment,
                urgency,
                category,
                region,
                summary_uz,
                evidence_quote,
                confidence,
                model_name,
                prompt_version,
                latency_ms,
                _utc_now_iso(),
                analysis_source,
                comment_id,
            ),
        )


def get_stats(db_path: Optional[str] = None) -> Dict[str, Any]:
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) AS cnt FROM comments").fetchone()["cnt"]
        analyzed = conn.execute("SELECT COUNT(*) AS cnt FROM comments WHERE is_analyzed = 1").fetchone()["cnt"]
        high_urgency = conn.execute("SELECT COUNT(*) AS cnt FROM comments WHERE urgency = 'high'").fetchone()["cnt"]
        today_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM comments WHERE published_at LIKE ? OR created_at LIKE ?",
            (f"{today_prefix}%", f"{today_prefix}%"),
        ).fetchone()["cnt"]

        sentiments = {"positive": 0, "neutral": 0, "negative": 0}
        for row in conn.execute(
            "SELECT sentiment, COUNT(*) AS cnt FROM comments WHERE sentiment IS NOT NULL GROUP BY sentiment"
        ):
            if row["sentiment"] in sentiments:
                sentiments[row["sentiment"]] = row["cnt"]

        categories = [
            {"category": row["category"], "count": row["cnt"]}
            for row in conn.execute(
                """
                SELECT COALESCE(category, 'boshqa') AS category, COUNT(*) AS cnt
                FROM comments
                WHERE is_analyzed = 1
                GROUP BY COALESCE(category, 'boshqa')
                ORDER BY cnt DESC
                """
            )
        ]

        regions = [
            {"region": row["region"], "count": row["cnt"]}
            for row in conn.execute(
                """
                SELECT region, COUNT(*) AS cnt
                FROM comments
                WHERE region IS NOT NULL AND TRIM(region) != ''
                GROUP BY region
                ORDER BY cnt DESC
                LIMIT 15
                """
            )
        ]

        platforms = [
            {"platform": row["platform"], "count": row["cnt"]}
            for row in conn.execute(
                """
                SELECT ct.platform, COUNT(*) AS cnt
                FROM comments c
                JOIN contents ct ON ct.id = c.content_id
                GROUP BY ct.platform
                ORDER BY cnt DESC
                """
            )
        ]

        return {
            "total_comments": total,
            "analyzed_comments": analyzed,
            "unanalyzed_comments": total - analyzed,
            "high_urgency": high_urgency,
            "today_comments": today_count,
            "sentiments": sentiments,
            "categories": categories,
            "regions": regions,
            "platforms": platforms,
        }


def query_comments(
    platform: Optional[str] = None,
    sentiment: Optional[str] = None,
    urgency: Optional[str] = None,
    category: Optional[str] = None,
    region: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    clauses: List[str] = []
    params: List[Any] = []

    if platform:
        clauses.append("ct.platform = ?")
        params.append(platform.lower())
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
            {where_sql}
            """,
            params,
        ).fetchone()["cnt"]

        rows = conn.execute(
            f"""
            SELECT
                c.id,
                c.content_id,
                c.author,
                c.text,
                c.published_at,
                c.sentiment,
                c.urgency,
                c.category,
                c.region,
                c.summary_uz,
                c.evidence_quote,
                c.confidence,
                c.model_name,
                c.prompt_version,
                c.latency_ms,
                c.is_analyzed,
                c.analyzed_at,
                c.analysis_source,
                ct.platform,
                ct.external_id AS content_external_id,
                ct.title AS content_title,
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
