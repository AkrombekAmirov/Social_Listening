"""Application configuration package loaded from .env and config/sources.json."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCES_CONFIG_PATH = Path(__file__).resolve().parent / "sources.json"

# Load .env if present; fallback to .env.txt if user stored keys there locally.
_env_path = BASE_DIR / ".env"
_env_txt_path = BASE_DIR / ".env.txt"
if _env_path.exists():
    load_dotenv(_env_path)
elif _env_txt_path.exists():
    load_dotenv(_env_txt_path)


def _clean_env(key: str, default: str = "") -> str:
    """Read env var and strip accidental quotes, whitespace, or trailing commas."""
    val = os.getenv(key, default)
    if val is None:
        return default
    return val.strip().rstrip(",").strip().strip('"').strip("'")


def _clean_int_env(key: str, default: int = 0) -> int:
    raw = _clean_env(key, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


def _clean_bool_env(key: str, default: bool = False) -> bool:
    raw = _clean_env(key, "true" if default else "false").lower()
    return raw in ("1", "true", "yes", "on")


def load_sources_config(source_type: Optional[str] = None, enabled_only: bool = True) -> List[Dict[str, Any]]:
    """Load configured sources from config/sources.json plus optional RSS_FEEDS env override."""
    items: List[Dict[str, Any]] = []
    if SOURCES_CONFIG_PATH.exists():
        try:
            raw = json.loads(SOURCES_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items.extend(raw)
        except Exception:
            pass

    # Support optional comma-separated RSS_FEEDS in .env
    rss_env = _clean_env("RSS_FEEDS", "")
    if rss_env:
        existing_ids = {str(x.get("identifier", "")).strip() for x in items}
        for url in [u.strip() for u in rss_env.split(",") if u.strip()]:
            if url not in existing_ids:
                items.append(
                    {
                        "enabled": True,
                        "source_type": "rss",
                        "name": url.split("/")[2] if "://" in url else url,
                        "identifier": url,
                        "region_hint": None,
                        "max_items": 10,
                        "interval_sec": 1800,
                    }
                )

    result: List[Dict[str, Any]] = []
    for item in items:
        if enabled_only and not item.get("enabled", True):
            continue
        stype = str(item.get("source_type", "")).strip().lower()
        if source_type and stype != source_type.lower():
            continue
        result.append(item)
    return result


@dataclass(frozen=True)
class Settings:
    # YouTube Data API v3
    youtube_api_key: str = field(default_factory=lambda: _clean_env("YOUTUBE_API_KEY"))

    # Telegram (Telethon — strictly read-only)
    telegram_api_id: int = field(default_factory=lambda: _clean_int_env("TELEGRAM_API_ID", 0))
    telegram_api_hash: str = field(default_factory=lambda: _clean_env("TELEGRAM_API_HASH"))
    telegram_phone: str = field(default_factory=lambda: _clean_env("TELEGRAM_PHONE"))
    telegram_session_name: str = field(
        default_factory=lambda: _clean_env("TELEGRAM_SESSION_NAME", str(BASE_DIR / "social_listening_tg"))
    )

    # Local AI (Ollama) - tuned for 4 GB VRAM GPUs (RTX 3050 Ti)
    ollama_base_url: str = field(default_factory=lambda: _clean_env("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    ollama_model: str = field(default_factory=lambda: _clean_env("OLLAMA_MODEL", "qwen2.5:3b"))
    ollama_timeout: int = field(default_factory=lambda: _clean_int_env("OLLAMA_TIMEOUT", 120))
    ollama_connect_timeout: int = field(default_factory=lambda: _clean_int_env("OLLAMA_CONNECT_TIMEOUT", 10))
    ollama_retries: int = field(default_factory=lambda: _clean_int_env("OLLAMA_RETRIES", 2))
    ollama_num_ctx_profile: str = field(default_factory=lambda: _clean_env("OLLAMA_NUM_CTX_PROFILE", "balanced"))
    ollama_num_gpu: int = field(default_factory=lambda: _clean_int_env("OLLAMA_NUM_GPU", 99))
    ollama_num_batch: int = field(default_factory=lambda: _clean_int_env("OLLAMA_NUM_BATCH", 256))
    ollama_flash_attention: int = field(default_factory=lambda: _clean_int_env("OLLAMA_FLASH_ATTENTION", 1))
    ollama_kv_cache_type: str = field(default_factory=lambda: _clean_env("OLLAMA_KV_CACHE_TYPE", "q8_0"))
    prompt_version: str = field(default_factory=lambda: _clean_env("PROMPT_VERSION", "sentiment_v2"))
    max_comment_chars: int = field(default_factory=lambda: _clean_int_env("MAX_COMMENT_CHARS", 800))

    # Optional High-Urgency Alert Guard (disabled by default)
    alert_high_urgency_enabled: bool = field(default_factory=lambda: _clean_bool_env("ALERT_HIGH_URGENCY_ENABLED", False))
    alert_min_confidence: float = field(default_factory=lambda: float(_clean_env("ALERT_MIN_CONFIDENCE", "0.75")))
    alert_webhook_url: str = field(default_factory=lambda: _clean_env("ALERT_WEBHOOK_URL", ""))

    # Database
    db_path: str = field(
        default_factory=lambda: str(
            BASE_DIR / _clean_env("DB_PATH", "social_listening.db")
            if not Path(_clean_env("DB_PATH", "social_listening.db")).is_absolute()
            else Path(_clean_env("DB_PATH", "social_listening.db"))
        )
    )

    # Server
    api_host: str = field(default_factory=lambda: _clean_env("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _clean_int_env("API_PORT", 8000))

    # Convenience accessors backed by config/sources.json
    @property
    def youtube_queries(self) -> List[str]:
        return [s["identifier"] for s in load_sources_config("youtube")]

    @property
    def telegram_channels(self) -> List[str]:
        return [s["identifier"] for s in load_sources_config("telegram")]

    @property
    def news_rss_feeds(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": s.get("name", "RSS"),
                "url": s["identifier"],
                "max_items": int(s.get("max_items", 10)),
                "region_hint": s.get("region_hint"),
            }
            for s in load_sources_config("rss")
        ]


settings = Settings()
