"""Application configuration loaded from environment / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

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


@dataclass(frozen=True)
class Settings:
    # YouTube Data API v3
    youtube_api_key: str = field(default_factory=lambda: _clean_env("YOUTUBE_API_KEY"))

    # Telegram (Telethon)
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

    # Default search / collection targets for Uzbekistan Ministry of Education
    youtube_queries: List[str] = field(
        default_factory=lambda: [
            "O'zbekiston maktab ta'lim vazirligi",
            "o'qituvchilar maoshi darsliklar O'zbekiston",
            "OTM qabul imtihon DTM O'zbekiston",
        ]
    )
    telegram_channels: List[str] = field(
        default_factory=lambda: [
            "uzedu",
            "eduuz",
            "xalq_talimi_info",
        ]
    )
    news_rss_feeds: List[dict] = field(
        default_factory=lambda: [
            {"name": "Kun.uz", "url": "https://kun.uz/news/rss"},
            {"name": "Gazeta.uz", "url": "https://www.gazeta.uz/uz/rss/"},
            {"name": "Daryo.uz", "url": "https://daryo.uz/rss"},
        ]
    )


settings = Settings()
