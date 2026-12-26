"""Structured JSON-line file logger and console logger for LLMOps observability."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from config import BASE_DIR

LOGS_DIR = BASE_DIR / "logs"
APP_LOG_PATH = LOGS_DIR / "app.log"


class JsonLineFormatter(logging.Formatter):
    """Formats log records as structured JSON lines for logs/app.log."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str = "social_listening") -> logging.Logger:
    """Return a configured logger writing structured JSON lines to logs/app.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    file_handler = logging.FileHandler(APP_LOG_PATH, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(JsonLineFormatter())

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    )

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def mask_secret(value: Optional[str], visible_prefix: int = 3, visible_suffix: int = 3) -> str:
    """Mask API keys, tokens, or phone numbers before writing to logs."""
    if not value:
        return "<missing>"
    s = str(value).strip()
    if len(s) <= visible_prefix + visible_suffix:
        return "***"
    return f"{s[:visible_prefix]}***{s[-visible_suffix:]}"


def log_event(logger: logging.Logger, message: str, level: str = "info", **fields: Any) -> None:
    """Emit a structured log event with arbitrary key-value observability fields."""
    log_fn = getattr(logger, level.lower(), logger.info)
    log_fn(message, extra={"structured": fields})
