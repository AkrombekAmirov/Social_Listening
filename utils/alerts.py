"""Optional High-Urgency Alert Guard (disabled by default; enabled via ALERT_HIGH_URGENCY_ENABLED=true)."""

from __future__ import annotations

from typing import Any, Dict, List

import httpx

from config import settings
from utils.logger import get_logger, log_event, mask_secret

logger = get_logger("social_listening.alerts")


def dispatch_high_urgency_alerts(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate newly analyzed items and emit alerts if urgency=='high' and confidence>=threshold."""
    if not settings.alert_high_urgency_enabled:
        return {"enabled": False, "triggered": 0}

    min_conf = settings.alert_min_confidence
    flagged = [
        item
        for item in items
        if item.get("urgency") == "high" and float(item.get("confidence") or 0.0) >= min_conf
    ]
    if not flagged:
        return {"enabled": True, "triggered": 0}

    sent = 0
    for item in flagged:
        log_event(
            logger,
            "HIGH_URGENCY_ALERT triggered",
            level="warning",
            comment_id=item.get("comment_id"),
            category=item.get("category"),
            region=item.get("region"),
            confidence=item.get("confidence"),
            summary_uz=item.get("summary_uz"),
        )
        if settings.alert_webhook_url:
            try:
                with httpx.Client(timeout=5.0) as client:
                    client.post(
                        settings.alert_webhook_url,
                        json={
                            "event": "high_urgency_education_alert",
                            "category": item.get("category"),
                            "region": item.get("region"),
                            "confidence": item.get("confidence"),
                            "summary_uz": item.get("summary_uz"),
                            "evidence_quote": item.get("evidence_quote"),
                        },
                    )
                sent += 1
            except Exception as exc:
                log_event(
                    logger,
                    "Alert webhook delivery failed",
                    level="warning",
                    webhook=mask_secret(settings.alert_webhook_url, 12, 4),
                    error=str(exc),
                )

    return {"enabled": True, "triggered": len(flagged), "webhook_sent": sent}
