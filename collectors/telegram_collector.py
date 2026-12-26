"""Strictly READ-ONLY Telegram public channel & discussion collector using Telethon with FloodWait backoff and dry-run."""

from __future__ import annotations

import argparse
import asyncio
from datetime import timezone
from typing import Any, Dict, List, Optional

from config import load_sources_config, settings
from database import init_db, insert_comment, upsert_content, upsert_source
from utils.logger import get_logger, log_event, mask_secret

logger = get_logger("social_listening.collectors.telegram")

CHANNEL_PAUSE_SECONDS = 1.2
MAX_FLOOD_WAIT_SLEEP = 60


async def _collect_telegram_async(
    channels: Optional[List[str]] = None,
    posts_per_channel: int = 3,
    max_items_per_source: int = 10,
    dry_run: bool = False,
    interactive_auth: bool = False,
) -> Dict[str, Any]:
    """Read-only Telegram collector. Never sends, forwards, reacts, or mutates memberships."""
    if not dry_run:
        init_db()

    if not settings.telegram_api_id or not settings.telegram_api_hash:
        log_event(logger, "Telegram collector skipped: API credentials missing", level="warning")
        return {
            "platform": "telegram",
            "status": "skipped",
            "dry_run": dry_run,
            "auth_required": False,
            "reason": "TELEGRAM_API_ID / TELEGRAM_API_HASH not configured",
            "fetched": 0,
            "inserted": 0,
            "duplicates_skipped": 0,
            "errors": [],
        }

    try:
        from telethon import TelegramClient
        from telethon.errors import FloodWaitError, MsgIdInvalidError
    except ImportError as exc:
        return {
            "platform": "telegram",
            "status": "error",
            "dry_run": dry_run,
            "auth_required": False,
            "reason": f"telethon not installed: {exc}",
            "fetched": 0,
            "inserted": 0,
            "duplicates_skipped": 0,
            "errors": [str(exc)],
        }

    if channels is None:
        sources = load_sources_config("telegram", enabled_only=True)
        target_channels = [
            {
                "name": s.get("name", f"@{s['identifier']}"),
                "username": s["identifier"].lstrip("@").strip(),
                "max_items": min(int(s.get("max_items", max_items_per_source)), max_items_per_source),
            }
            for s in sources
            if s.get("identifier")
        ]
    else:
        target_channels = [
            {"name": f"@{c.lstrip('@')}", "username": c.lstrip("@").strip(), "max_items": max_items_per_source}
            for c in channels
            if c.strip()
        ]

    posts_seen = 0
    fetched = 0
    inserted = 0
    duplicates_skipped = 0
    errors: List[str] = []

    client = TelegramClient(
        settings.telegram_session_name,
        settings.telegram_api_id,
        settings.telegram_api_hash,
    )

    try:
        await client.connect()
        if not await client.is_user_authorized():
            if not interactive_auth:
                msg = (
                    "Telegram session avtorizatsiyadan o'tmagan. "
                    "Alohida terminalda `python -m collectors.telegram_collector --auth` buyrug'ini 1 marta bajaring."
                )
                log_event(
                    logger,
                    "Telegram collector skipped: session authorization required",
                    level="warning",
                    phone=mask_secret(settings.telegram_phone, 4, 2),
                )
                return {
                    "platform": "telegram",
                    "status": "auth_required",
                    "dry_run": dry_run,
                    "auth_required": True,
                    "reason": msg,
                    "fetched": 0,
                    "inserted": 0,
                    "duplicates_skipped": 0,
                    "errors": [],
                }
            await client.start(phone=settings.telegram_phone or None)

        for idx, ch in enumerate(target_channels):
            if idx > 0:
                await asyncio.sleep(CHANNEL_PAUSE_SECONDS)

            clean_user = ch["username"]
            ch_cap = max(1, int(ch["max_items"]))
            ch_fetched = 0
            source_id = (
                None
                if dry_run
                else upsert_source(
                    platform="telegram",
                    name=ch["name"],
                    handle_or_url=f"https://t.me/{clean_user}",
                    is_active=True,
                )
            )
            try:
                entity = await client.get_entity(clean_user)
                async for msg in client.iter_messages(entity, limit=posts_per_channel):
                    if ch_fetched >= ch_cap:
                        break
                    if not msg.message:
                        continue
                    post_url = f"https://t.me/{clean_user}/{msg.id}"
                    published_at = (
                        msg.date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if msg.date
                        else None
                    )
                    first_line = msg.message.strip().splitlines()[0][:140]
                    posts_seen += 1

                    content_id = (
                        None
                        if dry_run
                        else upsert_content(
                            platform="telegram",
                            external_id=f"{clean_user}_{msg.id}",
                            title=first_line,
                            url=post_url,
                            embed_url=f"https://t.me/{clean_user}/{msg.id}?embed=1",
                            published_at=published_at,
                            source_id=source_id,
                        )
                    )

                    # Read discussion replies if enabled on the channel
                    if getattr(msg, "replies", None) and msg.replies.comments:
                        remaining = max(1, ch_cap - ch_fetched)
                        try:
                            async for reply in client.iter_messages(
                                entity, reply_to=msg.id, limit=remaining
                            ):
                                if not reply.message:
                                    continue
                                sender = await reply.get_sender()
                                author = (
                                    getattr(sender, "username", None)
                                    or " ".join(
                                        filter(
                                            None,
                                            [
                                                getattr(sender, "first_name", None),
                                                getattr(sender, "last_name", None),
                                            ],
                                        )
                                    )
                                    or "Telegram foydalanuvchisi"
                                )
                                r_pub = (
                                    reply.date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                                    if reply.date
                                    else published_at
                                )
                                fetched += 1
                                ch_fetched += 1

                                if dry_run or content_id is None:
                                    continue

                                row_id = insert_comment(
                                    content_id=content_id,
                                    external_id=f"tg_{clean_user}_{msg.id}_{reply.id}",
                                    author=author,
                                    text=reply.message,
                                    published_at=r_pub,
                                )
                                if row_id is not None:
                                    inserted += 1
                                else:
                                    duplicates_skipped += 1
                        except MsgIdInvalidError:
                            pass
            except FloodWaitError as fw:
                wait_sec = min(int(fw.seconds) + 1, MAX_FLOOD_WAIT_SLEEP)
                msg = f"Telegram FloodWaitError on @{clean_user}: sleeping {wait_sec}s"
                errors.append(msg)
                log_event(logger, msg, level="warning", channel=clean_user, wait_seconds=wait_sec)
                await asyncio.sleep(wait_sec)
            except Exception as exc:
                msg = f"Telegram channel @{clean_user} error: {exc}"
                errors.append(msg)
                log_event(logger, msg, level="warning", channel=clean_user)
    finally:
        await client.disconnect()

    result = {
        "platform": "telegram",
        "status": "ok" if (not errors or fetched > 0 or posts_seen > 0) else "error",
        "dry_run": dry_run,
        "auth_required": False,
        "posts_seen": posts_seen,
        "fetched": fetched,
        "inserted": inserted,
        "duplicates_skipped": duplicates_skipped,
        "errors": errors,
    }
    log_event(
        logger,
        "Telegram read-only collection finished",
        dry_run=dry_run,
        posts_seen=posts_seen,
        fetched=fetched,
        inserted=inserted,
        duplicates_skipped=duplicates_skipped,
        error_count=len(errors),
    )
    return result


def collect_telegram(
    channels: Optional[List[str]] = None,
    posts_per_channel: int = 3,
    max_items_per_source: int = 10,
    dry_run: bool = False,
    interactive_auth: bool = False,
) -> Dict[str, Any]:
    """Synchronous wrapper for read-only Telegram collection."""
    return asyncio.run(
        _collect_telegram_async(
            channels=channels,
            posts_per_channel=posts_per_channel,
            max_items_per_source=max_items_per_source,
            dry_run=dry_run,
            interactive_auth=interactive_auth,
        )
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Read-only Telegram Collector (dry-run & interactive auth CLI)")
    parser.add_argument("--auth", action="store_true", help="Run interactive 1-time Telethon sign-in.")
    parser.add_argument("--dry-run", action="store_true", help="Check connectivity without writing to SQLite.")
    parser.add_argument("--max-items", type=int, default=5, help="Max comments per channel.")
    args = parser.parse_args()
    print(
        collect_telegram(
            max_items_per_source=args.max_items,
            dry_run=args.dry_run,
            interactive_auth=args.auth,
        )
    )


if __name__ == "__main__":
    _cli()
