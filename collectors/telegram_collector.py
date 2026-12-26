"""Telegram public channel & discussion comment collector using Telethon."""

from __future__ import annotations

import asyncio
import logging
from datetime import timezone
from typing import Any, Dict, List, Optional

from config import settings
from database import init_db, insert_comment, upsert_content, upsert_source

logger = logging.getLogger(__name__)


async def _collect_telegram_async(
    channels: Optional[List[str]] = None,
    posts_per_channel: int = 5,
    comments_per_post: int = 15,
    interactive: bool = False,
) -> Dict[str, Any]:
    init_db()
    if not settings.telegram_api_id or not settings.telegram_api_hash:
        return {
            "platform": "telegram",
            "status": "skipped",
            "reason": "TELEGRAM_API_ID / TELEGRAM_API_HASH not configured",
            "posts": 0,
            "comments": 0,
        }

    try:
        from telethon import TelegramClient
        from telethon.errors import MsgIdInvalidError
    except ImportError as exc:
        return {"platform": "telegram", "status": "error", "reason": f"telethon not installed: {exc}", "posts": 0, "comments": 0}

    target_channels = channels or settings.telegram_channels
    posts_added = 0
    comments_added = 0
    errors: List[str] = []

    client = TelegramClient(
        settings.telegram_session_name,
        settings.telegram_api_id,
        settings.telegram_api_hash,
    )

    try:
        await client.connect()
        if not await client.is_user_authorized():
            if not interactive:
                return {
                    "platform": "telegram",
                    "status": "skipped",
                    "reason": "Telegram session not authorized yet. Run `python -m collectors.telegram_collector` interactively once to sign in.",
                    "posts": 0,
                    "comments": 0,
                }
            await client.start(phone=settings.telegram_phone or None)

        for username in target_channels:
            clean_user = username.lstrip("@").strip()
            if not clean_user:
                continue
            source_id = upsert_source(
                platform="telegram",
                name=f"@{clean_user}",
                handle_or_url=f"https://t.me/{clean_user}",
                is_active=True,
            )
            try:
                entity = await client.get_entity(clean_user)
                async for msg in client.iter_messages(entity, limit=posts_per_channel):
                    if not msg.message:
                        continue
                    post_url = f"https://t.me/{clean_user}/{msg.id}"
                    published_at = (
                        msg.date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if msg.date
                        else None
                    )
                    first_line = msg.message.strip().splitlines()[0][:140]
                    content_id = upsert_content(
                        platform="telegram",
                        external_id=f"{clean_user}_{msg.id}",
                        title=first_line,
                        url=post_url,
                        embed_url=f"https://t.me/{clean_user}/{msg.id}?embed=1",
                        published_at=published_at,
                        source_id=source_id,
                    )
                    posts_added += 1

                    # Collect discussion replies if the channel has comments enabled
                    if getattr(msg, "replies", None) and msg.replies.comments:
                        try:
                            async for reply in client.iter_messages(
                                entity, reply_to=msg.id, limit=comments_per_post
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
                                if insert_comment(
                                    content_id=content_id,
                                    external_id=f"tg_{clean_user}_{msg.id}_{reply.id}",
                                    author=author,
                                    text=reply.message,
                                    published_at=r_pub,
                                ):
                                    comments_added += 1
                        except MsgIdInvalidError:
                            pass
            except Exception as exc:
                msg = f"Telegram channel @{clean_user} error: {exc}"
                logger.warning(msg)
                errors.append(msg)
    finally:
        await client.disconnect()

    return {
        "platform": "telegram",
        "status": "ok" if not errors or comments_added > 0 else "error",
        "posts": posts_added,
        "comments": comments_added,
        "errors": errors,
    }


def collect_telegram(
    channels: Optional[List[str]] = None,
    posts_per_channel: int = 5,
    comments_per_post: int = 15,
    interactive: bool = False,
) -> Dict[str, Any]:
    """Synchronous wrapper for Telegram collection."""
    return asyncio.run(
        _collect_telegram_async(
            channels=channels,
            posts_per_channel=posts_per_channel,
            comments_per_post=comments_per_post,
            interactive=interactive,
        )
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(collect_telegram(interactive=True))
