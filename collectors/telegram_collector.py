"""Telegram Deep Collection Engine (Strictly READ-ONLY Telethon):
- Channel & Group discovery metadata (channel_id, title, entity_kind, discussion_group_id)
- Historical paginated collection (streaming iterator, low RAM)
- Incremental collection via collection_checkpoints.last_message_id + edit/reconciliation detection
- Discussion comments linked to parent posts + reply threads (parent_comment_id)
- Optional read-only event-based live monitoring (--live)
- FloodWaitError backoff + non-blocking auth (--auth CLI only)
"""

from __future__ import annotations

import argparse
import asyncio
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from config import load_sources_config, settings
from database import (
    clear_all_monitoring_data,
    get_checkpoint,
    init_db,
    insert_comments_batch,
    record_collection_log,
    upsert_checkpoint,
    upsert_content,
    upsert_source,
)
from utils.logger import get_logger, log_event, mask_secret

logger = get_logger("social_listening.collectors.telegram")

CHANNEL_PAUSE_SECONDS = 1.0
MAX_FLOOD_WAIT_SLEEP = 60


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _msg_iso(dt: Any) -> Optional[str]:
    if not dt:
        return None
    try:
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def _sender_name(sender: Any) -> str:
    if not sender:
        return "Telegram foydalanuvchisi"
    return (
        getattr(sender, "username", None)
        or " ".join(filter(None, [getattr(sender, "first_name", None), getattr(sender, "last_name", None)]))
        or getattr(sender, "title", None)
        or "Telegram foydalanuvchisi"
    )


async def _collect_telegram_async(
    channels: Optional[List[str]] = None,
    posts_per_channel: int = 100,
    max_items_per_source: int = 300,
    mode: str = "historical",  # "historical" | "incremental"
    days_back: int = 10,
    include_replies: bool = True,
    dry_run: bool = False,
    interactive_auth: bool = False,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Strictly read-only Telegram deep collection engine."""
    t_all = time.perf_counter()
    if not dry_run:
        init_db()

    if not settings.telegram_api_id or not settings.telegram_api_hash:
        log_event(logger, "Telegram collector skipped: API credentials missing", level="warning")
        return {
            "platform": "telegram",
            "status": "skipped",
            "mode": mode,
            "dry_run": dry_run,
            "auth_required": False,
            "reason": "TELEGRAM_API_ID / TELEGRAM_API_HASH not configured",
            "fetched": 0,
            "inserted": 0,
            "duplicates_skipped": 0,
            "duration_sec": 0.0,
            "items_per_min": 0.0,
            "errors": [],
        }

    try:
        from telethon import TelegramClient
        from telethon.errors import ChannelPrivateError, FloodWaitError, MsgIdInvalidError, UsernameInvalidError
        from telethon.tl.functions.channels import GetFullChannelRequest
    except ImportError as exc:
        return {
            "platform": "telegram",
            "status": "error",
            "mode": mode,
            "dry_run": dry_run,
            "auth_required": False,
            "reason": f"telethon not installed: {exc}",
            "fetched": 0,
            "inserted": 0,
            "duplicates_skipped": 0,
            "duration_sec": 0.0,
            "items_per_min": 0.0,
            "errors": [str(exc)],
        }

    if channels is None:
        sources = load_sources_config("telegram", enabled_only=True)
        target_sources = [
            {
                "name": s.get("name", f"@{s['identifier']}"),
                "username": s["identifier"].lstrip("@").strip(),
                "entity_kind": s.get("entity_kind", "channel"),
                "max_items": min(int(s.get("max_items", max_items_per_source)), max_items_per_source),
            }
            for s in sources
            if s.get("identifier")
        ]
    else:
        target_sources = [
            {"name": f"@{c.lstrip('@')}", "username": c.lstrip("@").strip(), "entity_kind": "channel", "max_items": max_items_per_source}
            for c in channels
            if c.strip()
        ]

    posts_seen = 0
    comments_seen = 0
    fetched = 0
    inserted = 0
    duplicates_skipped = 0
    errors: List[str] = []
    source_reports: List[Dict[str, Any]] = []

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
                    "mode": mode,
                    "dry_run": dry_run,
                    "auth_required": True,
                    "reason": msg,
                    "fetched": 0,
                    "inserted": 0,
                    "duplicates_skipped": 0,
                    "duration_sec": round(time.perf_counter() - t_all, 3),
                    "items_per_min": 0.0,
                    "errors": [],
                }
            await client.start(phone=settings.telegram_phone or None)

        for idx, src in enumerate(target_sources):
            if idx > 0:
                await asyncio.sleep(CHANNEL_PAUSE_SECONDS)

            t_src = time.perf_counter()
            src_started = _utc_now_iso()
            clean_user = src["username"]
            source_key = f"telegram:{clean_user}"
            ch_cap = max(1, int(src["max_items"]))
            cp = None if dry_run else get_checkpoint(source_key)
            min_id = int(cp["last_message_id"]) if (mode == "incremental" and cp and cp.get("last_message_id")) else 0
            now_utc = datetime.now(timezone.utc)
            cutoff_dt = now_utc - timedelta(days=days_back) if days_back and days_back > 0 else None
            cutoff_str = cutoff_dt.strftime("%Y-%m-%d %H:%M UTC") if cutoff_dt else "chegarasiz"

            if progress_callback:
                progress_callback(
                    {
                        "current_source": "telegram",
                        "current_channel": f"@{clean_user}",
                        "current_post_url": f"https://t.me/{clean_user}",
                        "days_back": days_back,
                        "cutoff_date": cutoff_str,
                        "step_message": f"@{clean_user}: eng oxirgi postdan yuqoriga qarab oxirgi {days_back} kunlik ({cutoff_str} gacha) tekshirish boshlandi...",
                    }
                )

            try:
                entity = await client.get_entity(clean_user)
                entity_id = str(getattr(entity, "id", ""))
                entity_title = getattr(entity, "title", src["name"])
                is_broadcast = bool(getattr(entity, "broadcast", False))
                entity_kind = "channel" if is_broadcast else "group"
                discussion_group_id: Optional[str] = None

                # Discover linked discussion group for broadcast channels (strictly read-only)
                if is_broadcast:
                    try:
                        full = await client(GetFullChannelRequest(entity))
                        linked = getattr(full.full_chat, "linked_chat_id", None)
                        if linked:
                            discussion_group_id = str(linked)
                    except Exception:
                        pass

                source_id = (
                    None
                    if dry_run
                    else upsert_source(platform="telegram", name=entity_title, handle_or_url=f"https://t.me/{clean_user}", is_active=True)
                )

                ch_posts = 0
                ch_comments = 0
                ch_max_msg_id = min_id
                batch_rows: List[Dict[str, Any]] = []

                # Paginated streaming iterator from NEWEST post backwards over the last `days_back` days
                iter_kwargs: Dict[str, Any] = {"limit": posts_per_channel}
                if min_id > 0:
                    iter_kwargs["min_id"] = min_id

                async for msg in client.iter_messages(entity, **iter_kwargs):
                    # Stop cleanly once we walk past the 10-day cutoff window
                    if cutoff_dt and getattr(msg, "date", None):
                        msg_utc = msg.date.astimezone(timezone.utc)
                        if msg_utc < cutoff_dt:
                            if progress_callback:
                                progress_callback(
                                    {
                                        "step_message": f"@{clean_user}: oxirgi {days_back} kunlik chegaraga yetildi ({cutoff_str}). Post tekshiruvi yakunlandi.",
                                    }
                                )
                            break

                    if ch_comments >= ch_cap:
                        break
                    if msg.id and msg.id > ch_max_msg_id:
                        ch_max_msg_id = int(msg.id)
                    if not msg.message:
                        continue

                    post_url = f"https://t.me/{clean_user}/{msg.id}"
                    pub_iso = _msg_iso(msg.date)
                    pub_short = msg.date.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M") if msg.date else ""
                    edit_iso = _msg_iso(getattr(msg, "edit_date", None))
                    first_line = msg.message.strip().splitlines()[0][:140]
                    posts_seen += 1
                    ch_posts += 1

                    if progress_callback:
                        progress_callback(
                            {
                                "current_source": "telegram",
                                "current_channel": f"@{clean_user}",
                                "current_post_id": msg.id,
                                "current_post_date": pub_short,
                                "current_post_url": post_url,
                                "posts_checked": posts_seen,
                                "step_message": f"Post #{msg.id} ({pub_short}) tekshirilmoqda: \"{first_line[:65]}\"",
                            }
                        )

                    content_id = (
                        None
                        if dry_run
                        else upsert_content(
                            platform="telegram",
                            external_id=f"{clean_user}_{msg.id}",
                            title=first_line,
                            url=post_url,
                            embed_url=f"https://t.me/{clean_user}/{msg.id}?embed=1",
                            published_at=pub_iso,
                            source_id=source_id,
                            body_text=msg.message.strip(),
                        )
                    )

                    # For open groups, standalone messages are also comments/feedback items
                    if entity_kind == "group":
                        sender = await msg.get_sender()
                        reply_to_id = str(msg.reply_to.reply_to_msg_id) if getattr(msg, "reply_to", None) and getattr(msg.reply_to, "reply_to_msg_id", None) else None
                        fetched += 1
                        ch_comments += 1
                        if not dry_run and content_id is not None:
                            batch_rows.append(
                                {
                                    "content_id": content_id,
                                    "external_id": f"tg_grp_{clean_user}_{msg.id}",
                                    "parent_comment_id": reply_to_id,
                                    "parent_post_id": f"{clean_user}_{msg.id}",
                                    "thread_id": reply_to_id or str(msg.id),
                                    "permalink": post_url,
                                    "author": _sender_name(sender),
                                    "text": msg.message,
                                    "published_at": pub_iso,
                                    "edited_at": edit_iso,
                                }
                            )
                        continue

                    # For broadcast channels, collect linked discussion comments with exact Copy message link
                    post_reply_count = 0
                    if include_replies and getattr(msg, "replies", None) and msg.replies.comments:
                        remaining = max(1, ch_cap - ch_comments)
                        try:
                            async for reply in client.iter_messages(entity, reply_to=msg.id, limit=remaining):
                                if not reply.message:
                                    continue
                                sender = await reply.get_sender()
                                r_parent = (
                                    str(reply.reply_to.reply_to_msg_id)
                                    if getattr(reply, "reply_to", None) and getattr(reply.reply_to, "reply_to_msg_id", None)
                                    else str(msg.id)
                                )
                                # Official Telegram "Copy message link" format for channel post comments
                                reply_permalink = (
                                    f"https://t.me/{clean_user}/{msg.id}?comment={reply.id}"
                                    if getattr(reply, "id", None)
                                    else post_url
                                )
                                fetched += 1
                                comments_seen += 1
                                ch_comments += 1
                                post_reply_count += 1
                                if not dry_run and content_id is not None:
                                    batch_rows.append(
                                        {
                                            "content_id": content_id,
                                            "external_id": f"tg_{clean_user}_{msg.id}_{reply.id}",
                                            "parent_comment_id": r_parent,
                                            "parent_post_id": f"{clean_user}_{msg.id}",
                                            "thread_id": str(msg.id),
                                            "permalink": reply_permalink,
                                            "author": _sender_name(sender),
                                            "text": reply.message,
                                            "published_at": _msg_iso(reply.date) or pub_iso,
                                            "edited_at": _msg_iso(getattr(reply, "edit_date", None)),
                                        }
                                    )
                                if progress_callback:
                                    progress_callback(
                                        {
                                            "comments_checked": comments_seen,
                                            "current_comment_link": reply_permalink,
                                        }
                                    )
                        except MsgIdInvalidError:
                            pass

                    if progress_callback:
                        progress_callback(
                            {
                                "posts_checked": posts_seen,
                                "comments_checked": comments_seen,
                                "step_message": f"Post #{msg.id}: {post_reply_count} ta izoh olindi (Copy message link tayyor).",
                            }
                        )

                ch_ins, ch_dups = (0, 0) if dry_run else insert_comments_batch(batch_rows)
                inserted += ch_ins
                duplicates_skipped += ch_dups
                src_dur = round(time.perf_counter() - t_src, 3)

                if not dry_run:
                    upsert_checkpoint(
                        source_key=source_key,
                        platform="telegram",
                        scan_status="ok",
                        entity_kind=entity_kind,
                        channel_id=entity_id,
                        username=clean_user,
                        title=entity_title,
                        accessibility="public",
                        discussion_group_id=discussion_group_id,
                        last_message_id=ch_max_msg_id if ch_max_msg_id > 0 else None,
                        mark_success=True,
                    )
                    record_collection_log(
                        source_key=source_key,
                        platform="telegram",
                        mode=mode,
                        fetched=ch_comments,
                        inserted=ch_ins,
                        duplicates_skipped=ch_dups,
                        comments_count=ch_comments,
                        error_count=0,
                        duration_sec=src_dur,
                        started_at=src_started,
                        finished_at=_utc_now_iso(),
                        details={"posts_seen": ch_posts, "discussion_group_id": discussion_group_id, "entity_kind": entity_kind},
                    )

                source_reports.append(
                    {
                        "username": clean_user,
                        "entity_kind": entity_kind,
                        "has_discussion": discussion_group_id is not None,
                        "posts_seen": ch_posts,
                        "comments_fetched": ch_comments,
                        "inserted": ch_ins,
                        "duplicates_skipped": ch_dups,
                        "duration_sec": src_dur,
                    }
                )
            except FloodWaitError as fw:
                wait_sec = min(int(fw.seconds) + 1, MAX_FLOOD_WAIT_SLEEP)
                msg = f"Telegram FloodWaitError on @{clean_user}: sleeping {wait_sec}s"
                errors.append(msg)
                log_event(
                    logger,
                    msg,
                    level="warning",
                    channel=clean_user,
                    wait_seconds=wait_sec,
                    phone=mask_secret(settings.telegram_phone, 4, 2),
                )
                if not dry_run:
                    upsert_checkpoint(source_key, "telegram", scan_status="rate_limited", username=clean_user, increment_error=True)
                await asyncio.sleep(wait_sec)
            except (ChannelPrivateError, UsernameInvalidError) as exc:
                msg = f"Telegram @{clean_user} inaccessible: {exc}"
                errors.append(msg)
                if not dry_run:
                    upsert_checkpoint(source_key, "telegram", scan_status="inaccessible", username=clean_user, accessibility="private_or_invalid", increment_error=True)
            except Exception as exc:
                msg = f"Telegram @{clean_user} error: {exc}"
                errors.append(msg)
                if not dry_run:
                    upsert_checkpoint(source_key, "telegram", scan_status="error", username=clean_user, increment_error=True)
    finally:
        await client.disconnect()

    duration_sec = round(time.perf_counter() - t_all, 3)
    rate_ipm = round((fetched / max(0.01, duration_sec)) * 60.0, 1)
    result = {
        "platform": "telegram",
        "status": "ok" if (not errors or fetched > 0 or posts_seen > 0) else "error",
        "mode": mode,
        "dry_run": dry_run,
        "auth_required": False,
        "posts_seen": posts_seen,
        "comments_seen": comments_seen,
        "fetched": fetched,
        "inserted": inserted,
        "duplicates_skipped": duplicates_skipped,
        "duration_sec": duration_sec,
        "items_per_min": rate_ipm,
        "errors": errors,
        "sources": source_reports,
    }
    log_event(
        logger,
        "Telegram deep read-only collection finished",
        mode=mode,
        dry_run=dry_run,
        posts_seen=posts_seen,
        fetched=fetched,
        inserted=inserted,
        duplicates_skipped=duplicates_skipped,
        duration_sec=duration_sec,
        items_per_min=rate_ipm,
        error_count=len(errors),
    )
    return result


async def _run_live_monitor_async() -> None:
    """Strictly read-only event-based Telegram live monitor (CLI --live), deduplicated via SQLite content_hash."""
    from telethon import TelegramClient, events

    init_db()
    channels = [s["identifier"].lstrip("@").strip() for s in load_sources_config("telegram", enabled_only=True)]
    client = TelegramClient(settings.telegram_session_name, settings.telegram_api_id, settings.telegram_api_hash)
    await client.connect()
    if not await client.is_user_authorized():
        print("Telegram session not authorized. Run `--auth` first.")
        await client.disconnect()
        return

    @client.on(events.NewMessage(chats=channels))
    async def _on_new_message(event: Any) -> None:
        msg = event.message
        if not msg or not msg.message:
            return
        chat = await event.get_chat()
        username = getattr(chat, "username", str(chat.id))
        source_id = upsert_source("telegram", getattr(chat, "title", username), f"https://t.me/{username}")
        content_id = upsert_content(
            platform="telegram",
            external_id=f"{username}_{msg.id}",
            title=msg.message.strip().splitlines()[0][:140],
            url=f"https://t.me/{username}/{msg.id}",
            embed_url=f"https://t.me/{username}/{msg.id}?embed=1",
            published_at=_msg_iso(msg.date),
            source_id=source_id,
        )
        sender = await event.get_sender()
        insert_comments_batch(
            [
                {
                    "content_id": content_id,
                    "external_id": f"tg_live_{username}_{msg.id}",
                    "author": _sender_name(sender),
                    "text": msg.message,
                    "published_at": _msg_iso(msg.date),
                }
            ]
        )
        upsert_checkpoint(f"telegram:{username}", "telegram", scan_status="live", last_message_id=int(msg.id), mark_success=True)

    print(f"Live read-only Telegram monitor listening on {len(channels)} channels/groups... (Ctrl+C to stop)")
    await client.run_until_disconnected()


def collect_telegram(
    channels: Optional[List[str]] = None,
    posts_per_channel: int = 100,
    max_items_per_source: int = 300,
    mode: str = "historical",
    days_back: int = 10,
    include_replies: bool = True,
    dry_run: bool = False,
    interactive_auth: bool = False,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Synchronous entry point for Telegram deep collection (safe in worker threads)."""
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(
            _collect_telegram_async(
                channels=channels,
                posts_per_channel=posts_per_channel,
                max_items_per_source=max_items_per_source,
                mode=mode,
                days_back=days_back,
                include_replies=include_replies,
                dry_run=dry_run,
                interactive_auth=interactive_auth,
                progress_callback=progress_callback,
            )
        )
    finally:
        loop.close()


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Telegram Deep Read-Only Collection Engine")
    parser.add_argument("--channel", default=None, help="Target channel username (e.g. @OTM_Minbari).")
    parser.add_argument("--include-replies", action=argparse.BooleanOptionalAction, default=True, help="Collect discussion replies under posts (default: True).")
    parser.add_argument("--auth", action="store_true", help="1-time interactive Telethon sign-in.")
    parser.add_argument("--dry-run", action="store_true", help="Test connectivity without DB writes.")
    parser.add_argument("--reset-db", action="store_true", help="Clear old monitoring data before scanning.")
    parser.add_argument("--mode", choices=["incremental", "historical"], default="historical")
    parser.add_argument("--days", type=int, default=10, help="Scan from newest post backwards for N days (default: 10).")
    parser.add_argument("--max-items", type=int, default=300)
    parser.add_argument("--posts-limit", type=int, default=100)
    parser.add_argument("--live", action="store_true", help="Start read-only event-based live monitor.")
    args = parser.parse_args()

    if args.reset_db and not args.dry_run:
        cleared = clear_all_monitoring_data(keep_cache=True)
        print("Cleared old DB data:", cleared)

    if args.live:
        asyncio.run(_run_live_monitor_async())
    else:
        target_channels = [args.channel] if args.channel else None
        print(
            collect_telegram(
                channels=target_channels,
                posts_per_channel=args.posts_limit,
                max_items_per_source=args.max_items,
                mode=args.mode,
                days_back=args.days,
                include_replies=args.include_replies,
                dry_run=args.dry_run,
                interactive_auth=args.auth,
            )
        )


if __name__ == "__main__":
    _cli()
