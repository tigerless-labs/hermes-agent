"""Move inbound attachments into their chat's cache directory (``terminal.docker_cache_scope: chat``).

Platform adapters cache attachments before the gateway knows the session, so the files land in the
shared cache roots. With chat scoping on, the gateway moves each one into
``<cache dir>/chats/<platform>-<chat>/`` as soon as the event arrives — the only directory that
chat's sandbox mounts — and rewrites the event's paths. With ``line`` that is the part of the chat's
caches every line of it reads: what someone sent in a chat, the whole chat already sees.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _platform_name(source: Any) -> str:
    platform = getattr(source, "platform", None)
    return str(getattr(platform, "value", platform) or "")


def scope_inbound_media(event: Any, source: Any) -> None:
    from hermes_constants import (
        chat_cache_scope_enabled, chat_scope_slug, get_hermes_dir, line_cache_scope_enabled, shared_scope_slug)
    from tools.credential_files import _CACHE_DIRS

    media = getattr(event, "media_urls", None)
    if not media or source is None or not chat_cache_scope_enabled():
        return
    platform, chat_id = _platform_name(source), str(getattr(source, "chat_id", "") or "")
    if not platform or not chat_id:
        return
    slug = (shared_scope_slug if line_cache_scope_enabled() else chat_scope_slug)(platform, chat_id)
    roots = [get_hermes_dir(sub, old, chat_scoped=False).resolve() for sub, old in _CACHE_DIRS]
    for index, raw in enumerate(media):
        path = Path(raw)
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            continue
        root = next((candidate for candidate in roots if resolved.parent == candidate), None)
        if root is None or not resolved.is_file():
            continue
        target = root / "chats" / slug / resolved.name
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(resolved, target)
        except OSError:
            logger.warning("Could not move inbound attachment %s into its chat cache", resolved.name)
            continue
        media[index] = str(target)


def remove_retired_chat_caches(max_age_hours: int | None = None) -> int:
    """With ``line``, the caches a whole chat shared under ``chat`` belong to no line and nothing reads them:
    remove each once nothing in it was written for *max_age_hours* (default ``terminal.cache_max_age_hours``);
    return the count removed. Any other scope removes nothing."""
    from hermes_constants import cache_max_age_hours, get_hermes_dir, line_cache_scope_enabled
    from hermes_constants_scratch import subtree_touched_since
    from tools.credential_files import _CACHE_DIRS

    if not line_cache_scope_enabled():
        return 0
    cutoff = time.time() - (cache_max_age_hours() if max_age_hours is None else max_age_hours) * 3600
    removed = 0
    for sub, old in _CACHE_DIRS:
        chats = get_hermes_dir(sub, old, chat_scoped=False) / "chats"
        for directory in (list(chats.iterdir()) if chats.is_dir() and not chats.is_symlink() else ()):
            if "." in directory.name or directory.is_symlink() or not directory.is_dir():
                continue
            if not subtree_touched_since(directory, cutoff):
                shutil.rmtree(directory, ignore_errors=True)
                removed += not directory.exists()
    return removed
