"""``SLACK_HISTORY_SOCKET`` (fork, Lara): a thread's messages from a local socket before Slack is asked.

A deployment that keeps the messages its Slack app is sent (Slack rate-limits ``conversations.replies`` for some
apps, never the events it pushes) answers reads on a unix socket: one JSON line
``{"method": "conversations.replies", "params": {...}}`` in, one line out, ``{"covered": true, "body": {...}}`` with
``body`` shaped as Slack's own answer, or ``{"covered": false}``. Only a covered, well-formed answer is used; not
covered, no socket, a slow or malformed answer all mean None, and the caller asks Slack as it always did. Unset
keeps Slack as the only source.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

REPLIES = "conversations.replies"
ANSWER_SECONDS = 2.0
MAX_ANSWER_BYTES = 16 * 1024 * 1024


def _covered(line: bytes) -> Optional[dict]:
    try:
        answer = json.loads(line)
    except ValueError:
        return None
    body = answer.get("body") if isinstance(answer, dict) and answer.get("covered") is True else None
    if not isinstance(body, dict) or body.get("ok") is not True:
        return None
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
        return None
    return body


async def _ask(path: str, question: bytes) -> bytes:
    reader, writer = await asyncio.open_unix_connection(path, limit=MAX_ANSWER_BYTES)
    try:
        writer.write(question)
        await writer.drain()
        return await reader.readline()
    finally:
        writer.close()


async def replies(path: str, *, channel: str, ts: str, limit: int, team: str = "") -> Optional[dict[str, Any]]:
    """The thread's messages as ``conversations.replies`` would answer, or None when the socket does not cover it."""
    params = {"channel": channel, "ts": ts, "limit": str(limit)}
    if team:
        params["team"] = team
    question = json.dumps({"method": REPLIES, "params": params}, separators=(",", ":")).encode() + b"\n"
    try:
        line = await asyncio.wait_for(_ask(path, question), ANSWER_SECONDS)
    except (OSError, ValueError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
        logger.debug("[Slack] History socket %s gave no answer (%s); asking Slack", path, type(exc).__name__)
        return None
    return _covered(line) if line.endswith(b"\n") else None
