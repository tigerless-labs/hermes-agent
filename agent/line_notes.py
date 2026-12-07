"""Notes waiting for a conversation line's next turn (fork).

A messaging adapter learns something the line's agent should hear (Slack: a person edited an earlier
message) while no turn of that line is running, or in another process. It keeps the note in the session
DB under the line's gateway session key; the next turn of that line, whatever starts it (a person's
message, a plugin-injected turn, a scheduled run of that line), takes the notes on the per-turn note
channel, once.
"""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger("run_agent")

META_PREFIX = "line_notes:"
KEPT_NOTES_MAX = 20


def _notes(raw: Any) -> list[str]:
    try:
        found = json.loads(raw) if raw else []
    except (TypeError, ValueError):
        return []
    return [note for note in found if isinstance(note, str) and note] if isinstance(found, list) else []


def keep_line_note(session_db: Any, session_key: str, note: str) -> None:
    """Add ``note`` to what waits for ``session_key``'s next turn (the oldest drop past the cap)."""
    key = META_PREFIX + session_key
    notes = [*_notes(session_db.get_meta(key)), note][-KEPT_NOTES_MAX:]
    session_db.set_meta(key, json.dumps(notes, ensure_ascii=False))


def take_line_notes(agent: Any) -> str:
    """The notes waiting for this agent's line, cleared as they are taken; "" for a subagent, an agent
    without a gateway session key or session DB, or nothing waiting."""
    session_key = getattr(agent, "_gateway_session_key", None)
    session_db = getattr(agent, "_session_db", None)
    if not session_key or session_db is None or getattr(agent, "_delegate_depth", 0) \
            or getattr(agent, "_parent_session_id", None):
        return ""
    key = META_PREFIX + str(session_key)
    try:
        notes = _notes(session_db.get_meta(key))
        if notes:
            session_db.set_meta(key, "")
    except Exception:
        logger.debug("line notes: unreadable for %s", session_key, exc_info=True)
        return ""
    return "\n\n".join(notes)
