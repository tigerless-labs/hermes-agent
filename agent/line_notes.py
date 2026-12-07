"""Notes waiting for a conversation line's next turn (fork).

A messaging adapter learns something the line's agent should hear (Slack: a person edited an earlier
message) while no turn of that line is running, or in another process. It keeps the note in the session
DB under the line's gateway session key; the next turn of that line, whatever starts it (a person's
message, a plugin-injected turn, a scheduled run of that line), takes the notes on the per-turn note
channel, once.

Two more records sit beside the notes. A line's latest handed messages (``HANDED_PREFIX``) let the
adapter tell, in a process that never saw them, an edit of a message it handed over from a new
message. A chat's notes for one person (``CHAT_PREFIX``) are a second copy of that person's notes for
the turns that open a line of their own: a plugin's background turn takes them into its line as it
starts.
"""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger("run_agent")

META_PREFIX = "line_notes:"
HANDED_PREFIX = "line_handed:"
CHAT_PREFIX = "chat_notes:"
KEPT_NOTES_MAX = 20
KEPT_HANDED_MAX = 50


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


def keep_handed_message(session_db: Any, session_key: str, message_id: str) -> None:
    """Record ``message_id`` as the latest message handed to ``session_key``'s line (the oldest drop past the cap)."""
    key = HANDED_PREFIX + session_key
    kept = [found for found in _notes(session_db.get_meta(key)) if found != message_id]
    session_db.set_meta(key, json.dumps([*kept, message_id][-KEPT_HANDED_MAX:]))


def handed_messages(session_db: Any, session_key: str) -> list[str]:
    """The messages recorded as handed to ``session_key``'s line, oldest first."""
    return _notes(session_db.get_meta(HANDED_PREFIX + session_key))


def chat_note_key(source: Any) -> str:
    """The key of one person's notes in one chat, whatever line they were written in; "" without both."""
    chat_id, user_id = getattr(source, "chat_id", None), getattr(source, "user_id", None)
    if not (chat_id and user_id):
        return ""
    platform = getattr(getattr(source, "platform", None), "value", "")
    return ":".join(str(part) for part in (platform, getattr(source, "scope_id", None) or "", chat_id, user_id))


def keep_chat_note(session_db: Any, chat_key: str, note: str) -> None:
    """Add ``note`` to what waits for the person's next background turn in the chat."""
    key = CHAT_PREFIX + chat_key
    session_db.set_meta(key, json.dumps([*_notes(session_db.get_meta(key)), note][-KEPT_NOTES_MAX:], ensure_ascii=False))


def move_chat_notes(session_db: Any, chat_key: str, session_key: str) -> None:
    """Hand the chat's waiting notes to ``session_key``'s line, after the notes that line already holds."""
    waiting = _notes(session_db.get_meta(CHAT_PREFIX + chat_key))
    if not waiting:
        return
    key = META_PREFIX + session_key
    session_db.set_meta(key, json.dumps([*_notes(session_db.get_meta(key)), *waiting][-KEPT_NOTES_MAX:], ensure_ascii=False))
    session_db.set_meta(CHAT_PREFIX + chat_key, "")
