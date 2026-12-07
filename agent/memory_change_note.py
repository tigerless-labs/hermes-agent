"""Memory changed outside a conversation reaches it without a prompt rebuild (fork).

The built-in memory is a snapshot frozen into the system prompt, and a continuing session restores
those bytes verbatim from the session DB so the provider prefix cache stays warm; only compaction
re-reads the files. With ``memory.partition_by_speaker`` one person's memory is written from every
chat they talk in, so a preference taught in one chat would not reach an already-open conversation
in another until it compacted. With ``memory.change_notice`` on, every turn compares the memory files
on disk with what this session has been told and delivers the difference on the per-turn note channel,
behind the cached prefix.

What a session has been told lives in the session DB (``state_meta``), keyed by session and tied to
the prompt it amends: a rebuilt agent restoring the same prompt does not repeat a note, and a rebuilt
prompt (compaction) starts counting again from what it carries. Writes made by this line's own memory
tool count as told; a background review shares the store but not the session DB, so its writes are told.

``memory.turn_reminder`` is one configured sentence added to every turn ("" = none).
"""
from __future__ import annotations

import hashlib
import json
import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional

logger = logging.getLogger("run_agent")

_NOTE_HEAD = (
    "[System: Memory was updated outside this conversation since you last saw it — in another chat "
    "with this person, a scheduled task or a background review. The copy in the system prompt above "
    "is older; use the current version below."
)
_GROUP_NOTES_LABEL = "this group chat's notes (read-only)"
_META_PREFIX = "memory_told:"

_Files = dict[str, list[str]]


def _active(agent: Any) -> bool:
    return (bool(getattr(agent, "_memory_change_notice", False))
            and getattr(agent, "_memory_store", None) is not None
            and getattr(agent, "_session_db", None) is not None
            and bool(getattr(agent, "session_id", None)))


def _paths(agent: Any) -> dict[str, Any]:
    store = agent._memory_store
    paths = {}
    if getattr(agent, "_user_profile_enabled", False):
        paths["USER.md"] = store._path_for("user")
    if getattr(agent, "_memory_enabled", False):
        paths["MEMORY.md"] = store._path_for("memory")
    group_notes = getattr(agent, "_group_notes_store", None)
    if group_notes is not None:
        paths[_GROUP_NOTES_LABEL] = group_notes._path_for("memory")
    return paths


def _on_disk(agent: Any) -> _Files:
    from tools.memory_tool import MemoryStore
    return {label: list(dict.fromkeys(MemoryStore._read_file(path))) for label, path in _paths(agent).items()}


def _key(agent: Any) -> str:
    return f"{_META_PREFIX}{agent.session_id}"


def _prompt_id(prompt: Any) -> str:
    return hashlib.sha256(str(prompt or "").encode("utf-8")).hexdigest()[:16]


def _load(agent: Any) -> Optional[dict[str, Any]]:
    try:
        raw = agent._session_db.get_meta(_key(agent))
        record = json.loads(raw) if raw else None
    except Exception:
        logger.debug("memory change note: record unreadable", exc_info=True)
        return None
    return record if isinstance(record, dict) and isinstance(record.get("told"), dict) else None


def _save(agent: Any, prompt_id: str, told: _Files) -> None:
    try:
        agent._session_db.set_meta(_key(agent), json.dumps({"prompt": prompt_id, "told": told}, ensure_ascii=False))
    except Exception:
        logger.warning("memory change note: could not record what session %s was told", agent.session_id,
                       exc_info=True)


def _shown(entry: str, label: str) -> str:
    from tools.threat_patterns import scan_for_threats
    findings = scan_for_threats(entry, scope="strict") if not entry.startswith("[BLOCKED:") else None
    if not findings:
        return entry
    return f"[BLOCKED: {label} entry contained threat pattern(s): {', '.join(findings)}.]"


def _diff_lines(label: str, sign: str, entries: list[str]) -> list[str]:
    return [f"{sign} {line}" for entry in entries for line in _shown(entry, label).splitlines() or [""]]


def _render(changes: dict[str, tuple[list[str], list[str]]]) -> str:
    parts = [_NOTE_HEAD]
    for label, (removed, added) in changes.items():
        parts += [f"{label}:", "```diff", *_diff_lines(label, "-", removed), *_diff_lines(label, "+", added), "```"]
    return "\n".join(parts) + "]"


def stage_memory_change_note(agent: Any, prompt: Any) -> bool:
    """Stage a one-shot note when this person's memory on disk differs from what the session has been
    told. A prompt this session has no record for (a new session, a compaction rebuild, a session older
    than the switch) is taken as current. Returns whether it staged."""
    if not _active(agent):
        return False
    prompt_id, now = _prompt_id(prompt), _on_disk(agent)
    record = _load(agent)
    if record is None or record.get("prompt") != prompt_id:
        _save(agent, prompt_id, now)
        return False
    told = record["told"]
    changes = {}
    for label, entries in now.items():
        before = told.get(label) or []
        removed = [e for e in before if e not in entries]
        added = [e for e in entries if e not in before]
        if removed or added:
            changes[label] = (removed, added)
    if not changes:
        return False
    agent._memory_change_note = _render(changes)
    _save(agent, prompt_id, now)
    logger.info("Session %s: memory changed elsewhere (%s); delivering the change as a turn note "
                "(prefix cache preserved).", agent.session_id, ", ".join(changes))
    return True


@contextmanager
def own_memory_write(agent: Any) -> Iterator[None]:
    """Count what this line's memory tool writes inside the block as told. Only the write's own change
    is folded in: a change made elsewhere before it stays untold and is noted next turn."""
    if not _active(agent):
        yield
        return
    before = _on_disk(agent)
    try:
        yield
    finally:
        after = _on_disk(agent)
        record = _load(agent)
        if record is not None and before != after:
            told = record["told"]
            for label, entries in after.items():
                removed = [e for e in before.get(label, []) if e not in entries]
                added = [e for e in entries if e not in before.get(label, [])]
                kept = [e for e in told.get(label) or [] if e not in removed]
                told[label] = kept + [e for e in added if e not in kept]
            _save(agent, record.get("prompt", ""), told)


def memory_turn_reminder(agent: Any) -> str:
    """The configured per-turn reminder when this agent has built-in memory; "" otherwise."""
    if getattr(agent, "_memory_store", None) is None:
        return ""
    reminder = getattr(agent, "_memory_turn_reminder", "")
    return reminder if isinstance(reminder, str) else ""
