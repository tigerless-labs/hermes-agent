"""Tools that exist only inside a background run-step (Lara fork addition, see agent.profile_run).

Registered by ``register(step)`` from the run-step process, never at import: built-in discovery imports only modules
that register at module level, so the gateway's registry never holds them. The person is fixed by the run-step's
caller; no tool takes a person argument.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

TOOLSET = "profile_background"
READ_LIMIT_DEFAULT = 50
READ_LIMIT_MAX = 200


@dataclass
class Step:
    person: str
    state_db: Path
    output_schema: Optional[dict[str, Any]] = None
    submission: list[Any] = field(default_factory=list)

    @property
    def submitted(self) -> bool:
        return bool(self.submission)


def _read_only(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=10)


def read_person_conversation(step: Step, limit: Any = None) -> str:
    try:
        count = max(1, min(int(limit or READ_LIMIT_DEFAULT), READ_LIMIT_MAX))
    except (TypeError, ValueError):
        count = READ_LIMIT_DEFAULT
    if not step.state_db.is_file():
        return json.dumps({"messages": []})
    with _read_only(step.state_db) as conn:
        rows = conn.execute(
            "SELECT s.id, s.chat_id, s.thread_id, m.role, m.content, m.timestamp FROM messages m "
            "JOIN sessions s ON s.id = m.session_id WHERE s.user_id = ? AND m.role IN ('user', 'assistant') "
            "AND m.content IS NOT NULL AND m.content != '' ORDER BY m.timestamp DESC, m.id DESC LIMIT ?",
            (step.person, count)).fetchall()
    messages = [{"session": sid, "chat": chat, "thread": thread, "role": role, "content": content, "at": at}
                for sid, chat, thread, role, content, at in reversed(rows)]
    return json.dumps({"messages": messages}, ensure_ascii=False)


def _schema_errors(value: Any, schema: Optional[dict[str, Any]]) -> list[str]:
    if schema is None:
        return [] if isinstance(value, str) and value.strip() else ["result must be a non-empty string"]
    from jsonschema.validators import validator_for
    errors = sorted(validator_for(schema)(schema).iter_errors(value), key=lambda e: list(e.absolute_path))
    return ["$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in e.absolute_path) + f": {e.message}"
            for e in errors[:10]]


def submit_result(step: Step, result: Any) -> str:
    if step.submitted:
        return json.dumps({"error": "A result was already recorded for this step."})
    errors = _schema_errors(result, step.output_schema)
    if errors:
        return json.dumps({"error": "The result does not match the required shape.", "problems": errors})
    step.submission.append(result)
    return json.dumps({"recorded": True})


def _read_schema() -> dict:
    return {
        "name": "read_person_conversation",
        "description": "Read the most recent messages of the person this step is about, across their conversations "
                       "with the agent, oldest first.",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": READ_LIMIT_MAX,
                      "description": f"How many recent messages to read (default {READ_LIMIT_DEFAULT})."}}},
    }


def _submit_schema(output_schema: Optional[dict[str, Any]]) -> dict:
    result = output_schema if output_schema is not None else {"type": "string"}
    return {
        "name": "submit_result",
        "description": "Record this step's result. The first result that matches the required shape is kept.",
        "parameters": {"type": "object", "properties": {"result": result}, "required": ["result"]},
    }


def register(step: Step) -> None:
    from tools.registry import registry
    registry.register(name="read_person_conversation", toolset=TOOLSET, schema=_read_schema(),
                      handler=lambda args, **kw: read_person_conversation(step, (args or {}).get("limit")))
    registry.register(name="submit_result", toolset=TOOLSET, schema=_submit_schema(step.output_schema),
                      handler=lambda args, **kw: submit_result(step, (args or {}).get("result")))
