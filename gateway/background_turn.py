"""A background turn: one a plugin injects to run without anything of it reaching the platform.

``PluginContext.inject_message(origin=..., background=True)`` marks the injected event; the turn
runs and is recorded like any other, and the gateway sends none of it (reply, streaming, progress,
typing, notices). What the person should see is the plugin's to send. Only a trusted injected
event can be background: human content never is.

The session such a turn ran in stays background: the turns the gateway itself starts there later (a
finished delegation or background command waking it, a restart-interrupted turn resuming) are background
too. They would otherwise answer through the session's stored origin, which is the plugin's place for
the turn, not a destination the platform knows. A person's message in that session is still answered.
"""

from contextvars import ContextVar
from typing import Any, Mapping, Optional

BACKGROUND_TURN = "hermes_background_turn"
BACKGROUND_SESSION = "hermes_background_session"
_handling_background: ContextVar[bool] = ContextVar("hermes_handling_background_turn", default=False)


def background_event(event: Any) -> bool:
    return bool(getattr(event, "internal", False)) and (getattr(event, "metadata", None) or {}).get(
        BACKGROUND_TURN) is True


def background_metadata(event: Any) -> dict:
    """The display metadata that carries the mark from the event to its turn (and a queued follow-up)."""
    return {BACKGROUND_TURN: True} if background_event(event) else {}


def background_turn(display_metadata: Optional[Mapping[str, Any]]) -> bool:
    return (display_metadata or {}).get(BACKGROUND_TURN) is True


def enter_turn(event: Any) -> None:
    """Record, for the task handling ``event``, whether its turn is background; the notices sent
    before the agent runs (session reset, compression) have no event in reach and read this."""
    _handling_background.set(background_event(event))


def handling_background_turn() -> bool:
    return _handling_background.get()


def background_entry(entry: Any) -> bool:
    return (getattr(entry, "metadata", None) or {}).get(BACKGROUND_SESSION) is True


def background_session(store: Any, session_key: Optional[str]) -> bool:
    """Whether a background turn has run in the session ``session_key`` names."""
    if not session_key or store is None:
        return False
    return store.get_session_metadata(session_key, BACKGROUND_SESSION, False) is True


def remember_background_session(store: Any, session_key: str) -> None:
    store.set_session_metadata(session_key, BACKGROUND_SESSION, True)
