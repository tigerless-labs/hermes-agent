"""Blocks a plugin adds to a turn's final reply (Slack ``extra.final_reply_blocks``).

A plugin registers one :class:`FinalReplyBlocks` (``ctx.register_final_reply_blocks``). The runner marks the
text an agent turn answers with as an :class:`AgentReply` carrying the session it ran in; the final-reply send
(``send_final_ledgered``, normal and queued lanes) asks the provider for that turn's blocks and the platform
appends them to the final reply's own blocks, on every path that posts it. Interim messages, notices, command
replies and error replies are plain text and never ask. Off, unregistered, failing, slow or not fitting the
message: the reply goes out exactly as upstream sends it.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

FINAL_REPLY_BLOCKS = "final_reply_blocks"


@dataclass(frozen=True)
class FinalReplyContext:
    """Where a turn's final reply goes and which session produced it."""

    platform: str
    scope_id: str
    chat_id: str
    thread_id: str
    user_id: str
    session_id: str
    session_key: str


class FinalReplyBlocks(ABC):
    """Registered by a plugin; the platform-native blocks a turn's final reply carries after its own."""

    @abstractmethod
    def blocks(self, context: FinalReplyContext) -> list[dict[str, Any]]:
        """The blocks for this reply; an empty list adds none. Runs off the event loop, within a time limit."""


class AgentReply(str):
    """The text an agent turn answers with, carrying the session it ran in. Subclassing ``str`` keeps it
    transparent to everything that treats handler results as text; any rewrite of the text drops the mark,
    and a reply without the mark gets no blocks."""

    session_id: str

    def __new__(cls, text: str, session_id: str):
        instance = super().__new__(cls, text)
        instance.session_id = session_id
        return instance


def agent_reply(text: Any, session_id: Optional[str]) -> Any:
    """``text`` marked as the agent's reply while a plugin provides final-reply blocks; unchanged otherwise."""
    if not (isinstance(text, str) and text and session_id) or registered_provider() is None:
        return text
    return AgentReply(text, str(session_id))


def reply_session(response: Any) -> Optional[str]:
    """The session an agent reply ran in, or None for any other response."""
    return response.session_id if isinstance(response, AgentReply) else None


def registered_provider() -> Optional[FinalReplyBlocks]:
    from hermes_cli.plugins import get_plugin_final_reply_blocks
    return get_plugin_final_reply_blocks()


def valid_blocks(blocks: Any) -> Optional[list[dict[str, Any]]]:
    """``blocks`` when it is a non-empty list of objects, else None."""
    if isinstance(blocks, list) and blocks and all(isinstance(block, dict) for block in blocks):
        return list(blocks)
    return None
