"""What a stop command answers once it stopped a turn (``display.stop_command_quiet``).

Upstream answers every stop with a "Stopped" line; on a platform without ephemeral messages that is
a public message in the conversation. The interrupted turn already ends where people see it (its
task card, its reaction), so with the switch on a stop that stopped something answers nothing. A
stop that found nothing to stop keeps its answer.
"""
from __future__ import annotations

from typing import Any

from gateway.platforms.base import EphemeralReply


def stopped_reply(runner: Any, source: Any, text: str) -> str | EphemeralReply:
    return "" if runner._busy_steer_switch(source, "stop_command_quiet") else EphemeralReply(text)
