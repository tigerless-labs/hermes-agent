"""A stop command that stopped a turn sends no reply (``display.stop_command_quiet``).

Upstream answers every ``/stop`` with a "Stopped" line, which on Slack is a public message in the
thread. The interrupted turn already ends where people see it (its task card), so with the switch on
the command only interrupts. A stop that found nothing to stop keeps upstream's answer.
"""

from __future__ import annotations

import pytest

from agent.i18n import t
from gateway.run import _AGENT_PENDING_SENTINEL
from tests.gateway.test_busy_steer_same_sender import OPENER, SESSION, _event, _runner


def _stopping(runner, monkeypatch) -> list:
    stopped = []

    async def interrupt(session_key, source, *, interrupt_reason, invalidation_reason):
        stopped.append(session_key)

    monkeypatch.setattr(runner, "_interrupt_and_clear_session", interrupt)
    return stopped


def _text(reply) -> str:
    return str(reply or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["busy", "handler"])
async def test_a_stop_that_stopped_a_running_turn_says_nothing(tmp_path, monkeypatch, route):
    runner, agent, _ = _runner(tmp_path, monkeypatch, stop_command_quiet=True)
    stopped = _stopping(runner, monkeypatch)
    runner._running_agents[SESSION] = agent
    event = _event("/stop", source=OPENER)
    reply = (await runner._busy_stop_command(event, SESSION, OPENER) if route == "busy"
             else await runner._handle_stop_command(event))
    assert stopped == [SESSION] and _text(reply) == ""


@pytest.mark.asyncio
async def test_a_stop_of_a_turn_still_starting_says_nothing(tmp_path, monkeypatch):
    runner, _, _ = _runner(tmp_path, monkeypatch, stop_command_quiet=True)
    stopped = _stopping(runner, monkeypatch)
    runner._running_agents[SESSION] = _AGENT_PENDING_SENTINEL
    assert _text(await runner._handle_stop_command(_event("/stop", source=OPENER))) == ""
    assert stopped == [SESSION]


@pytest.mark.asyncio
async def test_a_stop_with_nothing_running_keeps_upstreams_answer(tmp_path, monkeypatch):
    runner, _, _ = _runner(tmp_path, monkeypatch, stop_command_quiet=True)
    stopped = _stopping(runner, monkeypatch)
    runner._session_state(SESSION).turn.agent = None
    runner._running_agents.pop(SESSION, None)
    reply = await runner._handle_stop_command(_event("/stop", source=OPENER))
    assert stopped == [] and _text(reply) == t("gateway.stop.no_active")


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["busy", "handler"])
async def test_switched_off_a_stop_answers_as_upstream(tmp_path, monkeypatch, route):
    runner, agent, _ = _runner(tmp_path, monkeypatch)
    stopped = _stopping(runner, monkeypatch)
    runner._running_agents[SESSION] = agent
    event = _event("/stop", source=OPENER)
    reply = (await runner._busy_stop_command(event, SESSION, OPENER) if route == "busy"
             else await runner._handle_stop_command(event))
    assert stopped == [SESSION] and _text(reply) == t("gateway.stop.stopped")
