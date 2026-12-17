"""A session that ran a background turn stays background: the turns the gateway itself starts in it
later (a finished delegation or background command waking it, a restart-interrupted turn resuming)
send nothing either. A person's message in that session is still answered.

Same harness as the background-injection tests: real ``GatewayRunner`` and ``BasePlatformAdapter``
ingress with a recording transport; only the model call is replaced.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

import gateway.run as gateway_run
from gateway.background_turn import BACKGROUND_SESSION, BACKGROUND_TURN, background_session
from gateway.platforms.base import MessageEvent, MessageType
from tests.gateway.test_plugin_background_injection import _grant_background, _record_turns
from tests.gateway.test_plugin_origin_injection import (  # noqa: F401  (gateway is a fixture)
    _context, _origin, _publish, _settle, gateway,
)

BACKGROUND_KEY = "agent:alpha:telegram:group:100:7"
PLAIN_KEY = "agent:alpha:telegram:group:101:7"


async def _inject(gateway, *, background_chat: str = "100", plain_chat: str | None = None) -> list:
    runner, alpha = gateway.runner, gateway.adapters["alpha"]
    _grant_background(gateway.homes["alpha"])
    turns = _record_turns(runner)
    ctx, manager = _context(gateway.homes["alpha"])
    with patch("hermes_cli.plugins._known_plugin_managers", return_value=[manager]):
        await _publish(runner)
        assert ctx.inject_message("Run the task", origin=_origin(background_chat), background=True) is True
        await _settle(runner, alpha)
        if plain_chat is not None:
            assert ctx.inject_message("Say hello", origin=_origin(plain_chat)) is True
            await _settle(runner, alpha)
    return turns


async def _wake(gateway, session_key: str) -> None:
    runner, alpha = gateway.runner, gateway.adapters["alpha"]
    async with gateway_run._async_profile_runtime_scope(gateway.homes["alpha"]):
        assert await runner._inject_watch_notification(
            "[ASYNC DELEGATION BATCH COMPLETE] two results", {"session_key": session_key}) is True
    await _settle(runner, alpha)


@pytest.mark.asyncio
async def test_a_background_turn_marks_its_session_and_an_ordinary_one_does_not(gateway):
    await _inject(gateway, plain_chat="101")
    store = gateway.runner.session_store
    assert background_session(store, BACKGROUND_KEY) is True
    assert background_session(store, PLAIN_KEY) is False


@pytest.mark.asyncio
async def test_a_wake_in_a_background_session_runs_and_sends_nothing(gateway):
    runner, alpha = gateway.runner, gateway.adapters["alpha"]
    turns = await _inject(gateway)
    await _wake(gateway, BACKGROUND_KEY)
    first, wake = turns
    assert wake.session_id == first.session_id
    assert wake.display_metadata.get(BACKGROUND_TURN) is True
    assert alpha.sent == []


@pytest.mark.asyncio
async def test_redteam_a_wake_in_an_ordinary_session_is_answered(gateway):
    alpha = gateway.adapters["alpha"]
    turns = await _inject(gateway, plain_chat="101")
    await _wake(gateway, PLAIN_KEY)
    assert BACKGROUND_TURN not in turns[-1].display_metadata
    assert alpha.sent == [("101", "reply-2"), ("101", "reply-3")]


@pytest.mark.asyncio
async def test_redteam_a_person_in_a_background_session_is_still_answered_after_a_wake(gateway):
    runner, alpha = gateway.runner, gateway.adapters["alpha"]
    turns = await _inject(gateway)
    await _wake(gateway, BACKGROUND_KEY)
    source = alpha.build_source(chat_id="100", chat_type="group", thread_id="7", user_id="u1")
    async with gateway_run._async_profile_runtime_scope(gateway.homes["alpha"]):
        await alpha.handle_message(MessageEvent(text="what happened?", message_type=MessageType.TEXT,
                                                source=source, metadata={BACKGROUND_TURN: True}))
    await _settle(runner, alpha)
    assert BACKGROUND_TURN not in turns[-1].display_metadata
    assert alpha.sent == [("100", "reply-3")]


def _resume_event(runner, entry) -> MessageEvent:
    events = []

    async def _resume(adapter, event, session_key):
        events.append(event)

    runner._resume_pending_candidates = lambda platform=None: [entry]
    runner._is_session_running = lambda key: False
    runner._delivery_adapter_for = lambda source: object()
    runner._resume_owner_authorized = lambda key, source: True
    runner._restored_source = lambda found: found.origin
    runner._run_startup_resume_event = _resume
    return events


@pytest.mark.asyncio
@pytest.mark.parametrize("marked", [True, False], ids=["background-session", "ordinary-session"])
async def test_a_restart_resume_of_a_background_session_is_background(gateway, marked):
    runner = gateway.runner
    entry = SimpleNamespace(session_key=BACKGROUND_KEY, origin=SimpleNamespace(platform=None),
                            last_resume_marked_at=None, updated_at=None,
                            metadata={BACKGROUND_SESSION: True} if marked else {})
    events = _resume_event(runner, entry)
    with patch.object(gateway_run, "_is_fresh_gateway_interruption", return_value=True), \
            patch.object(runner, "_session_state", return_value=SimpleNamespace(turn=SimpleNamespace())), \
            patch.object(runner, "_persist_active_agents", return_value=None), \
            patch.object(runner, "_retain_background_task", side_effect=lambda task: task):
        assert runner._schedule_resume_pending_sessions() == 1
        await _settle(runner, gateway.adapters["alpha"])
    [event] = events
    assert event.internal is True
    assert (event.metadata or {}).get(BACKGROUND_TURN, False) is marked
