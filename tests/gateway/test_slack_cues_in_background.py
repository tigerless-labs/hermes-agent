"""``platforms.slack.extra.cue_writes_in_background``: the thread title and the 👀 reaction no longer hold up a turn.

Upstream awaits both Slack writes (``agents.sessions.rename``, ``reactions.add``) before the message is handed on,
about 0.15 s each. With the switch on, both are still sent, but in the background: the message goes on while they
are in flight. The reaction's swap at the end of the turn waits for its own 👀 first, so Slack still sees add 👀 →
remove 👀 → ✅ in that order. A write that fails changes nothing. Off is upstream: both are awaited.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType, ProcessingOutcome
from gateway.session import SessionSource
from plugins.platforms.slack.adapter import SlackAdapter

TS, DM, TEAM, USER = "1790000000.000100", "D0DM", "T0TEAM", "U0ANN"
QUICK = 0.5


class SlowSlack:
    """Slack's web client whose writes wait until released, recording each call in order."""

    def __init__(self) -> None:
        self.released = asyncio.Event()
        self.calls: list[tuple[str, dict]] = []

    def method(self, name: str, *, fails: bool = False) -> AsyncMock:
        async def call(**kwargs):
            await self.released.wait()
            self.calls.append((name, kwargs))
            if fails:
                raise RuntimeError("slack said no")
            return {"ok": True}

        return AsyncMock(side_effect=call)


def _adapter(slack: SlowSlack, *, switch, fails: bool = False) -> SlackAdapter:
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake-token"))
    if switch is not None:
        adapter.config.extra["cue_writes_in_background"] = switch
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._app.client.reactions_add = slack.method("reactions.add", fails=fails)
    adapter._app.client.reactions_remove = slack.method("reactions.remove", fails=fails)
    adapter._app.client.agents_sessions_rename = slack.method("agents.sessions.rename", fails=fails)
    adapter._bot_user_id = "U0BOT"
    adapter._running = True
    adapter.handle_message = AsyncMock()
    return adapter


def _event() -> MessageEvent:
    source = SessionSource(platform=Platform.SLACK, chat_id=DM, chat_type="dm", user_id=USER, scope_id=TEAM)
    return MessageEvent(text="hello", message_type=MessageType.TEXT, source=source, message_id=TS)


async def _finishes_quickly(awaitable) -> bool:
    try:
        await asyncio.wait_for(asyncio.shield(awaitable), QUICK)
        return True
    except asyncio.TimeoutError:
        return False


async def _handled(adapter: SlackAdapter) -> asyncio.Task:
    event = {"type": "message", "channel": DM, "channel_type": "im", "user": USER, "text": "summarize the incident",
             "ts": TS}
    with patch.object(adapter, "_resolve_user_name", new=AsyncMock(return_value="ann")), \
            patch.object(adapter, "_resolve_channel_name", new=AsyncMock(return_value="dm")):
        return asyncio.ensure_future(adapter._handle_slack_message(event, {"team_id": TEAM, "event": event}))


@pytest.mark.asyncio
async def test_with_the_switch_the_message_goes_on_while_the_title_is_in_flight_and_the_title_is_still_sent():
    slack = SlowSlack()
    adapter = _adapter(slack, switch=True)
    handled = await _handled(adapter)
    assert await _finishes_quickly(handled)
    adapter.handle_message.assert_awaited_once()
    slack.released.set()
    await asyncio.sleep(0)
    await asyncio.wait_for(_until(lambda: slack.calls), QUICK)
    assert slack.calls == [("agents.sessions.rename", {"channel_id": DM, "thread_ts": TS,
                                                       "title": "summarize the incident"})]


@pytest.mark.asyncio
@pytest.mark.parametrize("switch", [None, False], ids=["unset", "off"])
async def test_without_the_switch_the_title_is_awaited_as_upstream(switch):
    slack = SlowSlack()
    adapter = _adapter(slack, switch=switch)
    handled = await _handled(adapter)
    assert not await _finishes_quickly(handled)
    adapter.handle_message.assert_not_awaited()
    slack.released.set()
    await handled
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_with_the_switch_processing_starts_while_eyes_is_in_flight_and_the_swap_keeps_slack_s_order():
    slack = SlowSlack()
    adapter = _adapter(slack, switch=True)
    event = _event()
    adapter._track_reacting_message(TEAM, TS)
    assert await _finishes_quickly(adapter.on_processing_start(event))
    assert slack.calls == []
    completing = asyncio.ensure_future(adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS))
    await asyncio.sleep(0.05)
    slack.released.set()
    await asyncio.wait_for(completing, QUICK)
    assert [(name, kw["name"]) for name, kw in slack.calls] == [
        ("reactions.add", "eyes"), ("reactions.remove", "eyes"), ("reactions.add", "white_check_mark")]


@pytest.mark.asyncio
@pytest.mark.parametrize("switch", [None, False], ids=["unset", "off"])
async def test_without_the_switch_eyes_is_awaited_as_upstream(switch):
    slack = SlowSlack()
    adapter = _adapter(slack, switch=switch)
    adapter._track_reacting_message(TEAM, TS)
    starting = asyncio.ensure_future(adapter.on_processing_start(_event()))
    assert not await _finishes_quickly(starting)
    slack.released.set()
    await starting
    assert [(name, kw["name"]) for name, kw in slack.calls] == [("reactions.add", "eyes")]


@pytest.mark.asyncio
async def test_redteam_writes_that_fail_in_the_background_change_nothing():
    slack = SlowSlack()
    slack.released.set()
    adapter = _adapter(slack, switch=True, fails=True)
    handled = await _handled(adapter)
    await asyncio.wait_for(handled, QUICK)
    event = _event()
    adapter._track_reacting_message(TEAM, TS)
    await adapter.on_processing_start(event)
    await asyncio.wait_for(adapter.on_processing_complete(event, ProcessingOutcome.FAILURE), QUICK)
    adapter.handle_message.assert_awaited_once()
    assert [(name, kw.get("name")) for name, kw in slack.calls] == [
        ("agents.sessions.rename", None), ("reactions.add", "eyes"), ("reactions.remove", "eyes"),
        ("reactions.add", "x")]


@pytest.mark.asyncio
async def test_background_writes_are_cancelled_with_the_adapter_s_other_background_work():
    slack = SlowSlack()
    adapter = _adapter(slack, switch=True)
    adapter._track_reacting_message(TEAM, TS)
    await adapter.on_processing_start(_event())
    in_flight = [task for task in adapter._background_tasks if not task.done()]
    assert in_flight
    await adapter.cancel_background_tasks()
    assert all(task.done() for task in in_flight)


async def _until(check) -> None:
    while not check():
        await asyncio.sleep(0.01)
