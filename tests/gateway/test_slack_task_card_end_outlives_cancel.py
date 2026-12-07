"""A stopped turn's card still ends when the turn's cleanup cancels the card task mid-close
(``extra.task_card_end_outlives_cancel``).

On ``/stop`` the run stops being current, so the card task leaves its loop and starts closing the card
(closing open tasks, ``chat.stopStream`` with the stopped title). The turn's cleanup then cancels that
task; upstream the cancellation lands inside those Slack calls and the card stays titled as working.
"""

import asyncio
import queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway.config import PlatformConfig
from gateway.run_turn_runner import TurnRunner
from plugins.platforms.slack.adapter import SlackAdapter


class SlowSlack:
    """Fake Web API that, once ``slow`` is set, waits on each call until released (the ending's Slack calls);
    records the calls that finished."""

    def __init__(self):
        self.slow = False
        self.stop_started = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = []

    async def api_call(self, method, *, json):
        if self.slow:
            self.stop_started.set()
            await self.release.wait()
        self.finished.append((method, dict(json)))
        return {"ok": True, "ts": "card-1"}


def _adapter(slack, outlives):
    extra = {"native_task_cards": True, "task_card_close_open_tasks": True,
             "task_card_done_title": "Worked for {duration}", "task_card_stopped_title": "Stopped after {duration}"}
    if outlives is not None:
        extra["task_card_end_outlives_cancel"] = outlives
    adapter = SlackAdapter(PlatformConfig(extra=extra))
    adapter._get_client = Mock(return_value=SimpleNamespace(api_call=slack.api_call))
    adapter._app = object()
    return adapter


async def _stopped_mid_close(outlives):
    slack = SlowSlack()
    adapter = _adapter(slack, outlives)
    events = queue.Queue()
    events.put({"type": "tool.started", "tool_call_id": "t1", "tool_name": "terminal", "preview": "sleep 90"})
    agent = SimpleNamespace(is_interrupted=False)
    current = [True]
    ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id="C1"), _progress_reply_to=None, _progress_metadata={"thread_id": "100.1"},
        _cleanup_progress=False, progress_queue=events, tool_progress_enabled=False, agent_holder=[agent],
        _run_still_current=lambda: current[0])
    card_task = asyncio.create_task(TurnRunner(None, ctx)._send_native_task_card_progress(adapter))
    while not any(method == "chat.appendStream" for method, _ in slack.finished):
        await asyncio.sleep(0.01)
    slack.slow = True
    agent.is_interrupted, current[0] = True, False
    await asyncio.wait_for(slack.stop_started.wait(), 2)
    card_task.cancel()
    await asyncio.sleep(0)
    agent.is_interrupted = False
    slack.release.set()
    with pytest.raises(asyncio.CancelledError):
        await card_task
    for _ in range(20):
        await asyncio.sleep(0.01)
    return [payload for method, payload in slack.finished if method == "chat.stopStream"]


@pytest.mark.asyncio
async def test_the_stopped_card_ends_with_its_title_though_cleanup_cancels_the_task():
    [stop] = await _stopped_mid_close(True)
    assert [chunk["title"] for chunk in stop["chunks"]][0].startswith("Stopped after")


@pytest.mark.asyncio
@pytest.mark.parametrize("outlives", [None, False])
async def test_switched_off_the_cancel_cuts_the_end_off_as_upstream(outlives):
    assert await _stopped_mid_close(outlives) == []
