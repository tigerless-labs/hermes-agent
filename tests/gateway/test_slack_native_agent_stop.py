"""Slack's native agent Stop (``extra.native_agent_stop``).

With the app subscribed to ``agent_session_stopped``, Slack draws "Stop <app>" under a thread whose agent session is
``processing``; a click only sends the event. Anyone's click stops every turn running in that thread the way a stop
command does. While a card is open the session is held ``processing`` (``extra.native_agent_stop_keepalive_seconds``),
and every way a card ends puts it back to ``active``, a restart included.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import PlatformConfig
from gateway.run_busy import GatewayBusySessionMixin
from gateway.session import build_session_key
from plugins.platforms.slack.adapter import AGENT_SESSIONS_FILE, SlackAdapter

STARTER, OTHER, THIRD, TEAM = "U0STARTER", "U0OTHER", "U0THIRD", "T0TEAM"
CHANNEL, THREAD = "C0CHAN", "1796761320.944319"
METADATA = {"thread_id": THREAD, "user_id": STARTER, "slack_team_id": TEAM}
RUNNING = [{"id": "call-1", "title": "terminal", "status": "in_progress"}]
TICK = 0.01
EXTRA = {"native_task_cards": True, "native_agent_stop": True, "native_agent_stop_keepalive_seconds": TICK,
         "thread_lines": True, "thread_sessions_per_user": True}


class Slack:
    def __init__(self, failing=()):
        self.cards, self.calls, self.failing = 0, [], set(failing)

    async def api_call(self, method, *, json):
        self.calls.append((method, dict(json)))
        if method in self.failing:
            raise RuntimeError(f"{method} refused")
        if method == "chat.startStream":
            self.cards += 1
            return {"ok": True, "ts": f"card-{self.cards}"}
        return {"ok": True}

    async def chat_update(self, **kwargs):
        self.calls.append(("chat.update", dict(kwargs)))
        return {"ok": True}

    async def chat_postEphemeral(self, **kwargs):
        self.calls.append(("chat.postEphemeral", dict(kwargs)))
        return {"ok": True}

    async def chat_postMessage(self, **kwargs):
        self.calls.append(("chat.postMessage", dict(kwargs)))
        if "chat.postMessage" in self.failing:
            raise RuntimeError("chat.postMessage refused")
        return {"ok": True, "ts": f"posted-{len(self.of('chat.postMessage'))}"}

    def statuses(self, thread=THREAD):
        return [payload["status"] for name, payload in self.calls
                if name == "agents.sessions.setStatus" and payload["thread_ts"] == thread]

    def of(self, method):
        return [payload for name, payload in self.calls if name == method]


class Runner(GatewayBusySessionMixin):
    """The gateway's side: per-person thread keys, its running turns and its interrupt."""

    def __init__(self):
        self._running_agents = {}
        self._interrupt_and_clear_session = AsyncMock()

    @staticmethod
    def _session_key_for_source(source):
        return build_session_key(source, thread_sessions_per_user=True)

    @staticmethod
    def _profile_name_for_source(*_args, **_kwargs):
        return None

    def _snapshot_running_agents(self):
        return dict(self._running_agents)

    def interrupted(self):
        return sorted(call.args[0] for call in self._interrupt_and_clear_session.await_args_list)


def _adapter(slack, **extra):
    adapter = SlackAdapter(PlatformConfig(extra={**EXTRA, **extra}))
    client = SimpleNamespace(
        api_call=AsyncMock(side_effect=slack.api_call), chat_update=AsyncMock(side_effect=slack.chat_update),
        chat_postEphemeral=AsyncMock(side_effect=slack.chat_postEphemeral),
        chat_postMessage=AsyncMock(side_effect=slack.chat_postMessage))
    adapter._get_client = Mock(return_value=client)
    adapter._client_for = Mock(return_value=client)
    adapter._app = object()
    adapter._is_interactive_user_authorized = Mock(return_value=True)
    adapter.gateway_runner = Runner()
    return adapter


def _run(adapter, user, *, team=TEAM, channel=CHANNEL, thread=THREAD):
    chat_type = "dm" if channel.startswith("D") else "group"
    source = adapter.build_source(chat_id=channel, chat_type=chat_type, user_id=user, thread_id=thread, scope_id=team)
    key = adapter.gateway_runner._session_key_for_source(source)
    adapter.gateway_runner._running_agents[key] = object()
    return key


def _end(adapter, key):
    adapter.gateway_runner._running_agents.pop(key, None)


async def _click(adapter, user=OTHER, *, team=TEAM, channel=CHANNEL, thread=THREAD, **fields):
    event = {"type": "agent_session_stopped", "channel": channel, "user": user, "thread_ts": thread,
             "streaming_message_ts": ["card-1"], "event_ts": "1796761371.750829", **fields}
    await adapter._handle_agent_session_stopped(event, {"type": "event_callback", "team_id": team, "event": event})


async def _ticks(count=4):
    await asyncio.sleep(TICK * count)


@pytest.fixture(autouse=True)
def _hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


# ── the click ────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_anyones_click_stops_the_turn_running_in_the_thread_as_a_stop_command_does():
    from gateway.run import _INTERRUPT_REASON_STOP
    slack = Slack()
    adapter = _adapter(slack)
    key = _run(adapter, STARTER)
    await _click(adapter, OTHER)
    assert adapter.gateway_runner.interrupted() == [key]
    [call] = adapter.gateway_runner._interrupt_and_clear_session.await_args_list
    assert call.kwargs["interrupt_reason"] == _INTERRUPT_REASON_STOP
    assert (call.args[1].chat_id, call.args[1].thread_id) == (CHANNEL, THREAD)
    assert slack.of("chat.postEphemeral") == [] and slack.of("chat.postMessage") == []


@pytest.mark.asyncio
async def test_every_persons_line_in_the_thread_is_stopped():
    slack = Slack()
    adapter = _adapter(slack)
    keys = sorted([_run(adapter, STARTER), _run(adapter, OTHER)])
    await _click(adapter, THIRD)
    assert adapter.gateway_runner.interrupted() == keys


@pytest.mark.asyncio
async def test_the_clickers_own_turn_is_stopped_too():
    slack = Slack()
    adapter = _adapter(slack)
    key = _run(adapter, STARTER)
    await _click(adapter, STARTER)
    assert adapter.gateway_runner.interrupted() == [key]


@pytest.mark.asyncio
async def test_in_a_direct_message_the_click_stops_its_turn():
    slack = Slack()
    adapter = _adapter(slack)
    key = _run(adapter, STARTER, channel="D0DM")
    await _click(adapter, STARTER, channel="D0DM")
    assert adapter.gateway_runner.interrupted() == [key]


@pytest.mark.asyncio
@pytest.mark.parametrize("elsewhere", [{"team": "T0OTHER"}, {"channel": "C0ELSE"}, {"thread": "1796761399.000001"}])
async def test_a_click_elsewhere_stops_nothing_here(elsewhere):
    slack = Slack()
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    await _click(adapter, OTHER, **elsewhere)
    assert adapter.gateway_runner.interrupted() == []


@pytest.mark.asyncio
async def test_with_nothing_running_the_session_goes_back_to_active():
    slack = Slack()
    adapter = _adapter(slack)
    await _click(adapter, OTHER)
    assert adapter.gateway_runner.interrupted() == []
    [status] = slack.of("agents.sessions.setStatus")
    assert status == {"channel_id": CHANNEL, "thread_ts": THREAD, "status": "active"}


@pytest.mark.asyncio
async def test_an_unauthorized_clicker_changes_nothing():
    slack = Slack()
    adapter = _adapter(slack)
    adapter._is_interactive_user_authorized = Mock(return_value=False)
    _run(adapter, STARTER)
    await _click(adapter, OTHER)
    assert adapter.gateway_runner.interrupted() == [] and slack.calls == []


@pytest.mark.asyncio
async def test_a_click_in_an_ignored_channel_changes_nothing(monkeypatch):
    slack = Slack()
    adapter = _adapter(slack)
    monkeypatch.setattr(adapter, "_is_ignored_channel", lambda channel: channel == CHANNEL)
    _run(adapter, STARTER)
    await _click(adapter, OTHER)
    assert adapter.gateway_runner.interrupted() == [] and slack.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {"user": ""}, {"user": None}, {"user": "not a user"}, {"channel": ""}, {"channel": "C0CHAN:1.2"},
    {"thread_ts": ""}, {"thread_ts": "1796761320"}, {"thread_ts": ["1796761320.944319"]}, {"thread_ts": "x.y"}])
async def test_a_malformed_event_changes_nothing(fields):
    slack = Slack()
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    event = {"type": "agent_session_stopped", "channel": CHANNEL, "user": OTHER, "thread_ts": THREAD, **fields}
    await adapter._handle_agent_session_stopped(event, {"team_id": TEAM, "event": event})
    assert adapter.gateway_runner.interrupted() == [] and slack.calls == []


@pytest.mark.asyncio
async def test_without_a_gateway_the_click_only_puts_the_session_back():
    slack = Slack()
    adapter = _adapter(slack)
    adapter.gateway_runner = None
    await _click(adapter, OTHER)
    assert slack.statuses() == ["active"]


@pytest.mark.asyncio
async def test_switched_off_a_click_changes_nothing():
    slack = Slack()
    adapter = _adapter(slack, native_agent_stop=False)
    _run(adapter, STARTER)
    await _click(adapter, OTHER)
    assert adapter.gateway_runner.interrupted() == [] and slack.calls == []


# ── holding the session processing ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_open_card_holds_the_session_processing_and_its_end_puts_it_back():
    slack = Slack()
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _ticks()
    held = slack.statuses()
    assert held and set(held) == {"processing"}
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Worked for 4s")
    ended = len(slack.statuses())
    await _ticks()
    assert slack.statuses()[-1] == "active" and len(slack.statuses()) == ended


@pytest.mark.asyncio
async def test_after_a_click_the_session_is_not_held_processing_again():
    slack = Slack()
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _ticks()
    await _click(adapter, OTHER)
    clicked = len(slack.statuses())
    await _ticks()
    assert len(slack.statuses()) == clicked


@pytest.mark.asyncio
async def test_a_clicked_card_ends_as_a_fresh_message_so_slack_marks_none_stopped():
    slack = Slack()
    adapter = _adapter(slack)
    key = _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _click(adapter, OTHER)
    _end(adapter, key)
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Stopped after 4s")
    fresh = slack.of("chat.postMessage")
    assert len(fresh) == 1 and fresh[0]["thread_ts"] == THREAD
    plan = fresh[0]["blocks"][0]
    assert plan["title"] == "Stopped after 4s"
    assert [task["task_id"] for task in plan["tasks"]] == [task["id"] for task in RUNNING]
    assert len(slack.of("chat.startStream")) == 1
    assert slack.of("chat.delete") == [{"channel": CHANNEL, "ts": "card-1"}]
    order = [(name, payload.get("ts")) for name, payload in slack.calls if name in ("chat.stopStream", "chat.delete")]
    assert order[-2:] == [("chat.stopStream", "card-1"), ("chat.delete", "card-1")]
    assert slack.statuses()[-1] == "active"


@pytest.mark.asyncio
async def test_a_clicked_card_whose_turn_ended_as_done_first_still_ends_titled_as_stopped():
    slack = Slack()
    adapter = _adapter(slack, task_card_done_title="Worked for {duration}",
                       task_card_stopped_title="Stopped after {duration}")
    key = _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _click(adapter, OTHER)
    _end(adapter, key)
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Worked for 18s")
    assert slack.of("chat.postMessage")[0]["blocks"][0]["title"] == "Stopped after 18s"


@pytest.mark.asyncio
async def test_a_card_nobody_clicked_keeps_its_done_title():
    slack = Slack()
    adapter = _adapter(slack, task_card_done_title="Worked for {duration}",
                       task_card_stopped_title="Stopped after {duration}")
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Worked for 18s")
    assert slack.of("chat.stopStream")[-1]["chunks"][0]["title"] == "Worked for 18s"


@pytest.mark.asyncio
async def test_a_card_nobody_clicked_ends_in_place():
    slack = Slack()
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Stopped after 4s")
    assert len(slack.of("chat.startStream")) == 1 and not slack.of("chat.delete")
    assert slack.of("chat.stopStream")[-1]["ts"] == "card-1"


@pytest.mark.asyncio
async def test_a_clicked_card_that_cannot_be_posted_anew_stays_and_carries_the_end_title():
    slack = Slack()
    adapter = _adapter(slack)
    key = _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _click(adapter, OTHER)
    _end(adapter, key)
    slack.failing.add("chat.postMessage")
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Stopped after 4s")
    assert not slack.of("chat.delete")
    assert [update["ts"] for update in slack.of("chat.update")] == ["card-1"]
    assert "Stopped after 4s" in json.dumps(slack.of("chat.update")[-1]["blocks"])
    assert slack.statuses()[-1] == "active"


@pytest.mark.asyncio
async def test_a_card_whose_turn_stopped_running_ends_and_puts_the_session_back():
    slack = Slack()
    adapter = _adapter(slack)
    key = _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    _end(adapter, key)
    await _ticks(8)
    assert slack.of("chat.stopStream") and slack.statuses()[-1] == "active"
    assert adapter._native_task_card_streams == {}


@pytest.mark.asyncio
async def test_one_missed_look_at_a_turn_ending_does_not_end_its_card():
    slack = Slack()
    adapter = _adapter(slack, native_agent_stop_keepalive_seconds=TICK * 4)
    key = _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    _end(adapter, key)
    await asyncio.sleep(TICK * 5)
    _run(adapter, STARTER)
    await asyncio.sleep(TICK * 6)
    assert slack.of("chat.stopStream") == []
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA)


@pytest.mark.asyncio
async def test_a_card_ending_while_another_is_open_in_the_thread_keeps_it_processing():
    slack = Slack()
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    _run(adapter, OTHER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    other = {**METADATA, "user_id": OTHER}
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=other)
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Worked for 4s")
    assert slack.statuses()[-1] == "processing"
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=other, title="Worked for 5s")
    assert slack.statuses()[-1] == "active"


@pytest.mark.asyncio
async def test_a_refused_status_does_not_stop_the_card_from_ending():
    slack = Slack(failing={"agents.sessions.setStatus"})
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _ticks()
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Worked for 4s")
    assert slack.of("chat.stopStream") and adapter._native_task_card_streams == {}


@pytest.mark.asyncio
async def test_shutting_down_puts_every_open_session_back():
    slack = Slack()
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    for key, stream in list(adapter._native_task_card_streams.items()):
        await adapter._stop_native_task_card_stream(key, stream)
    assert slack.statuses()[-1] == "active"


@pytest.mark.asyncio
async def test_switched_off_a_card_sets_no_status_and_keeps_no_record(_hermes_home):
    slack = Slack()
    adapter = _adapter(slack, native_agent_stop=False)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _ticks()
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Worked for 4s")
    assert slack.of("agents.sessions.setStatus") == []
    assert not (_hermes_home / AGENT_SESSIONS_FILE).exists()


# ── a restart ────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_restart_puts_back_the_sessions_a_killed_process_left_processing(_hermes_home):
    slack = Slack()
    killed = _adapter(slack)
    _run(killed, STARTER)
    await killed.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    record = _hermes_home / AGENT_SESSIONS_FILE
    assert [TEAM, CHANNEL, THREAD] in json.loads(record.read_text())["threads"]
    assert record.stat().st_mode & 0o077 == 0
    for stream in killed._native_task_card_streams.values():
        stream.keepalive.cancel()

    restarted_slack = Slack()
    restarted = _adapter(restarted_slack)
    await restarted._clear_agent_sessions_left_processing()
    assert restarted_slack.of("agents.sessions.setStatus") == [
        {"channel_id": CHANNEL, "thread_ts": THREAD, "status": "active"}]
    assert json.loads(record.read_text())["threads"] == []


@pytest.mark.asyncio
async def test_a_card_that_ended_leaves_nothing_for_the_restart(_hermes_home):
    slack = Slack()
    adapter = _adapter(slack)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Worked for 4s")
    assert json.loads((_hermes_home / AGENT_SESSIONS_FILE).read_text())["threads"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["not json", "[]", '{"threads": "x"}', '{"threads": [["T0", "C0"], 5, ["T0", "C0:1", "1.2"]]}'])
async def test_a_damaged_record_is_read_as_empty(_hermes_home, content):
    (_hermes_home / AGENT_SESSIONS_FILE).write_text(content)
    slack = Slack()
    adapter = _adapter(slack)
    await adapter._clear_agent_sessions_left_processing()
    assert slack.of("agents.sessions.setStatus") == []


@pytest.mark.asyncio
async def test_the_stop_log_names_when_slack_saw_the_click_and_only_a_well_formed_time(caplog):
    adapter = _adapter(Slack())
    _run(adapter, STARTER)
    with caplog.at_level("INFO"):
        await _click(adapter, OTHER)
        await _click(adapter, OTHER, event_ts="1796761371.750829\nforged line")
    stops = [record.getMessage() for record in caplog.records if "Agent Stop" in record.getMessage()]
    assert "clicked at 1796761371.750829" in stops[0]
    assert "forged" not in stops[1] and "clicked at -" in stops[1]


# ── the card as a message (``extra.task_card_as_message``) ─────────────────────────────────────────


MESSAGE_CARD = {"task_card_as_message": True, "task_card_done_title": "Worked for {duration}",
                "task_card_stopped_title": "Stopped after {duration}", "task_card_close_open_tasks": True}


@pytest.mark.asyncio
async def test_a_message_card_is_posted_once_and_edited_never_streamed():
    slack = Slack()
    adapter = _adapter(slack, **MESSAGE_CARD)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await adapter.send_native_task_card_progress(CHANNEL, [dict(RUNNING[0], status="complete")], metadata=METADATA)
    [posted] = slack.of("chat.postMessage")
    assert posted["thread_ts"] == THREAD and posted["blocks"][0]["type"] == "plan"
    assert [task["status"] for task in slack.of("chat.update")[-1]["blocks"][0]["tasks"]] == ["complete"]
    assert not [name for name, _ in slack.calls if name.endswith("Stream")]
    await _ticks()
    assert slack.statuses()[-1] == "processing"


@pytest.mark.asyncio
async def test_a_click_ends_the_message_card_in_place_titled_stopped_with_running_tasks_closed():
    slack = Slack()
    adapter = _adapter(slack, **MESSAGE_CARD)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _click(adapter, OTHER)
    ended = slack.of("chat.update")[-1]
    assert ended["ts"] == "posted-1" and ended["blocks"][0]["title"].startswith("Stopped after")
    assert all(task["status"] != "in_progress" for task in ended["blocks"][0]["tasks"])
    assert len(slack.of("chat.postMessage")) == 1 and not slack.of("chat.delete")
    assert slack.statuses()[-1] == "active"
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Stopped after 3s")
    assert slack.of("chat.update")[-1] == ended


@pytest.mark.asyncio
async def test_the_click_puts_the_session_back_to_active_before_the_turn_is_interrupted():
    slack = Slack()
    adapter = _adapter(slack, **MESSAGE_CARD)
    _run(adapter, STARTER)
    seen = []
    adapter.gateway_runner._interrupt_and_clear_session.side_effect = lambda *a, **k: seen.append(slack.statuses())
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _click(adapter, OTHER)
    assert seen and seen[0][-1] == "active"


@pytest.mark.asyncio
async def test_a_click_before_the_turn_is_running_stops_it_once_it_starts():
    slack = Slack()
    adapter = _adapter(slack, native_agent_stop_wait_seconds=1)
    adapter._processing_session_threads.add(adapter._workspace_thread_key(TEAM, CHANNEL, THREAD))

    async def turn_starts_later():
        await _ticks(5)
        return _run(adapter, STARTER)

    later = asyncio.ensure_future(turn_starts_later())
    await _click(adapter, OTHER)
    assert adapter.gateway_runner.interrupted() == [await later]


@pytest.mark.asyncio
async def test_a_click_on_a_thread_with_nothing_starting_waits_for_nothing():
    slack = Slack()
    adapter = _adapter(slack, native_agent_stop_wait_seconds=30)
    await asyncio.wait_for(_click(adapter, OTHER), timeout=1)
    assert adapter.gateway_runner.interrupted() == [] and slack.statuses() == ["active"]


@pytest.mark.asyncio
async def test_a_frozen_card_takes_no_more_from_its_turn_and_the_next_turn_opens_a_new_one():
    slack = Slack()
    adapter = _adapter(slack, **MESSAGE_CARD)
    key = _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    await _click(adapter, OTHER)
    edits = len(slack.of("chat.update"))
    closed = await adapter.send_native_task_card_progress(CHANNEL, [dict(RUNNING[0], status="error")], metadata=METADATA)
    assert closed.success and len(slack.of("chat.postMessage")) == 1 and len(slack.of("chat.update")) == edits
    await adapter.stop_native_task_card_progress(CHANNEL, metadata=METADATA, title="Stopped after 4s")
    _end(adapter, key)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    assert len(slack.of("chat.postMessage")) == 2


@pytest.mark.asyncio
async def test_progress_arriving_while_the_clicked_card_is_being_frozen_opens_no_second_card():
    slack = Slack()
    adapter = _adapter(slack, **MESSAGE_CARD)
    _run(adapter, STARTER)
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata=METADATA)
    client = adapter._get_client()
    gate = asyncio.Event()

    async def slow_update(**kwargs):
        await gate.wait()
        return await slack.chat_update(**kwargs)

    client.chat_update.side_effect = slow_update
    clicking = asyncio.ensure_future(_click(adapter, OTHER))
    await _ticks()
    await adapter.send_native_task_card_progress(CHANNEL, [dict(RUNNING[0], status="error")], metadata=METADATA)
    gate.set()
    await clicking
    assert len(slack.of("chat.postMessage")) == 1


@pytest.mark.asyncio
async def test_the_frozen_card_counts_from_the_message_its_turn_answers():
    import time as _time
    slack = Slack()
    adapter = _adapter(slack, **MESSAGE_CARD)
    _run(adapter, STARTER)
    sent = f"{_time.time() - 42:.6f}"
    await adapter.send_native_task_card_progress(CHANNEL, RUNNING, metadata={**METADATA, "message_id": sent})
    await _click(adapter, OTHER)
    assert slack.of("chat.update")[-1]["blocks"][0]["title"] in ("Stopped after 42s", "Stopped after 43s")
