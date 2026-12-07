"""The task card carries a Stop button for the person whose turn it is (``extra.task_card_stop_label``).

Their click stops that turn the way ``/stop`` does; anyone else's click changes nothing and only tells
them privately who can stop it. The button leaves the card when the card ends.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import TASK_CARD_STOP_ACTION, SlackAdapter

STARTER, OTHER, TEAM = "U_STARTER", "U_OTHER", "T1"
METADATA = {"thread_id": "100.1", "user_id": STARTER, "slack_team_id": TEAM}
RUNNING = [{"id": "call-1", "title": "terminal", "status": "in_progress"}]
DONE = [{"id": "call-1", "title": "terminal", "status": "complete"}]
EXTRA = {"native_task_cards": True, "task_card_stop_label": "Stop",
         "task_card_stop_others_notice": "Only <@{user}> can stop this.",
         "task_card_stop_ended_notice": "This has finished, so there is nothing to stop."}


class Sealed(Exception):
    def __init__(self):
        super().__init__("sealed")
        self.response = {"ok": False, "error": "message_not_in_streaming_state"}


class Slack:
    def __init__(self):
        self.cards, self.sealed, self.calls = 0, set(), []

    async def api_call(self, method, *, json):
        self.calls.append((method, dict(json)))
        if method == "chat.appendStream" and json["ts"] in self.sealed:
            raise Sealed()
        if method == "chat.startStream":
            self.cards += 1
            return {"ok": True, "ts": f"card-{self.cards}"}
        return {"ok": True}

    async def chat_update(self, **kwargs):
        self.calls.append(("chat.update", dict(kwargs)))
        return {"ok": True}

    async def chat_postEphemeral(self, **kwargs):
        self.calls.append(("chat.postEphemeral", dict(kwargs)))
        return {"ok": True, "message_ts": "eph-1"}

    def of(self, method):
        return [payload for name, payload in self.calls if name == method]


def _adapter(slack, **extra):
    adapter = SlackAdapter(PlatformConfig(extra={**EXTRA, **extra}))
    client = SimpleNamespace(
        api_call=AsyncMock(side_effect=slack.api_call), chat_update=AsyncMock(side_effect=slack.chat_update),
        chat_postEphemeral=AsyncMock(side_effect=slack.chat_postEphemeral))
    adapter._get_client = Mock(return_value=client)
    adapter._client_for = Mock(return_value=client)
    adapter._app = object()
    adapter._is_interactive_user_authorized = Mock(return_value=True)
    adapter.gateway_runner = Runner()
    return adapter


class Runner:
    """The gateway's side: sessions keyed by every field of their source, and its interrupt."""

    def __init__(self):
        self._running_agents = {}
        self._interrupt_and_clear_session = AsyncMock()

    @staticmethod
    def _session_key_for_source(source):
        return ":".join(str(part) for part in (
            source.chat_type, source.scope_id, source.chat_id, source.thread_id, source.user_id))

    def interrupted(self):
        return [(call.args[0], call.args[1], call.kwargs) for call in self._interrupt_and_clear_session.await_args_list]


def _buttons(payload):
    return [element for chunk in payload.get("chunks") or [] if chunk.get("type") == "blocks"
            for block in chunk["blocks"] if block.get("type") == "actions" for element in block["elements"]]


def _click(user, card_ts, *, channel="C1", value="stop"):
    body = {"type": "block_actions", "team": {"id": TEAM}, "user": {"id": user, "name": user},
            "channel": {"id": channel}, "message": {"ts": card_ts, "thread_ts": "100.1"}}
    return body, {"action_id": TASK_CARD_STOP_ACTION, "value": value}


def _running(adapter, chat_type="group"):
    source = adapter.build_source(chat_id="C1", chat_type=chat_type, user_id=STARTER, thread_id="100.1", scope_id=TEAM)
    adapter.gateway_runner._running_agents[adapter.gateway_runner._session_key_for_source(source)] = object()


@pytest.mark.asyncio
async def test_the_card_opens_with_one_stop_button():
    slack = Slack()
    adapter = _adapter(slack)
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    await adapter.send_native_task_card_progress("C1", DONE, metadata=METADATA)
    first, second = slack.of("chat.appendStream")
    [button] = _buttons(first)
    assert button["action_id"] == TASK_CARD_STOP_ACTION and button["text"]["text"] == "Stop"
    assert _buttons(second) == []
    chunk_types = [chunk["type"] for chunk in first["chunks"]]
    assert chunk_types.index("plan_update") < chunk_types.index("blocks")


@pytest.mark.asyncio
async def test_without_a_label_or_a_starter_there_is_no_button():
    for adapter_extra, metadata in (({"task_card_stop_label": ""}, METADATA), ({}, {"thread_id": "100.1"})):
        slack = Slack()
        adapter = _adapter(slack, **adapter_extra)
        await adapter.send_native_task_card_progress("C1", RUNNING, metadata=metadata)
        assert all(_buttons(payload) == [] for payload in slack.of("chat.appendStream"))


@pytest.mark.asyncio
async def test_a_card_reopened_after_slack_sealed_it_gets_the_button_again():
    slack = Slack()
    adapter = _adapter(slack)
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    slack.sealed.add("card-1")
    await adapter.send_native_task_card_progress("C1", DONE, metadata=METADATA)
    reopened = [payload for payload in slack.of("chat.appendStream") if payload["ts"] == "card-2"]
    assert len(_buttons(reopened[0])) == 1


@pytest.mark.asyncio
async def test_the_button_leaves_the_card_when_it_ends():
    slack = Slack()
    adapter = _adapter(slack)
    await adapter.send_native_task_card_progress("C1", DONE, metadata=METADATA)
    await adapter.stop_native_task_card_progress("C1", metadata=METADATA, title="Stopped after 4s")
    [update] = slack.of("chat.update")
    assert update["ts"] == "card-1" and [block["type"] for block in update["blocks"]] == ["plan"]
    assert update["blocks"][0]["title"] == "Stopped after 4s"
    assert [(task["task_id"], task["status"]) for task in update["blocks"][0]["tasks"]] == [("call-1", "complete")]
    methods = [name for name, _ in slack.calls]
    assert methods.index("chat.stopStream") < methods.index("chat.update")


@pytest.mark.asyncio
async def test_switched_off_the_card_ends_as_before():
    slack = Slack()
    adapter = _adapter(slack, task_card_stop_label="")
    await adapter.send_native_task_card_progress("C1", DONE, metadata=METADATA)
    await adapter.stop_native_task_card_progress("C1", metadata=METADATA, title="Worked for 4s")
    assert slack.of("chat.update") == []


@pytest.mark.asyncio
async def test_the_starters_click_stops_their_running_turn_as_stop_does():
    from gateway.run import _INTERRUPT_REASON_STOP
    slack = Slack()
    adapter = _adapter(slack)
    _running(adapter)
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(STARTER, "card-1"))
    [(session_key, source, kwargs)] = adapter.gateway_runner.interrupted()
    assert session_key in adapter.gateway_runner._running_agents
    assert (source.user_id, source.chat_id, source.thread_id) == (STARTER, "C1", "100.1")
    assert kwargs["interrupt_reason"] == _INTERRUPT_REASON_STOP
    assert slack.of("chat.postEphemeral") == [] and slack.of("chat.postMessage") == []


@pytest.mark.asyncio
async def test_in_a_direct_message_the_click_reaches_the_dm_session():
    slack = Slack()
    adapter = _adapter(slack)
    _running(adapter, chat_type="dm")
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(STARTER, "card-1"))
    [(session_key, source, _kwargs)] = adapter.gateway_runner.interrupted()
    assert source.chat_type == "dm" and session_key in adapter.gateway_runner._running_agents


@pytest.mark.asyncio
async def test_someone_elses_click_stops_nothing_and_tells_only_them_who_can():
    slack = Slack()
    adapter = _adapter(slack)
    _running(adapter)
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(OTHER, "card-1"))
    assert adapter.gateway_runner.interrupted() == []
    [notice] = slack.of("chat.postEphemeral")
    assert notice["user"] == OTHER and f"<@{STARTER}>" in notice["text"] and notice["thread_ts"] == "100.1"
    assert slack.of("chat.update") == []


@pytest.mark.asyncio
async def test_a_click_on_an_ended_card_tells_the_clicker_there_is_nothing_to_stop():
    slack = Slack()
    adapter = _adapter(slack)
    await adapter.send_native_task_card_progress("C1", DONE, metadata=METADATA)
    await adapter.stop_native_task_card_progress("C1", metadata=METADATA, title="Worked for 4s")
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(STARTER, "card-1"))
    assert adapter.gateway_runner.interrupted() == []
    [notice] = slack.of("chat.postEphemeral")
    assert notice["user"] == STARTER and "nothing to stop" in notice["text"]


@pytest.mark.asyncio
async def test_a_card_whose_turn_is_no_longer_running_stops_nothing():
    slack = Slack()
    adapter = _adapter(slack)
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(STARTER, "card-1"))
    assert adapter.gateway_runner.interrupted() == []
    assert "nothing to stop" in slack.of("chat.postEphemeral")[0]["text"]


@pytest.mark.asyncio
async def test_the_clicked_message_decides_not_the_buttons_value():
    slack = Slack()
    adapter = _adapter(slack)
    _running(adapter)
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    other_thread = {**METADATA, "thread_id": "200.2", "user_id": OTHER}
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=other_thread)
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(OTHER, "card-1", value="card-2"))
    assert adapter.gateway_runner.interrupted() == []
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(STARTER, "card-1", channel="C9"))
    assert adapter.gateway_runner.interrupted() == []


@pytest.mark.asyncio
async def test_without_a_gateway_to_interrupt_the_click_stops_nothing():
    slack = Slack()
    adapter = _adapter(slack)
    adapter.gateway_runner = None
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(STARTER, "card-1"))
    assert "nothing to stop" in slack.of("chat.postEphemeral")[0]["text"]


@pytest.mark.asyncio
async def test_an_unauthorized_clicker_gets_nothing():
    slack = Slack()
    adapter = _adapter(slack)
    adapter._is_interactive_user_authorized = Mock(return_value=False)
    _running(adapter)
    await adapter.send_native_task_card_progress("C1", RUNNING, metadata=METADATA)
    await adapter._handle_task_card_stop_action(AsyncMock(), *_click(STARTER, "card-1"))
    assert adapter.gateway_runner.interrupted() == []
    assert slack.of("chat.postEphemeral") == []
