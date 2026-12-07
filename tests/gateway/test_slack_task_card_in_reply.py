"""The reply that ends a turn carries its task card, and the card goes (``extra.task_card_in_reply``).

A turn that called tools leaves two thread replies upstream: the card, then the answer. With the switch the
answer goes out with the ended card's plan on top and the card is deleted, so the thread holds one reply
that still shows what was done.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import MESSAGE_TAG
from plugins.platforms.slack.adapter import SlackAdapter

METADATA = {"thread_id": "100.1"}
DONE = [{"id": "call-1", "title": "terminal", "status": "complete"},
        {"id": "call-2", "title": "web_search", "status": "complete"}]
END_TITLE = "Worked for 6s"


class Slack:
    """Fake Web API: cards get ``card-N``, posts ``msg-N``; methods in ``failing`` raise."""

    def __init__(self, *, failing=()):
        self.cards, self.posts, self.failing, self.calls = 0, 0, set(failing), []

    async def api_call(self, method, *, json):
        self.calls.append((method, dict(json)))
        if method in self.failing:
            raise RuntimeError(f"{method} failed")
        if method == "chat.startStream":
            self.cards += 1
            return {"ok": True, "ts": f"card-{self.cards}"}
        return {"ok": True}

    async def chat_postMessage(self, **kwargs):
        self.calls.append(("chat.postMessage", dict(kwargs)))
        carries_plan = any(block.get("type") == "plan" for block in kwargs.get("blocks") or [])
        if "chat.postMessage" in self.failing or (carries_plan and "plan" in self.failing):
            raise RuntimeError("chat.postMessage failed")
        self.posts += 1
        return {"ok": True, "ts": f"msg-{self.posts}"}

    async def files_upload_v2(self, **kwargs):
        self.calls.append(("files.upload", dict(kwargs)))
        if "files.upload" in self.failing:
            raise RuntimeError("upload failed")
        return {"ok": True, "files": [{"id": "F1", "name": "t.csv", "shares": {"public": {"C1": [{"ts": "file-msg"}]}}}]}

    def posted(self):
        return [payload for method, payload in self.calls if method == "chat.postMessage"]

    def deleted(self):
        return [payload["ts"] for method, payload in self.calls if method == "chat.delete"]


def _adapter(slack, in_reply=True, **extra):
    config = {"native_task_cards": True, "rich_blocks": True, **extra}
    if in_reply is not None:
        config["task_card_in_reply"] = in_reply
    adapter = SlackAdapter(PlatformConfig(extra=config))
    client = SimpleNamespace(
        api_call=AsyncMock(side_effect=slack.api_call),
        chat_postMessage=AsyncMock(side_effect=slack.chat_postMessage),
        files_upload_v2=AsyncMock(side_effect=slack.files_upload_v2))
    adapter._get_client = Mock(return_value=client)
    adapter._client_for = Mock(return_value=client)
    adapter._app = object()
    adapter.stop_typing = AsyncMock()
    return adapter


async def _ended_turn(adapter, metadata=METADATA, title=END_TITLE):
    await adapter.send_native_task_card_progress("C1", DONE, metadata=metadata)
    await adapter.stop_native_task_card_progress("C1", metadata=metadata, title=title)


def _plan(payload):
    blocks = payload.get("blocks") or []
    return blocks[0] if blocks and blocks[0].get("type") == "plan" else None


@pytest.mark.asyncio
async def test_the_reply_after_the_card_carries_its_plan_and_the_card_is_deleted():
    slack = Slack()
    adapter = _adapter(slack)
    await _ended_turn(adapter)
    result = await adapter.send("C1", "Done, the meeting is moved.", metadata=METADATA)
    [reply] = slack.posted()
    plan = _plan(reply)
    assert plan["title"] == END_TITLE
    assert [(task["task_id"], task["status"]) for task in plan["tasks"]] == [("call-1", "complete"), ("call-2", "complete")]
    assert len(reply["blocks"]) > 1 and "meeting is moved" in reply["text"]
    assert reply["thread_ts"] == "100.1"
    assert result.success and result.message_id == "msg-1"
    assert slack.deleted() == ["card-1"]
    methods = [method for method, _ in slack.calls]
    assert methods.index("chat.postMessage") < methods.index("chat.delete")


@pytest.mark.asyncio
async def test_only_the_first_reply_after_the_card_carries_it():
    slack = Slack()
    adapter = _adapter(slack)
    await _ended_turn(adapter)
    await adapter.send("C1", "first", metadata=METADATA)
    await adapter.send("C1", "second", metadata=METADATA)
    first, second = slack.posted()
    assert _plan(first) and not _plan(second)
    assert slack.deleted() == ["card-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_reply", [None, False])
async def test_switched_off_the_card_and_the_reply_stay_apart(in_reply):
    slack = Slack()
    adapter = _adapter(slack, in_reply)
    await _ended_turn(adapter)
    await adapter.send("C1", "Done.", metadata=METADATA)
    [reply] = slack.posted()
    assert not _plan(reply) and slack.deleted() == []


@pytest.mark.asyncio
async def test_a_message_while_the_card_still_runs_is_not_carried():
    slack = Slack()
    adapter = _adapter(slack)
    await adapter.send_native_task_card_progress("C1", DONE, metadata=METADATA)
    await adapter.send("C1", "Found the file, reading it now.", metadata=METADATA)
    [interim] = slack.posted()
    assert not _plan(interim) and slack.deleted() == []


@pytest.mark.asyncio
async def test_a_card_stopped_without_an_end_title_is_not_carried():
    slack = Slack()
    adapter = _adapter(slack)
    await _ended_turn(adapter, title="")
    await adapter.send("C1", "Done.", metadata=METADATA)
    assert not _plan(slack.posted()[0]) and slack.deleted() == []


@pytest.mark.asyncio
async def test_a_reply_in_another_thread_or_line_is_not_carried():
    slack = Slack()
    adapter = _adapter(slack, thread_lines=True)
    owner_a = {**METADATA, "user_id": "UA", "line_owner": "UA"}
    adapter._send_line_owner = Mock(side_effect=lambda chat, thread, md: (md or {}).get("line_owner", ""))
    await _ended_turn(adapter, metadata=owner_a)
    await adapter.send("C1", "other thread", metadata={"thread_id": "200.2", "line_owner": "UA"})
    await adapter.send("C1", "other line", metadata={**METADATA, "line_owner": "UB"})
    assert all(not _plan(payload) for payload in slack.posted()) and slack.deleted() == []
    await adapter.send("C1", "own line", metadata=owner_a)
    assert _plan(slack.posted()[-1]) and slack.deleted() == ["card-1"]


@pytest.mark.asyncio
async def test_a_tagged_send_is_not_carried():
    slack = Slack()
    adapter = _adapter(slack)
    await _ended_turn(adapter)
    await adapter.send("C1", "posted on someone's behalf", metadata={**METADATA, MESSAGE_TAG: "post-1"})
    assert not _plan(slack.posted()[0]) and slack.deleted() == []


@pytest.mark.asyncio
async def test_a_reply_past_the_time_limit_is_not_carried(monkeypatch):
    slack = Slack()
    adapter = _adapter(slack, task_card_in_reply_seconds=30)
    clock = [1000.0]
    monkeypatch.setattr("plugins.platforms.slack.adapter.time.monotonic", lambda: clock[0])
    await _ended_turn(adapter)
    clock[0] += 31
    await adapter.send("C1", "late", metadata=METADATA)
    assert not _plan(slack.posted()[0]) and slack.deleted() == []


@pytest.mark.asyncio
async def test_a_new_card_in_the_thread_drops_the_ended_one():
    slack = Slack()
    adapter = _adapter(slack)
    await _ended_turn(adapter)
    await adapter.send_native_task_card_progress("C1", DONE, metadata=METADATA)
    await adapter.send("C1", "mid next turn", metadata=METADATA)
    assert not _plan(slack.posted()[0]) and slack.deleted() == []


@pytest.mark.asyncio
async def test_a_refused_post_with_the_card_falls_back_to_the_plain_reply_and_keeps_the_card():
    slack = Slack(failing={"plan"})
    adapter = _adapter(slack)
    await _ended_turn(adapter)
    result = await adapter.send("C1", "Done.", metadata=METADATA)
    assert result.success
    assert not _plan(slack.posted()[-1]) and "Done." in slack.posted()[-1]["text"] and slack.deleted() == []


@pytest.mark.asyncio
async def test_a_failed_delete_leaves_the_reply_delivered():
    slack = Slack(failing={"chat.delete"})
    adapter = _adapter(slack)
    await _ended_turn(adapter)
    result = await adapter.send("C1", "Done.", metadata=METADATA)
    assert result.success and _plan(slack.posted()[0])


@pytest.mark.asyncio
async def test_a_reply_too_long_for_one_message_keeps_the_card():
    slack = Slack()
    adapter = _adapter(slack)
    await _ended_turn(adapter)
    await adapter.send("C1", "word " * (adapter.MAX_MESSAGE_LENGTH // 2), metadata=METADATA)
    assert all(not _plan(payload) for payload in slack.posted()) and slack.deleted() == []


@pytest.mark.asyncio
async def test_without_rendered_blocks_a_short_reply_still_carries_the_card():
    slack = Slack()
    adapter = _adapter(slack, rich_blocks=False)
    await _ended_turn(adapter)
    await adapter.send("C1", "Done.", metadata=METADATA)
    [reply] = slack.posted()
    assert _plan(reply) and reply["blocks"][1]["type"] == "section" and slack.deleted() == ["card-1"]


@pytest.mark.asyncio
async def test_a_reply_with_files_carries_the_card_in_the_upload(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,2\n")
    slack = Slack()
    adapter = _adapter(slack, media_in_one_message=True)
    await _ended_turn(adapter)
    await adapter.send("C1", "The table is attached.", metadata={**METADATA, "final_text_files": [str(path)]})
    [upload] = [payload for method, payload in slack.calls if method == "files.upload"]
    assert '"type":"plan"' in upload["blocks"] and slack.deleted() == ["card-1"]


@pytest.mark.asyncio
async def test_a_failed_upload_keeps_the_card(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,2\n")
    slack = Slack(failing={"files.upload"})
    adapter = _adapter(slack, media_in_one_message=True)
    await _ended_turn(adapter)
    await adapter.send("C1", "The table is attached.", metadata={**METADATA, "final_text_files": [str(path)]})
    assert slack.deleted() == []


@pytest.mark.asyncio
async def test_a_new_message_in_the_line_drops_a_card_whose_turn_ended_without_a_reply():
    slack = Slack()
    adapter = _adapter(slack)
    adapter._app = SimpleNamespace(client=SimpleNamespace(
        users_info=AsyncMock(return_value={"user": {"is_bot": False, "profile": {"display_name": "Ryan"}}}),
        conversations_replies=AsyncMock(return_value={"ok": True, "messages": []})))
    adapter._bot_user_id = "U_BOT"
    adapter._running = True
    adapter.handle_message = AsyncMock()
    adapter._reactions_enabled = Mock(return_value=False)
    dm_thread = {"thread_id": "100.1"}
    await adapter.send_native_task_card_progress("D1", DONE, metadata=dm_thread)
    await adapter.stop_native_task_card_progress("D1", metadata=dm_thread, title="Stopped after 3s")
    await adapter._handle_slack_message({
        "type": "message", "user": "U1", "channel": "D1", "channel_type": "im", "ts": "100.5",
        "thread_ts": "100.1", "text": "where did it stop?"})
    await adapter.send("D1", "It stopped at the terminal command.", metadata=dm_thread)
    assert not _plan(slack.posted()[-1]) and slack.deleted() == []


@pytest.mark.asyncio
async def test_a_stopped_turns_card_is_never_carried():
    slack = Slack()
    adapter = _adapter(slack, task_card_stopped_title="Stopped after {duration}")
    await _ended_turn(adapter, title="Stopped after 31s")
    await adapter.send("C1", "Stopped. You can continue this session.", metadata=METADATA)
    await adapter.send("C1", "It stopped at the terminal command.", metadata=METADATA)
    assert all(not _plan(payload) for payload in slack.posted()) and slack.deleted() == []
