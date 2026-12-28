"""A long final reply reaches Slack whole, or the chat and the session say it did not.

Shape from production: a Chinese reply of seven Xiaohongshu-style notes, rendered to 30+ Block Kit blocks,
refused by Slack with ``msg_blocks_too_long``.
"""

import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.session import SessionSource
from plugins.platforms.slack.adapter import SlackAdapter

NOTICE = {"default": "This reply didn't make it to Slack.", "zh": "这条回复没能发到 Slack。"}
SESSION_NOTE = "[Delivery note: the reply above did not reach Slack.]"
THREAD = "1700000000.000100"


def seven_notes() -> str:
    notes = []
    for n in range(1, 8):
        notes.append(
            f"## 笔记 {n}:留学生第一份工作的保险怎么选\n\n"
            f"**标题**:刚拿到 offer 的第 {n} 件事,先把保险看懂\n\n"
            "刚开始工作的时候,很多人第一次面对公司给的福利表,一大堆名词看得头大。"
            "这篇把最常见的几项拆开讲,帮你在开放登记截止之前做好决定。\n\n"
            "- 医疗险:先看自付额和共付比例,再看常去的医生在不在网络里\n"
            "- 牙科与视力:便宜但实用,第一年就能用上\n"
            "- 401k:公司匹配的部分一定要拿满\n\n"
            "#留学生 #第一份工作 #保险 #401k #小红书干货"
        )
    return "\n\n".join(notes)


class SlackRefused(Exception):
    def __init__(self, error: str):
        super().__init__(f"The request to the Slack API failed. The server responded with: {{'ok': False, 'error': '{error}'}}")
        self.response = {"ok": False, "error": error}


def make_adapter(extra=None):
    config = PlatformConfig(enabled=True, token="xoxb-fake", extra={"rich_blocks": True, **(extra or {})})
    adapter = SlackAdapter(config)
    adapter._app = MagicMock()
    client = AsyncMock()
    client.chat_postMessage = AsyncMock(return_value={"ts": "111.222"})
    adapter._get_client = MagicMock(return_value=client)
    adapter.stop_typing = AsyncMock()
    adapter._running = True
    return adapter, client


def refuse_blocks_too_long(**kwargs):
    if kwargs.get("blocks"):
        raise SlackRefused("msg_blocks_too_long")
    return {"ts": "111.333"}


def posted(client):
    return [call.kwargs for call in client.chat_postMessage.await_args_list]


def test_the_production_shape_renders_to_more_than_thirty_blocks():
    adapter, _ = make_adapter()
    assert len(adapter._maybe_blocks(seven_notes())) >= 30


class TestBlocksTooLong:
    @pytest.mark.asyncio
    async def test_refused_blocks_resend_the_whole_reply_as_text_once(self):
        adapter, client = make_adapter()
        client.chat_postMessage = AsyncMock(side_effect=refuse_blocks_too_long)
        content = seven_notes()

        result = await adapter.send("D1", content, metadata={"thread_id": THREAD})

        assert result.success is True
        calls = posted(client)
        assert len(calls) == 2
        assert calls[0].get("blocks")
        assert "blocks" not in calls[1]
        assert calls[1]["text"] == adapter.format_message(content)
        assert calls[1]["thread_ts"] == THREAD

    @pytest.mark.asyncio
    async def test_a_normal_reply_posts_once_with_its_blocks(self):
        adapter, client = make_adapter()

        result = await adapter.send("D1", "## 小结\n\n今天三件事都办完了。", metadata={"thread_id": THREAD})

        assert result.success is True
        calls = posted(client)
        assert len(calls) == 1
        assert calls[0].get("blocks")


class TestPlainFallback:
    @pytest.mark.asyncio
    async def test_fallback_posts_the_whole_reply_as_text_without_blocks(self):
        adapter, client = make_adapter({"plain_fallback_whole_text": True})
        content = seven_notes()

        result = await adapter._send_plain_fallback("D1", content, reply_to=None, metadata={"thread_id": THREAD})

        assert result.success is True
        calls = posted(client)
        assert all("blocks" not in call for call in calls)
        assert "".join(call["text"] for call in calls) == adapter.format_message(content)
        assert all(call["thread_ts"] == THREAD for call in calls)

    @pytest.mark.asyncio
    async def test_fallback_past_slacks_text_limit_splits_and_keeps_every_character(self):
        adapter, client = make_adapter({"plain_fallback_whole_text": True})
        content = "\n\n".join([seven_notes()] * 30)
        formatted = adapter.format_message(content)
        assert len(formatted) > adapter.MAX_MESSAGE_LENGTH

        result = await adapter._send_plain_fallback("D1", content, reply_to=None, metadata={"thread_id": THREAD})

        assert result.success is True
        calls = posted(client)
        assert len(calls) >= 2
        assert all(len(call["text"]) <= adapter.MAX_MESSAGE_LENGTH for call in calls)
        assert all("blocks" not in call for call in calls)
        joined = re.sub(r"\(\d+/\d+\)", "", "".join(call["text"] for call in calls))
        assert re.sub(r"\s", "", joined) == re.sub(r"\s", "", formatted)

    @pytest.mark.asyncio
    async def test_a_send_that_falls_back_delivers_the_whole_reply_without_blocks(self):
        adapter, client = make_adapter({"plain_fallback_whole_text": True})
        attempts = []

        def refuse_first(**kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                raise SlackRefused("invalid_arguments")
            return {"ts": "111.444"}

        client.chat_postMessage = AsyncMock(side_effect=refuse_first)
        content = seven_notes()

        result = await adapter._send_with_retry("D1", content, metadata={"thread_id": THREAD})

        assert result.success is True
        delivered = posted(client)[1:]
        assert all("blocks" not in call for call in delivered)
        assert "".join(call["text"] for call in delivered) == adapter.format_message(content)


class FakeSessionStore:
    def __init__(self):
        self.appended = []

    def peek_session_id(self, session_key):
        return "sid-1" if session_key == "key-1" else None

    def append_to_transcript(self, session_id, message, skip_db=False):
        self.appended.append((session_id, message))


@pytest.fixture
def ledger(monkeypatch):
    import gateway.delivery_ledger as delivery_ledger

    marks = []
    monkeypatch.setattr(delivery_ledger, "ledger_enabled", lambda config=None: True)
    monkeypatch.setattr(delivery_ledger, "record_obligation", lambda **kwargs: None)
    monkeypatch.setattr(delivery_ledger, "mark_attempting", lambda oid: None)
    monkeypatch.setattr(delivery_ledger, "mark_delivered", lambda oid: marks.append("delivered"))
    monkeypatch.setattr(delivery_ledger, "mark_failed", lambda oid, error="": marks.append("failed"))
    monkeypatch.setattr(delivery_ledger, "mark_abandoned", lambda oid, error="": marks.append("abandoned"))
    return marks


def event_in_thread():
    source = SessionSource(platform=Platform.SLACK, chat_id="D1", chat_type="dm", thread_id=THREAD, user_id="U1")
    return MessageEvent(text="把 7 篇都写出来", source=source, message_id="1700000000.000200")


def undelivered_adapter(failure: str, extra=None):
    adapter, client = make_adapter({
        "plain_fallback_whole_text": True, "undelivered_reply_notice": NOTICE,
        "undelivered_reply_session_note": SESSION_NOTE, **(extra or {})})
    store = FakeSessionStore()
    adapter.set_session_store(store)

    def refuse_the_reply(**kwargs):
        if len(kwargs["text"]) > 200:
            raise SlackRefused(failure)
        return {"ts": "111.555"}

    client.chat_postMessage = AsyncMock(side_effect=refuse_the_reply)
    return adapter, client, store


async def send_final(adapter, content):
    return await adapter.send_final_ledgered(
        event_in_thread(), "key-1", content, {"thread_id": THREAD}, reply_to=None)


class TestUndeliveredReply:
    @pytest.mark.asyncio
    async def test_a_reply_that_still_fails_is_announced_in_its_thread_and_marked_in_the_session(self, ledger):
        adapter, client, store = undelivered_adapter("invalid_arguments")

        result, _ = await send_final(adapter, seven_notes())

        assert result.success is False
        notices = [call for call in posted(client) if len(call["text"]) <= 200]
        assert [call["text"] for call in notices] == [NOTICE["zh"]]
        assert notices[0]["thread_ts"] == THREAD
        assert store.appended == [("sid-1", {"role": "user", "content": SESSION_NOTE})]
        assert ledger == ["abandoned"]

    @pytest.mark.asyncio
    async def test_the_notice_follows_the_language_of_the_reply(self, ledger):
        adapter, client, _ = undelivered_adapter("invalid_arguments")

        await send_final(adapter, "Here are the seven notes you asked for. " * 20)

        notices = [call["text"] for call in posted(client) if len(call["text"]) <= 200]
        assert notices == [NOTICE["default"]]

    @pytest.mark.asyncio
    async def test_a_rate_limited_reply_is_left_to_the_ledger_without_a_notice(self, ledger, monkeypatch):
        monkeypatch.setattr("gateway.platforms.base._SEND_RETRY_INLINE_WAIT_CAP_SECS", 0)
        adapter, client, store = undelivered_adapter("ratelimited")
        adapter._retry_after_from_exc = lambda e: 30.0

        result, _ = await send_final(adapter, seven_notes())

        assert result.success is False
        assert [call for call in posted(client) if len(call["text"]) <= 200] == []
        assert store.appended == []
        assert "abandoned" not in ledger

    @pytest.mark.asyncio
    async def test_without_the_switch_nothing_is_announced_or_marked(self, ledger):
        adapter, client = make_adapter()
        store = FakeSessionStore()
        adapter.set_session_store(store)
        client.chat_postMessage = AsyncMock(side_effect=SlackRefused("invalid_arguments"))

        result, _ = await send_final(adapter, seven_notes())

        assert result.success is False
        assert store.appended == []
        assert ledger == ["failed"]

    @pytest.mark.asyncio
    async def test_a_delivered_reply_leaves_the_session_and_ledger_as_usual(self, ledger):
        adapter, client, store = undelivered_adapter("invalid_arguments")
        client.chat_postMessage = AsyncMock(side_effect=refuse_blocks_too_long)

        result, _ = await send_final(adapter, seven_notes())

        assert result.success is True
        assert store.appended == []
        assert ledger == ["delivered"]
        assert all(len(call["text"]) > 200 for call in posted(client))
