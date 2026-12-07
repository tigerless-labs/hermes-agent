"""``platforms.slack.extra.history_socket`` / ``SLACK_HISTORY_SOCKET``: thread history from a local socket first.

With the switch set, the three places that read a thread ask the socket for ``conversations.replies`` before
Slack; a covered answer is used as Slack's own would be, anything else (not covered, no socket, a malformed or
slow answer) falls back to Slack. Unset, Slack is called exactly as before.
"""
import asyncio
import json
import os
import shutil
import tempfile
from unittest.mock import AsyncMock

import pytest

from plugins.platforms.slack import history_socket
from tests.gateway.test_slack_ignore_other_user_mentions import (  # noqa: F401 - fixtures
    BOT_USER_ID, CHANNEL_ID, _redirect_cache, adapter,
)

THREAD = "1700000000.000010"
TEAM = "T_TEAM"
KEPT = [{"ts": THREAD, "user": "U_HUMAN", "text": "kept root", "thread_ts": THREAD, "reply_count": 1},
        {"ts": "1700000000.000020", "user": "U_PEER", "text": "kept reply", "thread_ts": THREAD}]
LIVE = {"messages": [{"ts": THREAD, "user": "U_HUMAN", "text": "live root"}]}


class Serving:
    def __init__(self, answer):
        self.folder = tempfile.mkdtemp(prefix="hs-")
        self.path = os.path.join(self.folder, "history.sock")
        self.asked = []
        self._answer = answer
        self._server = None

    async def _handle(self, reader, writer):
        try:
            while line := await reader.readline():
                self.asked.append(json.loads(line))
                answer = self._answer(self.asked[-1])
                if asyncio.iscoroutine(answer):
                    answer = await answer
                writer.write(answer)
                await writer.drain()
        finally:
            writer.close()

    async def __aenter__(self):
        self._server = await asyncio.start_unix_server(self._handle, path=self.path)
        return self

    async def __aexit__(self, *_exc):
        self._server.close()
        await self._server.wait_closed()
        shutil.rmtree(self.folder, ignore_errors=True)


def covered(_question):
    return json.dumps({"covered": True, "body": {"ok": True, "messages": KEPT, "has_more": False}}).encode() + b"\n"


def _arm(adapter, path):
    if path:
        adapter.config.extra["history_socket"] = path
    adapter._app.client.conversations_replies = AsyncMock(return_value=LIVE)
    return adapter._app.client.conversations_replies


@pytest.mark.asyncio
async def test_a_covered_thread_is_read_from_the_socket_and_slack_is_not_called(adapter):
    async with Serving(covered) as serving:
        slack = _arm(adapter, serving.path)

        result = await adapter._conversations_replies_with_backoff(CHANNEL_ID, THREAD, 31, TEAM)

    assert result["messages"] == KEPT
    assert serving.asked == [{"method": "conversations.replies",
                              "params": {"channel": CHANNEL_ID, "ts": THREAD, "limit": "31", "team": TEAM}}]
    slack.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_thread_parent_comes_from_the_socket_too(adapter):
    async with Serving(covered) as serving:
        slack = _arm(adapter, serving.path)

        text = await adapter._fetch_thread_parent_text(CHANNEL_ID, THREAD, TEAM)

    assert text == "kept root"
    slack.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_reaction_finds_its_thread_from_the_socket(adapter):
    async with Serving(covered) as serving:
        slack = _arm(adapter, serving.path)

        thread = await adapter._reaction_thread_ts(adapter._app.client, CHANNEL_ID, "1700000000.000020",
                                                   {"item_user": BOT_USER_ID}, TEAM, True)

    assert thread == THREAD
    slack.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    b'{"covered":false}\n', b"not json\n", b"[]\n", b'{"covered":true}\n', b'{"covered":true,"body":{"ok":false}}\n',
    b'{"covered":true,"body":{"ok":true,"messages":"all"}}\n', b'{"covered":true,"body":{"ok":true,"messages":["x"]}}\n',
    b'{"covered":"yes","body":{"ok":true,"messages":[]}}\n', b"",
])
async def test_anything_but_a_covered_well_formed_answer_falls_back_to_slack(adapter, answer):
    async with Serving(lambda _question: answer) as serving:
        slack = _arm(adapter, serving.path)

        result = await adapter._conversations_replies_with_backoff(CHANNEL_ID, THREAD, 31, TEAM)

    assert result == LIVE
    slack.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_socket_at_the_path_falls_back_to_slack(adapter, tmp_path):
    slack = _arm(adapter, str(tmp_path / "absent.sock"))

    assert await adapter._conversations_replies_with_backoff(CHANNEL_ID, THREAD, 31, TEAM) == LIVE
    slack.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_socket_that_never_answers_is_given_up_on(adapter, monkeypatch):
    monkeypatch.setattr(history_socket, "ANSWER_SECONDS", 0.2)

    async def never(_question):
        await asyncio.sleep(5)
        return b""

    async with Serving(never) as serving:
        slack = _arm(adapter, serving.path)

        result = await asyncio.wait_for(adapter._conversations_replies_with_backoff(CHANNEL_ID, THREAD, 31, TEAM), 2)

    assert result == LIVE
    slack.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_answer_past_the_size_limit_is_not_used(adapter, monkeypatch):
    monkeypatch.setattr(history_socket, "MAX_ANSWER_BYTES", 64)
    async with Serving(covered) as serving:
        slack = _arm(adapter, serving.path)

        assert await adapter._conversations_replies_with_backoff(CHANNEL_ID, THREAD, 31, TEAM) == LIVE

    slack.assert_awaited_once()


@pytest.mark.asyncio
async def test_unset_slack_is_called_exactly_as_before(adapter):
    slack = _arm(adapter, "")

    assert await adapter._conversations_replies_with_backoff(CHANNEL_ID, THREAD, 31, TEAM) == LIVE
    slack.assert_awaited_once_with(channel=CHANNEL_ID, ts=THREAD, limit=31, inclusive=True)


@pytest.mark.asyncio
async def test_the_environment_names_the_socket_as_well(adapter, monkeypatch):
    async with Serving(covered) as serving:
        monkeypatch.setenv("SLACK_HISTORY_SOCKET", serving.path)
        slack = _arm(adapter, "")

        result = await adapter._conversations_replies_with_backoff(CHANNEL_ID, THREAD, 31, TEAM)

    assert result["messages"] == KEPT
    slack.assert_not_awaited()
