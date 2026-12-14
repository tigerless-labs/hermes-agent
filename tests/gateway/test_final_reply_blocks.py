"""A plugin's blocks ride on a turn's final reply, and only on it (Slack ``extra.final_reply_blocks``).

The runner marks an agent turn's answer with the session it ran in; the final-reply send asks the
registered ``FinalReplyBlocks`` for that turn's blocks and Slack appends them to the reply on every
path that posts it. Interim sends, notices and command replies carry none; switched off, unregistered,
failing, slow or too big, the reply goes out exactly as upstream sends it.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import hermes_cli.plugins as plugins_mod
from gateway.config import Platform, PlatformConfig
from gateway.final_reply_blocks import (
    FINAL_REPLY_BLOCKS, AgentReply, FinalReplyBlocks, FinalReplyContext, agent_reply, reply_session,
)
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from plugins.platforms.slack.adapter import SlackAdapter

FEEDBACK = {"type": "context_actions", "block_id": "fb:1",
            "elements": [{"type": "feedback_buttons", "action_id": "fb",
                          "positive_button": {"text": {"type": "plain_text", "text": "Good"}, "value": "up"},
                          "negative_button": {"text": {"type": "plain_text", "text": "Bad"}, "value": "down"}}]}
METADATA = {"thread_id": "100.1"}
FINAL = {**METADATA, FINAL_REPLY_BLOCKS: [FEEDBACK]}


class Provider(FinalReplyBlocks):
    def __init__(self, answer=None, *, error=None, delay=0.0):
        self.answer, self.error, self.delay, self.asked = answer, error, delay, []

    def blocks(self, context):
        self.asked.append(context)
        if self.delay:
            import time
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return [FEEDBACK] if self.answer is None else self.answer


@pytest.fixture
def provider(monkeypatch):
    registered = Provider()
    monkeypatch.setattr(plugins_mod.get_plugin_manager(), "_final_reply_blocks", registered)
    return registered


class Capture(BasePlatformAdapter):
    def __init__(self, on=True, **extra):
        super().__init__(PlatformConfig(enabled=True, token="t", extra=extra), Platform.SLACK)
        self.on, self.sent = on, []

    def _final_reply_blocks_on(self):
        return self.on

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content="", reply_to=None, metadata=None):
        self.sent.append({"content": content, "metadata": metadata})
        return SendResult(success=True, message_id=f"m-{len(self.sent)}")

    async def get_chat_info(self, chat_id):
        return {}


SOURCE = SessionSource(platform=Platform.SLACK, chat_id="C1", chat_type="group", thread_id="100.1",
                       user_id="U1", scope_id="T1")


async def _turn(adapter, response):
    adapter.set_message_handler(AsyncMock(return_value=response))
    adapter._keep_typing = AsyncMock()
    event = MessageEvent(text="hi", message_type=MessageType.TEXT, source=SOURCE, message_id="100.2")
    await adapter._process_message_background(event, "agent:main:slack:group:C1:100.1")
    return adapter.sent


def test_without_a_provider_the_agent_reply_stays_plain_text(monkeypatch):
    monkeypatch.setattr(plugins_mod.get_plugin_manager(), "_final_reply_blocks", None)
    reply = agent_reply("Done.", "s1")
    assert type(reply) is str and reply_session(reply) is None


def test_with_a_provider_the_agent_reply_carries_its_session(provider):
    reply = agent_reply("Done.", "s1")
    assert reply == "Done." and isinstance(reply, AgentReply) and reply_session(reply) == "s1"
    assert reply_session(reply + " more") is None
    assert agent_reply("", "s1") == "" and reply_session(agent_reply("", "s1")) is None
    assert reply_session(agent_reply("Done.", "")) is None


@pytest.mark.asyncio
async def test_an_agent_reply_carries_the_blocks_and_the_provider_learns_where_it_goes(provider):
    [sent] = await _turn(Capture(), AgentReply("Done.", "s1"))
    assert sent["content"] == "Done." and sent["metadata"][FINAL_REPLY_BLOCKS] == [FEEDBACK]
    [context] = provider.asked
    assert context == FinalReplyContext(platform="slack", scope_id="T1", chat_id="C1", thread_id="100.1",
                                        user_id="U1", session_id="s1", session_key="agent:main:slack:group:C1:100.1")


@pytest.mark.asyncio
async def test_a_reply_that_is_not_an_agent_turns_never_asks(provider):
    [sent] = await _turn(Capture(), "Usage: /status")
    assert FINAL_REPLY_BLOCKS not in (sent["metadata"] or {}) and provider.asked == []


@pytest.mark.asyncio
async def test_switched_off_on_the_platform_the_reply_is_upstreams(provider):
    [sent] = await _turn(Capture(on=False), AgentReply("Done.", "s1"))
    assert FINAL_REPLY_BLOCKS not in (sent["metadata"] or {}) and provider.asked == []


@pytest.mark.asyncio
@pytest.mark.parametrize("trouble", [{"error": RuntimeError("down")}, {"answer": []}, {"answer": "x"},
                                     {"answer": [FEEDBACK, "x"]}, {"delay": 0.5}])
async def test_a_failing_empty_malformed_or_slow_provider_leaves_the_reply_without_blocks(monkeypatch, trouble):
    monkeypatch.setattr(plugins_mod.get_plugin_manager(), "_final_reply_blocks", Provider(**trouble))
    [sent] = await _turn(Capture(final_reply_blocks_seconds=0.1), AgentReply("Done.", "s1"))
    assert sent["content"] == "Done." and FINAL_REPLY_BLOCKS not in (sent["metadata"] or {})


def test_a_plugin_registers_the_one_provider(tmp_path, monkeypatch, caplog):
    import yaml
    home = tmp_path / "home"
    good = ("from gateway.final_reply_blocks import FinalReplyBlocks\n\n"
            "class P(FinalReplyBlocks):\n    def blocks(self, context):\n        return []\n\n"
            "def register(ctx):\n    ctx.register_final_reply_blocks(P())\n")
    bodies = {"good-provider": good, "second-provider": good,
              "wrong-provider": "def register(ctx):\n    ctx.register_final_reply_blocks(object())\n"}
    for name, body in bodies.items():
        plugin_dir = home / "plugins" / name
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "plugin.yaml").write_text(yaml.dump({"name": name, "version": "0.1.0", "description": name}))
        (plugin_dir / "__init__.py").write_text(body)
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": list(bodies)}}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_mod, "_plugin_manager", None)
    plugins_mod._ensure_plugins_discovered()
    assert isinstance(plugins_mod.get_plugin_final_reply_blocks(), FinalReplyBlocks)
    assert "a provider is already registered" in caplog.text


@pytest.mark.asyncio
async def test_the_completion_seam_marks_the_reply_with_its_session(provider):
    from tests.gateway.test_queued_followup_final_delivery import _completion_seam
    from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter
    reply = await _completion_seam(ProgressCaptureAdapter(), {"final_response": "Done."}, "Done.")
    assert reply == "Done." and reply_session(reply) == "s1"


class Slack:
    def __init__(self, *, failing=()):
        self.calls, self.failing, self.posts = [], set(failing), 0

    async def api_call(self, method, *, json):
        self.calls.append((method, dict(json)))
        if method == "chat.startStream":
            return {"ok": True, "ts": "card-1"}
        return {"ok": True}

    async def chat_postMessage(self, **kwargs):
        self.calls.append(("chat.postMessage", dict(kwargs)))
        if "chat.postMessage" in self.failing:
            raise RuntimeError("refused")
        self.posts += 1
        return {"ok": True, "ts": f"msg-{self.posts}"}

    async def chat_update(self, **kwargs):
        self.calls.append(("chat.update", dict(kwargs)))
        return {"ok": True}

    async def files_upload_v2(self, **kwargs):
        self.calls.append(("files.upload", dict(kwargs)))
        if "files.upload" in self.failing:
            raise RuntimeError("upload failed")
        return {"ok": True, "files": [{"id": "F1", "name": "t.csv", "shares": {"public": {"C1": [{"ts": "file-msg"}]}}}]}

    def of(self, method):
        return [payload for name, payload in self.calls if name == method]


def _slack(slack, **extra):
    adapter = SlackAdapter(PlatformConfig(extra={"final_reply_blocks": True, **extra}))
    client = SimpleNamespace(**{name: AsyncMock(side_effect=getattr(slack, name))
                                for name in ("api_call", "chat_postMessage", "chat_update", "files_upload_v2")})
    adapter._get_client = Mock(return_value=client)
    adapter._client_for = Mock(return_value=client)
    adapter._app = object()
    adapter.stop_typing = AsyncMock()
    return adapter


def test_the_slack_switch_reads_the_extra():
    assert SlackAdapter(PlatformConfig(extra={"final_reply_blocks": True}))._final_reply_blocks_on() is True
    assert SlackAdapter(PlatformConfig(extra={}))._final_reply_blocks_on() is False


@pytest.mark.asyncio
async def test_a_rich_final_reply_ends_with_the_blocks():
    slack = Slack()
    await _slack(slack, rich_blocks=True).send("C1", "Done, the meeting is moved.", metadata=FINAL)
    [post] = slack.of("chat.postMessage")
    assert post["blocks"][-1] == FEEDBACK and post["blocks"][0]["type"] != "context_actions"
    assert "meeting is moved" in post["text"]


@pytest.mark.asyncio
async def test_a_plain_text_final_reply_becomes_one_section_of_the_same_text():
    slack = Slack()
    await _slack(slack).send("C1", "Done, *the* meeting is moved.", metadata=FINAL)
    [post] = slack.of("chat.postMessage")
    section, feedback = post["blocks"]
    assert section == {"type": "section", "text": {"type": "mrkdwn", "text": post["text"]}} and feedback == FEEDBACK


@pytest.mark.asyncio
@pytest.mark.parametrize("rich", [True, False])
async def test_a_send_without_the_blocks_is_unchanged(rich):
    with_blocks, without = Slack(), Slack()
    await _slack(without, rich_blocks=rich).send("C1", "Found the file, reading it now.", metadata=METADATA)
    await _slack(with_blocks, rich_blocks=rich, final_reply_blocks=False).send(
        "C1", "Found the file, reading it now.", metadata=METADATA)
    assert without.of("chat.postMessage") == with_blocks.of("chat.postMessage")
    assert all(FEEDBACK not in (post.get("blocks") or []) for post in without.of("chat.postMessage"))


@pytest.mark.asyncio
async def test_a_reply_at_the_block_limit_goes_out_without_them():
    fits, over = Slack(), Slack()
    forty_nine = "\n\n".join(f"paragraph {n}" for n in range(49))
    await _slack(fits, rich_blocks=True).send("C1", forty_nine, metadata=FINAL)
    await _slack(over, rich_blocks=True).send("C1", forty_nine, metadata={**FINAL, FINAL_REPLY_BLOCKS: [FEEDBACK] * 2})
    [fitting], [overflowing] = fits.of("chat.postMessage"), over.of("chat.postMessage")
    assert len(fitting["blocks"]) == 50 and fitting["blocks"][-1] == FEEDBACK
    assert len(overflowing["blocks"]) == 49 and FEEDBACK not in overflowing["blocks"]


@pytest.mark.asyncio
async def test_a_reply_split_into_several_messages_carries_none():
    slack = Slack()
    adapter = _slack(slack, rich_blocks=True)
    await adapter.send("C1", "x" * (adapter.MAX_MESSAGE_LENGTH + 10), metadata=FINAL)
    posts = slack.of("chat.postMessage")
    assert len(posts) > 1 and all(FEEDBACK not in (post.get("blocks") or []) for post in posts)


@pytest.mark.asyncio
async def test_the_reply_carrying_the_ended_task_card_ends_with_the_blocks():
    slack = Slack()
    adapter = _slack(slack, rich_blocks=True, native_task_cards=True, task_card_in_reply=True)
    tasks = [{"id": "call-1", "title": "terminal", "status": "complete"}]
    await adapter.send_native_task_card_progress("C1", tasks, metadata=METADATA)
    await adapter.stop_native_task_card_progress("C1", metadata=METADATA, title="Worked for 6s")
    await adapter.send("C1", "Done.", metadata=FINAL)
    [post] = slack.of("chat.postMessage")
    assert post["blocks"][0]["type"] == "plan" and post["blocks"][-1] == FEEDBACK


@pytest.mark.asyncio
async def test_a_reply_with_its_files_in_one_message_ends_with_the_blocks(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,2\n")
    slack = Slack()
    await _slack(slack, rich_blocks=True, media_in_one_message=True).send(
        "C1", "The table is attached.", metadata={**FINAL, "final_text_files": [str(path)]})
    [upload] = slack.of("files.upload")
    assert json.loads(upload["blocks"])[-1] == FEEDBACK


@pytest.mark.asyncio
async def test_a_reply_whose_upload_fails_posts_its_text_with_the_blocks(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,2\n")
    slack = Slack(failing={"files.upload"})
    await _slack(slack, rich_blocks=True, media_in_one_message=True).send(
        "C1", "The table is attached.", metadata={**FINAL, "final_text_files": [str(path)]})
    [post] = slack.of("chat.postMessage")[:1]
    assert post["blocks"][-1] == FEEDBACK


@pytest.mark.asyncio
async def test_a_sealed_stream_is_updated_once_to_carry_the_blocks():
    slack = Slack()
    adapter = _slack(slack)
    adapter._seal_stream = AsyncMock(return_value=True)
    result = await adapter._commit_stream(("T1", "C1", "100.1"), {"ts": "s1", "base": 0}, "Done.", FINAL)
    [update] = slack.of("chat.update")
    assert result.success and update["ts"] == "s1" and update["blocks"][-1] == FEEDBACK
    plain = Slack()
    quiet = _slack(plain)
    quiet._seal_stream = AsyncMock(return_value=True)
    await quiet._commit_stream(("T1", "C1", "100.1"), {"ts": "s1", "base": 0}, "Done.", METADATA)
    assert plain.of("chat.update") == []


@pytest.mark.asyncio
async def test_an_interim_edit_carries_none():
    slack = Slack()
    await _slack(slack, rich_blocks=True).edit_message("C1", "s1", "Working on it", metadata=FINAL)
    [update] = slack.of("chat.update")
    assert "blocks" not in update


@pytest.mark.asyncio
async def test_the_queued_lane_final_carries_the_blocks_of_its_own_session(provider, monkeypatch, tmp_path):
    from tests.gateway.test_queued_followup_final_delivery import _agent_returning, _run_with_refused_followup
    from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter

    class Switched(ProgressCaptureAdapter):
        def _final_reply_blocks_on(self):
            return True

    adapter, _ = await _run_with_refused_followup(monkeypatch, tmp_path, _agent_returning("answer 1"), Switched)
    first = adapter.sent[0]
    assert first["content"] == "answer 1" and first["metadata"][FINAL_REPLY_BLOCKS] == [FEEDBACK]
    assert provider.asked[0].session_id == "sess-refused-followup"
