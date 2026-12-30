"""``platforms.slack.extra.thread_judging_turns``: a thread reply nobody addressed to the bot is judged on arrival.

A reply the bot may leave unanswered (``thread_reply_judgement`` says False) gets a turn of its own in its
sender's line at once, marked ``SessionSource.unaddressed`` and with no reaction on it. While a turn runs in that
line it waits for it to end; what the sender said meanwhile is one turn, on their newest message, with the
earlier ones in its thread context. Other people's lines never hold it. An edit of such a message is judged
again; one that adds a mention is a message that must be answered. Off, nothing changes.
Driven through the real ``_handle_slack_message``.
"""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.platforms.event import MessageEvent, ProcessingOutcome
from plugins.platforms.slack.judging_turns import _LINE_FREE_CHECK_SECONDS
from tests.gateway.test_slack_ignore_other_user_mentions import (  # noqa: F401 - fixtures
    BOT_USER_ID, CHANNEL_ID, _redirect_cache, adapter,
)

THREAD = "1700000000.000010"
ALICE, BOB = "U_ALICE", "U_BOB"
ROOT = {"ts": THREAD, "user": ALICE, "text": f"<@{BOT_USER_ID}> pull last week's numbers"}
BOT_REPLY = {"ts": "1700000000.000020", "user": BOT_USER_ID, "bot_id": "B_SELF", "text": "Done."}
BOB_SPOKE = {"ts": "1700000000.000030", "user": BOB, "text": "I have the raw file"}
NOTE = "<@{author}> edited. Before: {before} After: {after}"


def _message(text, ts, *, user=ALICE, thread_ts=THREAD):
    return {"channel": CHANNEL_ID, "channel_type": "channel", "user": user, "text": text, "ts": ts,
            "thread_ts": thread_ts}


def _edit(message, new_text, stamp="9"):
    return {"type": "message", "subtype": "message_changed", "channel": CHANNEL_ID, "channel_type": "channel",
            "event_ts": f"{message['ts']}{stamp}", "ts": f"{message['ts']}{stamp}",
            "message": dict(message, text=new_text, edited={"user": message["user"], "ts": f"{message['ts']}{stamp}"}),
            "previous_message": dict(message)}


@pytest.fixture
def armed(adapter):
    adapter.config.extra.update({
        "thread_reply_judgement": True, "thread_judging_turns": True, "expected_reply_cues": True,
        "group_chat_flag": True, "thread_sessions_per_user": True})
    adapter._bot_display_name = "tiger"
    adapter._mentioned_threads.add(THREAD)
    adapter._app.client.conversations_replies = AsyncMock(
        return_value={"messages": [ROOT, BOT_REPLY, BOB_SPOKE]})
    adapter._react = AsyncMock(return_value=True)
    names = {ALICE: "alice", BOB: "bob"}
    patches = [
        patch.object(adapter, "_resolve_user_name",
                     new=AsyncMock(side_effect=lambda uid, **_kw: names.get(uid, "someone"))),
        patch.object(adapter, "_resolve_user_is_bot", new=AsyncMock(return_value=False)),
        patch.object(adapter, "_fetch_thread_context", new=AsyncMock(return_value=None)),
        patch.object(adapter, "_fetch_thread_parent_text", new=AsyncMock(return_value="")),
        patch.object(adapter, "_has_active_session_for_thread", return_value=True)]
    for each in patches:
        each.start()
    yield adapter
    for each in patches:
        each.stop()


def _handed(adapter):
    return [call.args[0] for call in adapter.handle_message.await_args_list]


def _reactions(adapter, *, remove):
    return [(call.args[1], call.args[2]) for call in adapter._react.await_args_list
            if call.kwargs.get("remove", call.args[4] if len(call.args) > 4 else None) is remove]


async def _settled():
    await asyncio.sleep(0.05)


async def _line_freed():
    await asyncio.sleep(_LINE_FREE_CHECK_SECONDS * 1.5)


def _line(adapter, user):
    return adapter._source_session_key(
        adapter.build_source(chat_id=CHANNEL_ID, chat_type="group", user_id=user, thread_id=THREAD))


def _running(adapter, user):
    key = _line(adapter, user)
    adapter._active_sessions[key] = asyncio.Event()
    return key


def _is_judging(turn):
    return turn.reply_expected is False and turn.source.unaddressed is True and turn.source.group_chat is True


@pytest.mark.asyncio
async def test_off_hands_an_unaddressed_reply_over_and_marks_nothing(armed):
    armed.config.extra.pop("thread_judging_turns")
    _running(armed, ALICE)
    await armed._handle_slack_message(_message("ok send it over", "2.1"))
    (turn,) = _handed(armed)
    assert turn.reply_expected is False and turn.source.unaddressed is None


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["ok send it over", "what is the total?", "tiger what do you think?",
                                  "@tiger what do you think?", "<@U_BOB> ask tiger about it"])
async def test_an_unaddressed_reply_is_judged_on_arrival_without_a_reaction(armed, text):
    await armed._handle_slack_message(_message(text, "2.1"))
    await _settled()
    (turn,) = _handed(armed)
    assert turn.message_id == "2.1" and _is_judging(turn)
    await armed.on_processing_start(turn)
    await armed.on_processing_complete(turn, ProcessingOutcome.SUCCESS)
    armed._react.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_mark_is_per_turn_and_never_serialised(armed):
    await armed._handle_slack_message(_message("one", "2.1"))
    await _settled()
    assert "unaddressed" not in _handed(armed)[0].source.to_dict()


@pytest.mark.asyncio
async def test_each_person_is_judged_in_their_own_line(armed):
    for text, ts, user in [("one", "2.1", ALICE), ("hm", "2.2", BOB)]:
        await armed._handle_slack_message(_message(text, ts, user=user))
    await _settled()
    turns = _handed(armed)
    assert [(e.source.user_id, e.message_id) for e in turns] == [(ALICE, "2.1"), (BOB, "2.2")]
    assert all(_is_judging(turn) for turn in turns)


@pytest.mark.asyncio
async def test_a_turn_in_another_persons_line_holds_nothing(armed):
    _running(armed, BOB)
    await armed._handle_slack_message(_message("one", "2.1"))
    await _settled()
    assert [e.message_id for e in _handed(armed)] == ["2.1"]


@pytest.mark.asyncio
async def test_while_their_own_line_runs_a_persons_replies_become_one_turn_after_it(armed):
    key = _running(armed, ALICE)
    for text, ts in [("one", "2.1"), ("two", "2.2"), ("three", "2.3")]:
        await armed._handle_slack_message(_message(text, ts))
    await _line_freed()
    assert _handed(armed) == []
    del armed._active_sessions[key]
    await _line_freed()
    (turn,) = _handed(armed)
    assert turn.message_id == "2.3" and _is_judging(turn)
    assert armed._judging_unread_for("", "2.3") == {"2.1", "2.2"}
    armed._react.assert_not_awaited()


@pytest.mark.asyncio
async def test_two_replies_in_a_row_never_enter_one_line_together(armed):
    entered = asyncio.Event()

    async def slow(*_args, **_kwargs):
        entered.set()
        await asyncio.sleep(0.2)
        return None, [], []

    with patch.object(armed, "_hydrate_thread_context", new=AsyncMock(side_effect=slow)):
        await armed._handle_slack_message(_message("one", "2.1"))
        await asyncio.wait_for(entered.wait(), 2)
        await armed._handle_slack_message(_message("two", "2.2"))
        await _settled()
        assert _handed(armed) == []
        await asyncio.sleep(_LINE_FREE_CHECK_SECONDS * 2 + 0.4)
    assert [e.message_id for e in _handed(armed)] == ["2.1", "2.2"]


@pytest.mark.asyncio
async def test_redteam_a_mention_into_the_running_line_leaves_the_waiting_ones_to_be_judged(armed):
    key = _running(armed, ALICE)
    await armed._handle_slack_message(_message("one", "2.1"))
    await armed._handle_slack_message(_message(f"<@{BOT_USER_ID}> so what is it?", "2.2"))
    (mention,) = _handed(armed)
    assert mention.message_id == "2.2" and mention.reply_expected is True and mention.source.unaddressed is None
    del armed._active_sessions[key]
    await _line_freed()
    (_, judged) = _handed(armed)
    assert judged.message_id == "2.1" and _is_judging(judged)


@pytest.mark.asyncio
async def test_a_mention_on_a_free_line_takes_the_senders_waiting_ones_into_its_context(armed):
    key = _running(armed, ALICE)
    await armed._handle_slack_message(_message("one", "2.1"))
    del armed._active_sessions[key]
    await armed._handle_slack_message(_message(f"<@{BOT_USER_ID}> so what is it?", "2.2"))
    await _line_freed()
    (turn,) = _handed(armed)
    assert turn.message_id == "2.2" and armed._judging_unread_for("", "2.2") == {"2.1"}


@pytest.fixture
def judging(armed):
    """Turns that run: a handed message occupies its line until ``ends`` ends its turn."""
    agents = {}

    async def runs(event):
        line = armed._source_session_key(event.source)
        agents.setdefault(line, SimpleNamespace(_api_call_count=1, _current_tool=None))
        armed._active_sessions.setdefault(line, asyncio.Event())

    async def ends(event):
        line = armed._source_session_key(event.source)
        await armed.on_processing_complete(event, ProcessingOutcome.SUCCESS)
        agents.pop(line, None)
        armed._active_sessions.pop(line, None)

    armed.handle_message.side_effect = runs
    armed.gateway_runner = SimpleNamespace(
        _session_db=None, _running_agents=agents, _session_key_for_source=armed._source_session_key,
        _profile_name_for_source=lambda *_a, **_k: None)
    armed.agents, armed.ends = agents, ends
    return armed


@pytest.mark.asyncio
async def test_a_mention_during_the_senders_judging_turn_gets_its_own_turn_after_it(judging):
    await judging._handle_slack_message(_message("I never know when to send it", "2.1"))
    await _settled()
    await judging._handle_slack_message(_message("same day or next?", "2.2"))
    arriving = asyncio.create_task(
        judging._handle_slack_message(_message(f"<@{BOT_USER_ID}> what do you think?", "2.3")))
    await _line_freed()
    (judged,) = _handed(judging)
    await judging.ends(judged)
    await asyncio.wait_for(arriving, 2)
    await _line_freed()
    (_, mention) = _handed(judging)
    assert _is_judging(judged) and judging._judging_unread_for("", "2.3") == {"2.2"}
    assert mention.message_id == "2.3" and mention.reply_expected is True and mention.source.unaddressed is None
    await judging.on_processing_start(mention)
    assert _reactions(judging, remove=False) == [("2.3", "eyes")]


@pytest.mark.asyncio
async def test_a_mention_sent_while_the_judging_turn_is_entering_waits_for_it(judging):
    inside = asyncio.Event()

    async def slow(*_args, **_kwargs):
        inside.set()
        await asyncio.sleep(0.2)
        return None, [], []

    with patch.object(judging, "_hydrate_thread_context", new=AsyncMock(side_effect=slow)):
        await judging._handle_slack_message(_message("one", "2.1"))
        await asyncio.wait_for(inside.wait(), 2)
        arriving = asyncio.create_task(judging._handle_slack_message(_message(f"<@{BOT_USER_ID}> two", "2.2")))
        await _line_freed()
        (judged,) = _handed(judging)
        await judging.ends(judged)
        await asyncio.wait_for(arriving, 2)
    assert [(e.message_id, e.reply_expected) for e in _handed(judging)] == [("2.1", False), ("2.2", True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", ["a tool runs", "a tool ran", "a question is open"])
async def test_a_mention_reaches_a_judging_turn_at_work(judging, busy):
    await judging._handle_slack_message(_message("pull the numbers", "2.1"))
    await _settled()
    agent = judging.agents[_line(judging, ALICE)]
    if busy == "a tool runs":
        agent._current_tool = "terminal"
    if busy == "a tool ran":
        agent._api_call_count = 2
    with patch("tools.clarify_gateway.get_pending_for_session",
               return_value=object() if busy == "a question is open" else None):
        await asyncio.wait_for(judging._handle_slack_message(_message(f"<@{BOT_USER_ID}> March too", "2.2")), 2)
    assert [e.message_id for e in _handed(judging)] == ["2.1", "2.2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["/stop", f"<@{BOT_USER_ID}> /stop", f"<@{BOT_USER_ID}> !stop"])
async def test_redteam_a_command_reaches_the_judging_turn_it_is_for(judging, text):
    await judging._handle_slack_message(_message("one", "2.1"))
    await _settled()
    await asyncio.wait_for(judging._handle_slack_message(_message(text, "2.2")), 2)
    assert _handed(judging)[-1].message_id == "2.2"


@pytest.mark.asyncio
async def test_redteam_a_mention_waits_for_neither_another_persons_judging_turn_nor_an_addressed_one(judging):
    await judging._handle_slack_message(_message("one", "2.1"))
    await _settled()
    for text, ts in [("two", "2.2"), ("three", "2.3")]:
        await asyncio.wait_for(
            judging._handle_slack_message(_message(f"<@{BOT_USER_ID}> {text}", ts, user=BOB)), 2)
    assert [e.message_id for e in _handed(judging)] == ["2.1", "2.2", "2.3"]


@pytest.mark.asyncio
async def test_redteam_a_mention_that_fails_on_its_way_in_can_be_delivered_again(judging):
    mention = _message(f"<@{BOT_USER_ID}> one", "2.1")
    with patch.object(judging, "_hydrate_thread_context", new=AsyncMock(side_effect=RuntimeError("slack is down"))):
        with pytest.raises(RuntimeError):
            await judging._handle_slack_message(mention)
    assert "2.1" not in judging._processed_message_ts and not judging._judging_entering


@pytest.mark.asyncio
async def test_a_reply_right_after_a_mention_waits_for_its_turn(judging):
    inside = asyncio.Event()

    async def slow(*_args, **_kwargs):
        inside.set()
        await asyncio.sleep(0.2)
        return None, [], []

    with patch.object(judging, "_hydrate_thread_context", new=AsyncMock(side_effect=slow)):
        mention = asyncio.create_task(judging._handle_slack_message(_message(f"<@{BOT_USER_ID}> one", "2.1")))
        await asyncio.wait_for(inside.wait(), 2)
        await judging._handle_slack_message(_message("two", "2.2"))
        await mention
        await _line_freed()
    assert [e.message_id for e in _handed(judging)] == ["2.1"]


@pytest.mark.asyncio
async def test_redteam_an_answer_to_the_question_a_turn_waits_on_goes_to_that_turn(armed):
    key = _running(armed, ALICE)
    asked = SimpleNamespace(clarify_id="c1")
    with patch("tools.clarify_gateway.get_pending_for_session",
               side_effect=lambda line, **_kw: asked if line == key else None):
        await armed._handle_slack_message(_message("the second one", "2.1"))
        (answer,) = _handed(armed)
        assert answer.message_id == "2.1" and _is_judging(answer)
        _running(armed, BOB)
        await armed._handle_slack_message(_message("not mine to answer", "2.2", user=BOB))
        await _settled()
        assert len(_handed(armed)) == 1


@pytest.mark.asyncio
async def test_redteam_an_unreadable_thread_means_it_must_be_answered(armed):
    armed._thread_people.clear()
    armed._app.client.conversations_replies = AsyncMock(side_effect=RuntimeError("slack is down"))
    await armed._handle_slack_message(_message("status?", "2.1"))
    (turn,) = _handed(armed)
    assert turn.reply_expected is True and turn.source.unaddressed is None


@pytest.mark.asyncio
async def test_a_thread_of_two_must_be_answered(armed):
    armed._app.client.conversations_replies = AsyncMock(return_value={"messages": [ROOT, BOT_REPLY]})
    await armed._handle_slack_message(_message("and the week before?", "2.1"))
    (turn,) = _handed(armed)
    assert turn.reply_expected is True and turn.source.unaddressed is None


@pytest.mark.asyncio
async def test_redteam_a_redelivered_reply_is_still_one_turn(armed):
    for _ in range(2):
        await armed._handle_slack_message(_message("one", "2.1"))
    await _line_freed()
    assert [e.message_id for e in _handed(armed)] == ["2.1"]


@pytest.mark.asyncio
async def test_redteam_her_name_alone_at_a_channels_top_level_wakes_nobody(armed):
    await armed._handle_slack_message(
        {"channel": CHANNEL_ID, "channel_type": "channel", "user": ALICE, "text": "tiger hello?", "ts": "3.1"})
    await _settled()
    assert _handed(armed) == []


@pytest.mark.asyncio
async def test_a_mention_gets_the_usual_reactions(armed):
    await armed._handle_slack_message(_message(f"tiger <@{BOT_USER_ID}> so?", "2.1"))
    (turn,) = _handed(armed)
    assert turn.reply_expected is True and turn.source.unaddressed is None
    await armed.on_processing_start(turn)
    await armed.on_processing_complete(turn, ProcessingOutcome.SUCCESS)
    assert _reactions(armed, remove=False) == [("2.1", "eyes"), ("2.1", "white_check_mark")]


@pytest.mark.asyncio
async def test_disconnect_drops_waiting_replies(armed):
    key = _running(armed, ALICE)
    await armed._handle_slack_message(_message("one", "2.1"))
    await armed._drop_judging_waits()
    del armed._active_sessions[key]
    await _line_freed()
    assert _handed(armed) == [] and not armed._judging_waits and not armed._judging_tasks


@pytest.mark.asyncio
async def test_a_first_judging_turn_reads_what_was_said_while_it_waited(armed):
    armed._has_active_session_for_thread.return_value = False
    armed._fetch_thread_context.side_effect = type(armed)._fetch_thread_context.__get__(armed)
    armed._collect_thread_root_images = AsyncMock(return_value=([], []))
    asked = {"ts": "2.1", "user": ALICE, "text": f"<@{BOT_USER_ID}> shorten it"}
    said = {"ts": "2.2", "user": BOB, "text": "back from my call"}
    answered = {"ts": "2.3", "user": BOT_USER_ID, "bot_id": "B_SELF", "text": "Here is the short one."}
    replies = armed._app.client.conversations_replies
    replies.return_value = {"messages": [ROOT, BOT_REPLY, BOB_SPOKE, asked]}
    await armed._handle_slack_message(_message(asked["text"], asked["ts"]))
    replies.return_value = {"messages": [ROOT, BOT_REPLY, BOB_SPOKE, asked, answered, said]}
    await armed._handle_slack_message(_message(said["text"], said["ts"], user=BOB))
    await _settled()
    turns = {e.source.user_id: e for e in _handed(armed)}
    assert answered["text"] not in turns[ALICE].channel_context
    assert answered["text"] in turns[BOB].channel_context


def test_a_line_reads_past_its_owners_waiting_messages(adapter):
    from plugins.platforms.slack.adapter import _line_seen_through
    later = [f"1700000000.00005{n}" for n in range(4)]
    messages = [ROOT, *({"ts": ts, "user": user} for ts, user in zip(later, [BOB, ALICE, BOB, ALICE]))]
    assert _line_seen_through(messages, ALICE, later[3], THREAD) == later[1]
    assert _line_seen_through(messages, ALICE, later[3], THREAD, unread={later[1]}) == THREAD


@pytest.mark.asyncio
async def test_redteam_a_waiting_message_reaches_the_judging_turn_though_the_line_read_on(armed):
    first, second = "1700000000.000041", "1700000000.000042"
    said = [{"ts": first, "user": ALICE, "text": "also add March"},
            {"ts": second, "user": ALICE, "text": "and a chart"}]
    armed._note_judging_unread(armed._workspace_message_marker("", second), [first])
    content, _ = await armed._format_thread_context(
        [ROOT, BOT_REPLY, *said], thread_ts=THREAD, current_ts=second, team_id="", channel_id=CHANNEL_ID,
        after_ts="1700000000.000043", without_own=True, line_owner=ALICE)
    assert "also add March" in content and "pull last week" not in content


@pytest.mark.asyncio
async def test_editing_a_waiting_reply_carries_the_new_words(armed):
    key = _running(armed, ALICE)
    waiting = _message("one", "2.1")
    await armed._handle_slack_message(waiting)
    await armed._handle_slack_message(_edit(waiting, "one, corrected"))
    assert _handed(armed) == []
    del armed._active_sessions[key]
    await _line_freed()
    (turn,) = _handed(armed)
    assert turn.message_id == "2.1" and "corrected" in turn.text and _is_judging(turn)


@pytest.mark.asyncio
async def test_a_mention_added_to_a_waiting_reply_goes_through_at_once_alone(armed):
    key = _running(armed, ALICE)
    waiting = _message("two", "2.2")
    await armed._handle_slack_message(_message("one", "2.1"))
    await armed._handle_slack_message(waiting)
    await armed._handle_slack_message(_edit(waiting, f"<@{BOT_USER_ID}> two"))
    (mention,) = _handed(armed)
    assert mention.message_id == "2.2" and mention.reply_expected is True and mention.source.unaddressed is None
    del armed._active_sessions[key]
    await _line_freed()
    assert [e.message_id for e in _handed(armed)] == ["2.2", "2.1"]


class _Store:
    def __init__(self):
        self.values = {}

    def get_meta(self, key):
        return self.values.get(key)

    def set_meta(self, key, value):
        self.values[key] = value


@pytest.fixture
def editable(armed):
    """Edits of handed messages as the bundle has them: withdrawn and answered again."""
    armed.config.extra.update({
        "changed_messages_edits_only": True, "edited_message_note": NOTE, "edited_message_reanswer": True,
        "edited_message_withdrawn_note": "Your earlier answer was withdrawn.", "edited_message_stop_wait_seconds": 1})

    async def interrupted(session_key, _source, **_kwargs):
        armed._active_sessions.pop(session_key, None)

    armed.gateway_runner = SimpleNamespace(
        _session_db=_Store(), _running_agents={}, _session_key_for_source=armed._source_session_key,
        _profile_name_for_source=lambda *_a, **_k: None, _interrupt_and_clear_session=AsyncMock(side_effect=interrupted))
    armed._app.client.chat_delete = AsyncMock(return_value={"ok": True})
    return armed


def _now(offset=0):
    return f"{time.time() + offset:.6f}"


def _notes(adapter):
    return [value for key, value in adapter.gateway_runner._session_db.values.items()
            if key.startswith("line_notes:") and value]


async def _judged(adapter, text, ts):
    message = _message(text, ts)
    await adapter._handle_slack_message(message)
    await _settled()
    return message


@pytest.mark.asyncio
@pytest.mark.parametrize("still_judging", [True, False])
async def test_redteam_an_edit_of_an_unaddressed_reply_is_judged_again_not_owed_an_answer(editable, still_judging):
    said = await _judged(editable, "lunch at 12?", _now(-3))
    if still_judging:
        _running(editable, ALICE)
    await editable._handle_slack_message(_edit(said, "lunch at 12:30?"))
    await _line_freed()
    first, again = _handed(editable)
    assert again.message_id == first.message_id and "12:30" in again.text and _is_judging(again)
    assert editable.gateway_runner._interrupt_and_clear_session.await_count == int(still_judging)
    assert len(_notes(editable)) == 1 and "lunch at 12?" in _notes(editable)[0]
    assert _reactions(editable, remove=False) == []


@pytest.mark.asyncio
async def test_a_withdrawn_answer_to_an_unaddressed_reply_is_told_to_the_turn_that_judges_again(editable):
    said = await _judged(editable, "what is the totl?", _now(-9))
    answer = {"ts": _now(-5), "user": BOT_USER_ID, "bot_id": "B_SELF", "text": "42", "thread_ts": THREAD}
    editable._remember_sent("", answer["ts"], THREAD, answer=True)
    editable._app.client.conversations_replies.return_value = {"messages": [ROOT, BOB_SPOKE, said, answer]}
    await editable._handle_slack_message(_edit(said, "what is the total?"))
    await _line_freed()
    assert editable._app.client.chat_delete.await_args.kwargs["ts"] == answer["ts"]
    assert "withdrawn" in _notes(editable)[0] and _is_judging(_handed(editable)[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("others_spoke", [True, False])
@pytest.mark.parametrize("still_judging", [True, False])
async def test_a_mention_added_after_the_judgement_is_answered_once_as_a_new_mention(
        editable, others_spoke, still_judging):
    said = await _judged(editable, "what is the total?", _now(-3))
    if still_judging:
        _running(editable, ALICE)
    if others_spoke:
        editable._app.client.conversations_replies.return_value = {
            "messages": [ROOT, said, {"ts": _now(-1), "user": BOB, "text": "hm", "thread_ts": THREAD}]}
    text = f"<@{BOT_USER_ID}> what is the total?"
    await editable._handle_slack_message(_edit(said, text))
    await editable._handle_slack_message(dict(said, type="app_mention", text=text))
    await _line_freed()
    (_, again) = _handed(editable)
    assert again.message_id == said["ts"] and again.reply_expected is True and again.source.unaddressed is None
    assert editable._line_busy(_line(editable, ALICE)) is False
    await editable.on_processing_start(again)
    await editable.on_processing_complete(again, ProcessingOutcome.SUCCESS)
    assert _reactions(editable, remove=False) == [(said["ts"], "eyes"), (said["ts"], "white_check_mark")]


@pytest.mark.asyncio
async def test_a_mention_added_to_an_earlier_reply_is_answered(editable):
    said = await _judged(editable, "what is the total?", _now(-9))
    await _judged(editable, "or roughly", _now(-6))
    await editable._handle_slack_message(_edit(said, f"<@{BOT_USER_ID}> what is the total?"))
    await _settled()
    assert [(e.message_id, e.reply_expected) for e in _handed(editable)[2:]] == [(said["ts"], True)]


@pytest.mark.asyncio
async def test_an_edit_of_an_unaddressed_reply_others_spoke_after_waits_for_the_next_turn(editable):
    said = await _judged(editable, "lunch at 12?", _now(-3))
    editable._app.client.conversations_replies.return_value = {
        "messages": [ROOT, said, {"ts": _now(-1), "user": BOB, "text": "sure", "thread_ts": THREAD}]}
    await editable._handle_slack_message(_edit(said, "lunch at 12:30?"))
    await _line_freed()
    assert len(_handed(editable)) == 1 and len(_notes(editable)) == 1


@pytest.mark.asyncio
async def test_an_edit_of_a_message_that_mentioned_her_is_still_owed_an_answer(editable):
    asked = _message(f"<@{BOT_USER_ID}> what is the totl?", _now(-3))
    await editable._handle_slack_message(asked)
    await editable._handle_slack_message(_edit(asked, f"<@{BOT_USER_ID}> what is the total?"))
    (_, again) = _handed(editable)
    assert again.reply_expected is True and again.source.unaddressed is None and "Before:" in again.text


@pytest.mark.asyncio
async def test_redteam_an_edit_while_the_reply_is_let_through_is_one_turn_at_a_time(editable):
    said = _message("lunch at 12?", _now(-1))
    inside = asyncio.Event()

    async def slow(*_args, **_kwargs):
        inside.set()
        await asyncio.sleep(0.2)
        return None, [], []

    async def runs(_event):
        editable._active_sessions[_line(editable, ALICE)] = asyncio.Event()

    editable.handle_message.side_effect = runs
    with patch.object(editable, "_hydrate_thread_context", new=AsyncMock(side_effect=slow)):
        await editable._handle_slack_message(said)
        await asyncio.wait_for(inside.wait(), 2)
        await editable._handle_slack_message(_edit(said, "lunch at 12:30?"))
        await _line_freed()
        await _settled()
    (_, again) = _handed(editable)
    editable.gateway_runner._interrupt_and_clear_session.assert_awaited_once()
    assert "12:30" in again.text and _is_judging(again)
