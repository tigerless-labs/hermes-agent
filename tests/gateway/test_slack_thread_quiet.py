"""``platforms.slack.extra.thread_quiet_seconds``: unaddressed thread replies wait for the thread to go quiet.

A reply the bot may leave unanswered (``thread_reply_judgement`` says False) is not handed to the agent at
once, and shows nothing on Slack: once no turn of that thread is running and nothing new arrived for the
configured time, each person who spoke gets one turn, on their newest message, with their earlier waiting
messages left in the thread context. A reply that must be answered goes through at once and
takes its sender's waiting messages along; everyone else keeps waiting. Off (unset or zero), nothing waits.
A reply that writes one of ``extra.thread_quiet_names`` does not wait: its sender gets the same judging turn at
once, or as soon as the turn running in their own line ends.
Driven through the real ``_handle_slack_message``.
"""
import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from gateway.platforms.event import ProcessingOutcome
from plugins.platforms.slack.quiet_threads import _LINE_FREE_CHECK_SECONDS
from tests.gateway.test_slack_ignore_other_user_mentions import (  # noqa: F401 - fixtures
    BOT_USER_ID, CHANNEL_ID, OTHER_USER_ID, _redirect_cache, adapter,
)

QUIET = 0.2
THREAD = "1700000000.000010"
ALICE, BOB = "U_ALICE", "U_BOB"
ROOT = {"ts": THREAD, "user": ALICE, "text": f"<@{BOT_USER_ID}> pull last week's numbers"}
BOT_REPLY = {"ts": "1700000000.000020", "user": BOT_USER_ID, "bot_id": "B_SELF", "text": "Done."}
BOB_SPOKE = {"ts": "1700000000.000030", "user": BOB, "text": "I have the raw file"}


def _message(text, ts, *, user=ALICE, thread_ts=THREAD):
    return {"channel": CHANNEL_ID, "channel_type": "channel", "user": user, "text": text, "ts": ts,
            "thread_ts": thread_ts}


def _edit(message, new_text):
    return {"type": "message", "subtype": "message_changed", "channel": CHANNEL_ID, "channel_type": "channel",
            "event_ts": f"{message['ts']}9", "ts": f"{message['ts']}9",
            "message": dict(message, text=new_text, edited={"user": message["user"], "ts": f"{message['ts']}9"}),
            "previous_message": dict(message)}


@pytest.fixture
def armed(adapter):
    adapter.config.extra.update({
        "thread_reply_judgement": True, "thread_quiet_seconds": QUIET,
        "thread_sessions_per_user": True})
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


async def _quiet():
    await asyncio.sleep(QUIET * 4)


def _running(adapter, user):
    source = adapter.build_source(chat_id=CHANNEL_ID, chat_type="group", user_id=user, thread_id=THREAD)
    key = adapter._source_session_key(source)
    adapter._active_sessions[key] = asyncio.Event()
    return key


@pytest.mark.asyncio
async def test_off_hands_an_unaddressed_reply_over_at_once(armed):
    armed.config.extra.pop("thread_quiet_seconds")
    await armed._handle_slack_message(_message("ok send it over", "2.1"))
    assert [e.reply_expected for e in _handed(armed)] == [False]
    assert _reactions(armed, remove=False) == []


@pytest.mark.asyncio
async def test_a_waiting_reply_never_touches_a_reaction(armed):
    await armed._handle_slack_message(_message("one", "2.1"))
    await armed._handle_slack_message(_message("hm", "2.2", user=BOB))
    await armed._handle_slack_message(_message("two", "2.3"))
    assert _handed(armed) == []
    await _quiet()
    turns = _handed(armed)
    assert len(turns) == 2
    for turn in turns:
        await armed.on_processing_start(turn)
        await armed.on_processing_complete(turn, ProcessingOutcome.SUCCESS)
    armed._react.assert_not_awaited()


@pytest.mark.asyncio
async def test_once_quiet_each_person_gets_one_turn_on_their_newest_message(armed):
    for text, ts, user in [("one", "2.1", ALICE), ("hm", "2.2", BOB), ("two", "2.3", ALICE), ("ok", "2.4", BOB)]:
        await armed._handle_slack_message(_message(text, ts, user=user))
    await _quiet()
    turns = {e.source.user_id: e for e in _handed(armed)}
    assert len(_handed(armed)) == 2 and set(turns) == {ALICE, BOB}
    assert turns[ALICE].message_id == "2.3" and turns[BOB].message_id == "2.4"
    assert all(e.reply_expected is False for e in turns.values())


@pytest.mark.asyncio
async def test_every_new_reply_restarts_the_wait(armed):
    await armed._handle_slack_message(_message("one", "2.1"))
    await asyncio.sleep(QUIET * 0.6)
    await armed._handle_slack_message(_message("hm", "2.2", user=BOB))
    await asyncio.sleep(QUIET * 0.6)
    assert _handed(armed) == []
    await _quiet()
    assert len(_handed(armed)) == 2


@pytest.mark.asyncio
async def test_a_running_turn_in_the_thread_holds_the_release_until_it_ends(armed):
    key = _running(armed, BOB)
    await armed._handle_slack_message(_message("one", "2.1"))
    await _quiet()
    assert _handed(armed) == []
    finished = armed.build_source(chat_id=CHANNEL_ID, chat_type="group", user_id=BOB, thread_id=THREAD)
    del armed._active_sessions[key]
    from gateway.platforms.event import MessageEvent
    await armed.on_processing_complete(
        MessageEvent(text="x", source=finished, message_id="1.9"), ProcessingOutcome.SUCCESS)
    assert _handed(armed) == []
    await _quiet()
    assert [e.message_id for e in _handed(armed)] == ["2.1"]


@pytest.mark.asyncio
async def test_redteam_a_mention_while_waiting_goes_through_at_once_with_the_senders_waiting_ones(armed):
    await armed._handle_slack_message(_message("one", "2.1"))
    await armed._handle_slack_message(_message("hm", "2.2", user=BOB))
    await armed._handle_slack_message(_message(f"<@{BOT_USER_ID}> so what is it?", "2.3"))
    (turn,) = _handed(armed)
    assert turn.message_id == "2.3" and turn.reply_expected is True
    assert "one" not in turn.text and "hm" not in turn.text
    assert armed._quiet_unread_for("", "2.3") == {"2.1"}
    await _quiet()
    assert [(e.source.user_id, e.message_id) for e in _handed(armed)[1:]] == [(BOB, "2.2")]


@pytest.mark.asyncio
async def test_redteam_a_name_like_the_bot_without_a_real_mention_still_waits(armed):
    await armed._handle_slack_message(_message("@tiger what do you think?", "2.1"))
    assert _handed(armed) == []


@pytest.mark.asyncio
async def test_redteam_an_unreadable_thread_means_answer_at_once(armed):
    armed._thread_people.clear()
    armed._app.client.conversations_replies = AsyncMock(side_effect=RuntimeError("slack is down"))
    await armed._handle_slack_message(_message("status?", "2.1"))
    assert [e.reply_expected for e in _handed(armed)] == [True]


@pytest.mark.asyncio
async def test_redteam_a_redelivered_waiting_message_is_still_one_turn(armed):
    await armed._handle_slack_message(_message("one", "2.1"))
    await armed._handle_slack_message(_message("one", "2.1"))
    await _quiet()
    assert [e.message_id for e in _handed(armed)] == ["2.1"]


@pytest.mark.asyncio
async def test_editing_a_waiting_message_restarts_the_wait_and_carries_the_new_words(armed):
    waiting = _message("one", "2.1")
    await armed._handle_slack_message(waiting)
    await asyncio.sleep(QUIET * 0.6)
    await armed._handle_slack_message(_edit(waiting, "one, corrected"))
    await asyncio.sleep(QUIET * 0.6)
    assert _handed(armed) == []
    await _quiet()
    (turn,) = _handed(armed)
    assert turn.message_id == "2.1" and "corrected" in turn.text


@pytest.mark.asyncio
async def test_an_edit_that_adds_a_mention_goes_through_at_once(armed):
    waiting = _message("one", "2.1")
    await armed._handle_slack_message(waiting)
    await armed._handle_slack_message(_edit(waiting, f"<@{BOT_USER_ID}> one"))
    (turn,) = _handed(armed)
    assert turn.message_id == "2.1" and turn.reply_expected is True
    await _quiet()
    assert len(_handed(armed)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["edit", "quiet"])
async def test_redteam_slack_naming_a_message_again_while_it_is_let_through_is_still_one_turn(armed, how):
    text = f"<@{BOT_USER_ID}> one" if how == "edit" else "one"
    waiting = _message("one", "2.1")

    async def named_again(*_args, **_kwargs):
        armed._hydrate_thread_context = AsyncMock(return_value=(None, [], []))
        await armed._handle_slack_message(dict(waiting, type="app_mention", text=text))
        return None, [], []

    armed._hydrate_thread_context = AsyncMock(side_effect=named_again)
    await armed._handle_slack_message(waiting)
    if how == "edit":
        await armed._handle_slack_message(_edit(waiting, text))
    await _quiet()
    (turn,) = _handed(armed)
    assert turn.message_id == "2.1" and turn.reply_expected is (how == "edit")


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["mention", "edit"])
async def test_a_must_answer_among_waiting_replies_gets_the_usual_reactions_alone(armed, how):
    armed.config.extra["expected_reply_cues"] = True
    waiting = _message("one", "2.1")
    await armed._handle_slack_message(_message("hm", "2.0", user=BOB))
    await armed._handle_slack_message(waiting)
    if how == "mention":
        await armed._handle_slack_message(_message(f"<@{BOT_USER_ID}> so?", "2.2"))
    else:
        await armed._handle_slack_message(_edit(waiting, f"<@{BOT_USER_ID}> one"))
    (turn,) = _handed(armed)
    await armed.on_processing_start(turn)
    await asyncio.sleep(0)
    assert _reactions(armed, remove=False) == [(turn.message_id, "eyes")]
    await armed.on_processing_complete(turn, ProcessingOutcome.SUCCESS)
    assert _reactions(armed, remove=True) == [(turn.message_id, "eyes")]
    assert _reactions(armed, remove=False) == [(turn.message_id, "eyes"), (turn.message_id, "white_check_mark")]


@pytest.mark.asyncio
async def test_disconnect_drops_waiting_messages(armed):
    await armed._handle_slack_message(_message("one", "2.1"))
    await armed._drop_quiet_holds()
    await _quiet()
    assert _handed(armed) == []
    armed._react.assert_not_awaited()


def test_a_line_reads_past_its_owners_earlier_waiting_messages(adapter):
    from plugins.platforms.slack.adapter import _line_seen_through
    later = [f"1700000000.00005{n}" for n in range(4)]
    messages = [ROOT, *({"ts": ts, "user": user} for ts, user in zip(later, [BOB, ALICE, BOB, ALICE]))]
    assert _line_seen_through(messages, ALICE, later[3], THREAD) == later[1]
    assert _line_seen_through(messages, ALICE, later[3], THREAD, unread={later[1]}) == THREAD


@pytest.mark.asyncio
async def test_a_first_judging_turn_reads_what_was_said_while_it_waited(armed):
    armed._has_active_session_for_thread.return_value = False
    armed._fetch_thread_context.side_effect = type(armed)._fetch_thread_context.__get__(armed)
    armed._collect_thread_root_images = AsyncMock(return_value=([], []))
    asked = {"ts": "2.1", "user": ALICE, "text": f"<@{BOT_USER_ID}> shorten it"}
    waiting = {"ts": "2.2", "user": BOB, "text": "back from my call"}
    answered = {"ts": "2.3", "user": BOT_USER_ID, "bot_id": "B_SELF", "text": "Here is the short one."}
    replies = armed._app.client.conversations_replies
    replies.return_value = {"messages": [ROOT, BOT_REPLY, BOB_SPOKE, asked]}
    await armed._handle_slack_message(_message(asked["text"], asked["ts"]))
    await armed._handle_slack_message(_message(waiting["text"], waiting["ts"], user=BOB))
    replies.return_value = {"messages": [ROOT, BOT_REPLY, BOB_SPOKE, asked, waiting, answered]}
    await _quiet()
    turns = {e.source.user_id: e for e in _handed(armed)}
    assert answered["text"] not in turns[ALICE].channel_context
    assert answered["text"] in turns[BOB].channel_context


@pytest.mark.asyncio
async def test_a_judging_turn_is_marked_as_one_nobody_addressed(armed):
    await armed._handle_slack_message(_message("one", "2.1"))
    await _quiet()
    (turn,) = _handed(armed)
    assert turn.source.unaddressed is True and "unaddressed" not in turn.source.to_dict()


@pytest.mark.asyncio
async def test_redteam_a_mention_while_waiting_is_not_marked_unaddressed(armed):
    await armed._handle_slack_message(_message("one", "2.1"))
    await armed._handle_slack_message(_message(f"<@{BOT_USER_ID}> so?", "2.2"))
    await _quiet()
    (turn,) = _handed(armed)
    assert turn.reply_expected is True and turn.source.unaddressed is None


@pytest.mark.asyncio
async def test_off_marks_nothing(armed):
    armed.config.extra.pop("thread_quiet_seconds")
    await armed._handle_slack_message(_message("one", "2.1"))
    assert _handed(armed)[0].source.unaddressed is None


@pytest.fixture
def named(armed):
    armed.config.extra.update({"thread_quiet_names": ["Tiger"], "expected_reply_cues": True})
    return armed


async def _soon():
    await asyncio.sleep(QUIET * 0.3)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "tiger what do you think?", "thanks TIGER.", "问一下tiger吧", "Tiger你看一下", "@tiger 看一下", "she asked:tiger, right?",
    "is this Tiger's number?", "tiger - can you look?", "<@U_BOB> ask tiger about it"])
async def test_a_reply_that_writes_her_name_is_judged_at_once_and_may_stay_unanswered(named, text):
    await named._handle_slack_message(_message(text, "2.1"))
    await _soon()
    (turn,) = _handed(named)
    assert turn.message_id == "2.1" and turn.reply_expected is False and turn.source.unaddressed is True
    await named.on_processing_start(turn)
    await named.on_processing_complete(turn, ProcessingOutcome.SUCCESS)
    named._react.assert_not_awaited()
    await _quiet()
    assert len(_handed(named)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "tigers are cats", "gotiger.ai is up", "the tiger-test channel", "in <#C0TIGER|tiger>", "team/tiger is a path",
    "<https://example.com/tiger|tiger doc>", "write to <mailto:tiger@example.com|tiger@example.com>",
    "nice :tiger: there", "see tiger_bot", "tiger.example.com is down"])
async def test_redteam_her_name_inside_another_word_or_link_still_waits(named, text):
    await named._handle_slack_message(_message(text, "2.1"))
    await _soon()
    assert _handed(named) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [None, [], "", 7, [""], [None, 3], {"tiger": 1}])
async def test_redteam_without_usable_names_a_named_reply_waits(named, names):
    named.config.extra["thread_quiet_names"] = names
    await named._handle_slack_message(_message("tiger what do you think?", "2.1"))
    await _soon()
    assert _handed(named) == []
    await _quiet()
    assert len(_handed(named)) == 1


@pytest.mark.asyncio
async def test_a_named_reply_takes_its_senders_waiting_ones_along_and_others_keep_waiting(named):
    await named._handle_slack_message(_message("one", "2.1"))
    await named._handle_slack_message(_message("hm", "2.2", user=BOB))
    await named._handle_slack_message(_message("tiger, which one?", "2.3"))
    await _soon()
    (turn,) = _handed(named)
    assert turn.message_id == "2.3" and turn.source.user_id == ALICE
    assert named._quiet_unread_for("", "2.3") == {"2.1"}
    await _quiet()
    assert [(e.source.user_id, e.message_id) for e in _handed(named)[1:]] == [(BOB, "2.2")]


@pytest.mark.asyncio
async def test_a_named_reply_waits_only_for_the_turn_in_its_senders_own_line(named):
    key = _running(named, ALICE)
    await named._handle_slack_message(_message("one", "2.1"))
    await named._handle_slack_message(_message("tiger, both please", "2.2"))
    await named._handle_slack_message(_message("tiger, and a chart", "2.3"))
    await _quiet()
    assert _handed(named) == []
    del named._active_sessions[key]
    await asyncio.sleep(_LINE_FREE_CHECK_SECONDS * 1.5)
    (turn,) = _handed(named)
    assert turn.message_id == "2.3" and turn.source.unaddressed is True
    assert named._quiet_unread_for("", "2.3") == {"2.1", "2.2"}


@pytest.mark.asyncio
async def test_a_turn_in_another_persons_line_does_not_hold_a_named_reply(named):
    _running(named, BOB)
    await named._handle_slack_message(_message("tiger, which one?", "2.1"))
    await _soon()
    assert [e.message_id for e in _handed(named)] == ["2.1"]


@pytest.mark.asyncio
async def test_two_named_replies_in_a_row_never_enter_one_line_together(named):
    entered = asyncio.Event()

    async def slow(*_args, **_kwargs):
        entered.set()
        await asyncio.sleep(QUIET)
        return None, [], []

    with patch.object(named, "_hydrate_thread_context", new=AsyncMock(side_effect=slow)):
        await named._handle_slack_message(_message("tiger, one", "2.1"))
        await asyncio.wait_for(entered.wait(), 2)
        await named._handle_slack_message(_message("tiger, two", "2.2"))
        await _soon()
        assert _handed(named) == []
        await asyncio.sleep(QUIET * 5)
    assert [e.message_id for e in _handed(named)] == ["2.1", "2.2"]


@pytest.mark.asyncio
async def test_an_edit_that_writes_her_name_is_judged_at_once(named):
    waiting = _message("which one?", "2.1")
    await named._handle_slack_message(waiting)
    await named._handle_slack_message(_edit(waiting, "tiger, which one?"))
    await _soon()
    (turn,) = _handed(named)
    assert turn.message_id == "2.1" and turn.reply_expected is False and turn.source.unaddressed is True
    named._react.assert_not_awaited()


@pytest.mark.asyncio
async def test_redteam_a_mention_beside_her_name_must_be_answered(named):
    await named._handle_slack_message(_message(f"tiger <@{BOT_USER_ID}> so?", "2.1"))
    (turn,) = _handed(named)
    assert turn.reply_expected is True and turn.source.unaddressed is None


@pytest.mark.asyncio
async def test_redteam_her_name_alone_at_a_channels_top_level_wakes_nobody(named):
    await named._handle_slack_message(
        {"channel": CHANNEL_ID, "channel_type": "channel", "user": ALICE, "text": "tiger hello?", "ts": "3.1"})
    await _quiet()
    assert _handed(named) == []


@pytest.mark.asyncio
async def test_disconnect_drops_a_named_reply_waiting_for_its_line(named):
    key = _running(named, ALICE)
    await named._handle_slack_message(_message("tiger, both please", "2.1"))
    await named._drop_quiet_holds()
    del named._active_sessions[key]
    await _quiet()
    assert _handed(named) == [] and not named._quiet_soon
