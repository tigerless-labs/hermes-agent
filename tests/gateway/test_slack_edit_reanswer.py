"""An edit of the author's latest message withdraws that turn and answers again
(``platforms.slack.extra.edited_message_reanswer``).

With the switch on, an edit of the author's latest message in a line (within
``edited_message_steer_seconds``), when the thread after it holds only the agent's posts for that line,
stops the turn still answering it, deletes those posts and the result reaction, and answers the edited
text as a new turn of the author's carrying the edited note; the note gains
``edited_message_withdrawn_note`` when an answer was among the deleted posts. Anyone else's post after
the message keeps the earlier behaviour: the note waits for the line's next turn.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter

DM, CHANNEL, USER, OTHER, BOT, TEAM = "D0RYANDM001", "C0TEAM00001", "U0RYAN", "U0OTHER", "U_BOT", "T0TEAM"
NOTE = "<@{author}> edited a message. Before: {before} After: {after}"
WITHDRAWN = "Your earlier answer was withdrawn; answer in full."
EXTRA = {"changed_messages_edits_only": True, "edited_message_note": NOTE, "edited_message_steer_seconds": 3600,
         "thread_lines": True, "thread_sessions_per_user": True, "edited_message_reanswer": True,
         "edited_message_withdrawn_note": WITHDRAWN, "edited_message_stop_wait_seconds": 1}
ROOT = "1792773795.000100"


class MetaStore:
    def __init__(self):
        self.values = {}

    def get_meta(self, key):
        return self.values.get(key)

    def set_meta(self, key, value):
        self.values[key] = value


class Runner:
    def __init__(self):
        self._session_db = MetaStore()
        self._running_agents = {}
        self.order = []
        self._interrupt_and_clear_session = AsyncMock(side_effect=self._interrupted)
        self.adapter = None
        self.turn_ends_on_interrupt = True

    async def _interrupted(self, session_key, source, **_kwargs):
        self.order.append("interrupt")
        self._running_agents.pop(session_key, None)
        if self.turn_ends_on_interrupt:
            self.adapter._active_sessions.pop(session_key, None)

    @staticmethod
    def _profile_name_for_source(*_args, **_kwargs):
        return None

    @staticmethod
    def _session_key_for_source(source):
        return ":".join(str(part) for part in (source.chat_type, source.chat_id, source.thread_id, source.user_id))


class LineRecord:
    @staticmethod
    def owner(msg):
        return ((msg.get("metadata") or {}).get("event_payload") or {}).get("owner")

    @staticmethod
    def metadata(owner):
        return {"event_type": "line", "event_payload": {"owner": owner}}


@pytest.fixture(autouse=True)
def clock_near_the_messages(monkeypatch):
    monkeypatch.setattr("plugins.platforms.slack.adapter.time.time", lambda: 1792774100.0)
    monkeypatch.setattr(SlackAdapter, "_slack_line_record", staticmethod(lambda: LineRecord()))


def make_adapter(thread_after=(), **extra) -> SlackAdapter:
    a = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-test", extra={**EXTRA, **extra}))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._app.client.users_info = AsyncMock(return_value={
        "user": {"is_bot": False, "profile": {"display_name": "Ryan"}, "real_name": "Ryan"}})
    a.thread = list(thread_after)
    a._app.client.conversations_replies = AsyncMock(side_effect=lambda **kw: {"ok": True, "messages": [
        m for m in a.thread if m.get("thread_ts", m["ts"]) == kw["ts"] or m["ts"] == kw["ts"]]})
    a._app.client.chat_delete = AsyncMock(return_value={"ok": True})
    a._app.client.reactions_remove = AsyncMock(return_value={"ok": True})
    a._bot_user_id = BOT
    a._running = True
    runner = Runner()
    runner.adapter = a
    a.gateway_runner = runner
    a.handle_message = AsyncMock(side_effect=lambda event: runner.order.append(("handled", event.text)))
    return a


def message(ts, text, *, user=USER, channel=DM, thread=ROOT, **fields):
    found = {"type": "message", "user": user, "channel": channel, "channel_type": "im" if channel == DM else "channel",
             "ts": ts, "text": text, "client_msg_id": f"c-{ts}", "team": TEAM, **fields}
    if thread:
        found["thread_ts"] = thread
    return found


def lara_post(ts, *, channel=DM, owner=None, thread=ROOT):
    post = {"type": "message", "user": BOT, "bot_id": "B_LARA", "channel": channel, "ts": ts, "thread_ts": thread,
            "text": "working"}
    if owner:
        post["metadata"] = LineRecord.metadata(owner)
    return post


def edit(original, new_text, *, edited_at="1792776500.000000", event_ts="1792776500.000100"):
    current = {**original, "text": new_text, "edited": {"user": original["user"], "ts": edited_at}}
    return {"type": "message", "subtype": "message_changed", "channel": original["channel"],
            "channel_type": original["channel_type"], "ts": event_ts, "event_ts": event_ts, "team": TEAM,
            "message": current, "previous_message": original}


def arrive(adapter, event):
    asyncio.run(adapter._handle_slack_message(event))


def handed(adapter):
    return [call.args[0] for call in adapter.handle_message.await_args_list]


def deleted(adapter):
    return [call.kwargs["ts"] for call in adapter._app.client.chat_delete.await_args_list]


def removed_reactions(adapter):
    return {(call.kwargs["timestamp"], call.kwargs["name"]) for call in adapter._app.client.reactions_remove.await_args_list}


def kept_notes(adapter):
    return {key: json.loads(value) for key, value in adapter.gateway_runner._session_db.values.items() if value}


def session_key(adapter, original):
    [first] = handed(adapter)[:1]
    return adapter.gateway_runner._session_key_for_source(first.source)


def test_an_answered_message_edited_has_its_posts_deleted_and_is_answered_again():
    first = message(ROOT, "book a room for Tuesday")
    card, answer = lara_post("1792773800.000100"), lara_post("1792773810.000100")
    adapter = make_adapter([first, card, answer])
    arrive(adapter, first)
    adapter._remember_sent(TEAM, answer["ts"], ROOT, answer=True)
    arrive(adapter, edit(first, "book a room for Wednesday"))
    assert sorted(deleted(adapter)) == sorted([card["ts"], answer["ts"]])
    assert {(ROOT, "white_check_mark"), (ROOT, "x")} <= removed_reactions(adapter)
    original, again = handed(adapter)
    assert again.message_id == ROOT and again.source.user_id == USER
    assert again.source.thread_id == original.source.thread_id
    assert "book a room for Tuesday" in again.text and "book a room for Wednesday" in again.text
    assert WITHDRAWN in again.text
    adapter.gateway_runner._interrupt_and_clear_session.assert_not_awaited()
    assert kept_notes(adapter) == {}


def test_a_turn_still_running_is_stopped_before_its_posts_go_and_the_new_turn_starts():
    first = message(ROOT, "summarise the deck")
    card, interim = lara_post("1792773800.000100"), lara_post("1792773805.000100")
    adapter = make_adapter([first, card, interim])
    arrive(adapter, first)
    key = session_key(adapter, first)
    adapter.gateway_runner._running_agents[key] = object()
    adapter._active_sessions[key] = asyncio.Event()
    arrive(adapter, edit(first, "summarise the memo"))
    from gateway.run import _INTERRUPT_REASON_STOP
    call = adapter.gateway_runner._interrupt_and_clear_session.await_args
    assert call.args[0] == key and call.kwargs["interrupt_reason"] == _INTERRUPT_REASON_STOP
    order = adapter.gateway_runner.order
    assert order.index("interrupt") < next(i for i, step in enumerate(order) if isinstance(step, tuple)
                                           and "summarise the memo" in step[1])
    assert sorted(deleted(adapter)) == sorted([card["ts"], interim["ts"]])
    assert WITHDRAWN not in handed(adapter)[-1].text


def test_a_post_that_lands_while_the_turn_ends_is_deleted_too():
    first = message(ROOT, "summarise the deck")
    card = lara_post("1792773800.000100")
    adapter = make_adapter([first, card])
    arrive(adapter, first)
    key = session_key(adapter, first)
    adapter.gateway_runner._running_agents[key] = object()
    adapter._active_sessions[key] = asyncio.Event()
    late = lara_post("1792773820.000100")

    async def answer_lands(session_key, source, **_kwargs):
        adapter.thread.append(late)
        adapter._remember_sent(TEAM, late["ts"], ROOT, answer=True)
        adapter._active_sessions.pop(session_key, None)

    adapter.gateway_runner._interrupt_and_clear_session.side_effect = answer_lands
    arrive(adapter, edit(first, "summarise the memo"))
    assert sorted(deleted(adapter)) == sorted([card["ts"], late["ts"]])
    assert WITHDRAWN in handed(adapter)[-1].text


def test_a_turn_that_does_not_end_in_time_still_has_its_posts_deleted_and_is_answered():
    first = message(ROOT, "summarise the deck")
    card = lara_post("1792773800.000100")
    adapter = make_adapter([first, card], edited_message_stop_wait_seconds=0.2)
    arrive(adapter, first)
    key = session_key(adapter, first)
    adapter._active_sessions[key] = asyncio.Event()
    adapter.gateway_runner.turn_ends_on_interrupt = False
    arrive(adapter, edit(first, "summarise the memo"))
    assert deleted(adapter) == [card["ts"]]
    assert "summarise the memo" in handed(adapter)[-1].text


def test_a_stopped_turn_edited_later_has_its_card_and_interim_deleted_without_the_withdrawn_sentence():
    first = message(ROOT, "draft the email")
    stopped_card, interim = lara_post("1792773800.000100"), lara_post("1792773801.000100")
    adapter = make_adapter([first, stopped_card, interim])
    arrive(adapter, first)
    arrive(adapter, edit(first, "draft the email to Ana"))
    assert sorted(deleted(adapter)) == sorted([stopped_card["ts"], interim["ts"]])
    again = handed(adapter)[-1]
    assert "draft the email to Ana" in again.text and WITHDRAWN not in again.text


def test_someone_else_replying_after_the_message_keeps_the_note_for_the_next_turn():
    first = message(ROOT, "<@U_BOT> list my meetings", channel=CHANNEL)
    answer = lara_post("1792773810.000100", channel=CHANNEL, owner=USER)
    theirs = message("1792773900.000100", "I can join too", user=OTHER, channel=CHANNEL)
    adapter = make_adapter([first, answer, theirs])
    arrive(adapter, first)
    count = len(handed(adapter))
    arrive(adapter, edit(first, "<@U_BOT> list my calls"))
    assert deleted(adapter) == [] and len(handed(adapter)) == count
    adapter.gateway_runner._interrupt_and_clear_session.assert_not_awaited()
    [notes] = kept_notes(adapter).values()
    assert "list my calls" in notes[0]


def test_lara_answering_someone_elses_line_after_the_message_keeps_the_note():
    first = message(ROOT, "<@U_BOT> list my meetings", channel=CHANNEL)
    mine = lara_post("1792773810.000100", channel=CHANNEL, owner=USER)
    for_other = lara_post("1792773910.000100", channel=CHANNEL, owner=OTHER)
    adapter = make_adapter([first, mine, for_other])
    arrive(adapter, first)
    arrive(adapter, edit(first, "<@U_BOT> list my calls"))
    assert deleted(adapter) == [] and len(kept_notes(adapter)) == 1


def test_only_posts_after_the_edited_message_in_its_line_are_deleted():
    earlier_answer = lara_post("1792773700.000100", channel=CHANNEL, owner=USER)
    first = message("1792773795.000200", "<@U_BOT> and Friday?", channel=CHANNEL)
    answer = lara_post("1792773810.000100", channel=CHANNEL, owner=USER)
    root = message(ROOT, "<@U_BOT> list my meetings", channel=CHANNEL)
    adapter = make_adapter([root, earlier_answer, first, answer])
    arrive(adapter, first)
    arrive(adapter, edit(first, "<@U_BOT> and Saturday?"))
    assert deleted(adapter) == [answer["ts"]]


def test_an_unreadable_thread_keeps_the_note_and_deletes_nothing():
    first = message(ROOT, "book a room")
    adapter = make_adapter([first])
    adapter._app.client.conversations_replies.side_effect = RuntimeError("ratelimited")
    arrive(adapter, first)
    arrive(adapter, edit(first, "book two rooms"))
    assert deleted(adapter) == [] and len(handed(adapter)) == 1 and len(kept_notes(adapter)) == 1


def test_the_ended_card_waiting_for_a_reply_is_not_carried_after_it_was_deleted():
    first = message(ROOT, "<@U_BOT> list my meetings", channel=CHANNEL)
    card = lara_post("1792773800.000100", channel=CHANNEL, owner=USER)
    adapter = make_adapter([first, card], task_card_in_reply=True)
    arrive(adapter, first)
    thread_key = adapter._workspace_thread_key(TEAM, CHANNEL, ROOT)
    adapter._ended_task_cards[(*thread_key, USER)] = SimpleNamespace(ts=card["ts"], plan={}, ended_at=0.0)
    arrive(adapter, edit(first, "<@U_BOT> list my calls"))
    assert (*thread_key, USER) not in adapter._ended_task_cards


def test_switched_off_the_edit_comes_in_as_before_and_nothing_is_deleted():
    first = message(ROOT, "book a room")
    adapter = make_adapter([first, lara_post("1792773810.000100")], edited_message_reanswer=False)
    arrive(adapter, first)
    arrive(adapter, edit(first, "book two rooms"))
    assert deleted(adapter) == [] and "book two rooms" in handed(adapter)[-1].text
    adapter._app.client.conversations_replies.assert_not_awaited()


def test_an_edit_of_an_earlier_message_still_waits_and_deletes_nothing():
    first = message(ROOT, "one")
    second = message("1792773900.000100", "two")
    adapter = make_adapter([first, second])
    arrive(adapter, first)
    arrive(adapter, second)
    arrive(adapter, edit(first, "one!"))
    assert deleted(adapter) == [] and len(handed(adapter)) == 2 and len(kept_notes(adapter)) == 1


def test_only_a_final_reply_counts_as_an_answer():
    adapter = make_adapter()
    adapter._remember_sent(TEAM, "1792773805.000100", ROOT)
    adapter._remember_sent(TEAM, "1792773810.000100", ROOT, answer=True)
    assert not adapter._withdraws_an_answer(TEAM, ["1792773805.000100"])
    assert adapter._withdraws_an_answer(TEAM, ["1792773805.000100", "1792773810.000100"])
    assert not adapter._withdraws_an_answer("T0ELSE", ["1792773810.000100"])


def test_send_marks_the_turns_final_reply_and_not_its_interim_messages():
    adapter = make_adapter()
    adapter._app.client.chat_postMessage = AsyncMock(side_effect=[{"ts": "1792773805.000100"}, {"ts": "1792773810.000100"}])
    metadata = {"thread_id": ROOT, "slack_team_id": TEAM}
    asyncio.run(adapter.send(DM, "looking at the deck", metadata=metadata))
    asyncio.run(adapter.send(DM, "here is the summary", metadata={**metadata, "notify": True}))
    assert not adapter._withdraws_an_answer(TEAM, ["1792773805.000100"])
    assert adapter._withdraws_an_answer(TEAM, ["1792773810.000100"])
