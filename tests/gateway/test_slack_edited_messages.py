"""An edit of a message already handed to the agent reaches the author's line
(``platforms.slack.extra.edited_message_note``).

Upstream drops such an edit, so the agent keeps working from the old words. With the note set: an edit of
the author's latest message in the line comes in as their own message, so a running turn takes it as a
steer and an idle line answers it; an edit of an earlier message is kept for that line's next turn,
whatever starts it, with the old and the new words.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageType
from plugins.platforms.slack.adapter import SlackAdapter

DM, CHANNEL, USER, OTHER, BOT, TEAM = "D0RYANDM001", "C0TEAM00001", "U0RYAN", "U0OTHER", "U_BOT", "T0TEAM"
NOTE = "<@{author}> edited a message. Before: {before} After: {after}"
EXTRA = {"changed_messages_edits_only": True, "edited_message_note": NOTE, "edited_message_steer_seconds": 3600,
         "thread_lines": True}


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

    @staticmethod
    def _profile_name_for_source(*_args, **_kwargs):
        return None

    @staticmethod
    def _session_key_for_source(source):
        return ":".join(str(part) for part in (source.chat_type, source.chat_id, source.thread_id, source.user_id))


@pytest.fixture(autouse=True)
def clock_near_the_messages(monkeypatch):
    monkeypatch.setattr("plugins.platforms.slack.adapter.time.time", lambda: 1792774100.0)


def make_adapter(**extra) -> SlackAdapter:
    a = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-test", extra={**EXTRA, **extra}))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._app.client.users_info = AsyncMock(return_value={
        "user": {"is_bot": False, "profile": {"display_name": "Ryan"}, "real_name": "Ryan"}})
    a._app.client.conversations_replies = AsyncMock(return_value={"ok": True, "messages": []})
    a._bot_user_id = BOT
    a._running = True
    a.handle_message = AsyncMock()
    a.gateway_runner = Runner()
    return a


def message(ts, text, *, user=USER, channel=DM, thread=None, **fields):
    found = {"type": "message", "user": user, "channel": channel, "channel_type": "im" if channel == DM else "channel",
             "ts": ts, "text": text, "client_msg_id": f"c-{ts}", "team": TEAM, **fields}
    if thread:
        found["thread_ts"] = thread
    return found


def edit(original, new_text, *, edited_at="1792776500.000000", event_ts="1792776500.000100"):
    current = {**original, "text": new_text, "edited": {"user": original["user"], "ts": edited_at}}
    return {"type": "message", "subtype": "message_changed", "channel": original["channel"],
            "channel_type": original["channel_type"], "ts": event_ts, "event_ts": event_ts, "team": TEAM,
            "message": current, "previous_message": original}


def arrive(adapter, event):
    asyncio.run(adapter._handle_slack_message(event))


def handed(adapter):
    return [call.args[0] for call in adapter.handle_message.await_args_list]


def kept_notes(adapter):
    return {key: json.loads(value) for key, value in adapter.gateway_runner._session_db.values.items() if value}


def test_an_edit_of_the_latest_message_comes_in_as_the_authors_own_message():
    adapter = make_adapter()
    first = message("1792773795.000100", "book a room for Tuesday", thread="1792773795.000100")
    arrive(adapter, first)
    arrive(adapter, edit(first, "book a room for Wednesday"))
    original, edited = handed(adapter)
    assert edited.message_type == MessageType.TEXT and edited.source.user_id == USER
    assert edited.source.thread_id == original.source.thread_id and edited.source.chat_id == DM
    assert "book a room for Tuesday" in edited.text and "book a room for Wednesday" in edited.text
    assert edited.message_id == first["ts"]
    assert kept_notes(adapter) == {}


def test_an_edit_of_an_earlier_message_waits_for_the_lines_next_turn():
    adapter = make_adapter()
    thread = "1792773795.000100"
    first = message(thread, "book a room for Tuesday", thread=thread)
    second = message("1792773900.000100", "and invite Ana", thread=thread)
    arrive(adapter, first)
    arrive(adapter, second)
    arrive(adapter, edit(first, "book a room for Wednesday"))
    assert len(handed(adapter)) == 2
    [(key, notes)] = kept_notes(adapter).items()
    assert key.endswith(f"{DM}:{thread}:{USER}")
    assert "book a room for Tuesday" in notes[0] and "book a room for Wednesday" in notes[0]
    arrive(adapter, edit(second, "and invite Ana and Bo", edited_at="1792776600.000000",
                         event_ts="1792776600.000100"))
    assert len(handed(adapter)) == 3


def test_two_earlier_edits_both_wait():
    adapter = make_adapter()
    thread = "1792773795.000100"
    first = message(thread, "one", thread=thread)
    second = message("1792773900.000100", "two", thread=thread)
    third = message("1792774000.000100", "three", thread=thread)
    for each in (first, second, third):
        arrive(adapter, each)
    arrive(adapter, edit(first, "one!"))
    arrive(adapter, edit(second, "two!", edited_at="1792776600.000000", event_ts="1792776600.000100"))
    [notes] = kept_notes(adapter).values()
    assert len(notes) == 2 and "one!" in notes[0] and "two!" in notes[1]


def test_an_old_latest_message_past_the_window_waits_instead(monkeypatch):
    adapter = make_adapter(edited_message_steer_seconds=60)
    first = message("1792773795.000100", "book a room", thread="1792773795.000100")
    arrive(adapter, first)
    monkeypatch.setattr("plugins.platforms.slack.adapter.time.time", lambda: 1792773795.0 + 120)
    arrive(adapter, edit(first, "book two rooms"))
    assert len(handed(adapter)) == 1 and len(kept_notes(adapter)) == 1


def test_switched_off_the_edit_of_a_handed_message_is_dropped_as_before():
    adapter = make_adapter(edited_message_note="")
    first = message("1792773795.000100", "book a room", thread="1792773795.000100")
    arrive(adapter, first)
    arrive(adapter, edit(first, "book two rooms"))
    assert len(handed(adapter)) == 1 and kept_notes(adapter) == {}


def test_a_change_that_is_not_an_edit_does_nothing():
    adapter = make_adapter()
    first = message("1792773795.000100", "book a room", thread="1792773795.000100")
    arrive(adapter, first)
    unfurl = edit(first, "book a room")
    unfurl["message"].pop("edited")
    arrive(adapter, unfurl)
    assert len(handed(adapter)) == 1 and kept_notes(adapter) == {}


def test_the_same_edit_delivered_twice_counts_once():
    adapter = make_adapter()
    first = message("1792773795.000100", "book a room", thread="1792773795.000100")
    arrive(adapter, first)
    changed = edit(first, "book two rooms")
    arrive(adapter, changed)
    arrive(adapter, changed)
    assert len(handed(adapter)) == 2


def test_an_edit_of_a_message_never_handed_over_keeps_upstreams_path():
    adapter = make_adapter()
    never = message("1792773795.000100", "hi all", channel=CHANNEL)
    arrive(adapter, edit(never, "hi all, and <@U_BOT> please summarise"))
    assert kept_notes(adapter) == {}
    assert all("Before:" not in event.text for event in handed(adapter))


def test_an_edit_reaches_only_its_authors_line():
    adapter = make_adapter()
    thread = "1792773795.000100"
    mine = message(thread, "<@U_BOT> list my meetings", channel=CHANNEL, thread=thread)
    theirs = message("1792773900.000100", "<@U_BOT> list my tasks", user=OTHER, channel=CHANNEL, thread=thread)
    later = message("1792774000.000100", "<@U_BOT> and tomorrow", channel=CHANNEL, thread=thread)
    for each in (mine, theirs, later):
        arrive(adapter, each)
    assert len(handed(adapter)) == 3
    arrive(adapter, edit(mine, "<@U_BOT> list my calls"))
    [(key, notes)] = kept_notes(adapter).items()
    assert key.endswith(f":{USER}") and OTHER not in key
    arrive(adapter, edit(theirs, "<@U_BOT> list my open tasks", edited_at="1792776600.000000",
                         event_ts="1792776600.000100"))
    steered = handed(adapter)[-1]
    assert steered.source.user_id == OTHER and "open tasks" in steered.text


def test_a_bots_edit_never_reaches_a_line():
    adapter = make_adapter()
    first = message("1792773795.000100", "book a room", thread="1792773795.000100")
    arrive(adapter, first)
    own = message("1792773800.000100", "Done.", user=BOT, thread="1792773795.000100", bot_id="B1")
    adapter._processed_message_ts[own["ts"]] = 0.0
    arrive(adapter, edit(own, "Done, room 4."))
    assert len(handed(adapter)) == 1 and kept_notes(adapter) == {}


def test_without_a_gateway_store_an_earlier_edit_is_left_out():
    adapter = make_adapter()
    adapter.gateway_runner = SimpleNamespace()
    thread = "1792773795.000100"
    first = message(thread, "one", thread=thread)
    arrive(adapter, first)
    arrive(adapter, message("1792773900.000100", "two", thread=thread))
    arrive(adapter, edit(first, "one!"))
    assert len(handed(adapter)) == 2
