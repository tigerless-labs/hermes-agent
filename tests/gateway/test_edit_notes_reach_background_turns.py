"""An edit of an earlier message also reaches the author's next background turn in that chat
(``platforms.slack.extra.edited_message_note_in_background_turns``).

A plugin's background turn (a scheduled run) opens a line of its own, so the note kept under the
edited message's line never reaches it. With the switch on the adapter keeps a second copy under the
chat and the author; the gateway hands that copy to the line of that person's next background turn in
that chat, once. The edited message's own line still gets its copy.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from agent.line_notes import chat_note_key, keep_chat_note, keep_line_note, move_chat_notes, take_line_notes
from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from tests.gateway.test_slack_edited_messages import (  # noqa: F401  (the clock is a fixture)
    CHANNEL, OTHER, TEAM, USER, MetaStore, arrive, clock_near_the_messages, edit, make_adapter, message,
)

THREAD = "1792773795.000100"
RUN_LINE = "run-line"


def source(*, chat=CHANNEL, user=USER, thread="background-1", team=TEAM):
    return SessionSource(platform=Platform.SLACK, chat_id=chat, chat_type="group", user_id=user, thread_id=thread,
                         scope_id=team)


def earlier_edit(adapter, *, user=USER):
    first = message(THREAD, "<@U_BOT> send the weekly numbers", user=user, channel=CHANNEL, thread=THREAD)
    arrive(adapter, first)
    arrive(adapter, message("1792773900.000100", "<@U_BOT> every Monday", user=user, channel=CHANNEL, thread=THREAD))
    arrive(adapter, edit(first, "<@U_BOT> send the monthly numbers"))
    return adapter.gateway_runner._session_db


def background_turn_starts(db, at, line=RUN_LINE):
    runner = object.__new__(GatewayRunner)
    runner._session_db = db
    asyncio.run(runner._hand_chat_notes_to_line(at, line))
    return take_line_notes(SimpleNamespace(_gateway_session_key=line, _session_db=db))


def test_the_authors_next_background_turn_in_the_chat_takes_the_edit_once():
    db = earlier_edit(make_adapter(edited_message_note_in_background_turns=True))
    taken = background_turn_starts(db, source())
    assert "weekly numbers" in taken and "monthly numbers" in taken
    assert background_turn_starts(db, source(thread="background-2"), "another-run") == ""


def test_the_edited_messages_own_line_still_gets_its_copy():
    adapter = make_adapter(edited_message_note_in_background_turns=True)
    db = earlier_edit(adapter)
    background_turn_starts(db, source())
    [line] = [key for key, value in db.values.items() if key.startswith("line_notes:") and THREAD in key and value]
    assert "monthly numbers" in json.loads(db.values[line])[0]


def test_redteam_no_one_elses_background_turn_takes_it():
    db = earlier_edit(make_adapter(edited_message_note_in_background_turns=True))
    for elsewhere in (source(user=OTHER), source(chat="C0OTHER0001"), source(team="T0OTHER"), source(user=None)):
        assert background_turn_starts(db, elsewhere) == ""
    assert "monthly numbers" in background_turn_starts(db, source())


def test_switched_off_only_the_line_keeps_the_edit():
    db = earlier_edit(make_adapter())
    assert not any(key.startswith("chat_notes:") for key in db.values)
    assert background_turn_starts(db, source()) == ""


def test_notes_already_waiting_for_the_line_come_first_and_nothing_is_lost():
    db = MetaStore()
    at = source()
    keep_line_note(db, RUN_LINE, "the line's own note")
    keep_chat_note(db, chat_note_key(at), "an edit in the chat")
    move_chat_notes(db, chat_note_key(at), RUN_LINE)
    taken = take_line_notes(SimpleNamespace(_gateway_session_key=RUN_LINE, _session_db=db))
    assert taken.index("the line's own note") < taken.index("an edit in the chat")


def test_a_chat_without_a_person_has_no_key():
    assert chat_note_key(source(user=None)) == "" and chat_note_key(source(chat="")) == ""
    assert chat_note_key(source()) != chat_note_key(source(user=OTHER))


def test_an_unreadable_store_starts_the_turn_without_the_edit():
    class Broken:
        def get_meta(self, _key):
            raise RuntimeError("database is locked")

        def set_meta(self, _key, _value):
            raise RuntimeError("database is locked")

    assert background_turn_starts(Broken(), source()) == ""
