"""The messages handed to the agent are kept in the session DB, so an edit after a restart is still
an edit (``platforms.slack.extra.handed_messages_kept``).

The adapter's record of handled messages lives in memory. A fresh process has none, so upstream takes
an edit of an answered message for a new message and answers it again. With the switch on each line
keeps its latest handed messages beside its notes, and an edit the process does not remember is judged
by that record: the line's latest comes in again as the author's message, an earlier one waits as a
note, a message never handed over keeps upstream's path.
"""

from __future__ import annotations

import json

from agent.line_notes import KEPT_HANDED_MAX, handed_messages, keep_handed_message
from tests.gateway.test_slack_edited_messages import (  # noqa: F401  (the clock is a fixture)
    CHANNEL, DM, OTHER, USER, MetaStore, arrive, clock_near_the_messages, edit, handed, make_adapter, message,
)

THREAD = "1792773795.000100"


def restarted(before, **extra):
    """A fresh adapter over the session DB the earlier process wrote."""
    after = make_adapter(handed_messages_kept=True, **extra)
    after.gateway_runner._session_db = before.gateway_runner._session_db
    return after


def notes(adapter):
    return [json.loads(value) for key, value in adapter.gateway_runner._session_db.values.items()
            if key.startswith("line_notes:") and value]


def test_after_a_restart_an_edit_of_the_latest_message_is_answered_as_an_edit():
    before = make_adapter(handed_messages_kept=True)
    first = message(THREAD, "book a room for Tuesday", thread=THREAD)
    arrive(before, first)
    after = restarted(before)
    arrive(after, edit(first, "book a room for Wednesday"))
    [edited] = handed(after)
    assert "book a room for Tuesday" in edited.text and "book a room for Wednesday" in edited.text
    assert edited.message_id == first["ts"] and edited.source.user_id == USER


def test_after_a_restart_an_edit_of_an_earlier_message_waits_as_a_note():
    before = make_adapter(handed_messages_kept=True)
    first = message(THREAD, "book a room for Tuesday", thread=THREAD)
    arrive(before, first)
    arrive(before, message("1792773900.000100", "and invite Ana", thread=THREAD))
    after = restarted(before)
    arrive(after, edit(first, "book a room for Wednesday"))
    assert handed(after) == []
    [[note]] = notes(after)
    assert "book a room for Tuesday" in note and "book a room for Wednesday" in note


def test_after_a_restart_a_message_handed_since_is_the_lines_latest():
    before = make_adapter(handed_messages_kept=True)
    first = message(THREAD, "book a room for Tuesday", thread=THREAD)
    arrive(before, first)
    after = restarted(before)
    arrive(after, message("1792773900.000100", "and invite Ana", thread=THREAD))
    arrive(after, edit(first, "book a room for Wednesday"))
    assert len(handed(after)) == 1 and len(notes(after)) == 1


def test_after_a_restart_a_message_never_handed_over_keeps_upstreams_path():
    before = make_adapter(handed_messages_kept=True)
    arrive(before, message(THREAD, "book a room", thread=THREAD))
    after = restarted(before)
    never = message("1792773900.000100", "hi all", channel=CHANNEL)
    arrive(after, edit(never, "hi all, and <@U_BOT> please summarise"))
    assert notes(after) == []
    assert all("Before:" not in event.text for event in handed(after))


def test_redteam_another_lines_record_does_not_make_a_message_handed():
    before = make_adapter(handed_messages_kept=True)
    mine = message(THREAD, "<@U_BOT> list my meetings", channel=CHANNEL, thread=THREAD)
    arrive(before, mine)
    after = restarted(before)
    theirs = message("1792773900.000100", "list my tasks", user=OTHER, channel=CHANNEL, thread=THREAD)
    forged = {**theirs, "ts": mine["ts"]}
    arrive(after, edit(forged, "list my open tasks"))
    assert notes(after) == []
    assert all("Before:" not in event.text for event in handed(after))


def test_switched_off_nothing_is_kept_and_a_restart_forgets_as_upstream():
    before = make_adapter()
    first = message(THREAD, "book a room", thread=THREAD)
    arrive(before, first)
    assert before.gateway_runner._session_db.values == {}
    after = make_adapter()
    after.gateway_runner._session_db = before.gateway_runner._session_db
    arrive(after, edit(first, "book two rooms"))
    assert all("Before:" not in event.text for event in handed(after)) and notes(after) == []


def test_an_unreadable_store_leaves_upstreams_path():
    before = make_adapter(handed_messages_kept=True)
    first = message(THREAD, "book a room", thread=THREAD)
    arrive(before, first)
    after = restarted(before)

    def broken(_key):
        raise RuntimeError("database is locked")

    after.gateway_runner._session_db.get_meta = broken
    arrive(after, edit(first, "book two rooms"))
    assert all("Before:" not in event.text for event in handed(after))


def test_a_line_keeps_its_latest_messages_in_order_under_the_cap():
    db = MetaStore()
    for n in range(KEPT_HANDED_MAX + 3):
        keep_handed_message(db, "line-a", f"{n}.0")
    keep_handed_message(db, "line-a", "5.0")
    kept = handed_messages(db, "line-a")
    assert len(kept) == KEPT_HANDED_MAX and kept[-1] == "5.0" and kept.count("5.0") == 1 and "0.0" not in kept
    assert handed_messages(db, "line-b") == []
    db.values["line_handed:line-a"] = "{not json"
    assert handed_messages(db, "line-a") == []
