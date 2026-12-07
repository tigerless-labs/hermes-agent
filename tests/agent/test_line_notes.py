"""Notes kept for a conversation line reach that line's next turn once (fork, ``agent.line_notes``)."""

from types import SimpleNamespace

from agent.line_notes import KEPT_NOTES_MAX, keep_line_note, take_line_notes
from agent.turn_context import _merge_gateway_notes


class MetaStore:
    def __init__(self):
        self.values = {}

    def get_meta(self, key):
        return self.values.get(key)

    def set_meta(self, key, value):
        self.values[key] = value


def _agent(db, session_key="line-a", **fields):
    return SimpleNamespace(_gateway_session_key=session_key, _session_db=db, **fields)


def test_the_next_turn_of_the_line_takes_every_kept_note_once():
    db = MetaStore()
    keep_line_note(db, "line-a", "first edit")
    keep_line_note(db, "line-a", "second edit")
    taken = take_line_notes(_agent(db))
    assert taken.index("first edit") < taken.index("second edit")
    assert take_line_notes(_agent(db)) == ""


def test_another_lines_turn_takes_nothing_and_leaves_the_note():
    db = MetaStore()
    keep_line_note(db, "line-a", "an edit")
    assert take_line_notes(_agent(db, "line-b")) == ""
    assert take_line_notes(_agent(db)) == "an edit"


def test_a_subagent_leaves_the_notes_to_its_parents_line():
    db = MetaStore()
    keep_line_note(db, "line-a", "an edit")
    assert take_line_notes(_agent(db, _delegate_depth=1)) == ""
    assert take_line_notes(_agent(db, _parent_session_id="parent")) == ""
    assert take_line_notes(_agent(db)) == "an edit"


def test_kept_notes_stay_under_the_cap_dropping_the_oldest():
    db = MetaStore()
    for n in range(KEPT_NOTES_MAX + 3):
        keep_line_note(db, "line-a", f"edit {n}")
    taken = take_line_notes(_agent(db)).split("\n\n")
    assert len(taken) == KEPT_NOTES_MAX and taken[-1] == f"edit {KEPT_NOTES_MAX + 2}" and "edit 0" not in taken


def test_an_unreadable_record_gives_nothing():
    db = MetaStore()
    db.values["line_notes:line-a"] = "{not json"
    assert take_line_notes(_agent(db)) == ""
    assert take_line_notes(SimpleNamespace()) == ""


def test_the_notes_ride_the_turns_user_message():
    db = MetaStore()
    keep_line_note(db, "line-a", "Ryan edited a message. Before: Tue After: Wed")
    messages = [{"role": "user", "content": "and invite Ana"}]
    context = _merge_gateway_notes(_agent(db), messages, 0, "")
    rendered = f"{context}\n{messages[0].get('api_content', '')}\n{messages[0]['content']}"
    assert "Before: Tue After: Wed" in rendered
    assert take_line_notes(_agent(db)) == ""
