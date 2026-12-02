"""A file named in a note beside a tool call is delivered like one in the final reply (``gateway.commentary_media``).

A note the model writes beside a tool call is posted while the turn runs; its ``MEDIA:`` tag is stripped for
display and upstream delivers media only from the final reply, so the file never goes out and the reply may
point at an attachment that does not exist. With the switch on, the tags of this turn's notes join the final
reply's, each path once, and then take the final reply's own delivery path.
"""

from pathlib import Path

import pytest
import yaml

import gateway.run as gateway_run
from gateway.platforms.base import BasePlatformAdapter
from gateway.run import _append_commentary_media_tags, _collect_history_media_paths

REPORT = "/tmp/outputs/GCP成本报表_2026-10_vs_2026-09.xlsx"
OUTSIDE = "/etc/ssl/private/server.pdf"


def _note(text: str, call_id: str = "c1") -> list[dict]:
    return [
        {"role": "assistant", "content": text, "tool_calls": [{"id": call_id, "function": {"name": "slack_post"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": '{"status": "ok"}'},
    ]


EARLIER_TURN = [{"role": "user", "content": "chart please"}, *_note("Here it is MEDIA:/tmp/outputs/old.png", "old"),
                {"role": "assistant", "content": "done"}]
QUESTION = {"role": "user", "content": "make the Excel report"}


def _turn(*produced: dict) -> list[dict]:
    return [*EARLIER_TURN, QUESTION, *produced]


def _appended(final: str, messages: list[dict]) -> str:
    return _append_commentary_media_tags(final, messages, history_offset=len(EARLIER_TURN),
                                         history_media_paths=_collect_history_media_paths(EARLIER_TURN))


def _delivered(text: str) -> list[str]:
    return [path for path, _voice in BasePlatformAdapter.extract_media(text)[0]]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    return tmp_path


@pytest.fixture
def switched_on(home: Path) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": {"commentary_media": True}}))


C1_NOTE = f"10 月 GCP 报表已做好，[GCP成本报表_2026-10_vs_2026-09.xlsx](MEDIA:{REPORT}) 10 月合计约 ¥1,755.58"
C1_FINAL = "10 月 GCP 报表已生成，见上方附件。"


def test_the_switch_is_off_by_default_and_known_to_the_config() -> None:
    from hermes_cli.config import _validate_config_key
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["gateway"]["commentary_media"] is False
    assert _validate_config_key("gateway.commentary_media")[0]


def test_switched_off_a_notes_file_stays_out_of_the_final_reply_as_upstream(home: Path) -> None:
    assert _appended(C1_FINAL, _turn(*_note(C1_NOTE))) == C1_FINAL


def test_switched_on_a_file_named_in_a_note_is_delivered_with_the_final_reply_once(switched_on: None) -> None:
    final = _appended(C1_FINAL, _turn(*_note(C1_NOTE)))
    assert final.startswith(C1_FINAL) and _delivered(final) == [REPORT]


def test_switched_on_a_path_the_final_reply_already_names_is_not_added_again(switched_on: None) -> None:
    final_with_file = f"{C1_FINAL}\nMEDIA:{REPORT}"
    assert _appended(final_with_file, _turn(*_note(C1_NOTE))) == final_with_file


def test_switched_on_two_notes_naming_one_file_deliver_it_once(switched_on: None) -> None:
    final = _appended(C1_FINAL, _turn(*_note(C1_NOTE, "a"), *_note(f"again MEDIA:{REPORT}", "b")))
    assert _delivered(final) == [REPORT]


def test_switched_on_an_earlier_turns_note_rides_no_later_reply(switched_on: None) -> None:
    assert _appended(C1_FINAL, _turn()) == C1_FINAL


def test_switched_on_a_note_without_a_tool_call_is_left_to_the_final_reply(switched_on: None) -> None:
    assert _appended(C1_FINAL, _turn({"role": "assistant", "content": C1_NOTE})) == C1_FINAL


@pytest.mark.parametrize("path", [REPORT, OUTSIDE])
def test_redteam_a_notes_path_meets_exactly_the_checks_a_final_replys_path_meets(switched_on: None, path: str) -> None:
    note = f"see MEDIA:{path}"
    from_note = _appended(C1_FINAL, _turn(*_note(note)))
    as_final = f"{C1_FINAL}\n{note}"
    assert _delivered(from_note) == _delivered(as_final)
    assert [BasePlatformAdapter.validate_media_delivery_path(p) for p in _delivered(from_note)] == \
        [BasePlatformAdapter.validate_media_delivery_path(p) for p in _delivered(as_final)]
