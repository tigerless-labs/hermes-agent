"""The owners of the other lines the bot has replied in (``SessionSource.other_line_owners``, fork, Lara) are bound
per turn as ``HERMES_SESSION_OTHER_LINE_OWNERS`` for plugins: a JSON list of ``[user id, display name]``, ``""``
when there are none; never serialized, so a peer cannot set them."""
import json

import pytest

from gateway.config import Platform
from gateway.session import SessionContext, SessionSource
from gateway.session_context import get_session_env
from tests.gateway.test_interim_one_to_one import _runner

VARIABLE = "HERMES_SESSION_OTHER_LINE_OWNERS"
OWNERS = (("U1", "Ann"), ("U2", 'B "]\n张'))


def _source(owners):
    source = SessionSource(platform=Platform.SLACK, chat_id="C1", chat_type="group", user_id="U9", thread_id="1.0")
    source.other_line_owners = owners
    return source


@pytest.mark.parametrize("owners", [OWNERS, (), None], ids=["two", "none", "unset"])
def test_each_turn_binds_its_sources_owners(tmp_path, monkeypatch, owners) -> None:
    runner = _runner(tmp_path, monkeypatch)
    tokens = runner._set_session_env(SessionContext(source=_source(owners), connected_platforms=[],
                                                    home_channels={}))
    try:
        bound = get_session_env(VARIABLE)
        assert [tuple(pair) for pair in json.loads(bound)] == list(owners) if owners else bound == ""
    finally:
        runner._clear_session_env(tokens)
    assert get_session_env(VARIABLE) == ""


def test_redteam_the_owners_never_travel_in_a_serialized_source() -> None:
    marked = _source(OWNERS)
    assert "other_line_owners" not in marked.to_dict()
    assert SessionSource.from_dict({**marked.to_dict(), "other_line_owners": [["U1", "Ann"]]}).other_line_owners is None
