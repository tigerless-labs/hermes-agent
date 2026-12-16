"""A turn the Slack adapter marks as nobody addressing the bot (``SessionSource.unaddressed``, fork, Lara) is bound
per turn as ``HERMES_SESSION_UNADDRESSED`` for plugins: ``"1"`` when marked, ``""`` otherwise; the mark is never
serialized, so a peer cannot set it."""
import pytest

from gateway.config import Platform
from gateway.session import SessionContext, SessionSource
from gateway.session_context import get_session_env
from tests.gateway.test_interim_one_to_one import _runner


def _source(unaddressed):
    source = SessionSource(platform=Platform.SLACK, chat_id="C1", chat_type="group", user_id="U1",
                           thread_id="1.0")
    source.unaddressed = unaddressed
    return source


@pytest.mark.parametrize("unaddressed, bound", [(True, "1"), (None, ""), (False, ""), ("true", "")],
                         ids=["marked", "unmarked", "false", "as text"])
def test_each_turn_binds_its_sources_mark(tmp_path, monkeypatch, unaddressed, bound) -> None:
    runner = _runner(tmp_path, monkeypatch)
    tokens = runner._set_session_env(SessionContext(source=_source(unaddressed), connected_platforms=[],
                                                    home_channels={}))
    try:
        assert get_session_env("HERMES_SESSION_UNADDRESSED") == bound
    finally:
        runner._clear_session_env(tokens)
    assert get_session_env("HERMES_SESSION_UNADDRESSED") == ""


def test_redteam_the_mark_never_travels_in_a_serialized_source() -> None:
    marked = _source(True)
    assert "unaddressed" not in marked.to_dict()
    assert SessionSource.from_dict({**marked.to_dict(), "unaddressed": True}).unaddressed is None
