"""onboarding.first_contact_note: "off" answers an install's first-ever message like any other: no
introduction note, no profile-build offer, nothing latched; anything else keeps the upstream note."""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

import gateway.run as gateway_run
from agent.onboarding import PLAIN_INTRO_NOTE, first_contact_turn_note, profile_build_directive
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import SessionSource

UPSTREAM_NOTES = {PLAIN_INTRO_NOTE, profile_build_directive().strip()}


@pytest.fixture
def first_message(tmp_path, monkeypatch):
    async def notes_and_config(onboarding):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))
        monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
        written = {} if onboarding is None else {"onboarding": onboarding}
        (tmp_path / "config.yaml").write_text(json.dumps(written))
        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="***")})
        runner.session_store = MagicMock(has_any_sessions=MagicMock(return_value=False))
        runner._deliver_platform_notice = AsyncMock()
        source = SessionSource(platform=Platform.SLACK, chat_id="D1", chat_type="dm", user_id="U1")
        notes: list[str] = []
        await runner._hmwa_first_contact_notes(source, [], notes)
        return notes, yaml.safe_load((tmp_path / "config.yaml").read_text()), written
    return notes_and_config


@pytest.mark.asyncio
@pytest.mark.parametrize("off", ["off", " OFF ", False])
@pytest.mark.parametrize("profile_build", [None, "ask", "off"])
async def test_switched_off_the_first_ever_message_carries_no_note_and_latches_nothing(first_message, off, profile_build):
    onboarding = {"first_contact_note": off, "home_channel_prompt": "off"}
    if profile_build is not None:
        onboarding["profile_build"] = profile_build
    notes, stored, written = await first_message(onboarding)
    assert notes == []
    assert stored == written


@pytest.mark.asyncio
@pytest.mark.parametrize("onboarding", [None, {}, {"first_contact_note": "ask"}, {"first_contact_note": None},
                                        {"first_contact_note": ["off"]}, "off"])
async def test_without_the_switch_or_with_anything_else_the_upstream_note_stays(first_message, onboarding):
    notes, _, _ = await first_message(onboarding)
    assert len(notes) == 1 and notes[0] in UPSTREAM_NOTES


@pytest.mark.parametrize("off", ["off", False])
def test_switched_off_every_caller_of_the_note_gets_none(tmp_path, off):
    config_path = tmp_path / "config.yaml"
    note = first_contact_turn_note({"onboarding": {"first_contact_note": off}}, config_path,
                                   session_history_empty=True, install_has_prior_sessions=False)
    assert note is None
    assert not config_path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("onboarding, noted", [({"first_contact_note": "off", "home_channel_prompt": "off"}, 0),
                                              ({"home_channel_prompt": "off"}, 1)])
async def test_on_a_real_empty_session_database_the_first_message_follows_the_switch(tmp_path, monkeypatch,
                                                                                    onboarding, noted):
    from gateway.session import SessionStore

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    (tmp_path / "config.yaml").write_text(json.dumps({"onboarding": onboarding}))
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="***")})
    runner.session_store = SessionStore(tmp_path / "sessions", runner.config)
    runner._deliver_platform_notice = AsyncMock()
    source = SessionSource(platform=Platform.SLACK, chat_id="D1", chat_type="dm", user_id="U1")
    runner.session_store.get_or_create_session(source)
    assert not runner.session_store.has_any_sessions()
    notes: list[str] = []
    await runner._hmwa_first_contact_notes(source, [], notes)
    assert len(notes) == noted
