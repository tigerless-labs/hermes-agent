"""Tests for ``platforms.slack.extra.app_posts_by_people``.

A message a person sends through an app (a user-token ``chat.postMessage``) arrives with that app's
``bot_id`` / ``bot_profile`` while ``user`` is still the person. With the switch on, such a post is the
person's once ``users.info`` says its author is a person; without that answer it stays a bot's.
"""

import sys
from unittest.mock import MagicMock

import pytest


# Mock slack-bolt / slack-sdk the same way test_slack_mention.py does.
def _ensure_slack_mock():
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return
    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock
    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock
    for name, mod in [
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        (
            "slack_bolt.adapter.socket_mode.async_handler",
            slack_bolt.adapter.socket_mode.async_handler,
        ),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)
    sys.modules.setdefault("aiohttp", MagicMock())


_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod

_slack_mod.SLACK_AVAILABLE = True

from plugins.platforms.slack.adapter import SlackAdapter

from gateway.config import Platform, PlatformConfig



from unittest.mock import AsyncMock

PERSON, BOT_USER, OWN_BOT, TEAM, CHANNEL = "U_person", "U_botuser", "U_lara", "T_team", "C_room"
PEOPLE = {
    PERSON: {"id": PERSON, "is_bot": False, "profile": {"display_name": "Pat"}},
    BOT_USER: {"id": BOT_USER, "is_bot": True, "profile": {"bot_id": "B_other"}},
    OWN_BOT: {"id": OWN_BOT, "is_bot": True, "profile": {"bot_id": "B_lara"}},
    "U_workflow": {"id": "U_workflow", "is_bot": False, "is_workflow_bot": True, "profile": {}},
    "U_gone": {"id": "U_gone", "is_bot": False, "deleted": True, "profile": {}},
    "U_profiled": {"id": "U_profiled", "is_bot": False, "profile": {"bot_id": "B_x"}},
}
STAMPS = (
    {"bot_id": "B_lara"},
    {"bot_profile": {"id": "B_lara", "app_id": "A_lara"}},
    {"bot_id": "B_lara", "app_id": "A_lara", "bot_profile": {"id": "B_lara", "app_id": "A_lara"}},
    {"app_id": "A_lara"},
)


def _make_adapter(switch=True, extra=None):
    adapter = object.__new__(SlackAdapter)
    adapter.platform = Platform.SLACK
    adapter.config = PlatformConfig(
        enabled=True, extra={**({"app_posts_by_people": True} if switch else {}), **(extra or {})})
    adapter._app = MagicMock()
    adapter._bot_user_id = OWN_BOT
    adapter._team_bot_user_ids = {TEAM: OWN_BOT}
    adapter._channel_team = {}
    adapter._user_is_bot_cache = {}
    adapter._user_name_cache = {}
    adapter._users_info_payload = AsyncMock(side_effect=_users_info)
    return adapter


async def _users_info(user_id, chat_id, team_id):
    return {"ok": True, "user": PEOPLE[user_id]} if user_id in PEOPLE else {}


def _post(user=PERSON, **fields):
    event = {"type": "message", "user": user, "team": TEAM, "channel": CHANNEL, "text": "<@U_lara> hi"}
    event.update(fields)
    return event


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("SLACK_API_HUMAN_USERS", raising=False)
    monkeypatch.delenv("SLACK_ALLOW_BOTS", raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("stamp", STAMPS)
async def test_a_persons_post_sent_through_an_app_is_theirs(stamp):
    adapter = _make_adapter()
    event = _post(**stamp)
    assert await adapter._drop_bot_sender(event) is False
    assert adapter._event_declares_bot_sender(event) is False
    assert await adapter._peer_bot_drop(event, PERSON, OWN_BOT, CHANNEL, TEAM, True) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("stamp", STAMPS)
async def test_with_the_switch_off_the_same_post_is_a_bots(stamp):
    adapter = _make_adapter(switch=False)
    event = _post(**stamp)
    assert await adapter._drop_bot_sender(event) is True
    assert adapter._event_declares_bot_sender(event) is True
    adapter._users_info_payload.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("author", [BOT_USER, OWN_BOT, "U_workflow", "U_gone", "U_profiled", "U_unknown"])
@pytest.mark.parametrize("stamp", STAMPS[:3])
async def test_a_post_whose_author_is_not_a_person_stays_a_bots(author, stamp):
    adapter = _make_adapter()
    event = _post(user=author, **stamp)
    assert await adapter._drop_bot_sender(event) is True
    assert adapter._event_declares_bot_sender(event) is True


@pytest.mark.asyncio
async def test_lara_s_own_bot_user_is_never_asked_about():
    adapter = _make_adapter()
    assert await adapter._drop_bot_sender(_post(user=OWN_BOT, bot_id="B_lara")) is True
    adapter._users_info_payload.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stamp", [{}, *STAMPS])
async def test_a_bot_message_stays_a_bots_whoever_it_names(stamp):
    adapter = _make_adapter()
    event = _post(subtype="bot_message", **stamp)
    assert await adapter._drop_bot_sender(event) is True
    assert adapter._event_declares_bot_sender(event) is True


@pytest.mark.asyncio
async def test_a_post_without_an_author_stays_a_bots():
    adapter = _make_adapter()
    event = {"type": "message", "team": TEAM, "channel": CHANNEL, "bot_id": "B_x", "text": "hi"}
    assert await adapter._drop_bot_sender(event) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("slack is down"), None])
async def test_while_slack_does_not_say_who_the_author_is_the_post_stays_a_bots(failure):
    adapter = _make_adapter()
    adapter._users_info_payload = AsyncMock(side_effect=failure, return_value={})
    event = _post(bot_id="B_lara")
    assert await adapter._drop_bot_sender(event) is True
    assert adapter._event_declares_bot_sender(event) is True
    adapter._users_info_payload = AsyncMock(side_effect=_users_info)
    assert await adapter._drop_bot_sender(event) is False


@pytest.mark.asyncio
async def test_a_person_is_asked_about_once_and_only_in_their_own_workspace():
    adapter = _make_adapter()
    assert await adapter._drop_bot_sender(_post(bot_id="B_lara")) is False
    asked = adapter._users_info_payload.await_count
    for _ in range(3):
        assert await adapter._drop_bot_sender(_post(bot_id="B_lara")) is False
    assert adapter._users_info_payload.await_count == asked
    elsewhere = _post(bot_id="B_lara", team="T_other")
    assert adapter._event_declares_bot_sender(elsewhere) is True


@pytest.mark.asyncio
async def test_a_typed_message_is_untouched():
    adapter = _make_adapter()
    event = _post(client_msg_id="abc")
    assert await adapter._drop_bot_sender(event) is False
    adapter._users_info_payload.assert_not_awaited()
