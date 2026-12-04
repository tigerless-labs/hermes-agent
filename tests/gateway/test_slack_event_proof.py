"""An event proof from the events socket reaches plugins as ``HERMES_SESSION_EVENT_PROOF`` for that turn.

The relay that hands Slack payloads over ``SLACK_EVENTS_SOCKET`` may add ``event_proof`` to a line: an opaque
string something beside the engine signed for that event. It rides with the dispatched payload, the Slack adapter
sets it on the message's source as ``event_proof`` (beside ``message_id``), and the gateway binds it for that turn
only. It is never serialized with the source, never in its repr, never read from the process environment and never
bridged into a subprocess's environment. A line without one dispatches exactly the body it carried.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
import yaml

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session import SessionContext, SessionSource
from gateway.session_context import clear_session_vars, get_session_env, reset_session_vars, set_session_vars
from plugins.platforms.slack.adapter import SlackAdapter
from plugins.platforms.slack.events_socket import EVENT_PROOF_BODY_KEY, SlackEventsSocket
from tests.gateway.test_slack_events_socket import (  # noqa: F401 - fixtures
    Relay, WAIT_SECONDS, bolt, fake_slack, message_event, socket_path, until,
)

PROOF = "eyJhbGciOiJFZERTQSJ9.eyJldmVudCI6IkV2MSJ9.c2lnbmF0dXJl"
PROOF_ENV = "HERMES_SESSION_EVENT_PROOF"
CHANNEL, USER, BOT, TEAM = "C0CHAN", "U0ANN", "U0BOT", "T0TEAM"


@pytest_asyncio.fixture
async def wired_with_bodies(fake_slack, socket_path):
    from slack_bolt.async_app import AsyncApp
    from slack_sdk.web.async_client import AsyncWebClient

    app = AsyncApp(token="xoxb-test", client=AsyncWebClient(token="xoxb-test", base_url=f"{fake_slack.base}/api/"))
    bodies: list[dict] = []

    @app.event("message")
    async def on_message(body):
        bodies.append(body)

    relay = Relay(socket_path)
    await relay.start()
    events = SlackEventsSocket(app, str(socket_path))
    events.reconnect_initial_s = 0.05
    events.start()
    yield relay, bodies
    await events.stop()
    await relay.stop()


async def _hand_line(relay: Relay, line: dict) -> None:
    await relay.hand(json.dumps(line).encode() + b"\n")


@pytest.mark.asyncio
async def test_a_line_s_proof_rides_with_its_dispatched_payload(wired_with_bodies) -> None:
    relay, bodies = wired_with_bodies
    await _hand_line(relay, {"id": "m-1", "kind": "events_api", "body": message_event("hi"), "event_proof": PROOF})
    assert await relay.answered("m-1")
    await until(lambda: bodies)
    assert bodies[0][EVENT_PROOF_BODY_KEY] == PROOF


@pytest.mark.asyncio
async def test_a_line_without_a_proof_dispatches_exactly_the_body_it_carried(wired_with_bodies) -> None:
    relay, bodies = wired_with_bodies
    body = message_event("hi")
    await _hand_line(relay, {"id": "m-2", "kind": "events_api", "body": body})
    assert await relay.answered("m-2")
    await until(lambda: bodies)
    assert bodies[0] == body


@pytest.mark.asyncio
@pytest.mark.parametrize("proof", ["", 42, {"a": 1}, ["x"], None])
async def test_redteam_a_proof_that_is_not_a_string_is_dropped(wired_with_bodies, proof) -> None:
    relay, bodies = wired_with_bodies
    await _hand_line(relay, {"id": "m-3", "kind": "events_api", "body": message_event("hi"), "event_proof": proof})
    assert await relay.answered("m-3")
    await until(lambda: bodies)
    assert EVENT_PROOF_BODY_KEY not in bodies[0]


@pytest.mark.asyncio
async def test_redteam_a_proof_a_slack_body_carries_itself_is_not_taken(wired_with_bodies) -> None:
    relay, bodies = wired_with_bodies
    forged = {**message_event("hi"), EVENT_PROOF_BODY_KEY: "forged"}
    await _hand_line(relay, {"id": "m-4", "kind": "events_api", "body": forged})
    assert await relay.answered("m-4")
    await until(lambda: bodies)
    assert EVENT_PROOF_BODY_KEY not in bodies[0]


@pytest.mark.asyncio
async def test_redteam_the_proof_is_never_logged(wired_with_bodies, caplog) -> None:
    relay, bodies = wired_with_bodies
    caplog.set_level(logging.DEBUG)
    await _hand_line(relay, {"id": "m-5", "kind": "events_api", "body": message_event("hi"), "event_proof": PROOF})
    await _hand_line(relay, {"id": "m-6", "kind": "workflow_steps", "body": message_event("x"), "event_proof": PROOF})
    assert await relay.answered("m-5") and await relay.answered("m-6")
    await until(lambda: bodies)
    assert PROOF not in caplog.text


def _adapter() -> SlackAdapter:
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake-token"))
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._bot_user_id = BOT
    adapter._running = True
    adapter.handle_message = AsyncMock()
    return adapter


async def _source_of(payload: dict) -> SessionSource:
    adapter = _adapter()
    with patch.object(adapter, "_resolve_user_name", new=AsyncMock(return_value="ann")), \
            patch.object(adapter, "_resolve_channel_name", new=AsyncMock(return_value="dm")):
        await adapter._handle_slack_message(payload["event"], payload)
    return adapter.handle_message.await_args.args[0].source


def _dm_payload(**extra) -> dict:
    event = {"type": "message", "channel": "D0DM", "channel_type": "im", "user": USER, "text": "hi", "ts": "5.0"}
    return {"type": "event_callback", "team_id": TEAM, "event_id": "Ev5", "event": event, **extra}


@pytest.mark.asyncio
async def test_the_adapter_sets_the_proof_on_the_message_s_source_beside_its_id() -> None:
    source = await _source_of(_dm_payload(**{EVENT_PROOF_BODY_KEY: PROOF}))
    assert source.event_proof == PROOF and source.message_id == "5.0"


@pytest.mark.asyncio
async def test_without_a_proof_the_source_carries_none() -> None:
    assert (await _source_of(_dm_payload())).event_proof is None


@pytest.mark.asyncio
async def test_redteam_a_proof_inside_the_slack_event_itself_is_not_taken() -> None:
    payload = _dm_payload()
    payload["event"][EVENT_PROOF_BODY_KEY] = "forged"
    assert (await _source_of(payload)).event_proof is None


def test_redteam_the_proof_never_travels_in_a_serialized_source_or_its_repr() -> None:
    source = SessionSource(platform=Platform.SLACK, chat_id="D0DM", user_id=USER, message_id="5.0")
    proved = dataclasses.replace(source, event_proof=PROOF)
    assert "event_proof" not in proved.to_dict() and PROOF not in json.dumps(proved.to_dict())
    assert PROOF not in repr(proved)
    assert proved == source


def _runner(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    return gateway_run.GatewayRunner(config=GatewayConfig())


def _context(proof) -> SessionContext:
    source = SessionSource(platform=Platform.SLACK, chat_id="D0DM", user_id=USER, message_id="5.0", scope_id=TEAM,
                           event_proof=proof)
    return SessionContext(source=source, connected_platforms=[], home_channels={})


@pytest.mark.parametrize("proof, bound", [(PROOF, PROOF), (None, "")], ids=["proof", "none"])
def test_each_turn_binds_its_source_s_proof_and_clears_it_after(tmp_path, monkeypatch, proof, bound) -> None:
    runner = _runner(tmp_path, monkeypatch)
    tokens = runner._set_session_env(_context(proof))
    try:
        assert get_session_env(PROOF_ENV) == bound
        assert get_session_env("HERMES_SESSION_MESSAGE_ID") == "5.0"
    finally:
        runner._clear_session_env(tokens)
    assert get_session_env(PROOF_ENV) == ""


def test_redteam_the_proof_is_never_read_from_the_process_environment(monkeypatch) -> None:
    monkeypatch.setenv(PROOF_ENV, "from-the-environment")
    reset_session_vars()
    assert get_session_env(PROOF_ENV) == ""
    tokens = set_session_vars(platform="slack", chat_id="D0DM")
    try:
        assert get_session_env(PROOF_ENV) == ""
    finally:
        clear_session_vars(tokens)


def test_redteam_the_proof_is_never_bridged_into_a_subprocess_environment() -> None:
    from tools.environments.local import _inject_session_context_env

    tokens = set_session_vars(platform="slack", chat_id="D0DM", message_id="5.0", event_proof=PROOF)
    try:
        env: dict = {}
        _inject_session_context_env(env)
        assert env.get("HERMES_SESSION_MESSAGE_ID") == "5.0"
        assert PROOF_ENV not in env and PROOF not in env.values()
    finally:
        clear_session_vars(tokens)


def test_a_turn_in_another_task_does_not_see_this_turn_s_proof() -> None:
    async def scenario() -> str:
        tokens = set_session_vars(platform="slack", chat_id="D0DM", event_proof=PROOF)
        try:
            async def other_turn() -> str:
                reset_session_vars()
                return get_session_env(PROOF_ENV)

            return await asyncio.create_task(other_turn())
        finally:
            clear_session_vars(tokens)

    assert asyncio.run(scenario()) == ""
    assert os.environ.get(PROOF_ENV) is None
