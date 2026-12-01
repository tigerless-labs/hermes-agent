"""``agent.context_length_lookup_once``: Anthropic's ``/v1/models`` is asked once per process per model and endpoint.

Upstream asks Anthropic for a model's ``max_input_tokens`` on every resolution, and a gateway turn resolves twice
(the inbound pressure check and the agent's own setup): about 0.2 s each, every turn, for a figure that does not
change while the process runs. With the switch on, the first answer for a model at an endpoint is kept for the
process; a lookup that got no answer is asked again next time, as upstream. Unset keeps upstream.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agent import model_metadata
from agent.model_metadata import get_model_context_length

MODEL, OTHER_MODEL = "claude-haiku-5-5", "claude-sonnet-5-5"
ENDPOINT, OTHER_ENDPOINT = "https://api.anthropic.com", "https://api.anthropic.com/regional"
WINDOW = {MODEL: 200_000, OTHER_MODEL: 1_000_000}


def _configure(tmp_path, monkeypatch, body: str) -> None:
    (tmp_path / "config.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))


@pytest.fixture
def once(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, "agent:\n  context_length_lookup_once: true\n")


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, "agent:\n  max_turns: null\n")


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch):
    monkeypatch.setattr(model_metadata, "_ANTHROPIC_CONTEXT_LENGTHS", {})


class Anthropic:
    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.asked: list[str] = []

    def get(self, url, **_kwargs):
        self.asked.append(url)
        answer = MagicMock(status_code=self.status)
        answer.json.return_value = {"data": [{"id": m, "max_input_tokens": w} for m, w in WINDOW.items()]}
        return answer


def _resolve(vendor: Anthropic, model: str = MODEL, endpoint: str = ENDPOINT) -> int:
    with patch.object(model_metadata.model_metadata_http, "get", side_effect=vendor.get), \
            patch.object(model_metadata, "get_cached_context_length", return_value=None):
        return get_model_context_length(model, base_url=endpoint, api_key="sk-ant-api-test", provider="anthropic")


def test_with_the_switch_a_model_at_an_endpoint_is_asked_once(once):
    vendor = Anthropic()
    assert [_resolve(vendor) for _ in range(3)] == [WINDOW[MODEL]] * 3
    assert len(vendor.asked) == 1


def test_without_the_switch_every_resolution_asks_as_upstream(upstream):
    vendor = Anthropic()
    assert [_resolve(vendor) for _ in range(3)] == [WINDOW[MODEL]] * 3
    assert len(vendor.asked) == 3


def test_another_model_or_endpoint_is_asked_for_itself(once):
    vendor = Anthropic()
    assert _resolve(vendor) == WINDOW[MODEL]
    assert _resolve(vendor, model=OTHER_MODEL) == WINDOW[OTHER_MODEL]
    assert _resolve(vendor, endpoint=OTHER_ENDPOINT) == WINDOW[MODEL]
    assert len(vendor.asked) == 3
    assert vendor.asked[2].startswith(OTHER_ENDPOINT)


def test_redteam_a_lookup_that_got_no_answer_is_asked_again(once):
    refusing = Anthropic(status=503)
    _resolve(refusing)
    _resolve(refusing)
    assert len(refusing.asked) == 2
    answering = Anthropic()
    assert _resolve(answering) == WINDOW[MODEL]
    assert _resolve(answering) == WINDOW[MODEL]
    assert len(answering.asked) == 1


def test_redteam_an_oauth_token_is_still_never_sent(once):
    vendor = Anthropic()
    with patch.object(model_metadata.model_metadata_http, "get", side_effect=vendor.get):
        model_metadata._query_anthropic_context_length(MODEL, ENDPOINT, "sk-ant-oat-secret")
    assert vendor.asked == []
