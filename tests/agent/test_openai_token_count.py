"""``compression.provider_token_count`` on OpenAI (fork addition): the Responses count endpoint
(``/v1/responses/input_tokens``) counts the request about to be sent; off OpenAI's own host, and on any failure, the
estimate stays."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from agent.provider_token_count import PROVIDER_COUNTERS, counted_request_pressure

OPENAI = "https://api.openai.com/v1"
TIMEOUT = 2.5
SYSTEM = "你是 Lara。"
HISTORY = [
    {"role": "user", "content": "搜一下大家关于压缩的讨论"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "slack__search", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "第一条：阈值放在八万五千之下。" * 200},
]
LOADED = {"type": "function", "function": {"name": "hub_tool", "description": "d",
                                           "parameters": {"type": "object", "properties": {}}}}


class FakeRoute:
    def __init__(self, answer=48_321, error=None):
        self.answer, self.error, self.calls, self.closed = answer, error, [], 0
        self.responses = SimpleNamespace(input_tokens=SimpleNamespace(count=self._count))

    def _count(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(input_tokens=self.answer)


def _configure(tmp_path, monkeypatch, body):
    (tmp_path / "config.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))


@pytest.fixture
def switched_on(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch,
               f"compression:\n  provider_token_count: true\n  provider_token_count_timeout_seconds: {TIMEOUT}\n")


def _agent(route, base_url=OPENAI):
    agent = SimpleNamespace(
        api_mode="codex_responses", model="gpt-6.1-terra", provider="openai", base_url=base_url, max_tokens=4096,
        reasoning_config={"enabled": True, "effort": "high"}, session_id="s1", _usage_anchor=None,
        _ephemeral_max_output_tokens=777, _ephemeral_reasoning_off=True,
    )
    agent._create_request_openai_client = lambda **kw: route
    agent._close_request_openai_client = lambda client, **kw: setattr(route, "closed", route.closed + 1)
    agent._prepare_messages_for_non_vision_model = lambda messages: messages
    return agent


def _count(agent, tools=None):
    return counted_request_pressure(agent, copy.deepcopy(HISTORY), [{"role": "system", "content": SYSTEM},
                                                                   *copy.deepcopy(HISTORY)], tools or [LOADED])


def test_the_responses_wire_has_a_counter_in_the_table():
    assert PROVIDER_COUNTERS["codex_responses"] == "agent.openai_token_count"


def test_on_openai_the_request_about_to_be_sent_is_counted_by_the_count_endpoint(switched_on):
    route = FakeRoute()
    assert _count(_agent(route)) == route.answer
    [sent] = route.calls
    assert sent["model"] == "gpt-6.1-terra" and sent["instructions"] == SYSTEM
    assert sent["input"] and [t["name"] for t in sent["tools"]] == ["hub_tool"]
    assert sent["reasoning"]["effort"] == "high"
    assert sent["timeout"] == TIMEOUT
    assert route.closed == 1


def test_only_fields_the_count_endpoint_reads_are_sent(switched_on):
    route = FakeRoute()
    _count(_agent(route))
    assert not {"store", "max_output_tokens", "prompt_cache_key", "include", "extra_body", "stream"} & set(
        route.calls[0])


def test_counting_leaves_the_real_request_s_one_shot_settings(switched_on):
    agent = _agent(FakeRoute())
    _count(agent)
    assert (agent._ephemeral_max_output_tokens, agent._ephemeral_reasoning_off) == (777, True)


def test_with_the_count_bound_on_the_input_items_are_shaped_as_messages(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, "compression:\n  provider_token_count: true\n"
               "  provider_token_count_timeout_seconds: 2\n  provider_token_count_bound: true\n")
    route = FakeRoute()
    agent = _agent(route)
    agent._request_bound_anchor = None
    agent._request_bound_pending = None
    agent.context_compressor = SimpleNamespace(threshold_tokens=85_000)
    assert _count(agent) == route.answer
    [sent] = route.calls
    assert sum(agent._request_bound_anchor.shape.parts.values()) == 1 + len(sent["tools"]) + len(sent["input"])


@pytest.mark.parametrize("base_url", ["https://api.x.ai/v1", "https://chatgpt.com/backend-api/codex",
                                      "https://api.openai.com.evil.example/v1", None])
def test_redteam_off_openai_s_own_host_the_estimate_stays(switched_on, base_url):
    route = FakeRoute()
    assert _count(_agent(route, base_url=base_url)) is None
    assert route.calls == []


@pytest.mark.parametrize("error", [TimeoutError("slow"), RuntimeError("boom"), ValueError("bad request")])
def test_redteam_a_failing_count_keeps_the_estimate(switched_on, error):
    route = FakeRoute(error=error)
    assert _count(_agent(route)) is None
    assert route.closed == 1


@pytest.mark.parametrize("answer", [0, -5, "48321", None, True, 3.5])
def test_redteam_an_answer_that_is_not_a_positive_count_keeps_the_estimate(switched_on, answer):
    assert _count(_agent(FakeRoute(answer=answer))) is None
