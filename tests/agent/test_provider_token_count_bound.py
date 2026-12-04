"""``compression.provider_token_count_bound``: count a request only when it could reach a decision line.

With ``compression.provider_token_count`` on, every request after new content was counted (~0.2 s each). With the
bound on, the anchor is the real size of the last request (its usage, or its count) and the parts it was made of;
each part the request about to be sent adds is bounded from above by its UTF-8 length plus framing. While anchor
plus bound stays under the compression threshold (and, until the summariser was probed, under the size that probes
it) the bound stands in and nothing is counted; otherwise the request is counted as before. Every pressure decision
equals the one the exact count gives. Another model, other settings, a part the provider fetches itself, a response
without usage or a request never anchored leave no bound. Real usage also feeds the tail calibration the counts fed.
"""

from __future__ import annotations

import copy
import json
import random
import re
from types import SimpleNamespace

import pytest

from agent.provider_token_count import anchor_request_usage, counted_request_pressure
from tests.agent.test_provider_token_count import TIMEOUT, _anthropic_agent, _configure

THRESHOLD = 60_000
CJK = re.compile(r"[　-鿿＀-￯]")


class Tokenizer:
    """count_tokens over a fake tokenizer: a CJK character is one token, four other characters are one, plus framing."""

    def __init__(self) -> None:
        self.calls = 0

    def tokens(self, fields: dict) -> int:
        def of(value) -> int:
            text = json.dumps(value, ensure_ascii=False)
            cjk = len(CJK.findall(text))
            return cjk + (len(text) - cjk) // 4 + 3

        system = fields.get("system")
        parts = ([system] if isinstance(system, str) else system or []) + list(fields.get("tools") or []) + list(
            fields.get("messages") or [])
        return sum(of(part) for part in parts)

    def count_tokens(self, **fields):
        self.calls += 1
        fields.pop("timeout")
        return SimpleNamespace(input_tokens=self.tokens(fields))


def _agent(tokenizer: Tokenizer, *, feasibility_checked: bool = True):
    agent = _anthropic_agent(tokenizer)
    agent.context_compressor = SimpleNamespace(context_length=200_000, threshold_tokens=THRESHOLD)
    agent._compression_feasibility_checked = feasibility_checked
    return agent


@pytest.fixture
def bounded(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, "compression:\n  provider_token_count: true\n"
                                      f"  provider_token_count_timeout_seconds: {TIMEOUT}\n"
                                      "  provider_token_count_bound: true\n")


@pytest.fixture
def counting(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, "compression:\n  provider_token_count: true\n"
                                      f"  provider_token_count_timeout_seconds: {TIMEOUT}\n")


def _search_result(rng: random.Random, chars: int) -> str:
    rows, out = [], ""
    while len(out) < chars:
        i = len(rows)
        rows.append({"channel": "C0C2UUL8EH3", "user": f"U0C{rng.randrange(10**7):07d}", "ts": f"1793{i:06d}.2142",
                     "text": f"第{i}条：大家讨论 Lara 的上下文压缩和成本，阈值放在八万五千之下。"})
        out = json.dumps({"messages": rows}, ensure_ascii=False)
    return out[:chars]


class Conversation:
    """A turn growing by tool rounds; each request is checked, sent, and answered with the tokenizer's real usage."""

    def __init__(self, agent, tokenizer: Tokenizer) -> None:
        self.agent, self.tokenizer = agent, tokenizer
        self.messages = [{"role": "user", "content": "搜一下最近大家关于压缩的讨论"}]
        self.tools: list = []

    def api_messages(self) -> list:
        return [{"role": "system", "content": "你是 Lara，公司的 Slack 办公助手。" * 20}, *copy.deepcopy(self.messages)]

    def exact(self) -> int:
        from agent.anthropic_token_count import request_fields

        return self.tokenizer.tokens(request_fields(self.agent, self.api_messages(), self.tools))

    def check(self) -> int:
        return counted_request_pressure(self.agent, self.messages, self.api_messages(), self.tools)

    def answer(self) -> None:
        anchor_request_usage(self.agent, self.exact())

    def tool_round(self, result: str, call: int) -> None:
        self.messages += [
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{call}", "type": "function",
                                                                "function": {"name": "slack__search",
                                                                             "arguments": json.dumps({"q": "压缩"})}}]},
            {"role": "tool", "tool_call_id": f"call_{call}", "content": result}]


def _big(conversation: Conversation, seed: int = 1) -> None:
    """A tool round whose bytes alone reach the threshold while its tokens stay well under it."""
    conversation.tool_round(_search_result(random.Random(seed), THRESHOLD), 900 + seed)
    assert conversation.exact() < THRESHOLD // 2


def test_with_no_anchor_the_whole_request_is_bounded_and_stands_in_far_under_the_threshold(bounded):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    figure = conversation.check()
    assert tokenizer.calls == 0
    assert conversation.exact() <= figure < THRESHOLD


def test_with_no_anchor_a_whole_request_bound_that_could_reach_the_threshold_is_counted(bounded):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    _big(conversation)
    assert conversation.check() == conversation.exact()
    assert tokenizer.calls == 1


def test_far_under_the_threshold_the_bound_stands_in_and_is_never_under_the_exact_count(bounded):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    _big(conversation)
    conversation.check()
    conversation.answer()
    conversation.tool_round("第一条：阈值放在八万五千之下。" * 20, 1)
    figure = conversation.check()
    assert tokenizer.calls == 1
    assert conversation.exact() <= figure < THRESHOLD


def test_a_bound_that_could_reach_the_threshold_is_replaced_by_the_count(bounded):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    conversation.check()
    conversation.answer()
    _big(conversation)
    assert conversation.check() == conversation.exact()
    assert tokenizer.calls == 1


def test_a_message_whose_cache_mark_moved_is_not_new(bounded):
    from agent.request_bound import shape_of

    marked = {"role": "user", "content": [{"type": "text", "text": "hi" * 500, "cache_control": {"type": "ephemeral"}}]}
    plain = {"role": "user", "content": "hi" * 500}
    assert shape_of({"model": "m", "messages": [marked]}).parts == shape_of({"model": "m", "messages": [plain]}).parts
@pytest.mark.parametrize("seed", range(6))
def test_every_pressure_decision_equals_the_exact_count_s_and_far_fewer_counts_are_made(bounded, seed):
    rng = random.Random(seed)
    tokenizer = Tokenizer()
    agent = _agent(tokenizer)
    conversation = Conversation(agent, tokenizer)
    checks = 0
    for call in range(200):
        figure = conversation.check()
        checks += 1
        exact = conversation.exact()
        assert (figure >= THRESHOLD) == (exact >= THRESHOLD)
        assert figure >= exact
        if exact >= THRESHOLD:
            break
        conversation.answer()
        conversation.tool_round(_search_result(rng, rng.choice([200, 2_000, 8_000])), call)
        if rng.random() < 0.2:
            conversation.tools.append({"type": "function", "function": {
                "name": f"hub__tool_{call}", "description": "读取平台的记录。" * rng.randrange(1, 30),
                "parameters": {"type": "object", "properties": {}}}})
    assert exact >= THRESHOLD
    assert tokenizer.calls < checks / 2


def test_without_the_bound_every_request_after_new_content_is_counted_as_before(counting):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    for call in range(3):
        conversation.check()
        conversation.answer()
        conversation.tool_round("一条结果", call)
    assert tokenizer.calls == 3


def test_a_bound_past_the_summariser_s_probe_size_still_stands_in_under_the_threshold(bounded):
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH

    tokenizer = Tokenizer()
    agent = _agent(tokenizer, feasibility_checked=False)
    agent.context_compressor.threshold_tokens = MINIMUM_CONTEXT_LENGTH * 4
    conversation = Conversation(agent, tokenizer)
    conversation.tool_round(_search_result(random.Random(2), MINIMUM_CONTEXT_LENGTH), 1)
    figure = conversation.check()
    assert tokenizer.calls == 0
    assert conversation.exact() < MINIMUM_CONTEXT_LENGTH <= figure < agent.context_compressor.threshold_tokens


def test_a_count_anchors_the_request_like_real_usage(bounded):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    _big(conversation)
    conversation.check()
    conversation.tool_round("一条结果", 1)
    conversation.check()
    assert tokenizer.calls == 1


def test_real_usage_still_feeds_the_tail_calibration(bounded):
    tokenizer = Tokenizer()
    agent = _agent(tokenizer)
    conversation = Conversation(agent, tokenizer)
    conversation.check()
    conversation.answer()
    assert agent.context_compressor._provider_count_last[0] == conversation.exact()


def _anchored_big(tokenizer: Tokenizer):
    agent = _agent(tokenizer)
    conversation = Conversation(agent, tokenizer)
    _big(conversation)
    conversation.check()
    conversation.answer()
    conversation.tool_round("一条结果", 1)
    return agent, conversation


def test_redteam_another_model_does_not_borrow_the_anchor(bounded):
    tokenizer = Tokenizer()
    agent, conversation = _anchored_big(tokenizer)
    agent.model = "claude-sonnet-5-5"
    assert conversation.check() == conversation.exact() and tokenizer.calls == 2


def test_redteam_other_settings_do_not_borrow_the_anchor(bounded):
    tokenizer = Tokenizer()
    agent, conversation = _anchored_big(tokenizer)
    agent.reasoning_config = {"enabled": True, "effort": "high"}
    conversation.check()
    assert tokenizer.calls == 2


def test_the_same_model_and_settings_do_borrow_it(bounded):
    tokenizer = Tokenizer()
    _, conversation = _anchored_big(tokenizer)
    conversation.check()
    assert tokenizer.calls == 1


def test_redteam_a_part_the_provider_fetches_itself_leaves_no_bound(bounded):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    conversation.messages.append({"role": "user", "content": [
        {"type": "text", "text": "看这张图"},
        {"type": "image_url", "image_url": {"url": "https://files.example/huge.png"}}]})
    conversation.check()
    assert tokenizer.calls == 1


def test_redteam_a_server_tool_other_than_the_advisor_leaves_no_bound():
    from agent.request_bound import bound_over, shape_of

    base = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    advisor = {"type": "advisor_20260301", "name": "advisor", "model": "claude-sonnet-5-5"}
    searcher = {"type": "web_search_20250305", "name": "web_search"}
    custom = {"name": "t", "input_schema": {"type": "object", "properties": {}}}
    assert bound_over(None, shape_of({**base, "tools": [custom, advisor]})) is not None
    assert bound_over(None, shape_of({**base, "tools": [custom, searcher]})) is None


def test_redteam_a_response_without_usage_leaves_no_anchor(bounded):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    conversation.check()
    anchor_request_usage(conversation.agent, None)
    assert getattr(conversation.agent, "_request_bound_anchor", None) is None


def test_redteam_a_count_that_fails_near_the_line_keeps_the_estimate(bounded):
    tokenizer = Tokenizer()
    agent = _agent(tokenizer)

    def refuse(**_fields):
        raise TimeoutError

    agent._anthropic_client = SimpleNamespace(messages=SimpleNamespace(count_tokens=refuse))
    conversation = Conversation(agent, tokenizer)
    _big(conversation)
    assert conversation.check() is None


def test_with_no_anchor_lara_s_request_shape_is_bounded():
    """System prompt as cache-marked text blocks, a tool whose schema has a parameter named ``source``, the advisor."""
    from agent.request_bound import bound_over, shape_of

    fields = {
        "model": "claude-haiku-5-5",
        "system": [{"type": "text", "text": "你是 Lara。" * 200, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                   {"type": "text", "text": "公司的平台经中枢调用。"}],
        "tools": [{"name": "customer_service__add_source", "description": "加一个知识来源",
                   "input_schema": {"type": "object", "properties": {"source": {"type": "string"},
                                                                     "kind": {"type": "string"}}}},
                  {"type": "advisor_20260301", "name": "advisor", "model": "claude-sonnet-5-5", "max_uses": 2}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi",
                                                   "cache_control": {"type": "ephemeral"}}]}],
    }
    assert bound_over(None, shape_of(fields)) is not None


def test_redteam_media_the_provider_fetches_still_leaves_no_bound():
    from agent.request_bound import bound_over, shape_of

    for source in ({"type": "url", "url": "https://files.example/a.pdf"}, {"type": "file", "file_id": "file_1"}):
        for block in ("image", "document"):
            fields = {"model": "m", "messages": [{"role": "user", "content": [{"type": block, "source": source}]}]}
            assert bound_over(None, shape_of(fields)) is None


SCHEMA_TYPES = [["string", "null"], {"anyOf": [{"type": "string"}]}, "object"]


@pytest.mark.parametrize("schema_type", SCHEMA_TYPES, ids=["list", "object", "string"])
def test_a_tool_schema_whose_type_is_not_a_name_is_bounded(schema_type):
    from agent.request_bound import bound_over, shape_of

    tool = {"name": "airtable__analyze_table", "description": "分析表",
            "input_schema": {"type": "object", "properties": {
                "filter": {"type": schema_type}, "source": {"type": schema_type},
                "content": [{"type": schema_type}]}}}
    assert bound_over(None, shape_of({"model": "m", "tools": [tool],
                                      "messages": [{"role": "user", "content": "hi"}]})) is not None


def test_a_first_request_with_such_a_tool_is_not_counted(bounded):
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    conversation.tools.append({"type": "function", "function": {
        "name": "airtable__analyze_table", "description": "分析表",
        "parameters": {"type": "object", "properties": {"filter": {"type": ["string", "null"]}}}}})
    figure = conversation.check()
    assert tokenizer.calls == 0
    assert conversation.exact() <= figure


def test_every_count_line_says_why_the_request_was_counted(bounded, caplog, monkeypatch):
    import logging

    from agent import request_bound

    caplog.set_level(logging.INFO, logger="agent.provider_token_count")
    tokenizer = Tokenizer()
    conversation = Conversation(_agent(tokenizer), tokenizer)
    _big(conversation)
    conversation.check()
    monkeypatch.setattr(request_bound, "shape_of", lambda fields: (_ for _ in ()).throw(TypeError("unhashable")))
    conversation.tool_round("一条结果", 2)
    conversation.check()
    counted = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Provider token count:")]
    assert len(counted) == 2
    assert "threshold)" in counted[0] and "(no request shape: TypeError)" in counted[1]
