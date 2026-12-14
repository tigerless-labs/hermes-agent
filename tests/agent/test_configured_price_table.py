"""``pricing.table`` (fork addition): a configured price table is the only source of offline prices; a model not in
it is unknown. Without it, pricing is exactly upstream's."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from agent import configured_prices
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, get_pricing_entry, has_known_pricing

MILLION = 1_000_000
TERRA = {"input": 1_000_000, "output": 5_000_000, "cache_read": 50_000, "cache_write_30m": 1_250_000,
         "cache_write_12h": 2_500_000, "long_context_above": 272_000,
         "long": {"input": 2_000_000, "output": 7_500_000, "cache_read": 100_000, "cache_write_30m": 2_500_000,
                  "cache_write_12h": 5_000_000}}
HAIKU = {"input": 100_000, "output": 500_000, "cache_read": 10_000, "cache_write_5m": 125_000,
         "cache_write_1h": 200_000}
TABLE = {"models": {"openai": {"gpt-6.1-terra": TERRA}, "anthropic": {"claude-haiku-5-5": HAIKU}}}
USAGE = CanonicalUsage(input_tokens=10_000, output_tokens=2_000, cache_read_tokens=50_000, cache_write_tokens=4_000)


def _usd(rate, tokens):
    return Decimal(rate) / MILLION * tokens / MILLION


def _configure(tmp_path, monkeypatch, body):
    (tmp_path / "config.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))


@pytest.fixture
def table_file(tmp_path, monkeypatch):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(TABLE), encoding="utf-8")
    _configure(tmp_path, monkeypatch, f"pricing:\n  table: {path}\nproviders:\n  openai:\n    prompt_cache_ttl: 12h\n")
    return path


def test_a_listed_model_is_priced_from_the_table_at_the_configured_cache_lifetime(table_file):
    cost = estimate_usage_cost("gpt-6.1-terra", USAGE, provider="openai", base_url="https://api.openai.com/v1")
    expected = (_usd(TERRA["input"], 10_000) + _usd(TERRA["output"], 2_000) + _usd(TERRA["cache_read"], 50_000)
                + _usd(TERRA["cache_write_12h"], 4_000))
    assert cost.amount_usd == expected and cost.status == "estimated"


def test_without_a_configured_lifetime_cache_writes_take_the_vendor_s_shortest_lifetime(table_file):
    cost = estimate_usage_cost("claude-haiku-5-5", USAGE, provider="anthropic")
    expected = (_usd(HAIKU["input"], 10_000) + _usd(HAIKU["output"], 2_000) + _usd(HAIKU["cache_read"], 50_000)
                + _usd(HAIKU["cache_write_5m"], 4_000))
    assert cost.amount_usd == expected


def test_a_request_past_the_long_context_line_is_priced_whole_at_the_long_rates(table_file):
    usage = CanonicalUsage(input_tokens=200_000, output_tokens=1_000, cache_read_tokens=80_000)
    cost = estimate_usage_cost("gpt-6.1-terra", usage, provider="openai")
    long = TERRA["long"]
    assert cost.amount_usd == _usd(long["input"], 200_000) + _usd(long["output"], 1_000) + _usd(long["cache_read"],
                                                                                                80_000)


def test_the_table_wins_over_the_bundled_snapshot(table_file):
    entry = get_pricing_entry("claude-haiku-5-5", provider="anthropic")
    assert entry.input_cost_per_million == Decimal(HAIKU["input"]) / MILLION
    assert entry.source == "custom_contract"


@pytest.mark.parametrize("model,provider", [
    ("claude-sonnet-5-5", "anthropic"),
    ("gpt-6.2-astra", "openai"),
    ("gpt-6.1-terra", "anthropic"),
    ("claude-haiku-5-5", "openai"),
])
def test_redteam_a_model_off_the_table_or_under_another_vendor_is_unknown(table_file, model, provider):
    cost = estimate_usage_cost(model, USAGE, provider=provider)
    assert cost.amount_usd is None and cost.status == "unknown"
    assert not has_known_pricing(model, provider=provider)


def test_the_table_may_be_given_inline(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, "pricing:\n  table:\n    models:\n      openai:\n        gpt-6.1-terra:\n"
               "          input: 1000000\n          output: 5000000\n")
    cost = estimate_usage_cost("gpt-6.1-terra", CanonicalUsage(input_tokens=MILLION, output_tokens=MILLION),
                               provider="openai")
    assert cost.amount_usd == Decimal(6)


def test_without_a_table_pricing_is_exactly_upstream_s(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, "model:\n  default: gpt-6.1-terra\n")
    assert configured_prices.configured_table() is None
    entry = get_pricing_entry("claude-haiku-5-5", provider="anthropic")
    assert entry.source == "official_docs_snapshot"


@pytest.mark.parametrize("body", ["pricing:\n  table: /nonexistent/prices.json\n",
                                  "pricing:\n  table: 42\n"])
def test_redteam_a_table_that_cannot_be_read_prices_everything_as_unknown(tmp_path, monkeypatch, body):
    _configure(tmp_path, monkeypatch, body)
    cost = estimate_usage_cost("claude-haiku-5-5", USAGE, provider="anthropic")
    assert cost.amount_usd is None and cost.status == "unknown"


def test_a_changed_table_file_is_read_again(table_file):
    estimate_usage_cost("gpt-6.1-terra", USAGE, provider="openai")
    changed = {"models": {"openai": {"gpt-6.1-terra": {**TERRA, "input": 3_000_000}}}}
    table_file.write_text(json.dumps(changed), encoding="utf-8")
    import os
    os.utime(table_file, (table_file.stat().st_atime, table_file.stat().st_mtime + 5))
    entry = get_pricing_entry("gpt-6.1-terra", provider="openai")
    assert entry.input_cost_per_million == Decimal(3)


FORWARDER = "http://api.openai.com:8083/v1"
NAMED_OPENAI = (f"model:\n  default: gpt-6.1-terra\n  provider: openai\nproviders:\n  openai:\n    base_url: {FORWARDER}\n"
                "    key_env: OPENAI_API_KEY\n    transport: codex_responses\n    prompt_cache_ttl: 12h\n")


@pytest.fixture
def named_openai(tmp_path, monkeypatch):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(TABLE), encoding="utf-8")
    _configure(tmp_path, monkeypatch, f"pricing:\n  table: {path}\n{NAMED_OPENAI}")
    monkeypatch.setenv("OPENAI_API_KEY", "key-of-the-test")


def test_a_route_hermes_resolves_from_a_named_provider_is_priced_under_that_vendor(named_openai):
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider()
    cost = estimate_usage_cost("gpt-6.1-terra", USAGE, provider=runtime["provider"], base_url=runtime["base_url"])
    expected = (_usd(TERRA["input"], 10_000) + _usd(TERRA["output"], 2_000) + _usd(TERRA["cache_read"], 50_000)
                + _usd(TERRA["cache_write_12h"], 4_000))
    assert cost.amount_usd == expected


@pytest.mark.parametrize("base_url", ["https://api.elsewhere.example/v1", "", None])
def test_redteam_a_custom_route_no_named_provider_points_at_stays_unknown(named_openai, base_url):
    cost = estimate_usage_cost("gpt-6.1-terra", USAGE, provider="custom", base_url=base_url)
    assert cost.amount_usd is None and cost.status == "unknown"


def test_redteam_two_named_providers_on_one_host_leave_the_vendor_unknown(tmp_path, monkeypatch):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(TABLE), encoding="utf-8")
    _configure(tmp_path, monkeypatch, f"pricing:\n  table: {path}\n{NAMED_OPENAI}  twin:\n    base_url: {FORWARDER}\n")
    assert estimate_usage_cost("gpt-6.1-terra", USAGE, provider="custom", base_url=FORWARDER).amount_usd is None
