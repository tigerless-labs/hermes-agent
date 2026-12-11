"""``providers.<name>.prompt_cache_ttl`` (fork addition): Responses requests to OpenAI carry the configured cache
lifetime; without it they carry none, as upstream sends."""

import copy

import pytest

from agent import vendor_prompt_cache as cache
from agent.transports.codex import ResponsesApiTransport

OPENAI = "https://api.openai.com/v1"
FORWARDER = "https://api.openai.com:8443/v1"


def built(base_url=OPENAI):
    return ResponsesApiTransport().build_kwargs(
        model="gpt-6.1-terra", messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        base_url=base_url, session_id="s1")


def config(ttl="30m", provider="openai"):
    return {"providers": {provider: {"base_url": OPENAI, "prompt_cache_ttl": ttl}}}


@pytest.mark.parametrize("base_url", [OPENAI, FORWARDER])
def test_a_configured_ttl_rides_as_the_cache_options_openai_reads(base_url):
    kwargs = built(base_url)
    cache.apply_prompt_cache_ttl(kwargs, provider="openai", base_url=base_url, config=config("12h"))
    assert kwargs["extra_body"]["prompt_cache_options"] == {"ttl": "12h"}
    assert "prompt_cache_options" not in kwargs


def test_an_existing_extra_body_keeps_its_fields():
    kwargs = built()
    kwargs["extra_body"] = {"some_field": 1}
    cache.apply_prompt_cache_ttl(kwargs, provider="openai", base_url=OPENAI, config=config())
    assert kwargs["extra_body"] == {"some_field": 1, "prompt_cache_options": {"ttl": "30m"}}


@pytest.mark.parametrize("cfg,provider,base_url", [
    ({}, "openai", OPENAI),
    (config(ttl=""), "openai", OPENAI),
    (config(provider="other"), "openai", OPENAI),
    (config(), "openai", "https://api.x.ai/v1"),
    (config(), "openai", "https://api.openai.com.evil.example/v1"),
])
def test_without_a_ttl_for_this_provider_on_openai_the_request_is_exactly_what_upstream_builds(cfg, provider, base_url):
    kwargs = built(base_url)
    before = copy.deepcopy(kwargs)
    cache.apply_prompt_cache_ttl(kwargs, provider=provider, base_url=base_url, config=cfg)
    assert kwargs == before


def test_a_named_openai_provider_hermes_resolves_to_custom_still_carries_its_lifetime():
    config = {"providers": {"openai": {"base_url": "http://api.openai.com:8083/v1", "prompt_cache_ttl": "30m"}}}
    kwargs = {"model": "gpt-6.1-terra"}
    cache.apply_prompt_cache_ttl(kwargs, provider="custom", base_url="http://api.openai.com:8083/v1", config=config)
    assert kwargs["extra_body"]["prompt_cache_options"] == {"ttl": "30m"}
