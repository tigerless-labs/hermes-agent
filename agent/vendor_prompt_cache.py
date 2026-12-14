"""``providers.<name>.prompt_cache_ttl`` (Lara fork addition): the prompt-cache lifetime sent to OpenAI.

OpenAI's Responses API takes the lifetime as ``prompt_cache_options.ttl``, which is not a ``responses.create()``
keyword in the SDK, so it rides in ``extra_body``. Only requests to OpenAI's own host carry it; without the setting
nothing is added and the vendor's default lifetime applies.
"""

from __future__ import annotations

from typing import Any, Optional


def configured_ttl(provider: Optional[str], config: Optional[dict] = None) -> str:
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    providers = (config or {}).get("providers")
    section = providers.get(provider or "") if isinstance(providers, dict) else None
    return str(section.get("prompt_cache_ttl") or "").strip() if isinstance(section, dict) else ""


def apply_prompt_cache_ttl(kwargs: dict, *, provider: Optional[str], base_url: Any,
                           config: Optional[dict] = None) -> None:
    """Add the configured lifetime to built Responses kwargs bound for OpenAI, in place."""
    from agent.transports.codex import _is_openai_api_origin
    if not _is_openai_api_origin(base_url):
        return
    from agent.configured_prices import configured_vendor
    ttl = configured_ttl(configured_vendor(provider, base_url, config), config)
    if not ttl:
        return
    extra_body = kwargs.get("extra_body")
    kwargs["extra_body"] = {**(extra_body if isinstance(extra_body, dict) else {}), "prompt_cache_options": {"ttl": ttl}}
