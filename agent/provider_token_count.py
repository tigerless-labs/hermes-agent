"""``compression.provider_token_count`` (fork, Lara): the pre-request pressure check takes the provider's own count.

Real usage arrives only with a response; what was appended since and a transcript a compaction rewrote are estimated
at about half their size on CJK-with-JSON payloads. With the switch on, when the usage anchor does not cover the
request about to be sent, a provider that can count it does so and the figure stands in for real usage. Which
providers count, and how, lives in each provider's own module; every failure keeps the estimate.
"""

from __future__ import annotations

import importlib
import logging
import time
from typing import Any, Optional

from agent import request_bound
from agent.usage_anchor import _anchor_matches

logger = logging.getLogger(__name__)

PROVIDER_COUNTERS = {"anthropic_messages": "agent.anthropic_token_count", "codex_responses": "agent.openai_token_count"}


def _counting_timeout() -> Optional[float]:
    try:
        from hermes_cli.config import load_config_readonly
        section = load_config_readonly().get("compression")
    except Exception:
        return None
    if not isinstance(section, dict) or section.get("provider_token_count") is not True:
        return None
    timeout = section.get("provider_token_count_timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        return None
    return float(timeout)


def _anchor_covers(messages: list[dict[str, Any]], anchor: Any) -> bool:
    if not isinstance(anchor, dict) or not _anchor_matches(messages, anchor):
        return False
    since = messages[int(anchor["base_count"]):]
    return not since or (len(since) == 1 and isinstance(since[0], dict) and since[0].get("role") == "assistant")


def _positive_count(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def counted_request_pressure(agent: Any, messages: list[dict[str, Any]], api_messages: list[dict[str, Any]],
                             tools_for_api: Optional[list[dict[str, Any]]]) -> Optional[int]:
    """The provider's count of the request about to be sent, or None to keep the estimate.

    With ``compression.provider_token_count_bound`` an upper bound stands in for the count while it stays under
    every decision line (see ``agent.request_bound``)."""
    timeout = _counting_timeout()
    counter = PROVIDER_COUNTERS.get(getattr(agent, "api_mode", ""))
    if timeout is None or counter is None:
        return None
    provider = importlib.import_module(counter)
    fields, why = _bounded_request_fields(agent, provider, api_messages, tools_for_api)
    if _anchor_covers(messages, getattr(agent, "_usage_anchor", None)):
        return None
    if fields is not None:
        bound = request_bound.bound_over(getattr(agent, "_request_bound_anchor", None), agent._request_bound_pending[0])
        line = request_bound.decision_line(agent)
        if bound is not None and bound < line:
            logger.info("Provider token count skipped: at most %d tokens, under the %d threshold", bound, line)
            return bound
        why = " (no bound)" if bound is None else f" (bound {bound} reaches the {line} threshold)"
    started = time.monotonic()
    try:
        counted = (provider.count_fields(agent, fields, timeout=timeout) if fields is not None else
                   provider.count_request_tokens(agent, api_messages, tools_for_api, timeout=timeout))
    except Exception as exc:
        logger.warning("Provider token count failed (%s); keeping the estimate", type(exc).__name__)
        return None
    counted = _positive_count(counted)
    if counted is not None:
        logger.info("Provider token count: %d tokens in %.0f ms%s", counted, (time.monotonic() - started) * 1000, why)
        from agent.compaction_tail import record_provider_count
        record_provider_count(agent, counted, api_messages, tools_for_api)
        if fields is not None:
            agent._request_bound_anchor = request_bound.Anchor(agent._request_bound_pending[0], counted)
    return counted


def _bounded_request_fields(agent: Any, provider: Any, api_messages: list[dict[str, Any]],
                            tools_for_api: Optional[list[dict[str, Any]]]) -> tuple[Optional[dict[str, Any]], str]:
    """Build the request once and keep its shape pending for the real usage its response will carry; without a
    shape, why there is none, for the count's log line."""
    agent._request_bound_pending = None
    if not request_bound.enabled():
        return None, " (bound off)"
    try:
        fields = provider.request_fields(agent, api_messages, tools_for_api)
        if fields is None:
            return None, " (no request to shape)"
        agent._request_bound_pending = (request_bound.shape_of(fields), api_messages, tools_for_api)
    except Exception as exc:
        logger.warning("Request shape for the count bound failed (%s: %s); counting", type(exc).__name__, exc)
        return None, f" (no request shape: {type(exc).__name__})"
    return fields, ""


def anchor_request_usage(agent: Any, prompt_tokens: Any) -> None:
    """The real prompt size a response reported anchors the request it answered (bound switch only)."""
    pending, agent._request_bound_pending = getattr(agent, "_request_bound_pending", None), None
    tokens = _positive_count(prompt_tokens)
    if pending is None or tokens is None:
        return
    shape, api_messages, tools_for_api = pending
    agent._request_bound_anchor = request_bound.Anchor(shape, tokens)
    from agent.compaction_tail import record_provider_count
    record_provider_count(agent, tokens, api_messages, tools_for_api)
