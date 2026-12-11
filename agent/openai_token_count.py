"""OpenAI's count of a Responses request (``/v1/responses/input_tokens``) for ``compression.provider_token_count``
(fork, Lara).

The request is built the way the main call builds it (same transport, deferred tools declared natively, the
engine's advisor where the main call carries it) without the one-shot settings that belong to the real request; only
the fields the count endpoint reads are sent. Only OpenAI's own host has the endpoint; elsewhere the estimate stays.
The request's pieces are handed to the count bound under the names it reads (``system``, ``messages``, ``tools``)
and sent under the endpoint's own.
"""

from __future__ import annotations

from typing import Any, Optional

BOUND_NAMES = {"instructions": "system", "input": "messages"}
WIRE_NAMES = {shaped: wire for wire, shaped in BOUND_NAMES.items()}
COUNTED_FIELDS = ("model", "instructions", "input", "tools", "tool_choice", "parallel_tool_calls", "reasoning", "text")


def count_request_tokens(agent: Any, api_messages: list[dict[str, Any]], tools_for_api: Optional[list[dict[str, Any]]],
                         *, timeout: float) -> Optional[int]:
    fields = request_fields(agent, api_messages, tools_for_api)
    return None if fields is None else count_fields(agent, fields, timeout=timeout)


def request_fields(agent: Any, api_messages: list[dict[str, Any]],
                   tools_for_api: Optional[list[dict[str, Any]]]) -> Optional[dict[str, Any]]:
    """The fields of the request the count endpoint would read, built as the main call builds them."""
    from agent.transports.codex import _is_openai_api_origin
    base_url = getattr(agent, "base_url", None)
    if not _is_openai_api_origin(base_url) or getattr(agent, "_create_request_openai_client", None) is None:
        return None
    from agent.transports import get_transport
    prepare = getattr(agent, "_prepare_messages_for_non_vision_model", None)
    request = get_transport("codex_responses").build_kwargs(
        model=agent.model, messages=prepare(api_messages) if callable(prepare) else api_messages, tools=tools_for_api,
        reasoning_config=getattr(agent, "reasoning_config", None), session_id=getattr(agent, "session_id", None),
        base_url=base_url, provider=getattr(agent, "provider", None), max_tokens=getattr(agent, "max_tokens", None),
        text_verbosity=getattr(agent, "text_verbosity", None))
    return {BOUND_NAMES.get(key, key): request[key] for key in COUNTED_FIELDS if request.get(key) is not None}


def count_fields(agent: Any, fields: dict[str, Any], *, timeout: float) -> Optional[int]:
    client = agent._create_request_openai_client(reason="token_count")
    try:
        wire = {WIRE_NAMES.get(key, key): value for key, value in fields.items()}
        return client.responses.input_tokens.count(**wire, timeout=timeout).input_tokens
    finally:
        agent._close_request_openai_client(client, reason="token_count_done")
