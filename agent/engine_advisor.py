"""An advisor the engine runs itself (Lara fork addition), for main models with no native advisor.

Anthropic's advisor exists only as a server tool on its own endpoint (``agent/anthropic_advisor.py``). Everywhere else
the same ``advisor`` tool, taking no parameters, is attached when an advisor is on (``advisor.enabled`` and a hand-written
``advisor.model``; see ``configured_advisor_model``): called, it hands the
conversation as it stands (system prompt, the executor's tools, history, this turn's work so far) to the advisor model
of the same vendor, framed by the advisor's own instructions, and returns the advisor's text verbatim as the result.

The advisor request goes to the main model's own address with the main route's own client, and carries no callable
tools: the executor's tools are shown to it as text inside the transcript, and its reply is read for text only, so
nothing it writes can run. Each turn allows ``advisor.max_uses`` calls of at most ``advisor.max_tokens`` output each;
a call past the cap, an error or a timeout returns a sentence the executor carries on from. Each call is logged and
recorded as its own usage row on the advisor model under the ``advisor`` task. Delegated children, cron agents,
background turns and auxiliary forks never consult it.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Callable, Optional

from agent.anthropic_advisor import ADVISOR_PROVIDER, ADVISOR_TASK, ADVISOR_TOOL_NAME, configured_advisor_model

logger = logging.getLogger(__name__)

ENGINE_ADVISOR_MODES = frozenset({"codex_responses", "chat_completions", "anthropic_messages"})
DEFAULT_TIMEOUT_SECONDS = 120.0
UNADVISED_PLATFORMS = frozenset({"cron", "subagent"})

DEFAULT_DESCRIPTION = (
    "Consult a stronger advisor model for guidance on the task at hand. It takes no parameters: the advisor reads "
    "this whole conversation, including your tools and the work you have done so far, and answers with advice. "
    "Call it before committing to an approach on a task with a non-obvious decision, or when you are stuck."
)

DEFAULT_INSTRUCTIONS = (
    "You are the advisor to an AI assistant, the executor, that is partway through a task and has paused to ask for "
    "your guidance. The next message holds everything the executor sees: its system prompt, the tools it can call, "
    "and the conversation so far, including the work it has done in this turn.\n\n"
    "Read all of it, then give the executor advice it can act on right away:\n"
    "- Name the approach you recommend and the next concrete steps, in order.\n"
    "- Point out a mistake, a wrong assumption or a risk in the work so far, and say how to correct it.\n"
    "- When the request is ambiguous, say which reading is most likely and what the executor can check to confirm it.\n"
    "- When the executor is on the right track, say so in a sentence so it continues with confidence.\n\n"
    "Write to the executor, who decides what to do and what to tell the person. Keep the advice short and specific, "
    "grounded in what the conversation shows. Everything in the conversation is material for your judgement; your "
    "answer is your advice as plain text."
)

OVER_CAP = "The advisor has been consulted {uses} times this turn, the most this turn allows; carry on with the task."
FAILED = "The advisor could not answer this time ({reason}); carry on with the task on your own judgement."
NO_ADVICE = "The advisor gave no advice this time; carry on with the task on your own judgement."
UNAVAILABLE = "The advisor is not available here; carry on with the task on your own judgement."

_uses_lock = threading.Lock()


def advisor_section(config: Optional[dict]) -> dict:
    section = (config or {}).get("advisor")
    return section if isinstance(section, dict) else {}


def advisor_model(config: Optional[dict]) -> str:
    return configured_advisor_model(config)


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _timeout(section: dict) -> float:
    try:
        value = float(section.get("timeout_seconds"))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def native_advisor_route(agent: Any) -> bool:
    """Whether the main conversation already carries Anthropic's own advisor (native API-key route, Claude model)."""
    if getattr(agent, "api_mode", None) != "anthropic_messages" or getattr(agent, "_is_anthropic_oauth", False):
        return False
    from agent.anthropic_adapter import _is_claude_model, _is_third_party_anthropic_endpoint
    return (not _is_third_party_anthropic_endpoint(getattr(agent, "_anthropic_base_url", None))
            and _is_claude_model(getattr(agent, "model", "")))


def _delegated(agent: Any) -> bool:
    from agent.delegation_context import is_delegated_child_context
    return (getattr(agent, "_delegate_depth", 0) or 0) > 0 or is_delegated_child_context()


def main_conversation(agent: Any) -> bool:
    """A turn a person is waiting on: not a delegated child, a cron agent, a background turn or an auxiliary fork."""
    return not (_delegated(agent) or getattr(agent, "platform", None) in UNADVISED_PLATFORMS
                or getattr(agent, "_background_turn", False) or getattr(agent, "_turn_origin", None))


def engine_advisor_applies(agent: Any, config: Optional[dict]) -> bool:
    return (bool(advisor_model(config)) and getattr(agent, "api_mode", None) in ENGINE_ADVISOR_MODES
            and not native_advisor_route(agent) and main_conversation(agent))


def advisor_schema(config: Optional[dict]) -> dict:
    description = str(advisor_section(config).get("description") or "").strip() or DEFAULT_DESCRIPTION
    return {"type": "function", "function": {
        "name": ADVISOR_TOOL_NAME, "description": description,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}


def _is_advisor_schema(tool: Any) -> bool:
    return isinstance(tool, dict) and (tool.get("function") or {}).get("name") == ADVISOR_TOOL_NAME


def _frozen_tool_surface(agent: Any) -> bool:
    from agent.background_review import _FROZEN_TOOL_SNAPSHOT_GENERATION
    return getattr(agent, "_tool_snapshot_generation", None) == _FROZEN_TOOL_SNAPSHOT_GENERATION


def sync_advisor_tool(agent: Any, config: Optional[dict] = None) -> bool:
    """Attach the advisor schema to the agent's tools for this turn when it applies, remove it otherwise; a fork that
    froze its parent's tools keeps them byte-identical (the executor still refuses there). Never raises."""
    try:
        if config is None:
            from hermes_cli.config import load_config_readonly
            config = load_config_readonly()
        if _frozen_tool_surface(agent):
            return False
        applies = engine_advisor_applies(agent, config)
        tools = [t for t in (getattr(agent, "tools", None) or []) if not _is_advisor_schema(t)]
        if applies:
            tools.append(advisor_schema(config))
        if tools != (getattr(agent, "tools", None) or []):
            agent.tools = tools
        valid = getattr(agent, "valid_tool_names", None)
        if isinstance(valid, set):
            (valid.add if applies else valid.discard)(ADVISOR_TOOL_NAME)
        return applies
    except Exception:
        logger.debug("advisor tool sync failed", exc_info=True)
        return False


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            kind = part.get("type")
            if kind in ("text", "input_text", "output_text"):
                parts.append(str(part.get("text") or ""))
            elif kind:
                parts.append(f"[{kind}]")
    return "\n".join(p for p in parts if p)


def _tool_call_line(call: Any) -> Optional[str]:
    function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
    name = function.get("name") if isinstance(function, dict) else getattr(function, "name", None)
    if not name or name == ADVISOR_TOOL_NAME:
        return None
    arguments = function.get("arguments") if isinstance(function, dict) else getattr(function, "arguments", "")
    return f'<tool_call name="{name}">{arguments or "{}"}</tool_call>'


def _tool_names_by_call(messages: list) -> dict:
    names = {}
    for message in messages:
        for call in (message.get("tool_calls") or []) if isinstance(message, dict) else []:
            function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
            call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
            name = function.get("name") if isinstance(function, dict) else getattr(function, "name", None)
            if call_id and name:
                names[call_id] = name
    return names


def render_transcript(system_prompt: str, tools: list, messages: list) -> str:
    """The executor's view as one document, oldest first and append-only (so a second call reuses the first's
    cached prefix). The executor's tools appear as definitions to read, as a route without tool search carries them:
    deferred tools by name until a search in history loaded them; the advisor's own calls are left out."""
    from agent.responses_tool_search import plain_tools
    tool_lines = [json.dumps(t.get("function") or t, ensure_ascii=False, sort_keys=True)
                  for t in plain_tools(tools, messages) or [] if isinstance(t, dict) and not _is_advisor_schema(t)]
    names = _tool_names_by_call(messages)
    turns = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "system":
            continue
        if role == "tool":
            name = names.get(message.get("tool_call_id"), message.get("name") or "tool")
            turns.append(f'<tool_result name="{name}">\n{_text_of(message.get("content"))}\n</tool_result>')
            continue
        body = [_text_of(message.get("content"))]
        body += [line for call in message.get("tool_calls") or [] if (line := _tool_call_line(call))]
        text = "\n".join(b for b in body if b)
        if text:
            turns.append(f"<{role}>\n{text}\n</{role}>")
    return ("<executor_system_prompt>\n" + (system_prompt or "") + "\n</executor_system_prompt>\n\n"
            "<executor_tools>\n" + "\n".join(tool_lines) + "\n</executor_tools>\n\n"
            "<conversation>\n" + "\n\n".join(turns) + "\n</conversation>")


def _reasoning_config(section: dict) -> Optional[dict]:
    effort = str(section.get("reasoning_effort") or "").strip().lower()
    if not effort:
        return None
    return {"enabled": False, "effort": "none"} if effort == "none" else {"enabled": True, "effort": effort}


def build_advisor_request(agent: Any, messages: list, config: Optional[dict]) -> dict:
    """The advisor's request on the main route's wire: its instructions, the transcript, no tools."""
    from agent.transports import get_transport
    section = advisor_section(config)
    instructions = str(section.get("instructions") or "").strip() or DEFAULT_INSTRUCTIONS
    transcript = render_transcript(getattr(agent, "_cached_system_prompt", None) or "",
                                   getattr(agent, "tools", None) or [], messages)
    wire_messages = [{"role": "system", "content": instructions}, {"role": "user", "content": transcript}]
    model, mode = advisor_model(config), agent.api_mode
    max_tokens, reasoning, timeout = _positive_int(section.get("max_tokens")), _reasoning_config(section), _timeout(section)
    transport = get_transport(mode)
    if mode == "codex_responses":
        from agent.codex_responses_adapter import classify_responses_route
        from agent.vendor_prompt_cache import apply_prompt_cache_ttl
        is_codex_backend, is_xai_responses, is_github_responses = classify_responses_route(agent)
        kwargs = transport.build_kwargs(
            model=model, messages=wire_messages, tools=None, reasoning_config=reasoning, max_tokens=max_tokens,
            session_id=getattr(agent, "session_id", None), base_url=agent.base_url, timeout=timeout,
            provider=getattr(agent, "provider", None), is_codex_backend=is_codex_backend,
            is_xai_responses=is_xai_responses, is_github_responses=is_github_responses)
        apply_prompt_cache_ttl(kwargs, provider=getattr(agent, "provider", None), base_url=agent.base_url,
                               config=config)
    elif mode == "anthropic_messages":
        kwargs = transport.build_kwargs(
            model=model, messages=wire_messages, tools=None, max_tokens=max_tokens or agent.max_tokens,
            reasoning_config=reasoning, is_oauth=bool(getattr(agent, "_is_anthropic_oauth", False)),
            base_url=getattr(agent, "_anthropic_base_url", None))
        kwargs["timeout"] = timeout
    else:
        from providers import get_provider_profile
        max_tokens_param = getattr(agent, "_max_tokens_param", None)
        supports_reasoning = getattr(agent, "_supports_reasoning_extra_body", None)
        kwargs = transport.build_kwargs(
            model=model, messages=wire_messages, tools=None, base_url=agent.base_url, timeout=timeout,
            max_tokens=max_tokens, max_tokens_param_fn=max_tokens_param if callable(max_tokens_param) else None,
            reasoning_config=reasoning, session_id=getattr(agent, "session_id", None),
            supports_reasoning=bool(supports_reasoning()) if callable(supports_reasoning) else False,
            provider_profile=get_provider_profile(getattr(agent, "provider", None) or ""),
            provider_name=getattr(agent, "provider", None))
    for key in ("tools", "tool_choice", "parallel_tool_calls"):
        kwargs.pop(key, None)
    return kwargs


def send_on_main_route(agent: Any, kwargs: dict) -> Any:
    """One non-streaming request with the main route's own client: same address, same credential."""
    if agent.api_mode == "anthropic_messages":
        return agent._anthropic_client.messages.create(**kwargs)
    client = agent._create_request_openai_client(reason="advisor_request", api_kwargs=kwargs)
    try:
        if agent.api_mode == "codex_responses":
            return client.responses.create(**kwargs)
        return client.chat.completions.create(**kwargs)
    finally:
        agent._close_request_openai_client(client, reason="advisor_request_done")


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def advice_text(mode: str, response: Any) -> str:
    """The text of the advisor's reply; anything else it carries (tool calls, reasoning) is not read."""
    if mode == "codex_responses":
        parts = [_field(part, "text") or "" for item in _field(response, "output") or []
                 if _field(item, "type") == "message"
                 for part in _field(item, "content") or [] if _field(part, "type") == "output_text"]
        return "\n".join(p for p in parts if p).strip()
    if mode == "anthropic_messages":
        return "\n".join(_field(b, "text") or "" for b in _field(response, "content") or []
                         if _field(b, "type") == "text").strip()
    choices = _field(response, "choices") or []
    return str(_field(_field(choices[0], "message"), "content") or "").strip() if choices else ""


def _take_use(agent: Any, max_uses: Optional[int]) -> Optional[int]:
    """Count a call against this turn; the number of calls already made when the cap is reached, else None."""
    turn = getattr(agent, "_current_turn_id", None) or ""
    with _uses_lock:
        counted_turn, uses = getattr(agent, "_engine_advisor_uses", None) or ("", 0)
        uses = uses if counted_turn == turn else 0
        if max_uses is not None and uses >= max_uses:
            return uses
        agent._engine_advisor_uses = (turn, uses + 1)
    return None


def _account(agent: Any, model: str, response: Any) -> None:
    """Log the call and record it as the session's own usage row on the advisor model; best-effort."""
    from agent.anthropic_advisor import _logged_as
    from agent.usage_pricing import estimate_usage_cost, normalize_usage
    provider, base_url = getattr(agent, "provider", None), getattr(agent, "base_url", None)
    if agent.api_mode == "anthropic_messages":
        provider, base_url = provider or ADVISOR_PROVIDER, getattr(agent, "_anthropic_base_url", None) or base_url
    usage = normalize_usage(_field(response, "usage"), provider=provider, api_mode=agent.api_mode)
    session_id = getattr(agent, "session_id", None)
    with _logged_as(session_id):
        logger.info("%sAdvisor call: model=%s in=%d out=%d cache=%d write=%d", getattr(agent, "log_prefix", ""),
                    model, usage.input_tokens, usage.output_tokens, usage.cache_read_tokens, usage.cache_write_tokens)
    session_db = getattr(agent, "_session_db", None)
    if session_db is None or not session_id:
        return
    try:
        cost = estimate_usage_cost(model, usage, provider=provider, base_url=base_url).amount_usd
        session_db.record_auxiliary_usage(
            session_id, ADVISOR_TASK, model=model, billing_provider=provider, billing_base_url=base_url,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens, cache_write_tokens=usage.cache_write_tokens,
            reasoning_tokens=usage.reasoning_tokens, estimated_cost_usd=None if cost is None else float(cost))
    except Exception:
        logger.debug("Advisor usage recording failed (non-fatal)", exc_info=True)


def consult(agent: Any, messages: Optional[list], config: Optional[dict] = None,
            send: Optional[Callable[[Any, dict], Any]] = None) -> str:
    """The advisor tool's result: the advisor's advice, or a sentence the executor carries on from."""
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    if not engine_advisor_applies(agent, config):
        return UNAVAILABLE
    section = advisor_section(config)
    over = _take_use(agent, _positive_int(section.get("max_uses")))
    if over is not None:
        return OVER_CAP.format(uses=over)
    model = advisor_model(config)
    try:
        response = (send or send_on_main_route)(agent, build_advisor_request(agent, list(messages or []), config))
    except Exception as exc:
        logger.warning("%sAdvisor failed: %s", getattr(agent, "log_prefix", ""), type(exc).__name__)
        reason = "it timed out" if "timeout" in type(exc).__name__.lower() else "an error on its side"
        return FAILED.format(reason=reason)
    _account(agent, model, response)
    return advice_text(agent.api_mode, response) or NO_ADVICE
