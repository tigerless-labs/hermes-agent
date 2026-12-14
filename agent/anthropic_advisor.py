"""Anthropic's advisor tool on the main conversation (Lara fork addition).

The executor model consults a stronger advisor model inside the same Messages request. Off unless an
advisor is on (``configured_advisor_model``); only on the native Anthropic API-key route and for Claude executors.
The advisor's result is opaque (encrypted for newer advisors) and replays verbatim in its place,
because the thinking blocks after it are signed against it. A request can end with ``pause_turn``
while the advisor is still working; it is resent with the partial reply until the advisor answers. Each part is its
own billed request, so the joined reply is accounted as every part's executor passes.
The advisor's tokens are not in the request's top-level usage, so each advisor call is logged on its own line
and recorded as its own row of the session's usage, on the advisor's model under the ``advisor`` task.
"""

import contextlib
import copy
import logging
import threading
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

ADVISOR_TOOL_TYPE = "advisor_20260301"
ADVISOR_TOOL_NAME = "advisor"
ADVISOR_BETA = "advisor-tool-2026-03-01"
ADVISOR_BLOCK_TYPES = frozenset({"server_tool_use", "advisor_tool_result"})
ADVISOR_ITERATION = "advisor_message"
PAUSED = "pause_turn"
DEFAULT_RESUMES = 1
# Anthropic's mid-conversation nudge for executors that under-call the advisor (Haiku only).
NUDGE_TEXT = ("You have not consulted the advisor yet. If the task has a non-obvious design decision or a failure mode "
              "you haven't ruled out, call advisor now before committing to an approach.")
NUDGED_FAMILY = "haiku"
ADVISOR_TASK = "advisor"
ADVISOR_PROVIDER = "anthropic"


_warned_unset_model = threading.Event()
_SWITCH_WORDS = {"true": True, "on": True, "yes": True, "1": True, "false": False, "off": False, "no": False, "0": False}


def _switched(value: Any) -> bool:
    if isinstance(value, str):
        return _SWITCH_WORDS.get(value.strip().lower(), False)
    return bool(value)


def configured_advisor_model(config: Optional[dict]) -> str:
    """The advisor model both advisors use, or "" when none is on.

    ``advisor.enabled`` is the switch: off, no advisor whatever model is written; on, the model must be written by
    hand in ``advisor.model`` (no vendor default is picked), and on without one is logged and attaches nothing.
    A config without the switch keeps the earlier rule: an advisor exactly when a model is written.
    """
    section = (config or {}).get("advisor")
    section = section if isinstance(section, dict) else {}
    model = str(section.get("model") or "").strip()
    if "enabled" not in section:
        return model
    if not _switched(section.get("enabled")):
        return ""
    if not model and not _warned_unset_model.is_set():
        _warned_unset_model.set()
        logger.warning("advisor is switched on but advisor.model is not set; no advisor is attached")
    return model


def advisor_tool(config: Optional[dict]) -> Optional[dict[str, Any]]:
    """The advisor tool definition from ``config["advisor"]``, or None when no advisor is on."""
    section = (config or {}).get("advisor") or {}
    model = configured_advisor_model(config)
    if not model:
        return None
    tool: dict[str, Any] = {"type": ADVISOR_TOOL_TYPE, "name": ADVISOR_TOOL_NAME, "model": model}
    for key in ("max_uses", "max_tokens"):
        if section.get(key):
            tool[key] = int(section[key])
    if section.get("caching"):
        tool["caching"] = {"type": "ephemeral", "ttl": str(section["caching"])}
    return tool


def nudge_turn(config: Optional[dict]) -> int:
    """The assistant turn before which an executor that has not consulted the advisor is nudged; 0 = never."""
    return int(((config or {}).get("advisor") or {}).get("nudge_turn") or 0)


def apply_advisor(kwargs: dict, *, model: str, base_url: Optional[str], is_oauth: bool, tool: Optional[dict],
                  nudge_turn: int = 0, delegated: bool = False) -> None:
    """Add the advisor tool and its beta to built Messages kwargs, in place; nudge an under-calling Haiku."""
    from agent.anthropic_adapter import (
        _beta_header, _common_betas_for_base_url, _is_claude_model, _is_third_party_anthropic_endpoint,
    )
    if not tool or is_oauth or delegated or "tools" not in kwargs:
        return
    if _is_third_party_anthropic_endpoint(base_url) or not _is_claude_model(model):
        return
    kwargs["tools"] = [*kwargs["tools"], dict(tool)]
    headers = dict(kwargs.get("extra_headers") or {})
    current = [b for b in headers.get("anthropic-beta", "").split(",") if b] or _common_betas_for_base_url(base_url)
    kwargs["extra_headers"] = {**headers, **_beta_header([*current, ADVISOR_BETA])}
    if nudge_turn and NUDGED_FAMILY in str(model).lower():
        _nudge(kwargs["messages"], nudge_turn)


def _is_question(message: dict) -> bool:
    content = message.get("content")
    if message.get("role") != "user":
        return False
    return isinstance(content, str) or any(isinstance(b, dict) and b.get("type") != "tool_result" for b in content or [])


def _consulted(message: dict) -> bool:
    return any(isinstance(b, dict) and b.get("type") == "server_tool_use" and b.get("name") == ADVISOR_TOOL_NAME
               for b in message.get("content") or [] if isinstance(message.get("content"), list))


def _nudge(messages: list[dict], turn: int) -> None:
    asked = max((i for i, m in enumerate(messages) if _is_question(m)), default=-1)
    replies = [m for m in messages[asked + 1:] if m.get("role") == "assistant"]
    if len(replies) == turn - 1 and not any(_consulted(m) for m in replies):
        messages.append({"role": "user", "content": NUDGE_TEXT})


def advisor_in(kwargs: dict) -> Optional[dict]:
    return next((t for t in kwargs.get("tools") or [] if isinstance(t, dict) and t.get("type") == ADVISOR_TOOL_TYPE),
                None)


def carries_advice(blocks: list[dict]) -> bool:
    return any(isinstance(b, dict) and b.get("type") in ADVISOR_BLOCK_TYPES for b in blocks)


def replay_server_tool_use(b: dict) -> Optional[dict]:
    if not b.get("id"):
        return None
    return {"type": "server_tool_use", "id": b["id"], "name": b.get("name", ADVISOR_TOOL_NAME), "input": b.get("input") or {}}


def replay_advisor_tool_result(b: dict) -> Optional[dict]:
    if not b.get("tool_use_id") or not isinstance(b.get("content"), dict):
        return None
    return {"type": "advisor_tool_result", "tool_use_id": b["tool_use_id"], "content": copy.deepcopy(b["content"])}


def _wire_blocks(blocks: list[Any]) -> list[dict]:
    from agent.anthropic_message_convert import _sanitize_replay_block, _to_plain_data
    return [clean for b in blocks if (clean := _sanitize_replay_block(_to_plain_data(b))) is not None]


def resume_paused(send: Callable[[dict], Any], kwargs: dict, reply: Any, agent: Any = None) -> Any:
    """Resend a turn the advisor paused, with the partial reply, until it ends; join the parts and their accounting."""
    tool = advisor_in(kwargs)
    if tool is None or getattr(reply, "stop_reason", None) != PAUSED:
        return reply
    parts = [reply]
    while getattr(parts[-1], "stop_reason", None) == PAUSED and len(parts) <= tool.get("max_uses", DEFAULT_RESUMES):
        partial = [b for part in parts for b in part.content]
        parts.append(send({**kwargs, "messages": [*kwargs["messages"],
                                                  {"role": "assistant", "content": _wire_blocks(partial)}]}))
    final = parts[-1]
    final.content = [b for part in parts for b in part.content]
    _join_part_usage(parts, agent)
    return final


@contextlib.contextmanager
def _logged_as(session_id: Optional[str]) -> Iterator[None]:
    """Tag log lines with the request's session on a worker thread that has no session of its own."""
    import hermes_logging
    previous = getattr(hermes_logging._session_context, "session_id", None)
    if session_id:
        hermes_logging.set_session_context(session_id)
    try:
        yield
    finally:
        hermes_logging.set_session_context(previous)


EXECUTOR_ITERATION = "message"
PASS_FIELDS = {"input_tokens": "input_tokens", "output_tokens": "output_tokens",
               "cache_read_input_tokens": "cache_read_tokens", "cache_creation_input_tokens": "cache_write_tokens"}


def _executor_passes(usage: Any) -> list[dict]:
    """The executor passes of an advisor request, or [] when the breakdown is absent, single or malformed."""
    passes = []
    for iteration in getattr(usage, "iterations", None) or []:
        data = iteration if isinstance(iteration, dict) else getattr(iteration, "__dict__", None)
        if not isinstance(data, dict):
            return []
        if data.get("type") != EXECUTOR_ITERATION:
            continue
        counts = {name: data.get(field, 0) for field, name in PASS_FIELDS.items()}
        if not all(_counted(v) for v in counts.values()) or "input_tokens" not in data:
            return []
        passes.append(counts)
    return passes if len(passes) > 1 else []


def _counted(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _part_passes(usage: Any) -> Optional[list[dict]]:
    """A resumed request's part as executor passes: its breakdown when it has several, else its own counts as one
    pass; None when its usage cannot be read."""
    passes = getattr(usage, "executor_passes", None) or _executor_passes(usage)
    if passes:
        return passes
    counts = {name: getattr(usage, field, None) for field, name in PASS_FIELDS.items()}
    counts["cache_read_tokens"] = counts["cache_read_tokens"] or 0
    counts["cache_write_tokens"] = counts["cache_write_tokens"] or 0
    return [counts] if all(_counted(v) for v in counts.values()) else None


def _join_part_usage(parts: list[Any], agent: Any) -> None:
    """Account a resumed request as all of its parts: every part's executor passes and their summed counts, the first
    part's first pass as the context; a part whose usage cannot be read leaves the last part accounted alone."""
    per_part = [_part_passes(getattr(part, "usage", None)) for part in parts]
    if any(part_passes is None for part_passes in per_part):
        return
    passes = [executor_pass for part_passes in per_part for executor_pass in part_passes]
    usage = parts[-1].usage
    for field, name in PASS_FIELDS.items():
        setattr(usage, field, sum(executor_pass[name] for executor_pass in passes))
    usage.executor_passes = passes
    usage.initial_prompt_tokens = _pass_prompt(passes[0])
    usage.initial_cached_tokens = passes[0]["cache_read_tokens"]
    with _logged_as(getattr(agent, "session_id", None)):
        _log_passes(passes, getattr(agent, "log_prefix", ""))


def _log_passes(passes: list[dict], log_prefix: str) -> None:
    logger.info("%sExecutor passes: in/read/write/out=%s", log_prefix, " ".join(
        f"{p['input_tokens']}/{p['cache_read_tokens']}/{p['cache_write_tokens']}/{p['output_tokens']}" for p in passes))


def _pass_prompt(executor_pass: dict) -> int:
    return executor_pass["input_tokens"] + executor_pass["cache_read_tokens"] + executor_pass["cache_write_tokens"]


def mark_executor_passes(reply: Any, log_prefix: str = "") -> None:
    """Expose an advisor request's executor passes: the context engines read the first pass (the request built from
    the transcript, via the field Gemini's long decode uses) and pricing reads each pass."""
    usage = getattr(reply, "usage", None)
    passes = _executor_passes(usage)
    if not passes:
        return
    usage.executor_passes = passes
    if getattr(usage, "initial_prompt_tokens", None) is None:
        usage.initial_prompt_tokens = _pass_prompt(passes[0])
        usage.initial_cached_tokens = passes[0]["cache_read_tokens"]
    _log_passes(passes, log_prefix)


def executor_passes_cost(model: str, usage: Any, *, provider: Optional[str] = None, base_url: Optional[str] = None,
                         api_key: Optional[str] = None) -> Any:
    """Each executor pass priced at its own length, summed; None when the request has no passes to price."""
    from dataclasses import replace
    from decimal import Decimal

    from agent.usage_pricing import CanonicalUsage, estimate_usage_cost
    passes = getattr(usage, "executor_passes", None)
    if not passes:
        return None
    priced = [estimate_usage_cost(model, CanonicalUsage(**p), provider=provider, base_url=base_url, api_key=api_key)
              for p in passes]
    if any(result.amount_usd is None for result in priced):
        return None
    return replace(priced[0], amount_usd=sum((result.amount_usd for result in priced), Decimal(0)))


def account_advisor_usage(reply: Any, agent: Any) -> None:
    """Log each advisor call the reply carries and record it in the agent's session usage."""
    session_id = getattr(agent, "session_id", None)
    with _logged_as(session_id):
        mark_executor_passes(reply, getattr(agent, "log_prefix", ""))
    log_advisor_usage(reply, getattr(agent, "log_prefix", ""), session_id)
    _record_advisor_usage(reply, getattr(agent, "_session_db", None), session_id,
                          getattr(agent, "_anthropic_base_url", None))


def log_advisor_usage(reply: Any, log_prefix: str = "", session_id: Optional[str] = None) -> None:
    with _logged_as(session_id):
        _log_advisor_usage(reply, log_prefix)


def _advisor_calls(reply: Any) -> list[dict]:
    usage = getattr(reply, "usage", None)
    calls = []
    for iteration in getattr(usage, "iterations", None) or []:
        data = iteration if isinstance(iteration, dict) else getattr(iteration, "__dict__", {})
        if data.get("type") == ADVISOR_ITERATION:
            calls.append({"model": str(data.get("model") or "unknown"),
                          "input_tokens": int(data.get("input_tokens") or 0),
                          "output_tokens": int(data.get("output_tokens") or 0),
                          "cache_read_tokens": int(data.get("cache_read_input_tokens") or 0),
                          "cache_write_tokens": int(data.get("cache_creation_input_tokens") or 0)})
    return calls


def _log_advisor_usage(reply: Any, log_prefix: str) -> None:
    for block in getattr(reply, "content", None) or []:
        content = getattr(block, "content", None)
        if getattr(block, "type", None) == "advisor_tool_result" and _field(content, "type") == "advisor_tool_result_error":
            logger.warning("%sAdvisor failed: %s", log_prefix, _field(content, "error_code") or "unknown")
    for call in _advisor_calls(reply):
        logger.info("%sAdvisor call: model=%s in=%d out=%d cache=%d write=%d", log_prefix, call["model"],
                    call["input_tokens"], call["output_tokens"], call["cache_read_tokens"], call["cache_write_tokens"])


def _record_advisor_usage(reply: Any, session_db: Any, session_id: Optional[str], base_url: Optional[str]) -> None:
    """Best-effort, like every auxiliary accounting: a failed write never breaks the turn."""
    if session_db is None or not session_id:
        return
    from agent.usage_pricing import CanonicalUsage, estimate_usage_cost
    for call in _advisor_calls(reply):
        try:
            tokens = {k: v for k, v in call.items() if k != "model"}
            cost = estimate_usage_cost(call["model"], CanonicalUsage(**tokens), provider=ADVISOR_PROVIDER,
                                       base_url=base_url).amount_usd
            session_db.record_auxiliary_usage(
                session_id, ADVISOR_TASK, model=call["model"], billing_provider=ADVISOR_PROVIDER,
                billing_base_url=base_url, estimated_cost_usd=None if cost is None else float(cost), **tokens)
        except Exception:
            logger.debug("Advisor usage recording failed (non-fatal)", exc_info=True)


def carry_iterations(final: Any, accumulated: dict) -> None:
    """Copy the stream's ``usage.iterations`` onto the SDK's final message, which drops it."""
    iterations = ((accumulated or {}).get("usage") or {}).get("iterations")
    usage = getattr(final, "usage", None)
    if iterations and usage is not None and not getattr(usage, "iterations", None):
        setattr(usage, "iterations", iterations)


def iterations_of(event: Any) -> Optional[list]:
    """``usage.iterations`` carried by a stream event (the advisor's tokens arrive on ``message_delta``)."""
    usage = getattr(event, "usage", None)
    iterations = getattr(usage, "iterations", None)
    if iterations is None:
        iterations = (getattr(usage, "model_extra", None) or {}).get("iterations")
    return list(iterations) if iterations else None


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)
