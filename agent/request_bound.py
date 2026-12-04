"""``compression.provider_token_count_bound`` (fork, Lara): count a request only when it could reach the threshold.

With ``compression.provider_token_count`` every request after new content pays a provider count (~0.2 s). Like Claude
Code, the anchor here is the real size of the last request — its usage, or its count — kept with the parts it was
made of (system blocks, tools, messages) and its settings. For the request about to be sent, each part the anchored
one did not have is bounded from above by its UTF-8 length plus a framing allowance (a token covers at least one byte
of rendered text), and the request by an allowance for what the provider adds unseen (the tool-use prompt, the
advisor); with no anchor the whole request is bounded that way. While the bound stays under the compression threshold
the exact count would decide the same, so the bound stands in and nothing is counted; otherwise the request is counted
as before. The summariser's one-time feasibility probe, which runs once a pressure figure first reaches its size, may
so run on a bound before the exact size would have reached it. A new part its bytes cannot bound (media the provider
fetches, a server tool other than the advisor), other settings or another model leave no bound.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

PART_FRAMING_TOKENS = 16
REQUEST_UNSEEN_TOKENS = 2048
INLINE_SOURCES = frozenset({"base64", "text", "content"})
MEDIA_BLOCKS = frozenset({"image", "document"})
SHAPED_FIELDS = ("system", "tools", "messages")


@dataclass(frozen=True)
class RequestShape:
    settings: str
    parts: Counter
    bounds: dict


@dataclass(frozen=True)
class Anchor:
    shape: RequestShape
    tokens: int


def enabled() -> bool:
    try:
        from hermes_cli.config import load_config_readonly
        section = load_config_readonly().get("compression")
    except Exception:
        return False
    return isinstance(section, dict) and section.get("provider_token_count_bound") is True


def shape_of(fields: dict[str, Any]) -> RequestShape:
    settings = _digest("settings", {k: v for k, v in fields.items() if k not in SHAPED_FIELDS})
    parts, bounds = Counter(), {}
    system = fields.get("system")
    for kind, items in (("system", [system] if isinstance(system, str) else system or []),
                        ("tool", fields.get("tools") or []), ("message", fields.get("messages") or [])):
        for item in items:
            canonical = _plain(_without_cache_marks(item))
            key = _digest(kind, canonical)
            parts[key] += 1
            bounds[key] = None if kind == "tool" and _unseen_server_tool(canonical) else _token_bound(canonical)
    return RequestShape(settings, parts, bounds)


def bound_over(anchor: Optional[Anchor], shape: RequestShape) -> Optional[int]:
    """An upper bound on the tokens of ``shape``, from the anchored request when there is one; None when there is none."""
    if anchor is not None and anchor.shape.settings != shape.settings:
        anchor = None
    total, seen = REQUEST_UNSEEN_TOKENS, Counter()
    if anchor is not None:
        total, seen = total + anchor.tokens, anchor.shape.parts
    for key, count in shape.parts.items():
        added = count - seen.get(key, 0)
        if added > 0:
            if shape.bounds[key] is None:
                return None
            total += added * shape.bounds[key]
    return total


def decision_line(agent: Any) -> int:
    """The pressure the compression decision compares with; 0 when there is none to trust."""
    return max(0, int(getattr(getattr(agent, "context_compressor", None), "threshold_tokens", 0) or 0))


def _digest(kind: str, value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(f"{kind}:{raw}".encode("utf-8", "replace")).hexdigest()


def _plain(part: Any) -> Any:
    """A message whose content is one bare text block reads the same as that text (cache marks flip the form)."""
    content = part.get("content") if isinstance(part, dict) else None
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict) \
            and set(content[0]) == {"type", "text"} and content[0]["type"] == "text":
        return {**part, "content": content[0]["text"]}
    return part


def _token_bound(part: Any) -> Optional[int]:
    if _fetched_by_provider(part):
        return None
    return len(json.dumps(part, ensure_ascii=False, default=str).encode("utf-8", "replace")) + PART_FRAMING_TOKENS


def _unseen_server_tool(part: Any) -> bool:
    from agent.anthropic_advisor import ADVISOR_TOOL_TYPE

    kind = part.get("type") if isinstance(part, dict) and "input_schema" not in part else None
    return kind is not None and not _named(kind, {"custom", ADVISOR_TOOL_TYPE})


def _named(kind: Any, names: frozenset | set) -> bool:
    """Whether a block's ``type`` is one of ``names``; a schema's ``type`` may be a list or an object."""
    return isinstance(kind, str) and kind in names


def _fetched_by_provider(value: Any) -> bool:
    if isinstance(value, dict):
        source = value.get("source")
        source_kind = source.get("type") if isinstance(source, dict) else None
        if _named(value.get("type"), MEDIA_BLOCKS) and not _named(source_kind, INLINE_SOURCES):
            return True
        return any(_fetched_by_provider(v) for v in value.values())
    if isinstance(value, list):
        return any(_fetched_by_provider(v) for v in value)
    return False


def _without_cache_marks(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_cache_marks(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_without_cache_marks(v) for v in value]
    return value
