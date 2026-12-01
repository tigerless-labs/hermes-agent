"""``compression.provider_token_count_bound`` (fork, Lara): count a request only when it could reach a decision line.

With ``compression.provider_token_count`` every request after new content pays a provider count (~0.2 s). Like Claude
Code, the anchor here is the real size of the last request — its usage, or its count — kept with the parts it was
made of (system blocks, tools, messages) and its settings. For the request about to be sent, each part the anchored
one did not have is bounded from above by its UTF-8 length plus a framing allowance: a token covers at least one byte
of rendered text. When anchor plus bound stays under every line a decision compares the pressure with (the
compression threshold, and the size at which the summariser's feasibility is first probed), the exact count would
decide the same, so the bound stands in and nothing is counted. A new part its bytes cannot bound (media the provider
fetches), other settings or another model leave no bound, and the request is counted as before.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

PART_FRAMING_TOKENS = 16
INLINE_SOURCES = frozenset({"base64", "text", "content"})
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
            canonical = _without_cache_marks(item)
            key = _digest(kind, canonical)
            parts[key] += 1
            bounds[key] = _token_bound(canonical)
    return RequestShape(settings, parts, bounds)


def bound_over(anchor: Optional[Anchor], shape: RequestShape) -> Optional[int]:
    """An upper bound on the tokens of ``shape`` from the anchored request; None when there is none."""
    if anchor is None or anchor.shape.settings != shape.settings:
        return None
    total = anchor.tokens
    for key, count in shape.parts.items():
        added = count - anchor.shape.parts.get(key, 0)
        if added > 0:
            if shape.bounds[key] is None:
                return None
            total += added * shape.bounds[key]
    return total


def decision_line(agent: Any) -> int:
    """The lowest pressure any pre-request decision compares with; 0 when there is none to trust."""
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH

    lines = [int(getattr(getattr(agent, "context_compressor", None), "threshold_tokens", 0) or 0)]
    if not getattr(agent, "_compression_feasibility_checked", False):
        lines.append(MINIMUM_CONTEXT_LENGTH)
    return min(lines) if all(line > 0 for line in lines) else 0


def _digest(kind: str, value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(f"{kind}:{raw}".encode("utf-8", "replace")).hexdigest()


def _token_bound(part: Any) -> Optional[int]:
    if _fetched_by_provider(part):
        return None
    return len(json.dumps(part, ensure_ascii=False, default=str).encode("utf-8", "replace")) + PART_FRAMING_TOKENS


def _fetched_by_provider(value: Any) -> bool:
    if isinstance(value, dict):
        source = value.get("source")
        if isinstance(source, dict) and source.get("type") not in INLINE_SOURCES:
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
