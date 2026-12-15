"""Results a plugin tool declares to be outside content, marked the way web and MCP results are.

A plugin registers a tool with ``external_result``, a callable judging one raw result: True for content
other people wrote (a mailbox, a document), False for the plugin's own answer (an approval is pending).
The mark goes on after oversized results are spilled, so a file holds the result alone and still parses.
Tools registered without it behave as before.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

OPEN_PREFIX = '<untrusted_tool_result source="'
_CLOSE = "\n</untrusted_tool_result>"
_WEB_TOOL = "web_extract"


def is_external(name: str, result: Any) -> bool:
    """True when *name*'s plugin judges *result* to be outside content; a judgement that fails counts as True."""
    from agent.tool_dispatch_helpers import _is_untrusted_tool
    from tools.registry import registry

    entry = registry.get_entry(name) if name else None
    judge = getattr(entry, "external_result", None)
    if judge is None or _is_untrusted_tool(name):
        return False
    try:
        return bool(judge(result))
    except Exception as exc:
        logger.warning("Tool %s could not judge its result (%s); marking it as outside content", name, type(exc).__name__)
        return True


def mark(name: str, content: Any) -> Any:
    """*content* in the block a web result gets, naming *name* as its source."""
    from agent.tool_dispatch_helpers import _is_text_item, _maybe_wrap_untrusted

    if isinstance(content, str):
        block = _maybe_wrap_untrusted(_WEB_TOOL, content)
        return block.replace(f'{OPEN_PREFIX}{_WEB_TOOL}"', f'{OPEN_PREFIX}{name}"', 1) if block != content else content
    if isinstance(content, list):
        return [{**item, "text": mark(name, item["text"])} if _is_text_item(item) else item for item in content]
    return content


def unmarked(content: Any) -> Optional[tuple[str, str, str]]:
    """``(source, content, what follows the mark)`` of a marked string, else None. Content inside a mark
    cannot hold the delimiter, so the first closing one is the engine's."""
    if not isinstance(content, str) or not content.startswith(OPEN_PREFIX):
        return None
    source, _, rest = content[len(OPEN_PREFIX):].partition('">\n')
    _notice, opened, body = rest.partition("\n\n")
    inner, closed, after = body.partition(_CLOSE)
    return (source, inner, after) if opened and closed else None


def plugin_marked(name: str, content: Any) -> Optional[tuple[str, str, str]]:
    """``unmarked(content)`` when *name*'s plugin judges its results; a web or MCP result keeps upstream's wrapper."""
    from tools.registry import registry

    entry = registry.get_entry(name) if name else None
    return unmarked(content) if getattr(entry, "external_result", None) is not None else None


def under_turn_budget(batch: list[dict], enforce: Callable[[], Any]) -> None:
    """Run *enforce* over *batch* with the plugin marks off, then put them back on whatever it left inline."""
    taken: list[tuple[dict, str, str]] = []
    for message in batch:
        found = plugin_marked(message.get("tool_name") or "", message.get("content"))
        if found is not None:
            source, message["content"], after = found
            taken.append((message, source, after))
    try:
        enforce()
    finally:
        for message, source, after in taken:
            message["content"] = f"{mark(source, message['content'])}{after}"
