"""Lara fork: a plugin's client tool search (``agent.responses_tool_search``) on the Anthropic Messages API without
rewriting the prompt cache (``tools.anthropic_tool_references``).

Off (the default), deferred tools load plainly: once a search loads one, its definition appends to the tool array,
which changes the very front of the prompt and rewrites the whole cache on every load. On, the tool array keeps the
search tool and the tools loaded up front; every tool a search in history loaded follows, marked ``defer_loading``
(outside the cached prefix until referenced), with the definition that search returned first. The search's
``tool_result`` holds only ``tool_reference`` blocks naming what it loaded, which the API expands (it rejects a result
that mixes them with other content); the rest of the search's answer follows as a text block in the same message, so
the history holds no second copy of the definitions. Claude Code OAuth requests,
whose tool names are rewritten, keep the plain loading.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

from agent.anthropic_message_convert import _normalize_tool_input_schema
from agent.responses_tool_search import DEFER_MARK, ToolWire, _definitions_in, _text_of
from hermes_cli.config import load_config_readonly

SWITCH = "anthropic_tool_references"
REFERENCE = "tool_reference"


def applies(agent: Any) -> bool:
    switch = ((load_config_readonly() or {}).get("tools") or {}).get(SWITCH)
    return switch is True and not getattr(agent, "_is_anthropic_oauth", False)


def apply(kwargs: Dict[str, Any], tools: Optional[Iterable[Any]], api_messages: Iterable[Any]) -> None:
    """Append the loaded tools, deferred, to ``kwargs["tools"]`` and point each search result at them."""
    wire = ToolWire.of(tools)
    if not wire.marked:
        return
    loaded = wire.loaded_in(api_messages)
    if not loaded:
        return
    kwargs["tools"] = list(kwargs.get("tools") or []) + [_deferred(wire, definition) for definition in loaded]
    names = {definition["name"] for definition in loaded}
    for message, result in list(_search_results(kwargs.get("messages") or [], wire.search)):
        named = [definition["name"] for definition in _definitions_in(result.get("content"))
                 if definition.get("name") in names]
        if not named:
            continue
        rest = _rest_of(result.get("content"))
        result["content"] = [{"type": REFERENCE, "tool_name": name} for name in dict.fromkeys(named)]
        if rest:
            message["content"].append({"type": "text", "text": rest})


def _deferred(wire: ToolWire, definition: Dict[str, Any]) -> Dict[str, Any]:
    tool = wire.deferred[definition["name"]]
    description, parameters = definition.get("description"), definition.get("parameters")
    return {"name": tool.name, "description": description if isinstance(description, str) else "",
            "input_schema": _normalize_tool_input_schema(parameters if isinstance(parameters, dict) else tool.parameters),
            DEFER_MARK: True}


def _search_results(messages: List[Dict[str, Any]], search: Optional[str]) -> Iterable[Tuple[Dict[str, Any], Dict[str, Any]]]:
    calls: set = set()
    for message in messages:
        for block in message.get("content") if isinstance(message.get("content"), list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and block.get("name") == search:
                calls.add(block.get("id"))
            elif block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                yield message, block


def _rest_of(content: Any) -> str:
    rest = {key: value for key, value in json.loads(_text_of(content)).items() if key != "tools"}
    return json.dumps(rest, ensure_ascii=False) if rest else ""
