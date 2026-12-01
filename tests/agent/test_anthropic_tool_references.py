"""A plugin's client tool search on the Anthropic Messages API (tools.anthropic_tool_references): the tools sent
up front never change while tools load, a loaded tool goes out marked defer_loading, and the search's tool_result
names what it loaded with tool_reference blocks alone instead of carrying the definitions."""

import json
from types import SimpleNamespace

import pytest

from agent import anthropic_tool_references as references
from agent.anthropic_adapter import build_anthropic_kwargs
from agent.anthropic_message_convert import _sanitize_tool_id
from agent.responses_tool_search import plain_tools

SEARCH = "load_tools"
NAMESPACE = {"name": "notes", "description": "The notes platform, as this person."}
ARGUMENTS = {"type": "object", "properties": {"note_id": {"type": "integer"}}, "required": ["note_id"]}
NAMES = {"type": "object", "properties": {"names": {"type": "array", "items": {"type": "string"}}},
         "required": ["names"]}
NOTES = {"platforms": {"notes": "Each note belongs to one person."}}


def _function(name, *, description=None, parameters=None, **marks):
    function = {"name": name, "parameters": parameters or ARGUMENTS, **marks}
    if description is not None:
        function["description"] = description
    return {"type": "function", "function": function}


TOOLS = [
    _function(SEARCH, description="Load tools by their names.", parameters=NAMES, tool_search=True),
    _function("terminal", description="Run a command."),
    _function("notes__read_note", defer_loading=True, namespace=NAMESPACE),
    _function("notes__list_notes", defer_loading=True, namespace=NAMESPACE),
]


def _full(name, description="Read one note by its number."):
    return {"name": name, "description": description, "parameters": ARGUMENTS}


def _call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _search(call_id, answer):
    return [{"role": "assistant", "content": "", "tool_calls": [_call(call_id, SEARCH, {"names": ["notes.read_note"]})]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(answer)}]


def _read(call_id):
    return [{"role": "assistant", "content": "", "tool_calls": [_call(call_id, "notes__read_note", {"note_id": 7})]},
            {"role": "tool", "tool_call_id": call_id, "content": "Buy lemons."}]


QUESTION = [{"role": "user", "content": "What does note 7 say?"}]
LOADED = QUESTION + _search("call_s1", {"tools": [_full("notes__read_note")], **NOTES}) + _read("call_r1")


def _kwargs(messages, tools=TOOLS):
    kwargs = build_anthropic_kwargs(model="claude-haiku-5-5", messages=messages, tools=plain_tools(tools, []),
                                    max_tokens=1024, reasoning_config=None)
    references.apply(kwargs, tools, messages)
    return kwargs


def _deferred(kwargs):
    return [tool for tool in kwargs["tools"] if tool.get("defer_loading")]


def _results(kwargs, call_id):
    return [block for message in kwargs["messages"] if isinstance(message["content"], list)
            for block in message["content"]
            if block.get("type") == "tool_result" and block["tool_use_id"] == _sanitize_tool_id(call_id)]


def test_the_tools_sent_up_front_stay_the_same_while_tools_load():
    before, after = _kwargs(QUESTION), _kwargs(LOADED)
    up_front = [tool for tool in after["tools"] if not tool.get("defer_loading")]
    assert up_front == before["tools"]
    assert {tool["name"] for tool in up_front} == {SEARCH, "terminal"}


def test_a_loaded_tool_goes_out_deferred_with_the_definition_its_search_returned():
    tool, = _deferred(_kwargs(LOADED))
    assert tool["name"] == "notes__read_note"
    assert tool["description"] == _full("notes__read_note")["description"]
    assert tool["input_schema"]["properties"] == ARGUMENTS["properties"]
    assert "cache_control" not in tool


def test_nothing_goes_out_deferred_before_a_search_loads_it():
    assert _deferred(_kwargs(QUESTION)) == []


def _message_holding(kwargs, call_id):
    return next(message for message in kwargs["messages"] if isinstance(message["content"], list)
                and any(block.get("tool_use_id") == _sanitize_tool_id(call_id) for block in message["content"]))


def test_the_search_result_holds_only_references_and_the_rest_of_its_answer_follows_it():
    kwargs = _kwargs(LOADED)
    result, = _results(kwargs, "call_s1")
    assert result["content"] == [{"type": "tool_reference", "tool_name": "notes__read_note"}]
    message = _message_holding(kwargs, "call_s1")
    texts = [block for block in message["content"] if block.get("type") == "text"]
    assert [json.loads(block["text"]) for block in texts] == [NOTES]
    kinds = [block["type"] for block in message["content"]]
    assert kinds.index("text") > max(i for i, kind in enumerate(kinds) if kind == "tool_result")
    assert _full("notes__read_note")["description"] not in json.dumps(message)


def test_in_the_exact_request_no_result_mixes_references_with_other_content():
    history = LOADED + _search("call_s2", {"tools": [_full("notes__read_note"), _full("notes__list_notes")], **NOTES})
    kwargs = _kwargs(history)
    results = [block for message in kwargs["messages"] if isinstance(message["content"], list)
               for block in message["content"] if block.get("type") == "tool_result"]
    referencing = [result for result in results if isinstance(result["content"], list)
                   and any(block.get("type") == "tool_reference" for block in result["content"])]
    assert len(referencing) == 2
    assert all({block["type"] for block in result["content"]} == {"tool_reference"} for result in referencing)
    declared = {tool["name"] for tool in kwargs["tools"]}
    assert all(block["tool_name"] in declared for result in referencing for block in result["content"])


def test_a_search_that_loaded_only_tools_adds_no_text():
    kwargs = _kwargs(QUESTION + _search("call_s1", {"tools": [_full("notes__read_note")]}))
    assert [block["type"] for block in _message_holding(kwargs, "call_s1")["content"]] == ["tool_result"]


def test_every_reference_names_a_tool_in_the_tool_array():
    history = LOADED + _search("call_s2", {"tools": [_full("notes__read_note"), _full("notes__list_notes")]})
    kwargs = _kwargs(history)
    declared = {tool["name"] for tool in kwargs["tools"]}
    named = [block["tool_name"] for call_id in ("call_s1", "call_s2") for result in _results(kwargs, call_id)
             for block in result["content"] if block.get("type") == "tool_reference"]
    assert set(named) <= declared and len(named) == 3
    assert [tool["name"] for tool in _deferred(kwargs)] == ["notes__read_note", "notes__list_notes"]


def test_a_later_answer_never_changes_a_tool_already_loaded():
    history = LOADED + _search("call_s2", {"tools": [_full("notes__read_note", description="Changed.")]})
    tool, = _deferred(_kwargs(history))
    assert tool["description"] == _full("notes__read_note")["description"]


@pytest.mark.parametrize("answer", [{"tools": []}, {"error": "unknown tool"},
                                    {"tools": [_full("not_declared_deferred")]}])
def test_a_search_that_loaded_no_declared_tool_keeps_its_answer_as_it_was(answer):
    result, = _results(_kwargs(QUESTION + _search("call_s1", answer)), "call_s1")
    assert result["content"] == json.dumps(answer)


def test_tools_without_marks_are_left_alone():
    plain = [_function("terminal", description="Run a command.")]
    assert _kwargs(QUESTION, plain)["tools"] == build_anthropic_kwargs(
        model="claude-haiku-5-5", messages=QUESTION, tools=plain, max_tokens=1024, reasoning_config=None)["tools"]


def _wired(monkeypatch, *, switch, oauth=False):
    from agent import chat_completion_helpers as helpers

    sent = {}

    def capture(agent, api_messages, tools_for_api, *rest):
        sent["tools"] = tools_for_api
        return build_anthropic_kwargs(model="claude-haiku-5-5", messages=api_messages, tools=tools_for_api,
                                      max_tokens=1024, reasoning_config=None)

    monkeypatch.setattr(helpers, "_build_anthropic_kwargs", capture)
    monkeypatch.setattr(helpers, "_reasoning_config_for_wire", lambda agent: None)
    monkeypatch.setattr(helpers, "effective_request_overrides", lambda agent: {})
    monkeypatch.setattr(references, "load_config_readonly",
                        lambda: {"tools": {"anthropic_tool_references": switch}})
    agent = SimpleNamespace(api_mode="anthropic_messages", tools=TOOLS, _is_anthropic_oauth=oauth)
    return sent, helpers._build_api_kwargs_for_mode(agent, LOADED)


def test_with_the_switch_on_the_anthropic_request_references_loaded_tools(monkeypatch):
    sent, kwargs = _wired(monkeypatch, switch=True)
    assert sent["tools"] == plain_tools(TOOLS, [])
    assert [tool["name"] for tool in _deferred(kwargs)] == ["notes__read_note"]


@pytest.mark.parametrize("switch, oauth", [(False, False), (True, True)])
def test_otherwise_loaded_tools_append_plainly(monkeypatch, switch, oauth):
    sent, kwargs = _wired(monkeypatch, switch=switch, oauth=oauth)
    assert sent["tools"] == plain_tools(TOOLS, LOADED)
    assert _deferred(kwargs) == []
