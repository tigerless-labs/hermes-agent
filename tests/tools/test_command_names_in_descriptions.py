"""``tools.command_names_in_descriptions: false`` keeps slash-command names out of tool schemas.

Upstream's terminal and delegate_task schemas name ``/stop`` and ``/new``. A deployment whose
platform delivers no slash command hands the model names its users cannot type; with the switch off
those names are dropped and every other word stays. Anything else keeps upstream's schemas.
"""

import json
import re

import pytest

import hermes_cli.config as hermes_config
import tools.delegate_tool  # noqa: F401  (registers delegate_task)
import tools.terminal_tool  # noqa: F401  (registers terminal)
from hermes_cli.commands import GATEWAY_KNOWN_COMMANDS
from tools.command_names import DROPPED_FROM_DELEGATE_TASK, DROPPED_FROM_TERMINAL
from tools.registry import registry

TOOLS = ("terminal", "delegate_task")
COMMAND_NAME = re.compile(r"(?<![\w/.:~-])/(" + "|".join(sorted(map(re.escape, GATEWAY_KNOWN_COMMANDS))) + r")\b(?![/.\w-])")


def _definitions(monkeypatch, tools_section) -> dict[str, str]:
    config = {} if tools_section is None else {"tools": tools_section}
    monkeypatch.setattr(hermes_config, "load_config_readonly", lambda: config)
    rendered = {}
    for name in TOOLS:
        monkeypatch.setattr(registry.get_entry(name), "check_fn", None)
        [definition] = registry.get_definitions({name}, quiet=True)
        rendered[name] = json.dumps(definition["function"], ensure_ascii=False, sort_keys=True)
    return rendered


def test_upstream_still_names_the_commands_this_switch_drops(monkeypatch):
    upstream = _definitions(monkeypatch, None)
    assert all(COMMAND_NAME.search(upstream[name]) for name in TOOLS)
    assert DROPPED_FROM_TERMINAL in upstream["terminal"]
    assert DROPPED_FROM_DELEGATE_TASK in upstream["delegate_task"]


@pytest.mark.parametrize("off", [False, "false", "off", " OFF "])
def test_switched_off_no_tool_schema_names_a_command_and_every_other_word_stays(monkeypatch, off):
    upstream = _definitions(monkeypatch, None)
    quiet = _definitions(monkeypatch, {"command_names_in_descriptions": off})
    assert not any(COMMAND_NAME.search(quiet[name]) for name in TOOLS)
    assert quiet["terminal"] == upstream["terminal"].replace(DROPPED_FROM_TERMINAL, "")
    assert quiet["delegate_task"] == upstream["delegate_task"].replace(DROPPED_FROM_DELEGATE_TASK, "")


@pytest.mark.parametrize("section", [{}, {"command_names_in_descriptions": True}, {"command_names_in_descriptions": None},
                                     {"command_names_in_descriptions": "on"}, {"command_names_in_descriptions": ["off"]}])
def test_without_the_switch_or_with_anything_else_upstream_s_schemas_stay(monkeypatch, section):
    assert _definitions(monkeypatch, section) == _definitions(monkeypatch, None)


def test_switched_off_the_terminal_keeps_the_background_wait_wording(monkeypatch):
    import tools.terminal_wait as terminal_wait

    monkeypatch.setattr(hermes_config, "load_config_readonly", lambda: {
        "terminal": {"wait_in_background": True}, "tools": {"command_names_in_descriptions": False}})
    monkeypatch.setattr(registry.get_entry("terminal"), "check_fn", None)
    [definition] = registry.get_definitions({"terminal"}, quiet=True)
    function = definition["function"]
    assert function["parameters"]["properties"]["background"]["description"] == terminal_wait.BACKGROUND_PARAMETER_GUIDANCE
    assert not COMMAND_NAME.search(json.dumps(function, ensure_ascii=False))
