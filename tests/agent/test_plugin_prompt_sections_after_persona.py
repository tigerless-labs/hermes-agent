"""Lara fork: a plugin section can sit right after the persona, inside the stable prefix every session shares, and a
section renderer learns the conversation's chat type."""

from __future__ import annotations

import pytest

from agent import system_prompt
from agent.system_prompt import build_system_prompt, restore_plugin_prompt_sections
from hermes_cli import plugins
from hermes_cli.plugins import PLUGIN_SECTIONS_START, PluginContext, PluginManager, PluginManifest
from run_agent import AIAgent

PERSONA_TEXT = "Speak in short sentences."
MEMORY_TEXT = "Facts about this chat."


def _agent(**extra) -> AIAgent:
    return AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                   provider="openrouter", platform="cli", quiet_mode=True, skip_context_files=True,
                   skip_memory=True, session_id="after-persona-test", **extra)


@pytest.fixture
def sections(monkeypatch):
    monkeypatch.setattr("agent.coding_context.build_coding_workspace_block",
                        lambda cwd=None: "Workspace (snapshot at session start):\n- Root: /pinned")
    calls = []
    manager = PluginManager()
    manager._discovered = True
    ctx = PluginContext(PluginManifest(name="example-plugin", key="example-plugin", source="user"), manager)

    def persona(info):
        calls.append(dict(info))
        return PERSONA_TEXT

    ctx.register_system_prompt_section("example.persona", persona, position="after_persona")
    ctx.register_system_prompt_section("example.memory", MEMORY_TEXT, position="after_memory")
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    return calls


def _identity(agent) -> str:
    return system_prompt._identity_parts(agent, None)[0][0].strip()


def test_a_persona_section_follows_the_identity_inside_the_shared_prefix(sections):
    agent = _agent()
    prompt = build_system_prompt(agent)
    assert prompt.startswith(_identity(agent) + "\n\n" + PLUGIN_SECTIONS_START)
    assert PERSONA_TEXT in agent._cached_system_prompt_static
    assert MEMORY_TEXT not in agent._cached_system_prompt_static
    assert prompt.index(PERSONA_TEXT) < prompt.index(MEMORY_TEXT) < prompt.index("Conversation started:")


def test_a_resumed_prompt_gets_its_persona_section_back_without_rendering_again(sections):
    agent = _agent()
    prompt = build_system_prompt(agent)
    frozen = agent._plugin_system_prompt_sections_snapshot
    resumed = _agent()
    restore_plugin_prompt_sections(resumed, prompt)
    persona = [(s.id, s.content) for s in frozen if s.position == "after_persona"]
    assert [(s.id, s.content) for s in resumed._plugin_system_prompt_sections_snapshot
            if s.position == "after_persona"] == persona == [("example.persona", PERSONA_TEXT)]
    assert len(sections) == 1
    assert system_prompt.build_system_prompt_parts(resumed)["stable"] == agent._cached_system_prompt_static


def test_a_section_frame_quoted_later_in_the_prompt_is_not_taken_for_a_persona_section(monkeypatch):
    monkeypatch.setattr("agent.coding_context.build_coding_workspace_block",
                        lambda cwd=None: "Workspace (snapshot at session start):\n- Root: /pinned")
    monkeypatch.setattr(plugins, "_plugin_manager", PluginManager())
    quoted = plugins.format_system_prompt_sections(
        [plugins.RenderedPluginSystemPromptSection("example.persona", PERSONA_TEXT, "after_persona", "x")])
    agent = _agent()
    prompt = build_system_prompt(agent, system_message="Quoted:\n" + quoted)
    resumed = _agent()
    restore_plugin_prompt_sections(resumed, prompt)
    assert all(s.position != "after_persona" for s in resumed._plugin_system_prompt_sections_snapshot)


@pytest.mark.parametrize("chat_type, expected", [("group", "group"), ("dm", "dm"), (None, "")])
def test_a_section_renderer_learns_the_chat_type(sections, chat_type, expected):
    agent = _agent()
    agent._chat_type = chat_type
    build_system_prompt(agent)
    assert sections[0]["chat_type"] == expected
