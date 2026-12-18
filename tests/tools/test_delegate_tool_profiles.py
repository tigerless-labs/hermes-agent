"""Delegation by agent profile (fork addition, off unless ``agent_profiles.dir`` is set)."""

import copy
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agent import agent_profiles as ap
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tools import delegate_tool
from tools import delegate_tool_profiles as dp

GOAL = "Find the list price of the student health plan"
ROLES = {"worker": {"model": "claude-sonnet-5-5", "reasoning_effort": "low"}}
KNOWN = {"web_search", "read_file", "terminal"}
DELEGATION = {"provider": "anthropic", "model": "claude-haiku-5-5"}
CREDS = {"model": "claude-haiku-5-5", "provider": "anthropic", "base_url": "https://api.anthropic.com",
         "api_key": "test-key", "api_mode": "anthropic_messages"}


def _profile(pid, identity, description="Looks things up.", tools=("web_search",), schema=None):
    return ap.AgentProfile(pid, pid.title(), description, identity, "worker", tuple(tools), (), ("Placeholder.",),
                           schema)


LOADED = ap.LoadedProfiles({
    "researcher": _profile("researcher", ap.SPEAKER),
    "summariser": _profile("summariser", ap.NO_IDENTITY, "Summarises.", ("submit_result",)),
})
SETTINGS = ap.Settings(Path("/profiles"), ROLES, {})


def _parent():
    parent = MagicMock()
    parent.model = "claude-haiku-5-5"
    parent._delegate_depth = 0
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    return parent


def _overrides(monkeypatch, profiles):
    monkeypatch.setattr(delegate_tool, "_load_config", lambda: DELEGATION)
    monkeypatch.setattr(delegate_tool, "_profiles", lambda: profiles)
    return delegate_tool._build_dynamic_schema_overrides()


def test_with_profiles_off_the_schema_is_byte_identical_to_upstream(monkeypatch):
    off = _overrides(monkeypatch, (None, None))
    monkeypatch.setattr(delegate_tool, "_profiles", lambda: (None, None))
    assert dp.PROFILE_FIELD not in off["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert json.dumps(off, sort_keys=True) == json.dumps(
        {**off, "parameters": dp.with_profile_choice(off["parameters"], None)}, sort_keys=True)


def test_only_speaker_profiles_are_offered_each_with_its_description(monkeypatch):
    field = _overrides(monkeypatch, (SETTINGS, LOADED))["parameters"]["properties"]["tasks"]["items"]["properties"][
        dp.PROFILE_FIELD]
    assert field["enum"] == ["researcher"]
    assert "researcher: Looks things up." in field["description"] and "summariser" not in field["description"]


def test_the_static_schema_is_never_changed_by_offering_profiles(monkeypatch):
    before = copy.deepcopy(delegate_tool.DELEGATE_TASK_SCHEMA)
    _overrides(monkeypatch, (SETTINGS, LOADED))
    assert delegate_tool.DELEGATE_TASK_SCHEMA == before


@pytest.mark.parametrize("named", ["summariser", "no-such-profile", "../researcher"])
def test_redteam_a_profile_delegation_cannot_run_is_refused_before_any_child_is_built(monkeypatch, named):
    monkeypatch.setattr(delegate_tool, "_load_config", lambda: DELEGATION)
    monkeypatch.setattr(delegate_tool, "_profiles", lambda: (SETTINGS, LOADED))
    monkeypatch.setattr(delegate_tool, "_resolve_delegation_credentials", lambda cfg, parent: dict(CREDS))
    builder = MagicMock()
    monkeypatch.setattr(delegate_tool, "_build_children", builder)
    reply = json.loads(delegate_tool.delegate_task(tasks=[{"goal": GOAL, "profile": named}], parent_agent=_parent()))
    assert "error" in reply and named in reply["error"]
    builder.assert_not_called()


def test_with_profiles_off_a_named_profile_is_ignored_as_upstream_ignores_unknown_fields(monkeypatch):
    built = []
    monkeypatch.setattr(delegate_tool, "_build_child_preserving_parent_tools",
                        lambda **kwargs: built.append(kwargs) or MagicMock())
    delegate_tool._build_children(
        [{"goal": GOAL, "profile": "researcher"}], [None], CREDS, top_role="leaf", max_iterations=10,
        parent_agent=_parent(), routing_cfg=DELEGATION, live_deleg_id=None, live_writers=[])
    assert built[0]["model"] == CREDS["model"]


def test_a_profile_child_runs_on_its_role_route_with_its_prompt_and_whitelist(monkeypatch):
    built, applied = [], []
    monkeypatch.setattr(delegate_tool, "_resolve_delegation_credentials",
                        lambda cfg, parent: {**CREDS, "model": cfg["model"]})
    monkeypatch.setattr(delegate_tool, "_build_child_preserving_parent_tools",
                        lambda **kwargs: built.append(kwargs) or MagicMock())
    monkeypatch.setattr(ap, "apply_profile", lambda child, profile, **kw: applied.append((profile.id, kw)))
    children, error = delegate_tool._build_children(
        [{"goal": GOAL, "profile": "researcher", "model": "claude-opus-5-5"}], [None], CREDS, top_role="leaf",
        max_iterations=10, parent_agent=_parent(), routing_cfg=DELEGATION, live_deleg_id=None, live_writers=[],
        profiles=(SETTINGS, LOADED))
    assert error is None and built[0]["model"] == "claude-sonnet-5-5"
    assert applied == [("researcher", {"goal": GOAL, "context": None, "gates": {}, "reasoning_effort": "low"})]


def test_a_profile_s_output_schema_becomes_the_task_s_unless_the_task_brings_one():
    schema = {"type": "object", "required": ["price"]}
    loaded = ap.LoadedProfiles({"researcher": _profile("researcher", ap.SPEAKER, schema=schema)})
    tasks = [{"goal": GOAL, "profile": "researcher"}, {"goal": GOAL, "profile": "researcher", "output_schema": {}}]
    dp.fill_profile_schemas(tasks, loaded)
    assert tasks[0]["output_schema"] == schema and tasks[1]["output_schema"] == {}


# --- the real request a profile child sends ---------------------------------------------------------------

_RUN = '''
import json, sys
from run_agent import AIAgent
from tools import delegate_tool
parent = AIAgent(quiet_mode=True, platform="cli", skip_memory=True)
task = {"goal": "Say hello"}
if sys.argv[1] == "profile":
    task["profile"] = "greeter"
print(delegate_tool.delegate_task(tasks=[task], parent_agent=parent))
'''

_HOOK = '''
def _inject(**kwargs):
    return {"context": "PLUGIN-TURN-NOTE"}

def register(ctx):
    ctx.register_hook("pre_llm_call", _inject)
'''

_GREETER = '''
id = "greeter"
name = "Greeter"
description = "Greets."
identity = "speaker"
model_role = "worker"
tools = ["read_file"]
prompt = ["PROFILE-BLOCK-ONE", "PROFILE-BLOCK-TWO"]
'''


def _delegate_for_real(tmp_path, mode):
    home = tmp_path / "home"
    plugin = home / "plugins" / "note-probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: note-probe\nversion: 0.0.1\n")
    (plugin / "__init__.py").write_text(_HOOK)
    profiles = home / "profiles"
    profiles.mkdir()
    (profiles / "greeter.toml").write_text(_GREETER)
    (home / "SOUL.md").write_text("SOUL-PERSONA-TEXT\n")
    with FakeLLMServer([Text("hello")], default_text="hello") as srv:
        write_hermes_home(home, srv.base_url, extra_config=(
            "plugins:\n  enabled: [note-probe]\n"
            f"agent_profiles:\n  dir: {profiles}\n  roles:\n    worker:\n      model: fake-model\n"))
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("HERMES_", "_HERMES_")) and not k.endswith(("_API_KEY", "_TOKEN"))}
        env.update(HERMES_HOME=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        result = subprocess.run([sys.executable, "-c", _RUN, mode], env=env, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=240, check=False, cwd=str(tmp_path))
        requests = srv.main_requests()
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    assert "error" not in json.loads(result.stdout.strip().splitlines()[-1])
    (child_request,) = requests
    return child_request


def _system(request):
    return "\n".join(m["content"] for m in request["messages"] if m["role"] == "system")


def _tools(request):
    return sorted(t["function"]["name"] for t in request.get("tools") or [])


def test_without_a_profile_the_child_request_carries_hermes_s_own_assembly(tmp_path):
    request = _delegate_for_real(tmp_path, "plain")
    assert "PROFILE-BLOCK-ONE" not in _system(request)
    assert len(_tools(request)) > 1
    assert "PLUGIN-TURN-NOTE" in json.dumps(request["messages"])


def test_a_profile_child_sends_only_its_blocks_and_task_and_only_its_whitelist(tmp_path):
    request = _delegate_for_real(tmp_path, "profile")
    assert _system(request) == "PROFILE-BLOCK-ONE\n\nPROFILE-BLOCK-TWO\n\nSay hello"
    assert _tools(request) == ["read_file"]
    wire = json.dumps(request["messages"])
    assert "PLUGIN-TURN-NOTE" not in wire and "SOUL-PERSONA-TEXT" not in wire
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
