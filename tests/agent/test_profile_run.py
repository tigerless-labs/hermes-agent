"""The background run-step (fork addition): one ``none`` profile, one person, one process."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home

REPO = Path(__file__).resolve().parents[2]
TASK = "Summarise what this person asked for today"
PERSON, OTHER = "U0PERSONA1", "U0PERSONB2"

_SUMMARISER = '''
id = "summariser"
name = "Summariser"
description = "Summarises one person's conversations."
identity = "none"
model_role = "background"
tools = ["read_person_conversation", "submit_result"]
prompt = ["BACKGROUND-BLOCK-ONE", "BACKGROUND-BLOCK-TWO"]

[output_schema]
type = "object"
required = ["summary"]
properties = { summary = { type = "string" } }
'''

_GREETER = '''
id = "greeter"
name = "Greeter"
description = "Greets."
identity = "speaker"
model_role = "background"
tools = ["read_file"]
prompt = ["Placeholder."]
'''

_HOOK = '''
def _inject(**kwargs):
    return {"context": "PLUGIN-TURN-NOTE"}

def register(ctx):
    ctx.register_hook("pre_llm_call", _inject)
'''


def _seed_conversations(home: Path) -> None:
    code = (
        "import sys\n"
        "from hermes_state import SessionDB\n"
        "db = SessionDB()\n"
        f"db.create_session('s-a', 'slack', user_id={PERSON!r}, chat_id='C1')\n"
        "db.append_message('s-a', 'user', 'PERSON-A-ASKED for the renewal list')\n"
        "db.append_message('s-a', 'assistant', 'PERSON-A-ANSWERED with three rows')\n"
        f"db.create_session('s-b', 'slack', user_id={OTHER!r}, chat_id='C1')\n"
        "db.append_message('s-b', 'user', 'PERSON-B-PRIVATE salary question')\n"
        "db.close()\n")
    subprocess.run([sys.executable, "-c", code], env=_env(home), check=True, capture_output=True, timeout=120,
                   cwd=str(home))


def _env(home: Path) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HERMES_", "_HERMES_")) and not k.endswith(("_API_KEY", "_TOKEN"))}
    env.update(HERMES_HOME=str(home), PYTHONPATH=str(REPO))
    return env


def _state_fingerprint(home: Path) -> tuple:
    wal = home / "state.db-wal"
    return hashlib.sha256((home / "state.db").read_bytes()).hexdigest(), wal.stat().st_size if wal.exists() else 0


def _home(tmp_path: Path, base_url: str, *, enabled: bool = True) -> Path:
    home = tmp_path / "home"
    plugin = home / "plugins" / "note-probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: note-probe\nversion: 0.0.1\n")
    (plugin / "__init__.py").write_text(_HOOK)
    profiles = home / "profiles"
    profiles.mkdir()
    (profiles / "summariser.toml").write_text(_SUMMARISER)
    (profiles / "greeter.toml").write_text(_GREETER)
    (home / "SOUL.md").write_text("SOUL-PERSONA-TEXT\n")
    section = (f"agent_profiles:\n  dir: {profiles}\n  roles:\n    background:\n      model: fake-model\n"
               if enabled else "")
    write_hermes_home(home, base_url, extra_config="plugins:\n  enabled: [note-probe]\n" + section)
    _seed_conversations(home)
    return home


def _run_step(home: Path, profile: str, person: str) -> tuple[subprocess.CompletedProcess, Path]:
    task = home.parent / "task.txt"
    task.write_text(TASK)
    result = home.parent / "out" / "result.json"
    proc = subprocess.run(
        [sys.executable, "-m", "agent.profile_run", "--profile", profile, "--person", person, "--task", str(task),
         "--result", str(result)],
        env=_env(home), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240, check=False,
        cwd=str(home.parent))
    return proc, result


def _system(request):
    return "\n".join(m["content"] for m in request["messages"] if m["role"] == "system")


def _tools(request):
    return sorted(t["function"]["name"] for t in request.get("tools") or [])


def _tool_results(request):
    return [m["content"] for m in request["messages"] if m["role"] == "tool"]


def test_a_step_reads_only_its_person_submits_and_leaves_the_session_store_untouched(tmp_path):
    script = [ToolCall("read_person_conversation", {"limit": 20}),
              ToolCall("submit_result", {"result": {"summary": "asked for the renewal list"}}),
              Text("done")]
    with FakeLLMServer(script, default_text="done") as srv:
        home = _home(tmp_path, srv.base_url)
        before = _state_fingerprint(home)
        proc, result = _run_step(home, "summariser", PERSON)
        requests = srv.main_requests()
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert json.loads(result.read_text()) == {"summary": "asked for the renewal list"}
    first = requests[0]
    assert _system(first) == f"BACKGROUND-BLOCK-ONE\n\nBACKGROUND-BLOCK-TWO\n\n{TASK}"
    assert _tools(first) == ["read_person_conversation", "submit_result"]
    wire = json.dumps([r["messages"] for r in requests])
    assert "PLUGIN-TURN-NOTE" not in wire and "SOUL-PERSONA-TEXT" not in wire
    read = _tool_results(requests[1])[0]
    assert "PERSON-A-ASKED" in read and "PERSON-A-ANSWERED" in read
    assert "PERSON-B-PRIVATE" not in wire
    assert _state_fingerprint(home) == before


def test_redteam_the_model_cannot_name_another_person_to_read(tmp_path):
    script = [ToolCall("read_person_conversation", {"limit": 20, "person": OTHER, "user_id": OTHER}),
              ToolCall("submit_result", {"result": {"summary": "x"}}), Text("done")]
    with FakeLLMServer(script, default_text="done") as srv:
        home = _home(tmp_path, srv.base_url)
        proc, _ = _run_step(home, "summariser", PERSON)
        requests = srv.main_requests()
    assert proc.returncode == 0, proc.stderr[-4000:]
    schema = next(t for t in requests[0]["tools"] if t["function"]["name"] == "read_person_conversation")
    assert set(schema["function"]["parameters"]["properties"]) == {"limit"}
    assert "PERSON-B-PRIVATE" not in json.dumps([r["messages"] for r in requests])


def test_an_invalid_submission_is_sent_back_and_a_step_without_a_valid_one_writes_nothing(tmp_path):
    script = [ToolCall("submit_result", {"result": {"summary": 5}}), Text("gave up")]
    with FakeLLMServer(script, default_text="gave up") as srv:
        home = _home(tmp_path, srv.base_url)
        proc, result = _run_step(home, "summariser", PERSON)
        requests = srv.main_requests()
    assert proc.returncode == 1
    assert not result.exists()
    assert "summary" in _tool_results(requests[1])[0]


@pytest.mark.parametrize("profile", ["greeter", "no-such-profile", "../summariser"])
def test_redteam_the_run_step_refuses_anything_but_a_none_profile_before_any_model_call(tmp_path, profile):
    with FakeLLMServer([Text("x")], default_text="x") as srv:
        home = _home(tmp_path, srv.base_url)
        proc, result = _run_step(home, profile, PERSON)
        requests = srv.main_requests()
    assert proc.returncode == 2 and requests == [] and not result.exists()


def test_a_speaker_profile_with_built_in_tools_loads_and_is_refused_for_its_identity(tmp_path):
    with FakeLLMServer([Text("x")], default_text="x") as srv:
        home = _home(tmp_path, srv.base_url)
        proc, _ = _run_step(home, "greeter", PERSON)
    status = json.loads(proc.stdout.strip().splitlines()[-1])
    assert status["status"] == "refused" and "declares identity 'speaker'" in status["reason"]


@pytest.mark.parametrize("person", ["../U0PERSONA1", "U0PERSONA1/../x", "U0 PERSONA1", "", "U0PERSONA1\n"])
def test_redteam_a_person_id_with_path_or_control_characters_is_refused(tmp_path, person):
    with FakeLLMServer([Text("x")], default_text="x") as srv:
        home = _home(tmp_path, srv.base_url)
        proc, result = _run_step(home, "summariser", person)
        requests = srv.main_requests()
    assert proc.returncode == 2 and requests == [] and not result.exists()


def test_with_profiles_off_the_run_step_refuses(tmp_path):
    with FakeLLMServer([Text("x")], default_text="x") as srv:
        home = _home(tmp_path, srv.base_url, enabled=False)
        proc, result = _run_step(home, "summariser", PERSON)
        requests = srv.main_requests()
    assert proc.returncode == 2 and requests == [] and not result.exists()


def test_redteam_background_tools_never_reach_the_gateway_registry():
    from agent.agent_profiles import BACKGROUND_TOOLS
    from tools.registry import discover_builtin_tools, registry
    discover_builtin_tools()
    assert not BACKGROUND_TOOLS & set(registry.get_all_tool_names())
