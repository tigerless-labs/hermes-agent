"""Agent profiles: one loader for both paths (fork addition, off unless ``agent_profiles.dir`` is set)."""

import pytest

from agent import agent_profiles as ap

ROLES = {"worker": {"model": "claude-sonnet-5-5", "reasoning_effort": "low"}}
KNOWN = {"web_search", "web_extract", "read_file", "delegate_task", "send_message", "clarify"}


def _write(directory, name, text):
    (directory / f"{name}.toml").write_text(text, encoding="utf-8")


SPEAKER = """
id = "researcher"
name = "Researcher"
description = "Looks things up on the web."
identity = "speaker"
model_role = "worker"
tools = ["web_search"]
prompt = ["You research.", "You cite sources."]
"""

BACKGROUND = """
id = "summariser"
name = "Summariser"
description = "Summarises one person's conversation."
identity = "none"
model_role = "worker"
tools = ["read_person_conversation", "submit_result"]
prompt = ["You summarise."]
[output_schema]
type = "object"
required = ["summary"]
[output_schema.properties.summary]
type = "string"
"""


def _load(tmp_path, known=KNOWN, roles=ROLES):
    return ap.load_profiles(tmp_path, known_tools=known, roles=roles)


def test_a_valid_profile_loads_with_every_field(tmp_path):
    _write(tmp_path, "researcher", SPEAKER)
    loaded = _load(tmp_path)
    assert loaded.errors == {}
    profile = loaded.profiles["researcher"]
    assert profile.identity == ap.SPEAKER
    assert profile.tools == ("web_search",)
    assert profile.prompt == ("You research.", "You cite sources.")
    assert profile.description == "Looks things up on the web."


def test_a_background_profile_may_list_the_background_tools_and_carry_an_output_schema(tmp_path):
    _write(tmp_path, "summariser", BACKGROUND)
    loaded = _load(tmp_path)
    assert loaded.errors == {}
    assert loaded.profiles["summariser"].output_schema["required"] == ["summary"]


@pytest.mark.parametrize("tool", ["no_such_tool", "delegate_task", "send_message", "clarify"])
def test_redteam_a_whitelist_naming_an_unknown_or_main_agent_only_tool_fails_that_profile(tmp_path, tool):
    _write(tmp_path, "researcher", SPEAKER.replace('tools = ["web_search"]', f'tools = ["web_search", "{tool}"]'))
    _write(tmp_path, "summariser", BACKGROUND)
    loaded = _load(tmp_path)
    assert "researcher" not in loaded.profiles and tool in loaded.errors["researcher"]
    assert "summariser" in loaded.profiles


@pytest.mark.parametrize("tool", sorted(ap.BACKGROUND_TOOLS))
def test_redteam_a_speaker_profile_cannot_list_a_background_tool(tmp_path, tool):
    _write(tmp_path, "researcher", SPEAKER.replace('tools = ["web_search"]', f'tools = ["{tool}"]'))
    loaded = _load(tmp_path)
    assert "researcher" not in loaded.profiles and tool in loaded.errors["researcher"]


@pytest.mark.parametrize("tool", ["no_such_tool", "delegate_task"])
def test_redteam_a_gated_tool_obeys_the_same_whitelist_rules(tmp_path, tool):
    _write(tmp_path, "researcher", SPEAKER + f'\n[[gated_tools]]\ntool = "{tool}"\ngate = "extra"\n')
    assert "researcher" not in _load(tmp_path).profiles


@pytest.mark.parametrize("change,needle", [
    (('identity = "speaker"', 'identity = "owner"'), "identity"),
    (('model_role = "worker"', 'model_role = "nobody"'), "model_role"),
    (('id = "researcher"', 'id = "../researcher"'), "id"),
    (('prompt = ["You research.", "You cite sources."]', 'prompt = "You research."'), "prompt"),
    (('description = "Looks things up on the web."', 'description = ""'), "description"),
])
def test_redteam_malformed_fields_fail_the_profile(tmp_path, change, needle):
    _write(tmp_path, "researcher", SPEAKER.replace(*change))
    loaded = _load(tmp_path)
    assert loaded.profiles == {} and needle in next(iter(loaded.errors.values()))


def test_the_file_name_must_match_the_id(tmp_path):
    _write(tmp_path, "other", SPEAKER)
    loaded = _load(tmp_path)
    assert loaded.profiles == {} and "other" in loaded.errors


def test_a_profile_inherits_from_the_one_it_specializes_and_overrides_what_it_sets(tmp_path):
    _write(tmp_path, "researcher", SPEAKER)
    _write(tmp_path, "deep", 'id = "deep"\nname = "Deep"\ndescription = "Digs deeper."\nspecializes = "researcher"\n'
                             'tools = ["web_search", "web_extract"]\n')
    deep = _load(tmp_path).profiles["deep"]
    assert deep.tools == ("web_search", "web_extract")
    assert deep.prompt == ("You research.", "You cite sources.") and deep.identity == ap.SPEAKER


@pytest.mark.parametrize("files", [
    {"a": 'id = "a"\nspecializes = "b"\n', "b": 'id = "b"\nspecializes = "a"\n'},
    {"a": 'id = "a"\nspecializes = "missing"\n'},
])
def test_redteam_a_cycle_or_missing_parent_fails(tmp_path, files):
    for name, text in files.items():
        _write(tmp_path, name, text)
    loaded = _load(tmp_path)
    assert loaded.profiles == {} and set(loaded.errors) == set(files)


def test_gated_tools_join_the_whitelist_only_when_their_gate_is_on(tmp_path):
    _write(tmp_path, "researcher", SPEAKER + '\n[[gated_tools]]\ntool = "web_extract"\ngate = "extract"\n')
    profile = _load(tmp_path).profiles["researcher"]
    assert ap.profile_tools(profile, {}) == ["web_search"]
    assert ap.profile_tools(profile, {"extract": False}) == ["web_search"]
    assert ap.profile_tools(profile, {"extract": True}) == ["web_search", "web_extract"]


def test_the_system_prompt_is_the_profile_blocks_then_the_task(tmp_path):
    _write(tmp_path, "researcher", SPEAKER)
    profile = _load(tmp_path).profiles["researcher"]
    text = ap.profile_system_prompt(profile, "Find the price.", "For the Q3 deck.")
    assert text == "You research.\n\nYou cite sources.\n\nFind the price.\n\nFor the Q3 deck."
    assert ap.profile_system_prompt(profile, "Find the price.", None) == "You research.\n\nYou cite sources.\n\nFind the price."


def test_the_role_route_names_the_model_and_effort_and_keeps_the_delegation_provider():
    route = ap.role_route("worker", ROLES, {"provider": "anthropic", "model": "claude-haiku-5-5", "models": ["x"]})
    assert route["model"] == "claude-sonnet-5-5" and route["provider"] == "anthropic"
    assert route["reasoning_effort"] == "low" and "models" not in route


def test_off_without_a_directory(tmp_path):
    assert ap.settings({}) is None
    assert ap.settings({"agent_profiles": {"dir": ""}}) is None
    assert ap.settings({"agent_profiles": {"dir": str(tmp_path)}}).directory == tmp_path


@pytest.mark.parametrize("named", ["${LARA_AGENT_PROFILES_DIR}", "no-such-directory"])
def test_off_when_the_directory_does_not_exist(tmp_path, named):
    assert ap.settings({"agent_profiles": {"dir": str(tmp_path / named)}}) is None


def test_a_missing_directory_loads_nothing_without_raising(tmp_path):
    loaded = ap.load_profiles(tmp_path / "absent", known_tools=KNOWN, roles=ROLES)
    assert loaded.profiles == {} and loaded.errors == {}
