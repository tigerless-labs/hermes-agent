"""Per-task model choice for delegate_task (fork addition, off unless ``delegation.models`` lists models)."""

import copy
import json
import threading
from unittest.mock import MagicMock

import pytest

from tools import delegate_tool
from tools import delegate_tool_models as models

DEFAULT = "claude-sonnet-5-5"
STRONGER = "claude-opus-5-5"
CHOOSING = {"provider": "anthropic", "model": DEFAULT, "models": [DEFAULT, STRONGER]}
PINNED = {"provider": "anthropic", "model": DEFAULT}
CREDS = {"model": DEFAULT, "provider": "anthropic", "base_url": "https://api.anthropic.com", "api_key": "test-key",
         "api_mode": "anthropic_messages"}
GOAL = "Research the main competitors' student health plans and compare their prices"


def _parent():
    parent = MagicMock()
    parent.model = "claude-haiku-5-5"
    parent._delegate_depth = 0
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    return parent


def _task_fields(monkeypatch, cfg):
    monkeypatch.setattr(delegate_tool, "_load_config", lambda: cfg)
    return delegate_tool._build_dynamic_schema_overrides()["parameters"]["properties"]["tasks"]["items"]["properties"]


def test_without_a_model_list_the_schema_is_exactly_what_upstream_offers(monkeypatch):
    assert models.MODEL_FIELD not in _task_fields(monkeypatch, PINNED)


def test_with_a_model_list_each_task_may_name_one_of_those_models_and_only_those(monkeypatch):
    field = _task_fields(monkeypatch, CHOOSING)[models.MODEL_FIELD]
    assert field["enum"] == CHOOSING["models"]
    assert CHOOSING["model"] in field["description"]


def test_the_static_schema_is_never_changed_by_offering_the_choice(monkeypatch):
    before = copy.deepcopy(delegate_tool.DELEGATE_TASK_SCHEMA)
    _task_fields(monkeypatch, CHOOSING)
    assert delegate_tool.DELEGATE_TASK_SCHEMA == before


@pytest.mark.parametrize("task,expected", [
    ({"goal": GOAL, "model": STRONGER}, STRONGER),
    ({"goal": GOAL, "model": DEFAULT}, DEFAULT),
    ({"goal": GOAL}, DEFAULT),
])
def test_each_child_runs_on_the_model_its_task_chose_or_on_the_delegation_s_model(monkeypatch, task, expected):
    built = []
    monkeypatch.setattr(delegate_tool, "_build_child_preserving_parent_tools",
                        lambda **kwargs: built.append(kwargs["model"]) or MagicMock())
    children, error = delegate_tool._build_children(
        [task], [None], CREDS, top_role="leaf", max_iterations=10, parent_agent=_parent(), routing_cfg=CHOOSING,
        live_deleg_id=None, live_writers=[])
    assert error is None and built == [expected]


def test_without_a_model_list_a_named_model_is_ignored_as_upstream_ignores_unknown_fields(monkeypatch):
    built = []
    monkeypatch.setattr(delegate_tool, "_build_child_preserving_parent_tools",
                        lambda **kwargs: built.append(kwargs["model"]) or MagicMock())
    delegate_tool._build_children(
        [{"goal": GOAL, "model": STRONGER}], [None], CREDS, top_role="leaf", max_iterations=10,
        parent_agent=_parent(), routing_cfg=PINNED, live_deleg_id=None, live_writers=[])
    assert built == [CREDS["model"]]


@pytest.mark.parametrize("unlisted", ["claude-opus-5-5-contributor", "gpt-6.1-sol", "anthropic/claude-opus-5-5"])
def test_redteam_a_model_off_the_list_is_refused_before_any_child_is_built(monkeypatch, unlisted):
    monkeypatch.setattr(delegate_tool, "_load_config", lambda: CHOOSING)
    monkeypatch.setattr(delegate_tool, "_resolve_delegation_credentials", lambda cfg, parent: dict(CREDS))
    builder = MagicMock()
    monkeypatch.setattr(delegate_tool, "_build_children", builder)
    reply = json.loads(delegate_tool.delegate_task(tasks=[{"goal": GOAL, "model": unlisted}], parent_agent=_parent()))
    assert "error" in reply and unlisted in reply["error"]
    builder.assert_not_called()


SOL, ASTRA = "gpt-6.2-sol", "gpt-6.2-astra"
SOL_WHEN = "a task that weighs trade-offs or reasons over several sources"
ASTRA_WHEN = "the hardest tasks, where a wrong answer is costly"
WITH_USES = {"provider": "openai", "model": "gpt-6.1-terra",
             "models": [{"model": SOL, "use_when": SOL_WHEN}, {"model": ASTRA, "use_when": ASTRA_WHEN}]}
MIXED = {"provider": "openai", "model": "gpt-6.1-terra", "models": [SOL, {"model": ASTRA, "use_when": ASTRA_WHEN}]}


@pytest.mark.parametrize("cfg", [WITH_USES, MIXED])
def test_listed_models_may_carry_when_to_use_them_and_the_names_alone_are_the_choices(monkeypatch, cfg):
    assert models.model_choices(cfg) == [SOL, ASTRA]
    field = _task_fields(monkeypatch, cfg)[models.MODEL_FIELD]
    assert field["enum"] == [SOL, ASTRA]


def test_the_model_field_says_when_to_use_each_listed_model(monkeypatch):
    field = _task_fields(monkeypatch, WITH_USES)[models.MODEL_FIELD]
    for name, when in ((SOL, SOL_WHEN), (ASTRA, ASTRA_WHEN)):
        assert f"{name}: {when}" in field["description"]
    assert WITH_USES["model"] in field["description"]


def test_a_model_listed_by_name_alone_reads_as_before(monkeypatch):
    field = _task_fields(monkeypatch, CHOOSING)[models.MODEL_FIELD]
    assert field["description"] == (f"Optional model this child runs on. Without it, the child runs on "
                                    f"{CHOOSING['model']}.")


def test_a_child_runs_on_a_model_chosen_from_a_list_with_uses(monkeypatch):
    built = []
    monkeypatch.setattr(delegate_tool, "_build_child_preserving_parent_tools",
                        lambda **kwargs: built.append(kwargs["model"]) or MagicMock())
    delegate_tool._build_children(
        [{"goal": GOAL, "model": ASTRA}], [None], {**CREDS, "model": "gpt-6.1-terra"}, top_role="leaf",
        max_iterations=10, parent_agent=_parent(), routing_cfg=WITH_USES, live_deleg_id=None, live_writers=[])
    assert built == [ASTRA]


@pytest.mark.parametrize("entry", [{"use_when": "no name"}, {"model": ""}, 42, None, {"model": None}])
def test_redteam_an_entry_without_a_model_name_is_never_a_choice(entry):
    assert models.model_choices({"models": [entry, SOL]}) == [SOL]
    assert models.unlisted_model([{"goal": GOAL, "model": "no name"}], {"models": [entry, SOL]}) is not None


def test_the_delegate_tool_the_model_receives_lists_each_listed_model_with_when_to_use_it(monkeypatch):
    from tools.registry import registry
    monkeypatch.setattr(delegate_tool, "_load_config", lambda: WITH_USES)
    [schema] = registry.get_definitions({"delegate_task"}, quiet=True)
    field = schema["function"]["parameters"]["properties"]["tasks"]["items"]["properties"][models.MODEL_FIELD]
    assert field["enum"] == [entry["model"] for entry in WITH_USES["models"]]
    for entry in WITH_USES["models"]:
        assert f"{entry['model']}: {entry['use_when']}" in field["description"]
    assert f"the child runs on {WITH_USES['model']}" in field["description"]
