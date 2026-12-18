"""Delegation by agent profile (Lara fork addition; see ``agent.agent_profiles``).

Off unless ``agent_profiles.dir`` is set. Then each task may name a ``speaker`` profile in ``profile``; its child
runs on that profile's prompt, whitelist and role route. A task naming a profile that is not loaded, or one whose
identity is not ``speaker``, refuses the whole call before any child is built. With the feature off the field is
not offered and a named profile is ignored, as upstream ignores unknown task fields.
"""

from __future__ import annotations

from typing import Any, Optional

from agent.agent_profiles import SPEAKER, AgentProfile, LoadedProfiles

PROFILE_FIELD = "profile"


def _named(task: dict) -> str:
    return str(task.get(PROFILE_FIELD) or "").strip()


def with_profile_choice(parameters: dict[str, Any], loaded: Optional[LoadedProfiles]) -> dict[str, Any]:
    """delegate_task parameters with a per-task ``profile`` enum of the speaker profiles; unchanged when none."""
    offered = (loaded or LoadedProfiles()).with_identity(SPEAKER)
    if not offered:
        return parameters
    lines = "\n".join(f"- {pid}: {p.description}" for pid, p in sorted(offered.items()))
    field = {"type": "string", "enum": sorted(offered),
             "description": "Optional agent profile this child runs as. The profile sets the child's instructions, "
                            f"tools and model:\n{lines}"}
    tasks = parameters["properties"]["tasks"]
    items = tasks["items"]
    return {**parameters, "properties": {**parameters["properties"], "tasks": {
        **tasks, "items": {**items, "properties": {**items["properties"], PROFILE_FIELD: field}}}}}


def refused_profile(task_list: list[dict], loaded: Optional[LoadedProfiles]) -> Optional[str]:
    """An error for the first task naming a profile delegation cannot run; None when every named one is a speaker
    profile, or when the feature is off."""
    if loaded is None:
        return None
    speakers = loaded.with_identity(SPEAKER)
    for index, task in enumerate(task_list):
        named = _named(task)
        if named and named not in speakers:
            choices = ", ".join(sorted(speakers)) or "none are available"
            return f"Task {index} asks for profile {named!r}; choose one of: {choices}, or leave profile out."
    return None


def task_profile(task: dict, loaded: Optional[LoadedProfiles]) -> Optional[AgentProfile]:
    if loaded is None:
        return None
    profile = loaded.with_identity(SPEAKER).get(_named(task))
    return profile


def fill_profile_schemas(task_list: list[dict], loaded: Optional[LoadedProfiles]) -> None:
    """A profile task without its own output_schema takes the profile's."""
    for task in task_list:
        profile = task_profile(task, loaded)
        if profile is not None and profile.output_schema is not None and task.get("output_schema") is None:
            task["output_schema"] = profile.output_schema
