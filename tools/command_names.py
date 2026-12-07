"""``tools.command_names_in_descriptions``: ``false`` (or ``"off"``) drops slash-command names from tool schemas.

Upstream's terminal and delegate_task schemas name ``/stop`` and ``/new``. On a platform that delivers
no slash command the model would pass on names nobody can type, so with the switch off those names are
removed and every other word stays. Anything else keeps upstream's schemas untouched.
"""

DROPPED_FROM_TERMINAL = ", /new"
DROPPED_FROM_DELEGATE_TASK = "/stop, /new, or "


def descriptions_name_commands() -> bool:
    from hermes_cli.config import load_config_readonly

    section = load_config_readonly().get("tools")
    mode = section.get("command_names_in_descriptions") if isinstance(section, dict) else None
    return not (mode is False or (isinstance(mode, str) and mode.strip().lower() in {"off", "false"}))


def terminal_overrides(overrides: dict, parameters: dict) -> dict:
    """The terminal tool's overrides with ``persist_on_release`` naming no command when the switch is off."""
    if descriptions_name_commands():
        return overrides
    parameters = overrides.get("parameters", parameters)
    properties = parameters["properties"]
    persist = properties["persist_on_release"]
    return {**overrides, "parameters": {**parameters, "properties": {**properties, "persist_on_release": {
        **persist, "description": persist["description"].replace(DROPPED_FROM_TERMINAL, "")}}}}


def delegate_task_description(description: str) -> str:
    """The delegate_task description naming no command when the switch is off."""
    if descriptions_name_commands():
        return description
    return description.replace(DROPPED_FROM_DELEGATE_TASK, "")
