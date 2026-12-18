"""Agent profiles: named agent definitions shared by delegation and the background run-step (Lara fork addition).

A profile here is an agent definition (prompt blocks, tool whitelist, model role, output schema), shaped after
Muse's agent definitions. It is not a Hermes profile (a whole separate home). Off unless ``agent_profiles.dir``
names an existing directory of ``<id>.toml`` files.

Each profile declares one identity: ``speaker`` profiles run as delegated children inside the gateway with the
speaker's credentials; ``none`` profiles run only through the background run-step, in their own process, with no
platform identity. The loader validates every profile against the tools this process knows; a profile that fails
is unavailable and its error is kept for the operator.
"""

from __future__ import annotations

import logging
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

SPEAKER = "speaker"
NO_IDENTITY = "none"
IDENTITIES = frozenset({SPEAKER, NO_IDENTITY})
MAIN_AGENT_ONLY_TOOLS = frozenset({"delegate_task", "send_message", "clarify"})
BACKGROUND_TOOLS = frozenset({"submit_result", "read_person_conversation"})
CONFIG_KEY = "agent_profiles"

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_STRING_FIELDS = ("name", "description", "identity", "model_role")


@dataclass(frozen=True)
class AgentProfile:
    id: str
    name: str
    description: str
    identity: str
    model_role: str
    tools: tuple[str, ...]
    gated_tools: tuple[tuple[str, str], ...]
    prompt: tuple[str, ...]
    output_schema: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class LoadedProfiles:
    profiles: dict[str, AgentProfile] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    def with_identity(self, identity: str) -> dict[str, AgentProfile]:
        return {pid: p for pid, p in self.profiles.items() if p.identity == identity}


@dataclass(frozen=True)
class Settings:
    directory: Path
    roles: dict[str, Any]
    gates: dict[str, Any]


def settings(config: Optional[dict]) -> Optional[Settings]:
    """The ``agent_profiles`` section, or None when it names no existing directory (the feature is off)."""
    section = (config or {}).get(CONFIG_KEY) or {}
    if not isinstance(section, dict):
        return None
    directory = str(section.get("dir") or "").strip()
    if not directory or not Path(directory).is_dir():
        return None
    roles = section.get("roles") if isinstance(section.get("roles"), dict) else {}
    gates = section.get("gates") if isinstance(section.get("gates"), dict) else {}
    return Settings(Path(directory), roles, gates)


def load_settings() -> Optional[Settings]:
    try:
        from hermes_cli.config import load_config_readonly
        return settings(load_config_readonly())
    except Exception:
        logger.warning("agent_profiles: could not read the config", exc_info=True)
        return None


def _read_raw(directory: Path) -> tuple[dict[str, dict], dict[str, str]]:
    raw, errors = {}, {}
    if not directory.is_dir():
        return raw, errors
    for path in sorted(directory.glob("*.toml")):
        name = path.stem
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors[name] = f"unreadable: {exc}"
            continue
        if data.get("id") != name:
            errors[name] = f"id {data.get('id')!r} must match the file name {name!r}"
            continue
        raw[name] = data
    return raw, errors


def _resolve(name: str, raw: dict[str, dict], seen: tuple[str, ...] = ()) -> dict:
    if name in seen:
        raise ValueError(f"specializes forms a cycle: {' -> '.join((*seen, name))}")
    if name not in raw:
        raise ValueError(f"specializes names a profile that does not exist: {name!r}")
    data = raw[name]
    parent = data.get("specializes")
    if not parent:
        return dict(data)
    return {**_resolve(str(parent), raw, (*seen, name)), **{k: v for k, v in data.items() if k != "specializes"}}


def _string_list(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ValueError(f"{label} must be a list of non-empty strings")
    return tuple(value)


def _allowed_tools(identity: str, known_tools: set[str]) -> set[str]:
    allowed = set(known_tools) - MAIN_AGENT_ONLY_TOOLS - BACKGROUND_TOOLS
    return allowed | BACKGROUND_TOOLS if identity == NO_IDENTITY else allowed


def _build(name: str, data: dict, known_tools: set[str], roles: dict) -> AgentProfile:
    if not _ID.match(name):
        raise ValueError(f"id {name!r} must be lowercase letters, digits, '-' or '_'")
    for key in _STRING_FIELDS:
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    identity = data["identity"]
    if identity not in IDENTITIES:
        raise ValueError(f"identity {identity!r} must be one of {sorted(IDENTITIES)}")
    if data["model_role"] not in roles:
        raise ValueError(f"model_role {data['model_role']!r} is not in agent_profiles.roles")
    tools = _string_list(data.get("tools", []), "tools")
    gated = data.get("gated_tools", [])
    if not isinstance(gated, list) or not all(
            isinstance(g, dict) and isinstance(g.get("tool"), str) and isinstance(g.get("gate"), str) for g in gated):
        raise ValueError("gated_tools must be a list of {tool, gate} tables")
    gated_pairs = tuple((g["tool"], g["gate"]) for g in gated)
    allowed = _allowed_tools(identity, known_tools)
    refused = [t for t in (*tools, *(t for t, _ in gated_pairs)) if t not in allowed]
    if refused:
        raise ValueError(f"tools not allowed for a {identity!r} profile: {', '.join(refused)}")
    prompt = _string_list(data.get("prompt"), "prompt")
    schema = data.get("output_schema")
    if schema is not None:
        from tools.delegation_output_schema import coerce_output_schema
        schema, err = coerce_output_schema(schema)
        if err:
            raise ValueError(err)
    return AgentProfile(name, data["name"], data["description"], identity, data["model_role"], tools, gated_pairs,
                        prompt, schema)


def load_profiles(directory: Path, *, known_tools: set[str], roles: dict) -> LoadedProfiles:
    """Every ``<id>.toml`` under ``directory``, validated. A profile that fails is left out with its error."""
    raw, errors = _read_raw(Path(directory))
    profiles = {}
    for name in raw:
        try:
            profiles[name] = _build(name, _resolve(name, raw), known_tools, roles)
        except ValueError as exc:
            errors[name] = str(exc)
    for name, error in errors.items():
        logger.warning("agent profile %s is unavailable: %s", name, error)
    return LoadedProfiles(profiles, errors)


def profile_tools(profile: AgentProfile, gates: dict) -> list[str]:
    """The whitelist: listed tools, then gated tools whose gate is on."""
    names = list(profile.tools)
    for tool, gate in profile.gated_tools:
        if gates.get(gate) is True and tool not in names:
            names.append(tool)
    return names


def profile_system_prompt(profile: AgentProfile, goal: str, context: Optional[str]) -> str:
    """The whole system prompt of a profile run: its blocks, then the task."""
    return "\n\n".join(p.strip() for p in (*profile.prompt, goal, context or "") if p and p.strip())


_ROUTE_KEYS = ("provider", "base_url", "api_key", "api_mode")


def role_route(role: str, roles: dict, delegation_cfg: Optional[dict]) -> dict:
    """A per-call route shaped like the delegation section: the role's model and effort, on the role's provider
    when it names one, else on the delegation's provider and endpoint."""
    entry = roles.get(role) or {}
    base = {k: (delegation_cfg or {}).get(k) for k in _ROUTE_KEYS if (delegation_cfg or {}).get(k)}
    own = {k: entry[k] for k in _ROUTE_KEYS if entry.get(k)}
    route = own if own.get("provider") or own.get("base_url") else {**base, **own}
    route["model"] = entry.get("model")
    if "reasoning_effort" in entry:
        route["reasoning_effort"] = entry["reasoning_effort"]
    return route


def known_tool_names() -> set[str]:
    from tools.registry import registry
    return set(registry.get_all_tool_names())


_cache: dict[str, Any] = {}


def _fingerprint(current: Settings, tools: set[str]) -> tuple:
    try:
        files = tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in current.directory.glob("*.toml")))
    except OSError:
        files = ()
    return (str(current.directory), files, repr(sorted(current.roles.items())), frozenset(tools))


def load_configured(known_tools: Optional[set[str]] = None) -> tuple[Optional[Settings], LoadedProfiles]:
    """Settings and profiles from the live config; ``(None, empty)`` when the feature is off. Reloaded only when
    the files, the roles or the known tools change."""
    current = load_settings()
    if current is None:
        return None, LoadedProfiles()
    tools = known_tool_names() if known_tools is None else known_tools
    key = _fingerprint(current, tools)
    if _cache.get("key") != key:
        _cache["key"], _cache["loaded"] = key, load_profiles(current.directory, known_tools=tools, roles=current.roles)
    return current, _cache["loaded"]


def apply_profile(agent: Any, profile: AgentProfile, *, goal: str, context: Optional[str], gates: dict,
                  reasoning_effort: Any = None) -> None:
    """Turn a freshly built agent into a run of ``profile``: its system prompt replaces Hermes's, its tools are the
    whitelist alone, and per-turn context injection is off."""
    from model_tools import _apply_dynamic_schemas
    from tools.registry import registry

    names = profile_tools(profile, gates)
    agent._profile_system_prompt = profile_system_prompt(profile, goal, context)
    agent._agent_profile_id = profile.id
    agent.ephemeral_system_prompt = None
    agent.prefill_messages = []
    agent._cached_system_prompt = None
    agent.tools = _apply_dynamic_schemas(registry.get_definitions(set(names), quiet=True))
    agent.valid_tool_names = {t["function"]["name"] for t in agent.tools}
    agent.enabled_toolsets = sorted({ts for ts in (registry.get_toolset_for_tool(n) for n in names) if ts})
    agent.disabled_toolsets = []
    if reasoning_effort is not None:
        from hermes_constants import parse_reasoning_effort
        parsed = parse_reasoning_effort(reasoning_effort)
        if parsed is not None:
            agent.reasoning_config = parsed
