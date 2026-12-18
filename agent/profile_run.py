"""Run one step of a background agent profile in its own process (Lara fork addition).

    python -m agent.profile_run --profile ID --person PERSON --task FILE --result FILE

Only ``none`` profiles run here: no platform identity, no plugins, no MCP servers, no memory, no context files,
nothing written to the session store. The person is fixed by the caller and is the only one whose conversations
the step can read. The result file is written, atomically, only when the model submitted a result of the required
shape. Exit status: 0 written, 1 the step ran without a valid result, 2 refused before any model call.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

WRITTEN, NO_RESULT, REFUSED = 0, 1, 2
_PERSON = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:@-]{0,127}")


class Refused(Exception):
    pass


def _arguments(argv: Optional[list[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="agent.profile_run")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--person", required=True)
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    return parser.parse_args(argv)


def _profile(profile_id: str):
    from agent.agent_profiles import NO_IDENTITY, load_profiles, load_settings, known_tool_names
    from tools.registry import discover_builtin_tools
    current = load_settings()
    if current is None:
        raise Refused("agent profiles are off (agent_profiles.dir is not set)")
    discover_builtin_tools()
    loaded = load_profiles(current.directory, known_tools=known_tool_names(), roles=current.roles)
    profile = loaded.profiles.get(profile_id)
    if profile is None:
        raise Refused(f"no usable profile {profile_id!r}: {loaded.errors.get(profile_id, 'not found')}")
    if profile.identity != NO_IDENTITY:
        raise Refused(f"profile {profile_id!r} declares identity {profile.identity!r}; the run-step runs only "
                      f"{NO_IDENTITY!r} profiles")
    return current, profile


def _credentials(route: dict) -> dict:
    if route.get("provider") or route.get("base_url"):
        from tools.delegate_tool_config import _resolve_delegation_credentials
        return _resolve_delegation_credentials(route, None)
    from hermes_cli.runtime_provider import resolve_runtime_provider
    runtime = resolve_runtime_provider(requested=None, target_model=route.get("model"))
    return {**runtime, "model": route.get("model")}


def _max_iterations(config: dict) -> int:
    from hermes_cli.config import resolve_turn_limit
    section = config.get("agent_profiles") or {}
    return resolve_turn_limit(section.get("max_iterations", (config.get("delegation") or {}).get("max_iterations")))


def _write_atomically(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def run_step(profile_id: str, person: str, task: str, result_path: Path) -> int:
    if not _PERSON.fullmatch(person or ""):
        raise Refused("person must be a platform user id (letters, digits, '_', ':', '@', '-')")
    if not task.strip():
        raise Refused("the task is empty")
    from hermes_cli.config import load_config_readonly
    from hermes_constants import get_hermes_home
    from agent.agent_profiles import apply_profile, role_route
    from tools import profile_background_tools as background

    config = load_config_readonly()
    current, profile = _profile(profile_id)
    route = role_route(profile.model_role, current.roles, config.get("delegation") or {})
    creds = _credentials(route)
    step = background.Step(person=person, state_db=get_hermes_home() / "state.db", output_schema=profile.output_schema)
    background.register(step)

    from run_agent import AIAgent
    agent = AIAgent(
        model=creds.get("model"), api_key=creds.get("api_key"), base_url=creds.get("base_url"),
        provider=creds.get("provider"), api_mode=creds.get("api_mode"),
        request_overrides=creds.get("request_overrides"), max_iterations=_max_iterations(config),
        enabled_toolsets=[background.TOOLSET], quiet_mode=True, platform="subagent", skip_context_files=True,
        skip_memory=True, skip_background_review=True, session_db=None)
    agent._persist_disabled = True
    apply_profile(agent, profile, goal=task, context=None, gates=current.gates,
                  reasoning_effort=route.get("reasoning_effort"))
    agent.run_conversation(task)
    if not step.submitted:
        return NO_RESULT
    _write_atomically(result_path, step.submission[0])
    return WRITTEN


def main(argv: Optional[list[str]] = None) -> int:
    args = _arguments(argv)
    os.environ["HERMES_SAFE_MODE"] = "1"
    try:
        from hermes_cli.env_loader import load_hermes_dotenv
        load_hermes_dotenv()
        task = args.task.read_text(encoding="utf-8")
        code = run_step(args.profile, args.person, task, args.result)
    except Refused as exc:
        print(json.dumps({"profile": args.profile, "status": "refused", "reason": str(exc)}))
        return REFUSED
    print(json.dumps({"profile": args.profile, "status": "written" if code == WRITTEN else "no_result"}))
    return code


if __name__ == "__main__":
    sys.exit(main())
