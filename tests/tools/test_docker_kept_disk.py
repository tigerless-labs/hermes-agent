"""terminal.docker_kept_disk: a session sandbox may carry a kept disk that outlives it.

The host registers a ``kept_disk`` override for a task; with the switch on, that task's session sandbox mounts
``<hermes home>/kept-disks/<name>/home`` at /root and ``.../workspace`` at /workspace instead of tmpfs. Everything
else stays as before: the switch off, a malformed name, another task, the prompt-time probe, persistent mode.
"""

import subprocess

import pytest

from hermes_cli.config import TERMINAL_CONFIG_ENV_MAP
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_constants import get_hermes_home
from tools import terminal_tool, terminal_tool_backends
from tools.environments import docker as docker_env

PERSON, OTHER = "T0ACME001-U0ALICE01", "T0ACME001-U0BOB0001"
MALFORMED = ["", ".hidden", "-dash", "a/b", "../escape", "a:b", "a b", "x" * 82, "kept\n", "名字"]


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    before = dict(terminal_tool._task_env_overrides)
    terminal_tool._task_env_overrides.clear()
    with terminal_tool._container_alias_lock:
        aliases = dict(terminal_tool._container_aliases)
        terminal_tool._container_aliases.clear()
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", True)
    monkeypatch.setattr(terminal_tool, "_maybe_reap_docker_orphans", lambda cc: None)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    yield
    terminal_tool._task_env_overrides.clear()
    terminal_tool._task_env_overrides.update(before)
    with terminal_tool._container_alias_lock:
        terminal_tool._container_aliases.clear()
        terminal_tool._container_aliases.update(aliases)


def _switch(monkeypatch, on: bool) -> None:
    monkeypatch.setenv("TERMINAL_DOCKER_KEPT_DISK", "true" if on else "false")


def _built_kwargs(monkeypatch, task_id: str) -> dict:
    captured: dict = {}

    class _FakeDockerEnv:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(terminal_tool_backends, "_DockerEnvironment", _FakeDockerEnv)
    terminal_tool_backends._create_environment(
        env_type="docker", image="img:1", cwd="/root", timeout=60, container_config={},
        task_id=terminal_tool._resolve_container_task_id(task_id))
    return captured


def _docker_run_args(monkeypatch, **kwargs):
    docker_env._cgroup_limits_ok = True
    calls: list[list[str]] = []

    def _run(cmd, **_):
        calls.append(list(cmd))
        stdout = "fake-container-id\n" if len(cmd) > 1 and cmd[1] == "run" else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    environment = docker_env.DockerEnvironment(image="img:1", task_id="sess-a", persist_across_processes=False,
                                               **kwargs)
    [run] = [call for call in calls if len(call) > 1 and call[1] == "run"]
    return environment, run


def _mounts(run: list[str]) -> dict[str, list[str]]:
    pairs = list(zip(run, run[1:]))
    return {"bind": [value for flag, value in pairs if flag == "-v"],
            "tmpfs": [value.split(":")[0] for flag, value in pairs if flag == "--tmpfs"]}


def _disk(name: str = PERSON):
    return get_hermes_home() / docker_env.KEPT_DISKS_DIR / name


class TestSwitchAndOverride:
    def test_the_switch_is_a_terminal_setting_off_by_default(self):
        assert TERMINAL_CONFIG_ENV_MAP["docker_kept_disk"] == "TERMINAL_DOCKER_KEPT_DISK"
        assert DEFAULT_CONFIG["terminal"]["docker_kept_disk"] is False

    def test_a_task_with_a_kept_disk_hands_it_to_its_sandbox(self, monkeypatch):
        _switch(monkeypatch, True)
        terminal_tool.register_task_env_overrides("sess-a", {terminal_tool.KEPT_DISK_OVERRIDE: PERSON})
        assert _built_kwargs(monkeypatch, "sess-a")["kept_disk"] == PERSON

    def test_redteam_the_switch_off_ignores_a_registered_kept_disk(self, monkeypatch):
        _switch(monkeypatch, False)
        terminal_tool.register_task_env_overrides("sess-a", {terminal_tool.KEPT_DISK_OVERRIDE: PERSON})
        assert "kept_disk" not in _built_kwargs(monkeypatch, "sess-a")

    def test_redteam_another_task_never_inherits_a_kept_disk(self, monkeypatch):
        _switch(monkeypatch, True)
        terminal_tool.register_task_env_overrides("sess-a", {terminal_tool.KEPT_DISK_OVERRIDE: PERSON})
        assert "kept_disk" not in _built_kwargs(monkeypatch, "sess-b")
        assert "kept_disk" not in _built_kwargs(monkeypatch, "prompt-backend-probe")
        assert "kept_disk" not in _built_kwargs(monkeypatch, "default")

    def test_a_delegated_child_shares_its_parent_s_disk(self, monkeypatch):
        _switch(monkeypatch, True)
        terminal_tool.register_task_env_overrides("sess-a", {terminal_tool.KEPT_DISK_OVERRIDE: PERSON})
        terminal_tool.register_container_alias("child-1", "sess-a")
        assert _built_kwargs(monkeypatch, "child-1")["kept_disk"] == PERSON

    def test_redteam_a_child_s_own_override_never_replaces_its_parent_s_disk(self, monkeypatch):
        _switch(monkeypatch, True)
        terminal_tool.register_task_env_overrides("sess-a", {terminal_tool.KEPT_DISK_OVERRIDE: PERSON})
        terminal_tool.register_task_env_overrides("child-1", {terminal_tool.KEPT_DISK_OVERRIDE: OTHER})
        terminal_tool.register_container_alias("child-1", "sess-a")
        assert _built_kwargs(monkeypatch, "child-1")["kept_disk"] == PERSON

    def test_a_kept_disk_is_not_an_isolation_key(self, monkeypatch):
        _switch(monkeypatch, True)
        before = terminal_tool._resolve_container_task_id("sess-a")
        terminal_tool.register_task_env_overrides("sess-a", {terminal_tool.KEPT_DISK_OVERRIDE: PERSON})
        assert terminal_tool.KEPT_DISK_OVERRIDE not in terminal_tool._ISOLATION_OVERRIDE_KEYS
        assert terminal_tool._has_isolation_overrides("sess-a") is False
        assert terminal_tool._resolve_container_task_id("sess-a") == before

    def test_redteam_persistent_mode_carries_no_kept_disk(self, monkeypatch):
        _switch(monkeypatch, True)
        monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")
        terminal_tool.register_task_env_overrides("sess-a", {terminal_tool.KEPT_DISK_OVERRIDE: PERSON})
        assert "kept_disk" not in _built_kwargs(monkeypatch, "sess-a")


class TestMounts:
    def test_the_kept_disk_replaces_the_root_and_workspace_tmpfs(self, monkeypatch):
        _, run = _docker_run_args(monkeypatch, kept_disk=PERSON)
        mounts = _mounts(run)
        assert f"{_disk() / 'home'}:/root" in mounts["bind"]
        assert f"{_disk() / 'workspace'}:/workspace" in mounts["bind"]
        assert "/home" in mounts["tmpfs"]
        assert "/root" not in mounts["tmpfs"] and "/workspace" not in mounts["tmpfs"]
        assert (_disk() / "home").is_dir() and (_disk() / "workspace").is_dir()

    def test_a_claimed_workspace_leaves_only_the_home_part(self, monkeypatch, tmp_path):
        claimed = tmp_path / "claimed"
        claimed.mkdir()
        _, run = _docker_run_args(monkeypatch, kept_disk=PERSON, volumes=[f"{claimed}:/workspace"])
        mounts = _mounts(run)
        assert f"{_disk() / 'home'}:/root" in mounts["bind"]
        assert not any(bind.startswith(str(_disk() / "workspace")) for bind in mounts["bind"])
        assert not (_disk() / "workspace").exists()

    @pytest.mark.parametrize("name", MALFORMED)
    def test_redteam_a_malformed_name_means_today_s_tmpfs_exactly(self, monkeypatch, name):
        _, plain = _docker_run_args(monkeypatch)
        _, named = _docker_run_args(monkeypatch, kept_disk=name)
        assert _mounts(named) == _mounts(plain)
        assert not (get_hermes_home() / docker_env.KEPT_DISKS_DIR).exists()

    def test_redteam_two_people_never_share_a_disk(self, monkeypatch):
        _, first = _docker_run_args(monkeypatch, kept_disk=PERSON)
        _, second = _docker_run_args(monkeypatch, kept_disk=OTHER)
        writable = lambda run: {bind for bind in _mounts(run)["bind"] if not bind.endswith(":ro")}
        assert writable(first) and writable(second) and not writable(first) & writable(second)

    @pytest.mark.parametrize("force_remove", [True, False])
    def test_the_kept_disk_survives_the_sandbox_s_cleanup(self, monkeypatch, force_remove):
        environment, _ = _docker_run_args(monkeypatch, kept_disk=PERSON)
        (_disk() / "workspace" / "notes.txt").write_text("kept")
        environment.cleanup(force_remove=force_remove)
        environment.wait_for_cleanup()
        assert (_disk() / "workspace" / "notes.txt").read_text() == "kept"
        assert (_disk() / "home").is_dir()

    def test_the_kept_disk_survives_cleanup_before_any_container(self, monkeypatch):
        environment, _ = _docker_run_args(monkeypatch, kept_disk=PERSON)
        environment._container_id = None
        environment.cleanup()
        assert (_disk() / "home").is_dir() and (_disk() / "workspace").is_dir()
