"""terminal.docker_shared_sandbox and terminal.docker_kept_scratch.

The host may point several sessions at one sandbox key (register_container_alias) and register ``chat_view`` for
that key; the sandbox then mounts a chat view, synced to the current chat before each command, instead of one
chat's caches. With docker_kept_scratch a shared sandbox carrying a kept disk keeps /tmp and /var/tmp on the disk;
no sandbox mounts the /home tmpfs. Both switches off is today's behaviour exactly.
"""

import os
import subprocess

import pytest

from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli.config import TERMINAL_CONFIG_ENV_MAP
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_constants import chat_scope_slug, get_hermes_dir, get_hermes_home
from tools import terminal_tool, terminal_tool_backends, terminal_tool_lifecycle
from tools.environments import chat_view as chat_view_module
from tools.environments import docker as docker_env

PERSON, OTHER = "T0ACME001-U0ALICE01", "T0ACME001-U0BOB0001"
KEY, OTHER_KEY = f"person:{PERSON}", f"person:{OTHER}"


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    (tmp_path / "hermes").mkdir()
    before = dict(terminal_tool._task_env_overrides)
    terminal_tool._task_env_overrides.clear()
    with terminal_tool._container_alias_lock:
        aliases = dict(terminal_tool._container_aliases)
        terminal_tool._container_aliases.clear()
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", True)
    monkeypatch.setattr(terminal_tool, "_maybe_reap_docker_orphans", lambda cc: None)
    monkeypatch.setattr(chat_view_module, "_swept", chat_view_module.threading.Event())
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    monkeypatch.setenv("TERMINAL_DOCKER_CACHE_SCOPE", "chat")
    monkeypatch.setenv("TERMINAL_DOCKER_KEPT_DISK", "true")
    yield
    terminal_tool._task_env_overrides.clear()
    terminal_tool._task_env_overrides.update(before)
    with terminal_tool._container_alias_lock:
        terminal_tool._container_aliases.clear()
        terminal_tool._container_aliases.update(aliases)


def _switches(monkeypatch, shared: bool, scratch: bool = False) -> None:
    monkeypatch.setenv("TERMINAL_DOCKER_SHARED_SANDBOX", "true" if shared else "false")
    monkeypatch.setenv("TERMINAL_DOCKER_KEPT_SCRATCH", "true" if scratch else "false")


class _Chat:
    def __init__(self, chat_id: str) -> None:
        self.chat_id = chat_id

    def __enter__(self):
        self.tokens = set_session_vars(platform="slack", chat_id=self.chat_id)
        return self

    def __exit__(self, *_):
        clear_session_vars(self.tokens)


def _point(session: str, key: str = KEY, person: str = PERSON) -> None:
    terminal_tool.register_task_env_overrides(key, {terminal_tool.KEPT_DISK_OVERRIDE: person,
                                                    terminal_tool.CHAT_VIEW_OVERRIDE: True})
    terminal_tool.register_container_alias(session, key)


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


def _docker(monkeypatch, **kwargs):
    docker_env._cgroup_limits_ok = True
    calls: list[list[str]] = []

    def _run(cmd, **_):
        calls.append(list(cmd))
        stdout = "fake-container-id\n" if len(cmd) > 1 and cmd[1] == "run" else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    environment = docker_env.DockerEnvironment(image="img:1", task_id=KEY, persist_across_processes=False, **kwargs)
    [run] = [call for call in calls if len(call) > 1 and call[1] == "run"]
    return environment, run, calls


def _mounts(run: list[str]) -> dict[str, list[str]]:
    pairs = list(zip(run, run[1:]))
    return {"bind": [value for flag, value in pairs if flag == "-v"],
            "tmpfs": [value.split(":")[0] for flag, value in pairs if flag == "--tmpfs"]}


def _drop(chat: str, name: str, body: str = "x", subpath=("cache/documents", "document_cache")):
    with _Chat(chat):
        folder = get_hermes_dir(*subpath)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(body)
    return folder / name


def _seen(environment, chat: str, name: str):
    return environment._chat_view.path / "cache/documents" / "chats" / chat_scope_slug("slack", chat) / name


class TestSwitches:
    def test_both_switches_are_terminal_settings_off_by_default(self):
        assert TERMINAL_CONFIG_ENV_MAP["docker_shared_sandbox"] == "TERMINAL_DOCKER_SHARED_SANDBOX"
        assert TERMINAL_CONFIG_ENV_MAP["docker_kept_scratch"] == "TERMINAL_DOCKER_KEPT_SCRATCH"
        assert DEFAULT_CONFIG["terminal"]["docker_shared_sandbox"] is False
        assert DEFAULT_CONFIG["terminal"]["docker_kept_scratch"] is False

    def test_sessions_pointed_at_one_key_share_its_sandbox_and_disk(self, monkeypatch):
        _switches(monkeypatch, True)
        _point("sess-dm")
        _point("sess-thread")
        assert terminal_tool._resolve_container_task_id("sess-dm") == terminal_tool._resolve_container_task_id(
            "sess-thread") == KEY
        built = _built_kwargs(monkeypatch, "sess-dm")
        assert built["kept_disk"] == PERSON and built["chat_view"] is True

    def test_a_dropped_alias_resolves_to_the_session_s_own_sandbox(self, monkeypatch):
        _switches(monkeypatch, True)
        _point("sess-dm")
        terminal_tool.drop_container_alias("sess-dm")
        assert terminal_tool._resolve_container_task_id("sess-dm") == "sess-dm"
        assert "chat_view" not in _built_kwargs(monkeypatch, "sess-dm")

    def test_redteam_the_switch_off_never_builds_a_chat_view(self, monkeypatch):
        _switches(monkeypatch, False)
        _point("sess-dm")
        assert "chat_view" not in _built_kwargs(monkeypatch, "sess-dm")

    def test_redteam_two_people_never_resolve_to_one_sandbox(self, monkeypatch):
        _switches(monkeypatch, True)
        _point("sess-alice")
        _point("sess-bob", OTHER_KEY, OTHER)
        assert terminal_tool._resolve_container_task_id("sess-alice") != terminal_tool._resolve_container_task_id(
            "sess-bob")
        assert _built_kwargs(monkeypatch, "sess-bob")["kept_disk"] == OTHER

    def test_redteam_a_chat_view_override_on_a_session_key_is_ignored_unless_true(self, monkeypatch):
        _switches(monkeypatch, True)
        terminal_tool.register_task_env_overrides("sess-a", {terminal_tool.CHAT_VIEW_OVERRIDE: "yes"})
        assert "chat_view" not in _built_kwargs(monkeypatch, "sess-a")

    def test_a_delegated_child_follows_its_parent_into_the_shared_sandbox(self, monkeypatch):
        _switches(monkeypatch, True)
        _point("sess-dm")
        terminal_tool.register_container_alias("child-1", "sess-dm")
        assert terminal_tool._resolve_container_task_id("child-1") == KEY


class TestChatView:
    def test_the_view_replaces_the_chat_cache_mounts(self, monkeypatch):
        with _Chat("D0ALICE"):
            environment, run, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        binds = _mounts(run)["bind"]
        views = [b for b in binds if str(environment._chat_view.path) in b]
        assert views and all(b.endswith(":ro") for b in views)
        assert "/root/.hermes/cache/documents:ro" in {b.split(":", 1)[1] for b in views}
        assert not any("/chats/" in b for b in binds)

    def test_each_command_brings_in_the_current_chat_s_files(self, monkeypatch):
        with _Chat("D0ALICE"):
            environment, _, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        source = _drop("C0GROUP", "brief.pdf")
        with _Chat("C0GROUP"):
            environment._before_execute()
        seen = _seen(environment, "C0GROUP", "brief.pdf")
        assert seen.is_file() and os.path.samefile(seen, source)

    def test_a_file_gone_from_the_chat_goes_from_the_view(self, monkeypatch):
        with _Chat("D0ALICE"):
            environment, _, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        source = _drop("D0ALICE", "old.txt")
        with _Chat("D0ALICE"):
            environment._before_execute()
            source.unlink()
            environment._before_execute()
        assert not _seen(environment, "D0ALICE", "old.txt").exists()

    def test_a_replaced_file_is_relinked(self, monkeypatch):
        with _Chat("D0ALICE"):
            environment, _, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        source = _drop("D0ALICE", "a.txt", "one")
        with _Chat("D0ALICE"):
            environment._before_execute()
        source.unlink()
        _drop("D0ALICE", "a.txt", "two")
        with _Chat("D0ALICE"):
            environment._before_execute()
        assert _seen(environment, "D0ALICE", "a.txt").read_text() == "two"

    def test_redteam_a_chat_nobody_ran_in_never_enters_the_view(self, monkeypatch):
        with _Chat("D0ALICE"):
            environment, _, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        _drop("D0BOB", "bob-secret.txt")
        _drop("D0ALICE", "mine.txt")
        with _Chat("D0ALICE"):
            environment._before_execute()
        assert _seen(environment, "D0ALICE", "mine.txt").exists()
        assert not any(p.name == "bob-secret.txt" for p in environment._chat_view.path.rglob("*"))

    def test_redteam_two_people_s_views_are_separate(self, monkeypatch):
        with _Chat("C0GROUP"):
            alice, _, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
            bob, _, _ = _docker(monkeypatch, kept_disk=OTHER, chat_view=True)
        _drop("D0ALICE", "alice.txt")
        with _Chat("D0ALICE"):
            alice._before_execute()
        assert alice._chat_view.path != bob._chat_view.path
        assert not any(p.name == "alice.txt" for p in bob._chat_view.path.rglob("*"))

    def test_redteam_symlinks_in_a_chat_cache_are_not_followed(self, monkeypatch, tmp_path):
        with _Chat("D0ALICE"):
            environment, _, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        secret = tmp_path / "secret"
        secret.write_text("host")
        folder = _drop("D0ALICE", "ok.txt").parent
        (folder / "link").symlink_to(secret)
        with _Chat("D0ALICE"):
            environment._before_execute()
        assert not _seen(environment, "D0ALICE", "link").exists()

    def test_redteam_a_context_outside_any_chat_brings_in_nothing(self, monkeypatch):
        with _Chat("D0ALICE"):
            environment, _, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        _drop("D0ALICE", "mine.txt")
        environment._before_execute()
        assert not [p for p in environment._chat_view.path.rglob("*") if p.is_file()]

    def test_the_view_goes_with_the_sandbox(self, monkeypatch):
        with _Chat("D0ALICE"):
            environment, _, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        view = environment._chat_view.path
        environment.cleanup()
        environment.wait_for_cleanup()
        assert not view.exists()

    def test_a_new_process_sweeps_views_left_by_the_last_one(self, monkeypatch):
        stale = get_hermes_home() / chat_view_module.CHAT_VIEWS_DIR / "deadbeef"
        stale.mkdir(parents=True)
        with _Chat("D0ALICE"):
            _docker(monkeypatch, kept_disk=PERSON, chat_view=True)
        assert not stale.exists()

    def test_without_a_view_the_sandbox_mounts_its_own_chat_as_before(self, monkeypatch):
        with _Chat("D0ALICE"):
            _, run, _ = _docker(monkeypatch, kept_disk=PERSON)
        assert any("/chats/" in b for b in _mounts(run)["bind"])


class TestIdleReaper:
    def _env(self, key):
        class _Env:
            cleaned = False
        terminal_tool._active_environments[key] = _Env()
        terminal_tool._last_activity[key] = 0.0

    def test_a_running_process_of_any_pointed_session_keeps_the_shared_sandbox(self, monkeypatch):
        _switches(monkeypatch, True)
        _point("sess-thread")
        self._env(KEY)
        from tools.process_registry import process_registry
        monkeypatch.setattr(process_registry, "running_owner_task_ids", lambda: {"sess-thread"})
        monkeypatch.setattr(terminal_tool_lifecycle, "_teardown_env", lambda env, task_id, **_: None)
        try:
            terminal_tool_lifecycle._cleanup_inactive_envs(lifetime_seconds=60)
            assert KEY in terminal_tool._active_environments
        finally:
            terminal_tool._active_environments.pop(KEY, None)
            terminal_tool._last_activity.pop(KEY, None)

    def test_redteam_with_the_switch_off_it_is_reaped_as_today(self, monkeypatch):
        _switches(monkeypatch, False)
        _point("sess-thread")
        self._env(KEY)
        from tools.process_registry import process_registry
        monkeypatch.setattr(process_registry, "running_owner_task_ids", lambda: {"sess-thread"})
        monkeypatch.setattr(terminal_tool_lifecycle, "_teardown_env", lambda env, task_id, **_: None)
        terminal_tool_lifecycle._cleanup_inactive_envs(lifetime_seconds=60)
        assert KEY not in terminal_tool._active_environments

    def test_closing_one_session_leaves_the_shared_sandbox(self, monkeypatch):
        _switches(monkeypatch, True)
        _point("sess-thread")
        self._env(KEY)
        try:
            terminal_tool_lifecycle.cleanup_vm("sess-thread")
            assert KEY in terminal_tool._active_environments
        finally:
            terminal_tool._active_environments.pop(KEY, None)
            terminal_tool._last_activity.pop(KEY, None)


def _disk(name: str = PERSON):
    return get_hermes_home() / docker_env.KEPT_DISKS_DIR / name


class TestKeptScratch:
    def test_a_shared_sandbox_keeps_tmp_on_the_disk_and_empties_it_at_start(self, monkeypatch):
        with _Chat("D0ALICE"):
            _, run, calls = _docker(monkeypatch, kept_disk=PERSON, chat_view=True, kept_scratch=True)
        mounts = _mounts(run)
        assert f"{_disk() / 'tmp'}:/tmp" in mounts["bind"]
        assert f"{_disk() / 'var-tmp'}:/var/tmp" in mounts["bind"]
        assert not {"/tmp", "/var/tmp", "/home", "/root", "/workspace"} & set(mounts["tmpfs"])
        assert "/run" in mounts["tmpfs"]
        emptied = [c for c in calls if len(c) > 1 and c[1] == "exec"]
        assert emptied and "/tmp" in emptied[0][-1] and "/var/tmp" in emptied[0][-1]

    def test_redteam_a_sandbox_of_one_session_keeps_tmp_in_memory(self, monkeypatch):
        with _Chat("D0ALICE"):
            _, run, calls = _docker(monkeypatch, kept_disk=PERSON, kept_scratch=True)
        mounts = _mounts(run)
        assert {"/tmp", "/var/tmp"} <= set(mounts["tmpfs"]) and "/home" not in mounts["tmpfs"]
        assert not any(b.endswith(":/tmp") for b in mounts["bind"])
        assert not [c for c in calls if len(c) > 1 and c[1] == "exec"]

    def test_without_a_disk_only_home_leaves_memory(self, monkeypatch):
        with _Chat("D0ALICE"):
            _, run, _ = _docker(monkeypatch, kept_scratch=True)
        tmpfs = set(_mounts(run)["tmpfs"])
        assert "/home" not in tmpfs and {"/root", "/tmp", "/var/tmp", "/run"} <= tmpfs

    def test_the_switch_off_is_today_s_tmpfs_exactly(self, monkeypatch):
        with _Chat("D0ALICE"):
            _, plain, _ = _docker(monkeypatch, kept_disk=PERSON)
            _, off, _ = _docker(monkeypatch, kept_disk=PERSON, chat_view=True, kept_scratch=False)
        assert _mounts(off)["tmpfs"] == _mounts(plain)["tmpfs"]

    def test_the_backend_hands_the_switch_to_shared_and_single_sandboxes(self, monkeypatch):
        _switches(monkeypatch, True, scratch=True)
        _point("sess-dm")
        assert _built_kwargs(monkeypatch, "sess-dm")["kept_scratch"] is True
        assert _built_kwargs(monkeypatch, "sess-alone")["kept_scratch"] is True
        _switches(monkeypatch, True, scratch=False)
        assert "kept_scratch" not in _built_kwargs(monkeypatch, "sess-alone")
