"""A ``docker run`` the daemon refuses as busy waits and asks again, then reports the daemon's own sentence
(``terminal.docker_busy_refusal``, ``docker_busy_wait_seconds``, ``docker_busy_retry_seconds``).

A daemon behind a gate that caps how many containers run at once refuses a create with
``Error response from daemon: <gate>: busy: …``. Upstream raises the bare ``CalledProcessError`` — the failed command
line without its stderr — so the model is told the sandbox failed and nothing waits for a free place.
"""

import json
import subprocess

import pytest

import hermes_cli.config as hermes_config
from tools.environments import docker as docker_env
from tools.environments import docker_busy

GATE = "lara docker gate: busy:"
BUSY = "lara docker gate: busy: this company already holds its 2 containers; try again when one has finished"
BUSY_STDERR = f"docker: Error response from daemon: {BUSY}\n\nRun 'docker run --help' for more information\n"
SECRET = "sk-forwarded-secret-value"


class Daemon:
    """``subprocess.run`` stand-in: ``docker run`` answers from a script of outcomes, the rest succeed."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.runs: list[list[str]] = []
        self.removed: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        if isinstance(cmd, list) and len(cmd) >= 2:
            if cmd[1] == "run" and "sleep" in cmd and "infinity" in cmd:
                self.runs.append(list(cmd))
                outcome = self.outcomes.pop(0) if self.outcomes else "ok"
                if outcome == "ok":
                    return subprocess.CompletedProcess(cmd, 0, stdout="fresh-container-id\n", stderr="")
                if outcome == "timeout":
                    raise subprocess.TimeoutExpired(cmd, 120)
                raise subprocess.CalledProcessError(125, cmd, output="", stderr=outcome)
            if cmd[1] == "rm":
                self.removed.append(list(cmd))
            if cmd[1] == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


class Clock:
    def __init__(self):
        self.slept: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(docker_busy, "sleep", clock.sleep)
    return clock


def _configure(monkeypatch, **terminal) -> None:
    monkeypatch.setattr(hermes_config, "load_config_readonly", lambda: {"terminal": terminal})


def _start(monkeypatch, daemon: Daemon):
    docker_env._cgroup_limits_ok = True
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_get_active_profile_name", lambda: "default")
    monkeypatch.setattr(docker_env.subprocess, "run", daemon)
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    return docker_env.DockerEnvironment(image="python:3.11", cwd="/root", timeout=60, cpu=0, memory=0, disk=0,
                                        persistent_filesystem=False, task_id="busy-task", volumes=[],
                                        network=True, persist_across_processes=False,
                                        env={"FORWARDED": SECRET})


ON = {"docker_busy_refusal": GATE, "docker_busy_wait_seconds": 30, "docker_busy_retry_seconds": 5}


def test_without_the_switch_a_busy_refusal_fails_as_upstream_does(monkeypatch, clock):
    _configure(monkeypatch)
    daemon = Daemon([BUSY_STDERR, "ok"])
    with pytest.raises(subprocess.CalledProcessError):
        _start(monkeypatch, daemon)
    assert len(daemon.runs) == 1 and len(daemon.removed) == 1 and clock.slept == []


def test_a_short_burst_waits_for_a_free_place_and_never_surfaces(monkeypatch, clock):
    _configure(monkeypatch, **ON)
    daemon = Daemon([BUSY_STDERR, BUSY_STDERR, "ok"])
    env = _start(monkeypatch, daemon)
    assert env._container_id == "fresh-container-id"
    assert len(daemon.runs) == 3 and clock.slept == [5, 5] and daemon.removed == []
    assert len({tuple(run) for run in daemon.runs}) == 1


def test_a_refusal_that_outlasts_the_wait_reports_the_daemon_s_sentence_alone(monkeypatch, clock):
    _configure(monkeypatch, **ON)
    daemon = Daemon([BUSY_STDERR] * 50)
    with pytest.raises(docker_busy.DockerBusy) as refused:
        _start(monkeypatch, daemon)
    assert str(refused.value) == BUSY
    assert refused.value.__cause__ is None and refused.value.__suppress_context__
    assert len(daemon.runs) == 1 + 30 // 5 and sum(clock.slept) <= 30 and len(daemon.removed) == 1


@pytest.mark.parametrize("wait, retry", [(30, 7), (4, 5), (0, 5), (61, 1)])
def test_redteam_the_retries_never_pass_their_bound(monkeypatch, clock, wait, retry):
    _configure(monkeypatch, docker_busy_refusal=GATE, docker_busy_wait_seconds=wait, docker_busy_retry_seconds=retry)
    daemon = Daemon([BUSY_STDERR] * 500)
    with pytest.raises(docker_busy.DockerBusy):
        _start(monkeypatch, daemon)
    assert sum(clock.slept) <= wait and len(daemon.runs) == 1 + int(wait // retry)


def test_the_model_reads_the_sentence_and_no_command_line_secret_or_host_path(monkeypatch, clock):
    from tools.terminal_tool import _fatal_error_json

    _configure(monkeypatch, **ON)
    with pytest.raises(docker_busy.DockerBusy) as refused:
        _start(monkeypatch, Daemon([BUSY_STDERR] * 50))
    try:
        raise refused.value
    except docker_busy.DockerBusy as error:
        seen = json.loads(_fatal_error_json(error))
    assert seen["error"] == f"Failed to execute command: {BUSY}"
    shown = json.dumps(seen)
    assert SECRET not in shown and "sleep infinity" not in shown and "docker run" not in shown and "--name" not in shown


OTHER_FAILURES = [
    "docker: Error response from daemon: Conflict. The container name \"/hermes-1\" is already in use.\n",
    "docker: Error response from daemon: No such image: python:3.11\n",
    "Unable to find image 'python:3.11' locally\n",
    "docker: Error response from daemon: lara docker gate: refused a container on another network\n",
    "",
]


@pytest.mark.parametrize("stderr", OTHER_FAILURES)
def test_every_other_docker_run_failure_fails_exactly_as_upstream(monkeypatch, clock, stderr):
    _configure(monkeypatch, **ON)
    daemon = Daemon([stderr, "ok"])
    with pytest.raises(subprocess.CalledProcessError) as failed:
        _start(monkeypatch, daemon)
    assert not isinstance(failed.value, docker_busy.DockerBusy)
    assert len(daemon.runs) == 1 and len(daemon.removed) == 1 and clock.slept == []


def test_a_timeout_while_waiting_fails_as_upstream(monkeypatch, clock):
    _configure(monkeypatch, **ON)
    daemon = Daemon([BUSY_STDERR, "timeout", "ok"])
    with pytest.raises(subprocess.TimeoutExpired):
        _start(monkeypatch, daemon)
    assert len(daemon.runs) == 2 and len(daemon.removed) == 1


LOOKALIKES = [
    f"{BUSY}\n",
    f"some log line: Error response from daemon: {BUSY}\n",
    f"docker: Error response from daemon: an error that quotes {BUSY}\n",
    f"docker: Error response from daemon:  {BUSY}\n",
    f"docker: error response from daemon: {BUSY}\n",
]


@pytest.mark.parametrize("stderr", LOOKALIKES)
def test_redteam_busy_words_anywhere_but_the_start_of_the_daemon_s_refusal_are_not_the_refusal(
        monkeypatch, clock, stderr):
    _configure(monkeypatch, **ON)
    daemon = Daemon([stderr, "ok"])
    with pytest.raises(subprocess.CalledProcessError) as failed:
        _start(monkeypatch, daemon)
    assert not isinstance(failed.value, docker_busy.DockerBusy) and len(daemon.runs) == 1 and clock.slept == []


def test_redteam_the_refusal_is_read_from_the_daemon_s_error_stream_only(monkeypatch, clock):
    _configure(monkeypatch, **ON)
    assert docker_busy.refusal_of(subprocess.CalledProcessError(1, ["docker", "exec"], output=BUSY_STDERR, stderr="")) is None
    assert docker_busy.refusal_of(subprocess.CompletedProcess(["docker", "exec"], 0, stdout=BUSY_STDERR, stderr="")) is None
    assert docker_busy.refusal_of(subprocess.TimeoutExpired(["docker", "run"], 120, output=BUSY_STDERR, stderr=BUSY_STDERR)) is None
    assert docker_busy.refusal_of(subprocess.CalledProcessError(125, ["docker", "run"], output="", stderr=BUSY_STDERR)) == BUSY


@pytest.mark.parametrize("terminal", [
    {"docker_busy_refusal": ""}, {"docker_busy_refusal": None}, {"docker_busy_refusal": 7},
    {"docker_busy_refusal": GATE, "docker_busy_wait_seconds": -1},
    {"docker_busy_refusal": GATE, "docker_busy_wait_seconds": "soon"},
    {"docker_busy_refusal": GATE, "docker_busy_wait_seconds": float("inf")},
    {"docker_busy_refusal": GATE, "docker_busy_wait_seconds": 30, "docker_busy_retry_seconds": 0},
    {"docker_busy_refusal": GATE, "docker_busy_wait_seconds": 30, "docker_busy_retry_seconds": float("nan")},
])
def test_redteam_settings_out_of_shape_leave_upstream_behaviour(monkeypatch, clock, terminal):
    _configure(monkeypatch, **terminal)
    daemon = Daemon([BUSY_STDERR, "ok"])
    with pytest.raises(subprocess.CalledProcessError) as failed:
        _start(monkeypatch, daemon)
    assert not isinstance(failed.value, docker_busy.DockerBusy) and len(daemon.runs) == 1 and clock.slept == []


def test_an_unreadable_config_leaves_upstream_behaviour(monkeypatch, clock):
    def broken():
        raise OSError("config unreadable")

    monkeypatch.setattr(hermes_config, "load_config_readonly", broken)
    daemon = Daemon([BUSY_STDERR, "ok"])
    with pytest.raises(subprocess.CalledProcessError):
        _start(monkeypatch, daemon)
    assert len(daemon.runs) == 1


def test_an_interrupted_turn_stops_waiting_and_reports_the_sentence(monkeypatch, clock):
    _configure(monkeypatch, **ON)
    asked = iter([False, True])
    monkeypatch.setattr(docker_busy, "is_interrupted", lambda: next(asked, True))
    daemon = Daemon([BUSY_STDERR] * 50)
    with pytest.raises(docker_busy.DockerBusy) as refused:
        _start(monkeypatch, daemon)
    assert str(refused.value) == BUSY and len(daemon.runs) == 2


def test_an_overlong_refusal_is_cut_to_its_bound(monkeypatch, clock):
    _configure(monkeypatch, docker_busy_refusal=GATE, docker_busy_wait_seconds=0, docker_busy_retry_seconds=5)
    long_busy = BUSY + " x" * 1000
    with pytest.raises(docker_busy.DockerBusy) as refused:
        _start(monkeypatch, Daemon([f"docker: Error response from daemon: {long_busy}\n"]))
    assert str(refused.value) == long_busy[:docker_busy.SENTENCE_CHARS]


def test_the_switch_is_off_by_default():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    terminal = DEFAULT_CONFIG["terminal"]
    assert terminal["docker_busy_refusal"] == "" and terminal["docker_busy_wait_seconds"] == 0
    assert terminal["docker_busy_retry_seconds"] > 0
