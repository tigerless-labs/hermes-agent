"""Lara fork: the cgroup probe runs once for a burst of spawns and leaves no container behind.

A burst of new sandboxes right after a restart all found the probe uncached and each ran its own
probe container; under a container cap the extra probes were refused at start and stayed "Created",
holding the cap's places for good.
"""
import subprocess
import threading
import time

import pytest

import tools.environments.docker as docker_env

SPAWNS = 8


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    docker_env._cgroup_limits_ok = None
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    yield
    docker_env._cgroup_limits_ok = None


def _burst(call):
    start = threading.Barrier(SPAWNS)
    answers = []

    def spawn():
        start.wait()
        answers.append(call())

    threads = [threading.Thread(target=spawn) for _ in range(SPAWNS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    return answers


def _runs(answer):
    calls = []

    def run(cmd, *a, **k):
        calls.append(cmd)
        if cmd[1] == "run":
            time.sleep(0.2)
            return answer(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return calls, run


@pytest.mark.parametrize("returncode, stderr", [(0, ""), (125, "lara docker gate: busy: this company already holds its 6 containers")])
def test_a_burst_of_spawns_runs_one_probe_and_shares_its_answer(monkeypatch, returncode, stderr):
    calls, run = _runs(lambda cmd: subprocess.CompletedProcess(cmd, returncode, stdout="", stderr=stderr))
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    answers = _burst(lambda: docker_env._cgroup_limits_available("img"))
    assert len([c for c in calls if c[1] == "run"]) == 1
    assert len(answers) == SPAWNS and len(set(answers)) == 1


def test_a_probe_that_did_not_settle_is_tried_again_by_a_later_spawn(monkeypatch):
    calls, run = _runs(lambda cmd: subprocess.CompletedProcess(cmd, 125, stdout="", stderr="daemon busy"))
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    docker_env._cgroup_limits_available("img")
    docker_env._cgroup_limits_available("img")
    assert len([c for c in calls if c[1] == "run"]) == 2


@pytest.mark.parametrize("answer", [
    lambda cmd: subprocess.CompletedProcess(cmd, 125, stdout="", stderr="lara docker gate: busy"),
    lambda cmd: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd, 60)),
])
def test_a_failed_probe_removes_its_own_container(monkeypatch, answer):
    calls, run = _runs(answer)
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    assert docker_env._cgroup_limits_available("img") is False
    probe = next(c for c in calls if c[1] == "run")
    name = probe[probe.index("--name") + 1]
    assert ["/usr/bin/docker", "rm", "-f", name] in calls


def test_a_probe_that_ran_leaves_nothing_to_remove(monkeypatch):
    calls, run = _runs(lambda cmd: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""))
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    assert docker_env._cgroup_limits_available("img") is True
    assert not [c for c in calls if c[1] == "rm"]
