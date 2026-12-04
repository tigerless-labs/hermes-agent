"""Lara fork: concurrent prompt builds on a cold process share one backend probe."""
import threading
import time

import agent.prompt_builder as _pb

BUILDS = 8


def test_concurrent_prompt_builds_share_one_backend_probe(monkeypatch):
    _pb._clear_backend_probe_cache()
    probes = []

    def probe(env_type, terminal_tool):
        probes.append(env_type)
        time.sleep(0.2)
        return "os=Linux\nkernel=6.0"

    monkeypatch.setattr(_pb, "_run_backend_probe", probe)
    start = threading.Barrier(BUILDS)
    answers = []

    def build():
        start.wait()
        answers.append(_pb._probe_remote_backend("docker"))

    threads = [threading.Thread(target=build) for _ in range(BUILDS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    _pb._clear_backend_probe_cache()
    assert len(probes) == 1
    assert len(answers) == BUILDS and len(set(answers)) == 1 and answers[0]
