"""``cron.ticker: false``: the gateway starts no cron trigger, housekeeping still runs, and shutdown
has no ticker to wait for. Unset or any other value starts the ticker as upstream does."""

from __future__ import annotations

import asyncio
import threading
import types
from unittest.mock import MagicMock

import pytest

from gateway import run as gateway_run


class _Ticker:
    started: list = []

    def __init__(self, target, *, args=(), kwargs=None, stop_event=None, name="cron"):
        self.restarts = 0

    def start(self):
        _Ticker.started.append(self)

    def restart_if_dead(self):
        return False

    def is_alive(self):
        return False


@pytest.fixture
def gateway_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)

    def write(cron_section):
        text = "" if cron_section is None else f"cron:\n{cron_section}\n"
        (home / "config.yaml").write_text(text, encoding="utf-8")

    return write


@pytest.fixture
def started(monkeypatch):
    from cron import scheduler_provider, scheduler_thread

    _Ticker.started = []
    housekeeping = []
    resolved = []
    monkeypatch.setattr(scheduler_thread, "SupervisedTickerThread", _Ticker)
    monkeypatch.setattr(scheduler_provider, "resolve_cron_scheduler",
                        lambda: resolved.append(True) or scheduler_provider.InProcessCronScheduler())
    monkeypatch.setattr(gateway_run, "_cron_tick_profile_homes", lambda _config: [])
    monkeypatch.setattr(gateway_run, "_start_gateway_housekeeping",
                        lambda stop, **kwargs: housekeeping.append(kwargs))

    def start():
        runner = types.SimpleNamespace(
            config=types.SimpleNamespace(multiplex_profiles=False), adapters={}, _profile_adapters=None,
            _primary_profile_name="default", _draining=False, _external_drain_active=False)

        async def _start():
            return gateway_run._start_gateway_start_cron_and_housekeeping(runner)

        cron_stop, provider, thread, keeping = asyncio.run(_start())
        keeping.join(timeout=5)
        cron_stop.set()
        return types.SimpleNamespace(provider=provider, thread=thread, tickers=list(_Ticker.started),
                                     housekeeping=housekeeping, resolved=resolved)

    return start


def test_ticker_false_starts_no_trigger_and_keeps_housekeeping(gateway_home, started):
    gateway_home("  ticker: false")

    result = started()

    assert result.tickers == [] and result.resolved == []
    assert result.provider is None and result.thread is None
    assert len(result.housekeeping) == 1
    assert result.housekeeping[0]["cron_provider"] is None and result.housekeeping[0]["cron_thread"] is None


@pytest.mark.parametrize("cron_section", [None, "  ticker: true", "  ticker: 'false'", "  ticker: off_ish",
                                          "  ticker: 0", "  provider: ''"],
                         ids=["no-cron", "true", "quoted-false", "malformed", "zero", "unset"])
def test_anything_but_boolean_false_starts_the_ticker(gateway_home, started, cron_section):
    gateway_home(cron_section)

    result = started()

    assert len(result.tickers) == 1 and result.resolved == [True]
    assert result.provider is not None and result.thread is result.tickers[0]
    assert result.housekeeping[0]["cron_thread"] is result.thread


def test_unreadable_config_starts_the_ticker(gateway_home, started, monkeypatch):
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda *_a, **_kw: {})

    assert len(started().tickers) == 1


@pytest.mark.asyncio
async def test_shutdown_without_a_ticker_stops_no_provider(monkeypatch):
    stopped = []
    cron_stop = threading.Event()
    housekeeping = threading.Thread(target=cron_stop.wait, daemon=True)
    housekeeping.start()
    watcher_stop = threading.Event()
    watcher = threading.Thread(target=watcher_stop.wait, daemon=True)
    watcher.start()

    async def fake_mcp_shutdown(*_args, **_kwargs):
        stopped.append("mcp")

    monkeypatch.setattr(gateway_run, "_shutdown_mcp_servers_nonblocking", fake_mcp_shutdown)
    monkeypatch.setattr(gateway_run, "_stop_cron_provider", lambda provider: stopped.append("provider"))
    monkeypatch.setattr("hermes_cli.nous_auth_keepalive.stop_nous_auth_keepalive", lambda: None)
    runner = MagicMock(should_exit_with_failure=True, exit_reason="stopped", exit_code=None)

    result = await gateway_run._start_gateway_shutdown_tail(
        runner, None, cron_stop, None, None, housekeeping, watcher_stop, watcher, [False])

    assert result is False and stopped == ["mcp"]
    housekeeping.join(timeout=2)
    assert cron_stop.is_set() and not housekeeping.is_alive()
