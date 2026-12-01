"""``gateway.new_session_row_only``: a brand-new session writes only its own routing row.

Upstream treats every routing transition that creates a session as structural and rewrites the whole routing index
(every row in state.db plus the fsynced ``sessions.json`` mirror) — about 0.24 s on a new Slack thread with a few
hundred routes, before the first model request. A key that had no route has nothing to supersede, so with the
switch on its row goes in through the single-row upsert the per-turn path already uses; the mirror picks it up at
the next whole-index write. Resets of an existing key, heals and recoveries keep the full rewrite, and a failed
upsert falls back to it. Off is upstream.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.session import SessionSource
from tests.gateway.test_routing_save_fast_path import _make_store, _routing_row


def _source(thread: str) -> SessionSource:
    return SessionSource(platform=Platform.SLACK, chat_id="D0DM", chat_type="dm", user_id="U0ANN", thread_id=thread,
                         scope_id="T0TEAM")


def _switch(tmp_path, monkeypatch, value) -> None:
    body = "gateway:\n  write_sessions_json: true\n" + (
        "" if value is None else f"  new_session_row_only: {str(value).lower()}\n")
    (tmp_path / "config.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)


class Writes:
    def __init__(self, store) -> None:
        self.full, self.single = [], []
        db = store._db
        self._full, self._single = db.replace_gateway_routing_entries, db.save_gateway_routing_entry

        def full(entries, **kw):
            self.full.append(set(entries))
            return self._full(entries, **kw)

        def single(key, entry_json, **kw):
            self.single.append(key)
            return self._single(key, entry_json, **kw)

        db.replace_gateway_routing_entries, db.save_gateway_routing_entry = full, single


@pytest.fixture
def on(tmp_path, monkeypatch):
    _switch(tmp_path, monkeypatch, True)


def test_with_the_switch_a_new_session_writes_only_its_own_row(tmp_path, monkeypatch, on):
    store = _make_store(tmp_path, monkeypatch)
    store.get_or_create_session(_source("user-0"))
    writes = Writes(store)
    entries = [store.get_or_create_session(_source(f"user-{i}")) for i in range(1, 4)]
    assert len({entry.session_key for entry in entries}) == len(entries)
    assert writes.full == []
    assert writes.single == [entry.session_key for entry in entries]
    for entry in entries:
        assert _routing_row(store, entry.session_key)["session_id"] == entry.session_id
    store._db.close()


@pytest.mark.parametrize("value", [None, False], ids=["unset", "off"])
def test_without_the_switch_a_new_session_rewrites_the_whole_index_as_upstream(tmp_path, monkeypatch, value):
    _switch(tmp_path, monkeypatch, value)
    store = _make_store(tmp_path, monkeypatch)
    first = store.get_or_create_session(_source("user-0"))
    writes = Writes(store)
    second = store.get_or_create_session(_source("user-1"))
    assert writes.full == [{first.session_key, second.session_key}]
    store._db.close()


def test_a_new_session_written_alone_survives_a_restart_without_the_mirror(tmp_path, monkeypatch, on):
    store = _make_store(tmp_path, monkeypatch)
    entries = [store.get_or_create_session(_source(f"user-{i}")) for i in range(3)]
    store._db.close()
    (tmp_path / "sessions" / "sessions.json").unlink(missing_ok=True)
    restarted = _make_store(tmp_path, monkeypatch)
    assert [restarted.get_or_create_session(_source(f"user-{i}")).session_id for i in range(3)] == [
        entry.session_id for entry in entries]
    restarted._db.close()


def test_the_mirror_gets_the_new_row_at_the_next_whole_index_write(tmp_path, monkeypatch, on):
    store = _make_store(tmp_path, monkeypatch)
    entry = store.get_or_create_session(_source("user-0"))
    store._save_entries()
    import json
    mirror = json.loads((tmp_path / "sessions" / "sessions.json").read_text())
    assert mirror[entry.session_key]["session_id"] == entry.session_id
    store._db.close()


def test_resetting_an_existing_key_keeps_the_full_rewrite(tmp_path, monkeypatch, on):
    store = _make_store(tmp_path, monkeypatch)
    old = store.get_or_create_session(_source("user-0"))
    writes = Writes(store)
    new = store.get_or_create_session(_source("user-0"), force_new=True)
    assert new.session_id != old.session_id
    assert writes.full and writes.single == []
    assert _routing_row(store, new.session_key)["session_id"] == new.session_id
    store._db.close()


def test_redteam_a_failed_single_row_write_falls_back_to_the_full_rewrite(tmp_path, monkeypatch, on):
    store = _make_store(tmp_path, monkeypatch)
    writes = Writes(store)

    def refuse(*_a, **_kw):
        raise RuntimeError("database is locked")

    store._db.save_gateway_routing_entry = refuse
    entry = store.get_or_create_session(_source("user-0"))
    assert writes.full == [{entry.session_key}]
    assert _routing_row(store, entry.session_key)["session_id"] == entry.session_id
    store._db.close()


def test_a_full_rewrite_from_an_older_snapshot_never_drops_a_row_written_alone(tmp_path, monkeypatch, on):
    store = _make_store(tmp_path, monkeypatch)
    first = store.get_or_create_session(_source("user-0"))
    with store._lock:
        stale_snapshot = store._snapshot_routing_locked()
    second = store.get_or_create_session(_source("user-1"))
    store._persist_routing_data(*stale_snapshot)
    assert _routing_row(store, first.session_key)["session_id"] == first.session_id
    assert _routing_row(store, second.session_key)["session_id"] == second.session_id
    store._db.close()
