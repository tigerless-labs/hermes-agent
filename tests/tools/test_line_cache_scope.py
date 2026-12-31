"""Caches scoped by line (``terminal.docker_cache_scope: line``).

Several people talk to the agent in one channel, each in a line of their own and with their own access. What a
line fetches (oversized results, screenshots, web pages, delegated results, generated files) stays readable by
that person only; the attachments people sent in the channel are read by every line there.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.session_context import clear_session_vars, set_session_vars
from hermes_constants import (
    borrowed_chat_cache_scope, chat_attachments_scope, chat_scope_slug, chat_scoped_roots, current_chat_cache_scope,
    get_hermes_dir, readable_chat_cache_scopes)
from tools.credential_files import _CACHE_DIRS, from_agent_visible_cache_path, get_cache_directory_mounts

CHANNEL, OTHER_CHANNEL = "C1", "C2"
ALICE, BOB = "U0ALICE", "U0BOB"
SPILLOVER = ("cache/spillover", "cache/spillover")
IMAGES = ("cache/images", "image_cache")
DOCUMENTS = ("cache/documents", "document_cache")
FETCHED = [SPILLOVER, ("cache/screenshots", "browser_screenshots"), ("cache/web", "web_cache"),
           ("cache/delegation", "delegation_cache"), DOCUMENTS]
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=")


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_CACHE_SCOPE", "line")
    for name in ("PLATFORM", "CHAT_ID", "USER_ID"):
        monkeypatch.delenv(f"HERMES_SESSION_{name}", raising=False)
    (tmp_path / "hermes").mkdir()
    return tmp_path / "hermes"


class _Line:
    def __init__(self, person: str, chat: str = CHANNEL) -> None:
        self.person, self.chat = person, chat

    def __enter__(self):
        self.tokens = set_session_vars(platform="slack", chat_id=self.chat, user_id=self.person)
        return self

    def __exit__(self, *_):
        clear_session_vars(self.tokens)


def _write(subpath: tuple[str, str], name: str, body: bytes = b"x") -> Path:
    path = get_hermes_dir(*subpath) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def _attached(name: str, body: bytes = b"x", subpath: tuple[str, str] = DOCUMENTS, chat: str = CHANNEL) -> Path:
    with chat_attachments_scope("slack", chat):
        return _write(subpath, name, body)


def _reads(path: Path) -> bool:
    return any(Path(m["host_path"]) in path.parents for m in get_cache_directory_mounts())


@pytest.mark.parametrize("subpath", FETCHED)
def test_what_a_line_fetches_is_mounted_for_that_person_alone(subpath) -> None:
    with _Line(ALICE):
        fetched = _write(subpath, "result.txt")
        assert _reads(fetched)
    with _Line(BOB):
        assert not _reads(fetched)


def test_redteam_no_mount_of_one_line_holds_or_is_held_by_the_other_s_own(home: Path) -> None:
    with _Line(ALICE):
        alice, alice_own = {Path(m["host_path"]) for m in get_cache_directory_mounts()}, current_chat_cache_scope()
    with _Line(BOB):
        bob, bob_own = {Path(m["host_path"]) for m in get_cache_directory_mounts()}, current_chat_cache_scope()
    assert alice_own != bob_own
    common = alice & bob
    assert common and not any(path.name in (alice_own, bob_own) for path in common)
    assert not any(a in b.parents or b in a.parents for a in alice for b in bob)
    assert len(alice) == len(bob) == 2 * len(_CACHE_DIRS)


def test_the_same_person_s_next_message_and_delegated_work_read_it_and_another_chat_does_not() -> None:
    with _Line(ALICE):
        fetched = _write(SPILLOVER, "result.txt")
    with _Line(ALICE):
        seen: list[bool] = []
        worker = threading.Thread(target=contextvars.copy_context().run, args=(lambda: seen.append(_reads(fetched)),))
        worker.start()
        worker.join()
        assert _reads(fetched) and seen == [True]
    with _Line(ALICE, OTHER_CHANNEL):
        assert not _reads(fetched)


def test_an_attachment_sent_in_the_chat_is_read_by_every_line_there_and_by_no_other_chat() -> None:
    sent = _attached("report.pdf")
    for person in (ALICE, BOB):
        with _Line(person):
            assert _reads(sent)
    with _Line(ALICE, OTHER_CHANNEL):
        assert not _reads(sent)


def test_an_attachment_fetched_during_a_turn_goes_to_the_chat_only_when_it_is_that_chat_s() -> None:
    with _Line(ALICE):
        here, elsewhere = _attached("here.pdf"), _attached("elsewhere.pdf", chat=OTHER_CHANNEL)
        assert _reads(here) and _reads(elsewhere)
        after = _write(DOCUMENTS, "mine.pdf")
    with _Line(BOB):
        assert _reads(here) and not _reads(elsewhere) and not _reads(after)
    with _Line(BOB, OTHER_CHANNEL):
        assert not _reads(elsewhere)


def test_an_arriving_attachment_moves_into_the_part_the_whole_chat_reads(home: Path) -> None:
    from gateway.cache_scope import scope_inbound_media
    upload = home / "cache" / "documents" / "doc_abc_report.pdf"
    upload.parent.mkdir(parents=True)
    upload.write_bytes(b"%PDF")
    event = SimpleNamespace(media_urls=[str(upload)])
    scope_inbound_media(event, SimpleNamespace(platform=SimpleNamespace(value="slack"), chat_id=CHANNEL, user_id=ALICE))
    [moved] = map(Path, event.media_urls)
    assert moved.read_bytes() == b"%PDF" and not upload.exists()
    for person in (ALICE, BOB):
        with _Line(person):
            assert _reads(moved)


def test_redteam_a_guessed_container_path_of_another_line_never_maps_to_a_host_file() -> None:
    with _Line(ALICE):
        fetched = _write(SPILLOVER, "result.txt")
        inside = f"/root/.hermes/cache/spillover/chats/{fetched.parent.name}/result.txt"
        assert from_agent_visible_cache_path(inside) == str(fetched)
    with _Line(BOB):
        assert from_agent_visible_cache_path(inside) == inside


@pytest.mark.parametrize("hostile", ["../../etc", "U0ALICE/../U0BOB", "..", "/abs", "U\x00x", "U0ALICE ", "U0.ALICE",
                                     ".shared", "a" * 300, "\ud800", "\u738b"])
def test_redteam_a_person_id_never_leaves_its_directory_or_meets_another(home: Path, hostile: str) -> None:
    chats = (home / "cache" / "spillover" / "chats").resolve()
    with _Line(hostile):
        own = get_hermes_dir(*SPILLOVER)
        own.mkdir(parents=True)
        shared = readable_chat_cache_scopes()[-1]
    assert own.resolve().parent == chats and own.name != shared
    for other in (ALICE, BOB, hostile + "x", hostile.replace("/", "_")):
        if other != hostile:
            with _Line(other):
                assert get_hermes_dir(*SPILLOVER) != own


def test_a_line_s_name_never_equals_a_chat_s(home: Path) -> None:
    with _Line(ALICE):
        names = readable_chat_cache_scopes()
    assert all("." in name and "." not in chat_scope_slug("slack", name) for name in names)


def test_redteam_a_chat_without_a_known_person_reads_the_chat_s_attachments_and_writes_nothing() -> None:
    from agent import provider_media
    from tools.tool_result_storage import _outside_any_chat
    with _Line(ALICE):
        fetched = _write(SPILLOVER, "result.txt")
    sent = _attached("report.pdf")
    for scope in (_Line(""), borrowed_chat_cache_scope("slack", CHANNEL)):
        with scope:
            assert current_chat_cache_scope() == "" and _outside_any_chat()
            assert _reads(sent) and not _reads(fetched)
            with pytest.raises(PermissionError):
                provider_media.cache_dir("generated/images")


def test_a_context_outside_any_chat_reads_nothing(home: Path) -> None:
    assert readable_chat_cache_scopes() == [] and get_cache_directory_mounts() == []
    assert chat_scoped_roots([home / "cache" / "images"]) == []


def test_work_done_for_a_person_borrows_their_line_and_a_session_s_own_wins() -> None:
    with _Line(ALICE):
        fetched, own = _write(SPILLOVER, "result.txt"), current_chat_cache_scope()
    with borrowed_chat_cache_scope("slack", CHANNEL, ALICE):
        assert _reads(fetched) and current_chat_cache_scope() == own
        with _Line(BOB):
            assert not _reads(fetched)
    with borrowed_chat_cache_scope("slack", CHANNEL, BOB):
        assert not _reads(fetched)


def test_generated_media_is_the_person_s_own() -> None:
    from agent import provider_media
    with _Line(ALICE):
        made = provider_media.save_bytes("generated/images", _PNG, prefix="gen", extension="png")
        assert _reads(made)
    with _Line(BOB):
        assert not _reads(made)


def test_vision_reads_the_person_s_own_and_the_chat_s_attachments_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import tools.image_source as image_source
    monkeypatch.setattr(image_source, "_get_active_env", lambda task_id: None)
    monkeypatch.setattr(image_source, "_ensure_container_env", lambda task_id: None)

    def read(path: Path):
        return asyncio.run(image_source.resolve_image_source(str(path), image_source.ResolveContext(task_id="t1")))

    with _Line(ALICE):
        shot = _write(("cache/screenshots", "browser_screenshots"), "shot.png", _PNG)
    sent = _attached("photo.png", _PNG, IMAGES)
    with _Line(ALICE):
        assert read(shot).data == read(sent).data == _PNG
    with _Line(BOB):
        assert read(sent).data == _PNG
        with pytest.raises(image_source.SourceNotFound):
            read(shot)


def test_redteam_delivery_refuses_another_line_s_fresh_file(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.platforms import base
    monkeypatch.setattr(base, "MEDIA_DELIVERY_SAFE_ROOTS", (home / "cache" / "documents",))
    monkeypatch.setattr(base, "_profile_cache_roots", lambda: [])
    monkeypatch.setenv("HERMES_MEDIA_TRUST_RECENT_FILES", "true")
    sent = _attached("sent.pdf", b"%PDF")
    with _Line(ALICE):
        mine = _write(DOCUMENTS, "mine.pdf", b"%PDF")
        assert base.validate_media_delivery_path(str(mine)) and base.validate_media_delivery_path(str(sent))
    with _Line(BOB):
        assert base.validate_media_delivery_path(str(sent))
        assert base.validate_media_delivery_path(str(mine)) is None


def test_a_shared_sandbox_s_view_holds_the_speaker_s_line_and_the_chat_s_attachments() -> None:
    from tools.environments.chat_view import ChatView
    with _Line(ALICE):
        _write(SPILLOVER, "alice.txt")
    sent = _attached("report.pdf")

    def seen(view: ChatView) -> set[str]:
        return {path.name for path in view.path.rglob("*") if path.is_file()}

    alice_view, bob_view = ChatView(), ChatView()
    with _Line(ALICE):
        alice_view.sync_current_chat()
    with _Line(BOB):
        _write(SPILLOVER, "bob.txt")
        bob_view.sync_current_chat()
    assert seen(alice_view) == {"alice.txt", "report.pdf"} and seen(bob_view) == {"bob.txt", "report.pdf"}
    sent.unlink()
    with _Line(BOB):
        bob_view.sync_current_chat()
    assert seen(bob_view) == {"bob.txt"}


def _aged(path: Path, hours: float) -> Path:
    stamp = time.time() - hours * 3600
    for entry in (path, *path.parents):
        os.utime(entry, (stamp, stamp))
        if entry.name == "chats":
            break
    return path


def test_cleanup_sweeps_every_line_and_the_chat_s_attachments() -> None:
    from gateway.platforms.base import cleanup_document_cache
    from tools.tool_result_storage import cleanup_spillover_cache
    with _Line(ALICE):
        own, fresh = _aged(_write(SPILLOVER, "old.txt"), 48), _write(SPILLOVER, "new.txt")
    sent = _aged(_attached("old.pdf"), 48)
    assert cleanup_spillover_cache(max_age_hours=24) == 1 and cleanup_document_cache(max_age_hours=24) == 1
    assert fresh.exists() and not own.exists() and not sent.exists()


@pytest.mark.parametrize("subpath", [*FETCHED, ("cache/generated", "cache/generated")])
def test_what_a_whole_chat_shared_before_is_read_by_no_line_and_goes_once_idle(
        home: Path, monkeypatch: pytest.MonkeyPatch, subpath) -> None:
    from gateway.cache_scope import remove_retired_chat_caches

    def before(chat: str) -> Path:
        path = home / subpath[0] / "chats" / chat_scope_slug("slack", chat) / "live" / "old.txt"
        path.parent.mkdir(parents=True)
        path.write_text("x")
        return path

    idle, recent = _aged(before(CHANNEL), 48), before(OTHER_CHANNEL)
    os.utime(recent)
    with _Line(ALICE):
        own = home / subpath[0] / "chats" / current_chat_cache_scope() / "mine.txt"
        own.parent.mkdir(parents=True)
        own.write_text("x")
        assert _reads(_aged(own, 48)) and not _reads(idle)
    with _Line(ALICE, OTHER_CHANNEL):
        assert not _reads(recent)
    monkeypatch.setenv("TERMINAL_DOCKER_CACHE_SCOPE", "chat")
    assert remove_retired_chat_caches(max_age_hours=24) == 0 and idle.exists()
    monkeypatch.setenv("TERMINAL_DOCKER_CACHE_SCOPE", "line")
    assert remove_retired_chat_caches(max_age_hours=24) == 1
    assert not idle.exists() and recent.exists() and own.exists()
