"""terminal.docker_shared_sandbox: one session sandbox serving several chats sees them through a chat view.

A container's mounts are fixed when it starts, while chat caches (``terminal.docker_cache_scope: chat``) live in
``<cache dir>/chats/<chat>``. A sandbox the host keys for several sessions (``chat_view`` override) mounts its own
view directory instead, read-only, at the same container paths; before each command the host hard-links the
current chat's cache files (with ``line``: the speaker's line and the chat's shared part) into the view and drops
the ones whose source is gone. The view only ever holds chats
that sessions using this sandbox ran in, and is removed with the sandbox.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import uuid
from pathlib import Path

from hermes_constants import get_hermes_home, readable_chat_cache_scopes

logger = logging.getLogger(__name__)

CHAT_VIEWS_DIR = "chat-views"
_swept = threading.Event()
_sweep_lock = threading.Lock()


def _cache_roots(container_base: str) -> list[tuple[Path, str, str]]:
    """``(host cache root, relative view dir, container root)`` for every chat-scoped cache dir."""
    from tools.credential_files import _cache_dir_roots
    base = container_base.rstrip("/")
    return [(host, container[len(base) + 1:], container)
            for host, container in _cache_dir_roots(container_base, create_missing=True, scoped=False)]


def _sweep_leftovers(root: Path) -> None:
    """Views of a previous process of this home are stale: their sandboxes were reaped with it."""
    with _sweep_lock:
        if _swept.is_set():
            return
        if root.is_dir():
            for leftover in root.iterdir():
                shutil.rmtree(leftover, ignore_errors=True)
        _swept.set()


class ChatView:
    def __init__(self, container_base: str = "/root/.hermes") -> None:
        root = get_hermes_home() / CHAT_VIEWS_DIR
        _sweep_leftovers(root)
        self.path = root / uuid.uuid4().hex
        self._roots = _cache_roots(container_base)
        self._lock = threading.Lock()
        for _, relative, _ in self._roots:
            (self.path / relative).mkdir(parents=True, exist_ok=True)

    def mount_args(self) -> list[str]:
        return [arg for _, relative, container in self._roots
                for arg in ("-v", f"{self.path / relative}:{container}:ro")]

    def sync_current_chat(self) -> None:
        slugs = readable_chat_cache_scopes()
        if not slugs:
            return
        with self._lock:
            for host, relative, _ in self._roots:
                for slug in slugs:
                    _mirror(host / "chats" / slug, self.path / relative / "chats" / slug)

    def remove(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def _mirror(source: Path, target: Path) -> None:
    if not source.is_dir() or source.is_symlink():
        shutil.rmtree(target, ignore_errors=True)
        return
    target.mkdir(parents=True, exist_ok=True)
    wanted: set[str] = set()
    for entry in os.scandir(source):
        if entry.is_symlink():
            continue
        destination = target / entry.name
        if entry.is_dir(follow_symlinks=False):
            wanted.add(entry.name)
            _mirror(Path(entry.path), destination)
        elif entry.is_file(follow_symlinks=False):
            wanted.add(entry.name)
            _link(Path(entry.path), destination)
    for stale in os.scandir(target):
        if stale.name not in wanted:
            path = Path(stale.path)
            if stale.is_dir(follow_symlinks=False):
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)


def _link(source: Path, destination: Path) -> None:
    try:
        if destination.is_symlink() or destination.is_dir():
            shutil.rmtree(destination, ignore_errors=True) if destination.is_dir() else destination.unlink()
        elif destination.exists() and os.path.samefile(source, destination):
            return
        else:
            destination.unlink(missing_ok=True)
        os.link(source, destination)
    except OSError as error:
        logger.warning("chat view: could not link %s: %s", source.name, error)
