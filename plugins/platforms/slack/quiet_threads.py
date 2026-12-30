"""Unaddressed thread replies wait for the thread to go quiet (fork, Lara): ``extra.thread_quiet_seconds``.

A reply ``thread_reply_judgement`` lets go unanswered is held instead of handed to the agent, with no
reaction on it: once no turn of the thread runs and nothing new came for the configured time, each person's
newest held message is admitted again as their one turn, their earlier held ones left unread in the thread
context. A reply that must be answered goes through at once and takes its sender's held messages along.
One that writes a name in ``extra.thread_quiet_names`` gets that same turn without the wait, or as soon as
the turn running in its sender's own line ends: steered into it, the held messages before it would be lost.
Held messages live in memory only.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

_UNREAD_MAX = 2000
_LINE_FREE_CHECK_SECONDS = 0.5
_LINKS_AND_EMOJI = re.compile(r"<[^>]*>|:[\w+'-]+:", re.ASCII)
_NAME_ALONE = r"(?<![A-Za-z0-9_/#])(?<![A-Za-z0-9][.-])(?:{names})(?![A-Za-z0-9_@/]|[.-][A-Za-z0-9])"


@dataclass
class _Held:
    event: dict
    payload: Optional[dict]
    ts: str
    line: str


class QuietThreadsMixin:
    """Holds on ``SlackAdapter``; every method reads the adapter's own state and Slack calls."""

    def _init_quiet_threads(self) -> None:
        self._quiet_holds: dict[tuple, dict[str, list[_Held]]] = {}
        self._quiet_session_prefix: dict[tuple, str] = {}
        self._quiet_timers: dict[tuple, asyncio.Task] = {}
        self._quiet_soon: dict[tuple, asyncio.Task] = {}
        self._quiet_releasing: dict[Any, dict] = {}
        self._quiet_entering: set[str] = set()
        self._quiet_unread: dict[Any, frozenset] = {}

    def _quiet_ready(self) -> None:
        if not hasattr(self, "_quiet_holds"):
            self._init_quiet_threads()

    def _quiet_seconds(self) -> float:
        extra = self.config.extra if isinstance(self.config.extra, dict) else {}
        raw = extra.get("thread_quiet_seconds")
        valid = isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw) and raw > 0
        return float(raw) if valid and self._slack_thread_reply_judgement() else 0.0

    def _writes_quiet_name(self, text: str) -> bool:
        """Whether ``text`` writes one of ``thread_quiet_names`` as a word of its own."""
        extra = self.config.extra if isinstance(self.config.extra, dict) else {}
        raw = extra.get("thread_quiet_names")
        names = [re.escape(name) for name in raw if isinstance(name, str) and name.strip()] \
            if isinstance(raw, list) else []
        return bool(names) and re.search(
            _NAME_ALONE.format(names="|".join(names)), _LINKS_AND_EMOJI.sub(" ", text), re.IGNORECASE) is not None

    def _quiet_unread_for(self, team_id: str, ts: str) -> frozenset:
        """The sender's earlier held messages a turn on ``ts`` must still read in its thread context."""
        self._quiet_ready()
        return self._quiet_unread.get(self._workspace_message_marker(team_id, ts), frozenset())

    def _quiet_released(self, team_id: str, ts: str, event: dict) -> bool:
        """Whether ``event`` is the held copy being let through. Slack can name the same message in another
        event meanwhile (an edit that adds a mention also sends ``app_mention``); that one stays a duplicate."""
        self._quiet_ready()
        return self._quiet_releasing.get(self._workspace_message_marker(team_id, ts)) is event

    def _quiet_unaddressed(self, team_id: str, ts: str, reply_expected: Any) -> Optional[bool]:
        """True for a held reply admitted as its sender's judging turn (``SessionSource.unaddressed``), else None."""
        return True if reply_expected is False and self._quiet_letting_through(team_id, ts) else None

    def _quiet_letting_through(self, team_id: str, ts: str) -> bool:
        """Whether a held reply is being admitted now: its turn reads the thread anew, since the cached copy
        may lack what was said while it waited."""
        self._quiet_ready()
        return self._workspace_message_marker(team_id, ts) in self._quiet_releasing

    async def _quiet_hold_taken(
            self, event: dict, payload: Optional[dict], *, team_id: str, channel_id: str, thread_ts: str,
            user_id: str, ts: str, is_dm: bool, in_shared_thread: bool, addressed: bool, routing_text: str,
            bot_uid: Optional[str]) -> bool:
        """True when ``event`` is held; a message that goes on takes its sender's held ones along."""
        self._quiet_ready()
        marker = self._workspace_message_marker(team_id, ts)
        if self._quiet_released(team_id, ts, event):
            return False
        if not (self._quiet_seconds() and in_shared_thread and user_id and ts and thread_ts):
            return False
        key = self._workspace_thread_key(team_id, channel_id, thread_ts)
        verdict = True if addressed else await self._judged_reply_expected(
            self._slack_reply_expected(routing_text, bot_uid, channel_id=channel_id, addressed=False,
                                       opens_own_session=False),
            judged=True, channel_id=channel_id, thread_ts=thread_ts, team_id=team_id, user_id=user_id,
            text=routing_text, bot_uid=bot_uid)
        holds = self._quiet_holds.get(key, {})
        if verdict is False:
            line = self._quiet_session_key(team_id, channel_id, thread_ts, is_dm, user_id)
            self._quiet_holds.setdefault(key, {}).setdefault(user_id, []).append(_Held(event, payload, ts, line))
            self._quiet_session_prefix[key] = self._quiet_session_key(team_id, channel_id, thread_ts, is_dm)
            self._arm_quiet_timer(key)
            if self._writes_quiet_name(routing_text):
                self._judge_soon(key, user_id)
            return True
        earlier = holds.pop(user_id, [])
        self._note_quiet_unread(marker, [held.ts for held in earlier])
        if holds:
            self._arm_quiet_timer(key)
        else:
            self._forget_quiet_thread(key)
        return False

    async def _quiet_edit_taken(self, event: dict, payload: Optional[dict]) -> bool:
        """An edit of a held message: the held copy takes the new words and the wait restarts; with a
        mention of the bot, its sender's held messages go through at once, this one as the turn."""
        self._quiet_ready()
        current = event.get("message")
        if not isinstance(current, dict):
            return False
        team_id = self._event_team_id(event, payload)
        found = self._find_held(team_id, str(current.get("ts") or ""))
        if found is None:
            return False
        key, owner, held = found
        if not self._change_carries_new_edit(event):
            return True
        held.event = {**held.event, **{k: current[k] for k in ("text", "blocks", "files", "attachments")
                                         if k in current}}
        bot_uid = self._team_bot_user_ids.get(team_id, self._bot_user_id)
        routing_text = _mention_text(held.event)
        if not (bot_uid and f"<@{bot_uid}>" in routing_text):
            self._arm_quiet_timer(key)
            if self._writes_quiet_name(routing_text):
                self._judge_soon(key, owner)
            return True
        mine = self._quiet_holds.get(key, {}).pop(owner, [])
        if not self._quiet_holds.get(key):
            self._forget_quiet_thread(key)
        else:
            self._arm_quiet_timer(key)
        marker = self._workspace_message_marker(team_id, held.ts)
        self._note_quiet_unread(marker, [other.ts for other in mine if other is not held])
        await self._admit_held(team_id, held)
        return True

    def _find_held(self, team_id: str, ts: str) -> Optional[tuple[tuple, str, _Held]]:
        for key, holds in self._quiet_holds.items():
            if key[0] != str(team_id or ""):
                continue
            for owner, held_list in holds.items():
                for held in held_list:
                    if held.ts == ts:
                        return key, owner, held
        return None

    def _arm_quiet_timer(self, key: tuple) -> None:
        prior = self._quiet_timers.pop(key, None)
        if prior is not None and not prior.done() and prior is not asyncio.current_task():
            prior.cancel()
        self._quiet_timers[key] = asyncio.create_task(self._quiet_timer(key))

    async def _quiet_timer(self, key: tuple) -> None:
        try:
            await asyncio.sleep(self._quiet_seconds())
        except asyncio.CancelledError:
            return
        if self._quiet_timers.get(key) is not asyncio.current_task():
            return
        self._quiet_timers.pop(key, None)
        if self._quiet_thread_running(key):
            return
        await self._release_quiet_thread(key)

    async def _release_quiet_thread(self, key: tuple) -> None:
        holds = self._quiet_holds.pop(key, {})
        self._quiet_session_prefix.pop(key, None)
        for held_list in holds.values():
            await self._release_held(key[0], held_list)

    async def _release_held(self, team_id: str, held_list: list[_Held]) -> None:
        newest = held_list[-1]
        marker = self._workspace_message_marker(team_id, newest.ts)
        self._note_quiet_unread(marker, [held.ts for held in held_list[:-1]])
        await self._admit_held(team_id, newest)

    def _judge_soon(self, key: tuple, owner: str) -> None:
        if (key, owner) not in self._quiet_soon:
            self._quiet_soon[key, owner] = asyncio.create_task(self._judge_once_line_free(key, owner))

    async def _judge_once_line_free(self, key: tuple, owner: str) -> None:
        """One person's held replies become their judging turn once no turn runs in their own line."""
        while (mine := self._quiet_holds.get(key, {}).get(owner)) and (
                mine[-1].line in self._active_sessions or mine[-1].line in self._quiet_entering):
            await asyncio.sleep(_LINE_FREE_CHECK_SECONDS)
        self._quiet_soon.pop((key, owner), None)
        if not mine:
            return
        del self._quiet_holds[key][owner]
        if not self._quiet_holds[key]:
            self._forget_quiet_thread(key)
        await self._release_held(key[0], mine)

    async def _admit_held(self, team_id: str, held: _Held) -> None:
        marker = self._workspace_message_marker(team_id, held.ts)
        released = self._quiet_releasing[marker] = dict(held.event)
        self._quiet_entering.add(held.line)
        try:
            await self._handle_slack_message(released, held.payload)
        except Exception:
            logger.warning("[Slack] A held thread reply could not be handed over", exc_info=True)
        finally:
            self._quiet_releasing.pop(marker, None)
            self._quiet_entering.discard(held.line)

    def _quiet_session_key(
            self, team_id: str, channel_id: str, thread_ts: str, is_dm: bool, user_id: Optional[str] = None) -> str:
        """The session key of ``user_id``'s line in the thread; without one, the prefix its lines share."""
        source = self.build_source(chat_id=channel_id, chat_type="dm" if is_dm else "group",
                                   user_id=user_id, thread_id=thread_ts, scope_id=team_id or None)
        return self._source_session_key(source)

    def _quiet_thread_running(self, key: tuple) -> bool:
        prefix = self._quiet_session_prefix.get(key)
        if not prefix:
            return False
        return any(active == prefix or active.startswith(prefix + ":") for active in self._active_sessions)

    def _note_quiet_unread(self, marker: Any, earlier: list[str]) -> None:
        if not earlier:
            return
        self._quiet_unread.pop(marker, None)
        self._quiet_unread[marker] = frozenset(earlier)
        while len(self._quiet_unread) > _UNREAD_MAX:
            self._quiet_unread.pop(next(iter(self._quiet_unread)))

    def _forget_quiet_thread(self, key: tuple) -> None:
        self._quiet_holds.pop(key, None)
        self._quiet_session_prefix.pop(key, None)
        timer = self._quiet_timers.pop(key, None)
        if timer is not None and not timer.done() and timer is not asyncio.current_task():
            timer.cancel()

    async def _quiet_turn_done(self, event: Any) -> None:
        """A turn ended: a thread with held replies waits anew."""
        self._quiet_ready()
        source = getattr(event, "source", None)
        team_id = str(getattr(source, "scope_id", "") or "")
        channel_id = str(getattr(source, "chat_id", "") or "")
        ts = str(getattr(event, "message_id", "") or "")
        marker = self._workspace_message_marker(team_id, ts)
        self._quiet_unread.pop(marker, None)
        key = self._workspace_thread_key(team_id, channel_id, str(getattr(source, "thread_id", "") or ""))
        if key in self._quiet_holds:
            self._arm_quiet_timer(key)

    async def _drop_quiet_holds(self) -> None:
        self._quiet_ready()
        for waiting in (*self._quiet_timers.values(), *self._quiet_soon.values()):
            if not waiting.done():
                waiting.cancel()
        self._quiet_timers.clear()
        self._quiet_soon.clear()
        self._quiet_holds.clear()
        self._quiet_session_prefix.clear()


def _mention_text(event: dict) -> str:
    try:
        from .adapter import _slack_mention_detection_text
    except ImportError:  # pragma: no cover - plugin loaded outside package context
        from adapter import _slack_mention_detection_text  # type: ignore
    return _slack_mention_detection_text(event) or str(event.get("text") or "")
