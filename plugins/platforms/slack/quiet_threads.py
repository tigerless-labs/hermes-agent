"""Unaddressed thread replies wait for the thread to go quiet (fork, Lara): ``extra.thread_quiet_seconds``.

A reply ``thread_reply_judgement`` lets go unanswered is held instead of handed to the agent: 👀 on the
sender's newest held message, and once no turn of the thread runs and nothing new came for the configured
time, each person's newest held message is admitted again as their one turn, their earlier held ones left
unread in the thread context. A reply that must be answered goes through at once and takes its sender's held
messages along. Held messages live in memory only; disconnect takes their 👀 off.
"""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

_UNREAD_MAX = 2000


@dataclass
class _Held:
    event: dict
    payload: Optional[dict]
    ts: str


class QuietThreadsMixin:
    """Holds on ``SlackAdapter``; every method reads the adapter's own state and Slack calls."""

    def _init_quiet_threads(self) -> None:
        self._quiet_holds: dict[tuple, dict[str, list[_Held]]] = {}
        self._quiet_session_prefix: dict[tuple, str] = {}
        self._quiet_timers: dict[tuple, asyncio.Task] = {}
        self._quiet_releasing: set = set()
        self._quiet_unread: dict[Any, frozenset] = {}
        self._quiet_eyes: set = set()

    def _quiet_ready(self) -> None:
        if not hasattr(self, "_quiet_holds"):
            self._init_quiet_threads()

    def _quiet_seconds(self) -> float:
        extra = self.config.extra if isinstance(self.config.extra, dict) else {}
        raw = extra.get("thread_quiet_seconds")
        valid = isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw) and raw > 0
        return float(raw) if valid and self._slack_thread_reply_judgement() else 0.0

    def _quiet_unread_for(self, team_id: str, ts: str) -> frozenset:
        """The sender's earlier held messages a turn on ``ts`` must still read in its thread context."""
        self._quiet_ready()
        return self._quiet_unread.get(self._workspace_message_marker(team_id, ts), frozenset())

    def _quiet_released(self, team_id: str, ts: str) -> bool:
        self._quiet_ready()
        return self._workspace_message_marker(team_id, ts) in self._quiet_releasing

    def _quiet_unaddressed(self, team_id: str, ts: str, reply_expected: Any) -> Optional[bool]:
        """True for a held reply admitted as its sender's judging turn (``SessionSource.unaddressed``), else None."""
        return True if reply_expected is False and self._quiet_released(team_id, ts) else None

    async def _quiet_hold_taken(
            self, event: dict, payload: Optional[dict], *, team_id: str, channel_id: str, thread_ts: str,
            user_id: str, ts: str, is_dm: bool, in_shared_thread: bool, addressed: bool, routing_text: str,
            bot_uid: Optional[str]) -> bool:
        """True when ``event`` is held; a message that goes on takes its sender's held ones along."""
        self._quiet_ready()
        marker = self._workspace_message_marker(team_id, ts)
        if marker in self._quiet_releasing:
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
            mine = self._quiet_holds.setdefault(key, {}).setdefault(user_id, [])
            if mine:
                await self._quiet_eyes_off(channel_id, team_id, mine[-1].ts)
            mine.append(_Held(event, payload, ts))
            self._quiet_session_prefix[key] = self._quiet_thread_prefix(team_id, channel_id, thread_ts, is_dm)
            self._quiet_eyes.add(marker)
            await self._cue_write(self._react(channel_id, ts, "eyes", team_id, remove=False))
            self._arm_quiet_timer(key)
            return True
        earlier = holds.pop(user_id, [])
        if earlier:
            await self._quiet_eyes_off(channel_id, team_id, earlier[-1].ts)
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
            return True
        mine = self._quiet_holds.get(key, {}).pop(owner, [])
        if not self._quiet_holds.get(key):
            self._forget_quiet_thread(key)
        else:
            self._arm_quiet_timer(key)
        if mine:
            await self._quiet_eyes_off(key[1], team_id, mine[-1].ts)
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
            newest = held_list[-1]
            marker = self._workspace_message_marker(key[0], newest.ts)
            self._note_quiet_unread(marker, [held.ts for held in held_list[:-1]])
            await self._admit_held(key[0], newest)

    async def _admit_held(self, team_id: str, held: _Held) -> None:
        marker = self._workspace_message_marker(team_id, held.ts)
        self._quiet_releasing.add(marker)
        try:
            await self._handle_slack_message(dict(held.event), held.payload)
        except Exception:
            logger.warning("[Slack] A held thread reply could not be handed over", exc_info=True)
            await self._quiet_eyes_off(str(held.event.get("channel") or ""), team_id, held.ts)
        finally:
            self._quiet_releasing.discard(marker)

    def _quiet_thread_prefix(self, team_id: str, channel_id: str, thread_ts: str, is_dm: bool) -> str:
        source = self.build_source(chat_id=channel_id, chat_type="dm" if is_dm else "group",
                                   thread_id=thread_ts, scope_id=team_id or None)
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

    async def _quiet_eyes_off(self, channel_id: str, team_id: str, ts: str) -> None:
        marker = self._workspace_message_marker(team_id, ts)
        if marker not in self._quiet_eyes:
            return
        self._quiet_eyes.discard(marker)
        if channel_id:
            await self._react(channel_id, ts, "eyes", team_id, remove=True)

    async def _quiet_turn_done(self, event: Any) -> None:
        """A turn ended: a judging turn's 👀 comes off, and a thread with held replies waits anew."""
        self._quiet_ready()
        source = getattr(event, "source", None)
        team_id = str(getattr(source, "scope_id", "") or "")
        channel_id = str(getattr(source, "chat_id", "") or "")
        ts = str(getattr(event, "message_id", "") or "")
        marker = self._workspace_message_marker(team_id, ts)
        self._quiet_unread.pop(marker, None)
        await self._quiet_eyes_off(channel_id, team_id, ts)
        key = self._workspace_thread_key(team_id, channel_id, str(getattr(source, "thread_id", "") or ""))
        if key in self._quiet_holds:
            self._arm_quiet_timer(key)

    async def _drop_quiet_holds(self) -> None:
        self._quiet_ready()
        for timer in self._quiet_timers.values():
            if not timer.done():
                timer.cancel()
        self._quiet_timers.clear()
        holds, self._quiet_holds = self._quiet_holds, {}
        self._quiet_session_prefix.clear()
        for key, by_owner in holds.items():
            for held_list in by_owner.values():
                try:
                    await self._quiet_eyes_off(key[1], key[0], held_list[-1].ts)
                except Exception:
                    logger.debug("[Slack] 👀 on a held reply stayed at disconnect", exc_info=True)


def _mention_text(event: dict) -> str:
    try:
        from .adapter import _slack_mention_detection_text
    except ImportError:  # pragma: no cover - plugin loaded outside package context
        from adapter import _slack_mention_detection_text  # type: ignore
    return _slack_mention_detection_text(event) or str(event.get("text") or "")
