"""Unaddressed thread replies are each judged in a turn of their own (fork, Lara): ``extra.thread_judging_turns``.

A reply ``thread_reply_judgement`` lets go unanswered starts its sender's judging turn on arrival, marked
``SessionSource.unaddressed`` and with no reaction on it. While a turn runs in the sender's own line it waits for
that turn to end instead of being steered in, which would hand over its bare text, unmarked: the newest waiting
message is then admitted as the turn, the earlier ones left unread in the thread context. A message that must be
answered takes the place of its sender's judging turn that has not begun any work. Waiting messages live in
memory only.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

_UNREAD_MAX = 2000
_LINE_FREE_CHECK_SECONDS = 0.5
_LET_THROUGH_CHECK_SECONDS = 0.05
_EDITED_FIELDS = ("text", "blocks", "files", "attachments")


@dataclass
class _Waiting:
    event: dict
    payload: Optional[dict]
    ts: str
    team_id: str


class JudgingTurnsMixin:
    """Judging turns on ``SlackAdapter``; every method reads the adapter's own state and Slack calls."""

    def _init_judging_turns(self) -> None:
        self._judging_waits: dict[str, list[_Waiting]] = {}
        self._judging_tasks: dict[str, asyncio.Task] = {}
        self._judging_admitting: dict[Any, dict] = {}
        self._judging_entering: set[str] = set()
        self._judging_running: dict[str, _Waiting] = {}
        self._judging_unread: dict[Any, frozenset] = {}

    def _judging_ready(self) -> None:
        if not hasattr(self, "_judging_waits"):
            self._init_judging_turns()

    def _judging_turns_on(self) -> bool:
        return self._extra_flag("thread_judging_turns") and self._slack_thread_reply_judgement()

    def _judging_unread_for(self, team_id: str, ts: str) -> frozenset:
        """The sender's earlier waiting messages a turn on ``ts`` must still read in its thread context."""
        self._judging_ready()
        return self._judging_unread.get(self._workspace_message_marker(team_id, ts), frozenset())

    def _judging_admits(self, team_id: str, ts: str, event: dict) -> bool:
        """Whether ``event`` is the copy being let through. Slack can name the same message in another
        event meanwhile (an edit that adds a mention also sends ``app_mention``); that one stays a duplicate."""
        self._judging_ready()
        return self._judging_admitting.get(self._workspace_message_marker(team_id, ts)) is event

    def _judging_letting_through(self, team_id: str, ts: str) -> bool:
        """Whether a message is being admitted here now: its turn reads the thread anew, since the cached
        copy may lack what the bot just answered in another line."""
        self._judging_ready()
        return self._workspace_message_marker(team_id, ts) in self._judging_admitting

    def _mark_unaddressed(self, event: Any, *, in_shared_thread: bool) -> None:
        """Sets ``SessionSource.unaddressed`` on every thread turn that may stay unanswered."""
        source = event.source
        source.unaddressed = (
            True if in_shared_thread and event.reply_expected is False and self._judging_turns_on() else None)
        line = self._source_session_key(source)
        if source.unaddressed and not self._line_at_work(line):
            self._judging_running[line] = _Waiting({}, None, str(event.message_id or ""), str(source.scope_id or ""))

    async def _judging_turn_taken(
            self, event: dict, payload: Optional[dict], *, team_id: str, channel_id: str, thread_ts: str,
            user_id: str, ts: str, is_dm: bool, in_shared_thread: bool, addressed: bool, routing_text: str,
            bot_uid: Optional[str]) -> bool:
        """True when ``event`` was handed on from here: judged in a turn of its own, or, when it must be
        answered and its sender's line is free or only judging, admitted with their unanswered messages unread
        in its thread context. False sends it on: a command, or one for the turn at work in the line."""
        if self._judging_admits(team_id, ts, event):
            return False
        if not (self._judging_turns_on() and in_shared_thread and user_id and ts and thread_ts):
            return False
        line = self._source_session_key(self.build_source(
            chat_id=channel_id, chat_type="dm" if is_dm else "group", user_id=user_id, thread_id=thread_ts,
            scope_id=team_id or None))
        verdict = True if addressed else await self._judged_reply_expected(
            self._slack_reply_expected(routing_text, bot_uid, channel_id=channel_id, addressed=False,
                                       opens_own_session=False),
            judged=True, channel_id=channel_id, thread_ts=thread_ts, team_id=team_id, user_id=user_id,
            text=routing_text, bot_uid=bot_uid)
        if verdict is False:
            if self._line_awaits_answer(line):
                return False
            self._judge_when_free(line, _Waiting(event, payload, ts, team_id))
            return True
        if self._reads_as_command(routing_text, bot_uid):
            return False
        while line in self._judging_entering:
            await asyncio.sleep(_LET_THROUGH_CHECK_SECONDS)
        self._judging_entering.add(line)
        try:
            unread = await self._judging_turn_gives_way(line, team_id, channel_id, thread_ts, user_id, is_dm=is_dm)
            if self._line_at_work(line):
                return False
            unread += [w.ts for w in self._judging_waits.pop(line, [])]
            self._note_judging_unread(self._workspace_message_marker(team_id, ts), unread)
            await self._admit_waiting(line, _Waiting(event, payload, ts, team_id))
            return True
        finally:
            self._judging_entering.discard(line)

    @staticmethod
    def _reads_as_command(text: str, bot_uid: Optional[str]) -> bool:
        return text.replace(f"<@{bot_uid}>", "").strip().startswith(("/", "!"))

    def _line_at_work(self, line: str) -> bool:
        return line in self._active_sessions

    async def _judging_turn_gives_way(self, line: str, team_id: str, channel_id: str, thread_ts: str, user_id: str,
                                      *, is_dm: bool) -> list[str]:
        """Stops the line's judging turn that has called no tool and has no background work out, and returns
        the messages it was judging. Steering into it would miss it: it ends with its first model call."""
        judging = self._judging_running.get(line)
        if judging is None or not self._line_at_work(line) or self._line_awaits_answer(line):
            return []
        from tools.async_delegation import has_live_for_session
        source = self.build_source(chat_id=channel_id, chat_type="dm" if is_dm else "group", user_id=user_id,
                                   thread_id=thread_ts, scope_id=team_id or None)
        runner = getattr(self, "gateway_runner", None)
        session_key_for = getattr(runner, "_session_key_for_source", None)
        session_key = session_key_for(source) if callable(session_key_for) else line
        agent = (getattr(runner, "_running_agents", None) or {}).get(session_key)
        if (getattr(agent, "_api_call_count", 0) > 1 or getattr(agent, "_current_tool", None)
                or has_live_for_session(session_key=session_key)):
            return []
        judged = [*self._judging_unread_for(judging.team_id, judging.ts), judging.ts]
        await self._stop_line_turn(source, team_id, channel_id, thread_ts, user_id, reason="superseded_judging_turn")
        return judged

    def _line_busy(self, line: str) -> bool:
        return self._line_at_work(line) or line in self._judging_entering

    def _line_awaits_answer(self, line: str) -> bool:
        """Whether the line's running turn is blocked on a question it asked (``clarify``)."""
        if not self._line_at_work(line):
            return False
        from tools.clarify_gateway import get_pending_for_session
        return get_pending_for_session(line, include_choice_prompts=True) is not None

    def _judge_when_free(self, line: str, waiting: _Waiting) -> None:
        self._judging_waits.setdefault(line, []).append(waiting)
        if line not in self._judging_tasks:
            self._judging_tasks[line] = asyncio.create_task(self._judge_once_free(line))

    async def _judge_once_free(self, line: str) -> None:
        while line in self._judging_waits and self._line_busy(line):
            await asyncio.sleep(_LINE_FREE_CHECK_SECONDS)
        self._judging_tasks.pop(line, None)
        waits = self._judging_waits.pop(line, [])
        if not waits:
            return
        newest = waits[-1]
        self._note_judging_unread(
            self._workspace_message_marker(newest.team_id, newest.ts), [w.ts for w in waits[:-1]])
        try:
            await self._admit_waiting(line, newest)
        except Exception:
            logger.warning("[Slack] A thread reply could not be handed to its judging turn", exc_info=True)

    async def _admit_waiting(self, line: str, waiting: _Waiting) -> None:
        marker = self._workspace_message_marker(waiting.team_id, waiting.ts)
        admitted = self._judging_admitting[marker] = dict(waiting.event)
        self._judging_entering.add(line)
        if not self._line_at_work(line):
            self._judging_running.pop(line, None)
        try:
            await self._handle_slack_message(admitted, waiting.payload)
        finally:
            self._judging_admitting.pop(marker, None)
            self._judging_entering.discard(line)

    async def _waiting_edit_taken(self, event: dict, payload: Optional[dict]) -> bool:
        """An edit of a waiting message: it takes the new words and keeps waiting, or goes through at once
        with a mention of the bot. An edit of one being let through first lets it start its turn."""
        self._judging_ready()
        current = event.get("message")
        if not isinstance(current, dict):
            return False
        team_id, ts = self._event_team_id(event, payload), str(current.get("ts") or "")
        while self._judging_letting_through(team_id, ts):
            await asyncio.sleep(_LET_THROUGH_CHECK_SECONDS)
        line, waiting = next(((line, w) for line, waits in self._judging_waits.items() for w in waits
                              if w.ts == ts and w.team_id == team_id), (None, None))
        if waiting is None:
            return False
        if not self._change_carries_new_edit(event):
            return True
        waiting.event = {**waiting.event, **{k: current[k] for k in _EDITED_FIELDS if k in current}}
        if not self._mentions_bot(waiting.event, team_id):
            return True
        self._judging_waits[line].remove(waiting)
        if not self._judging_waits[line]:
            del self._judging_waits[line]
        await self._admit_waiting(line, waiting)
        return True

    async def _unaddressed_edit_verdict(self, event: dict, *, team_id: str, channel_id: str, author: str,
                                        one_to_one: bool) -> Optional[bool]:
        """For an edit of a handed thread reply that did not mention the bot: True when it now does, False
        when it still may go unanswered; None for any other edit, answered again as a mention is."""
        current, previous = event.get("message"), event.get("previous_message")
        if not (self._judging_turns_on() and isinstance(current, dict) and isinstance(previous, dict)) or one_to_one:
            return None
        thread_ts = str(current.get("thread_ts") or "")
        if thread_ts in ("", str(current.get("ts") or "")) or self._mentions_bot(previous, team_id):
            return None
        if self._mentions_bot(current, team_id):
            return True
        bot_uid, text = self._team_bot_user_ids.get(team_id, self._bot_user_id), _mention_text(current)
        expected = await self._judged_reply_expected(
            self._slack_reply_expected(text, bot_uid, channel_id=channel_id, addressed=False, opens_own_session=False),
            judged=True, channel_id=channel_id, thread_ts=thread_ts, team_id=team_id, user_id=author, text=text,
            bot_uid=bot_uid)
        return False if expected is False else None

    async def _take_edited_again(self, event: dict, payload: Optional[dict], *, team_id: str, channel_id: str,
                                 line: str, mentioned: bool) -> None:
        """The edited message comes in as the thread's own new message: a mention at once, else judged."""
        current = event["message"]
        ts = str(current.get("ts") or "")
        self._dedup.is_duplicate(self._workspace_event_id(team_id, ts))
        carried = {k: event[k] for k in ("channel_type", "team", "team_id") if event.get(k) and not current.get(k)}
        again = _Waiting({**current, **carried, "channel": channel_id}, payload, ts, team_id)
        if mentioned:
            await self._admit_waiting(line, again)
        else:
            self._judge_when_free(line, again)

    def _mentions_bot(self, message: dict, team_id: str) -> bool:
        bot_uid = self._team_bot_user_ids.get(team_id, self._bot_user_id)
        return bool(bot_uid) and f"<@{bot_uid}>" in _mention_text(message)

    def _note_judging_unread(self, marker: Any, earlier: list[str]) -> None:
        if not earlier:
            return
        self._judging_unread.pop(marker, None)
        self._judging_unread[marker] = frozenset(earlier)
        while len(self._judging_unread) > _UNREAD_MAX:
            self._judging_unread.pop(next(iter(self._judging_unread)))

    def _judging_turn_done(self, event: Any) -> None:
        self._judging_ready()
        source = getattr(event, "source", None)
        team_id, ts = str(getattr(source, "scope_id", "") or ""), str(getattr(event, "message_id", "") or "")
        self._judging_unread.pop(self._workspace_message_marker(team_id, ts), None)
        if getattr(source, "unaddressed", None) is True:
            self._judging_running.pop(self._source_session_key(source), None)

    async def _drop_judging_waits(self) -> None:
        self._judging_ready()
        for task in self._judging_tasks.values():
            if not task.done():
                task.cancel()
        self._judging_tasks.clear()
        self._judging_waits.clear()


def _mention_text(event: dict) -> str:
    try:
        from .adapter import _slack_mention_detection_text
    except ImportError:  # pragma: no cover - plugin loaded outside package context
        from adapter import _slack_mention_detection_text  # type: ignore
    return _slack_mention_detection_text(event) or str(event.get("text") or "")
