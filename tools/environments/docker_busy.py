"""``terminal.docker_busy_refusal``: a ``docker run`` the daemon refuses as busy waits, asks again, then says why.

A daemon behind a gate that caps how many containers a deployment runs at once refuses a create with
``Error response from daemon: <gate>: busy: …``. Upstream raises the ``CalledProcessError`` of the failed command
line and drops its stderr, so the model only learns that the sandbox did not start, and nothing waits for a place.

With ``terminal.docker_busy_refusal`` set to how that refusal's message begins, a ``docker run`` whose error stream
carries the daemon's refusal starting with it is asked again every ``terminal.docker_busy_retry_seconds`` for at most
``terminal.docker_busy_wait_seconds`` in all; still refused, it fails with the daemon's message alone as
:class:`DockerBusy`. Every other failure — and every failure while the setting is empty — is raised as upstream does.
"""

from __future__ import annotations

import logging
import math
import re
import subprocess
from dataclasses import dataclass
from time import sleep
from typing import Callable, TypeVar

from tools.interrupt import is_interrupted

logger = logging.getLogger(__name__)

SENTENCE_CHARS = 300
DAEMON_REFUSAL = re.compile(r"^(?:docker: )?Error response from daemon: (?P<message>\S.*)$", re.MULTILINE)
Result = TypeVar("Result")


class DockerBusy(RuntimeError):
    """The daemon still refused the container as busy once the wait ran out; the message is the daemon's own."""


@dataclass(frozen=True)
class BusySettings:
    refusal: str
    wait_seconds: float
    retry_seconds: float


def _seconds(value: object, *, least: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < least:
        return None
    return float(value)


def busy_settings() -> BusySettings | None:
    try:
        from hermes_cli.config import load_config_readonly

        section = load_config_readonly().get("terminal")
    except Exception as error:
        logger.warning("terminal.docker_busy_refusal unreadable (%s); a busy daemon fails the run at once", error)
        return None
    if not isinstance(section, dict):
        return None
    refusal = section.get("docker_busy_refusal")
    wait = _seconds(section.get("docker_busy_wait_seconds", 0), least=0)
    retry = _seconds(section.get("docker_busy_retry_seconds"), least=0)
    if not isinstance(refusal, str) or not refusal or wait is None or retry is None or retry == 0:
        return None
    return BusySettings(refusal, wait, retry)


def refusal_of(error: BaseException, settings: BusySettings | None = None) -> str | None:
    settings = settings or busy_settings()
    if settings is None or not isinstance(error, subprocess.CalledProcessError) or not isinstance(error.stderr, str):
        return None
    for found in DAEMON_REFUSAL.finditer(error.stderr):
        message = found.group("message").rstrip()
        if message.startswith(settings.refusal):
            return message[:SENTENCE_CHARS]
    return None


def run_while_busy(attempt: Callable[[], Result]) -> Result:
    settings = busy_settings()
    if settings is None:
        return attempt()
    waited = 0.0
    while True:
        try:
            return attempt()
        except subprocess.CalledProcessError as error:
            if refusal_of(error, settings) is None or waited + settings.retry_seconds > settings.wait_seconds \
                    or is_interrupted():
                raise
            logger.info("docker run refused as busy; asking again in %ss (%ss of %ss waited)",
                        settings.retry_seconds, waited, settings.wait_seconds)
            sleep(settings.retry_seconds)
            waited += settings.retry_seconds


def raise_if_busy(error: BaseException) -> None:
    sentence = refusal_of(error)
    if sentence is not None:
        raise DockerBusy(sentence) from None
