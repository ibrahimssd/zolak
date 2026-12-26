"""Hugging Face's proxy sometimes answers every call from the gateway to the worker Spaces with «429 Too Many
Requests» while the same calls from elsewhere go through (2026-12-25: a day and a half, until the gateway was
restarted; a container started on 2026-12-26 was refused from its first second). The calls never reach the
workers, so waking them does nothing; a fresh gateway container usually gets through.

`Throttle` decides when the gateway should restart itself: when calls have kept being refused for `after` seconds
with no successful call in between, and the process has run at least `min_uptime` seconds (so a container that is
refused from the start restarts every `min_uptime` seconds or so until one gets through, rather than at once and in a
tight loop). At most once per process.
"""
from __future__ import annotations

import time


def is_throttled(e: BaseException) -> bool:
    """True if the error is the proxy's «429 Too Many Requests» (gradio_client's TooManyRequestsError or an httpx
    HTTPStatusError)."""
    return "toomanyrequests" in type(e).__name__.lower() or "too many requests" in str(e).lower()


class Throttle:
    def __init__(self, after: float = 300, min_uptime: float = 600, clock=time.time):
        self.after, self.min_uptime, self.clock = after, min_uptime, clock
        self.started = clock()
        self.since: float | None = None   # first refusal since the last successful call
        self.restarted = False

    def ok(self) -> None:
        """A call to a worker went through."""
        self.since = None

    def hit(self) -> bool:
        """A call was refused; True once, when it is time to restart."""
        now = self.clock()
        if self.since is None:
            self.since = now
        if not self.restarted and now - self.since >= self.after and now - self.started >= self.min_uptime:
            self.restarted = True
            return True
        return False
