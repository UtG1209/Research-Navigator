"""Sliding-window limiter for provider free-tier limits (D21): tokens per minute and day, requests per minute."""
import threading
import time
from collections import deque
from collections.abc import Callable

MINUTE, DAY = 60.0, 86400.0


class WaitTooLong(RuntimeError):
    """acquire(max_wait=...) would have to sleep longer than allowed; nothing was reserved."""

    def __init__(self, wait_s: float):
        super().__init__(f"rate limit needs a {wait_s:.0f} s wait")
        self.wait_s = wait_s


class RateLimiter:
    def __init__(self, tpm: int | None, tpd: int | None, rpm: int | None,
                 now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.tpm, self.tpd, self.rpm = tpm, tpd, rpm
        self.now, self.sleep = now, sleep
        self._lock = threading.Lock()
        self._events: deque[list] = deque()  # [timestamp, tokens], oldest first, kept for one day
        self._open: deque[list] = deque()    # reservations from acquire() not yet record()ed

    @classmethod
    def from_spec(cls, spec) -> "RateLimiter | None":
        if spec.tpm is None and spec.tpd is None and spec.rpm is None:
            return None
        return cls(spec.tpm, spec.tpd, spec.rpm)

    def _wait(self, t: float, window: float, limit: int | None, need: int, tokens: bool) -> float:
        if limit is None:
            return 0.0
        evs = [(ts, n if tokens else 1) for ts, n in self._events if ts > t - window]
        excess = sum(w for _, w in evs) + min(need, limit) - limit
        wait = 0.0
        for ts, w in evs:  # wait until enough of the oldest usage leaves the window
            if excess <= 0:
                break
            excess -= w
            wait = ts + window - t
        return wait

    def acquire(self, estimated_tokens: int, max_wait: float | None = None) -> None:
        while True:
            with self._lock:
                t = self.now()
                while self._events and self._events[0][0] <= t - DAY:
                    self._events.popleft()
                wait = max(self._wait(t, MINUTE, self.tpm, estimated_tokens, True),
                           self._wait(t, DAY, self.tpd, estimated_tokens, True),
                           self._wait(t, MINUTE, self.rpm, 1, False))
                if wait <= 0:
                    ev = [t, min(x for x in (estimated_tokens, self.tpm, self.tpd) if x is not None)]
                    self._events.append(ev)
                    self._open.append(ev)
                    return
                if max_wait is not None and wait > max_wait:
                    raise WaitTooLong(wait)
            self.sleep(wait)  # outside the lock so parallel callers can record() meanwhile

    def record(self, actual_tokens: int) -> None:
        # shortcut: with parallel calls this corrects the oldest open reservation, not necessarily the
        # caller's own; window totals stay right, timing may shift by one call. Return a handle if that matters.
        with self._lock:
            if self._open:
                self._open.popleft()[1] = actual_tokens
