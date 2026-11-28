"""
app/rate_limit.py

Small in-memory "too many tries" counters for the login-related routes
(Hardening Batch 2). No extra package.

- Works with waitress (8 threads, ONE process): one lock protects the counters.
- Counters live inside the app object (app.extensions), so every app made by
  create_app() starts empty (tests do not disturb each other).
- Counters are lost when the server restarts (this is also the quick way to
  unlock everything during a demo).
- Old entries are pruned, so memory stays small.
"""
import math
import threading
import time
from collections import deque

from flask import current_app, jsonify, request

# name -> (how many, in how many seconds)
LIMITS = {
    "login_email":     (10, 15 * 60),   # failed logins per e-mail
    "login_ip":        (30, 15 * 60),   # failed logins per IP
    "forgot_email":    (5, 60 * 60),    # reset e-mails asked per e-mail
    "forgot_ip":       (20, 60 * 60),   # reset e-mails asked per IP
    "code_ip":         (30, 15 * 60),   # wrong 6-digit codes per IP (reset + verify)
    "resend_email":    (5, 60 * 60),    # resend-code requests per e-mail
    "resend_ip":       (20, 60 * 60),   # resend-code requests per IP
    "register_ip":     (20, 60 * 60),   # sign-up tries per IP
    "admin_code_ip":   (5, 15 * 60),    # wrong admin sign-up codes per IP
}

_PRUNE_EVERY = 500      # calls between clean-ups
_EXT_KEY = "hamkalaam_rate_limiter"
_create_lock = threading.Lock()


class RateLimiter:
    """Sliding-window counters: (name, key) -> times of the counted events."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._events = {}     # (name, key) -> deque of times
        self._calls = 0

    # -- inside the lock only --------------------------------------------
    def _recent(self, name, key, now):
        window = LIMITS[name][1]
        q = self._events.get((name, key))
        if q is None:
            return None
        while q and q[0] <= now - window:
            q.popleft()
        if not q:
            del self._events[(name, key)]
            return None
        return q

    def _wait(self, name, key, now):
        """Seconds to wait if this (name, key) is at its limit, else None."""
        limit, window = LIMITS[name]
        q = self._recent(name, key, now)
        if q is None or len(q) < limit:
            return None
        # the oldest counted event must leave the window first
        return max(1, math.ceil(q[0] + window - now))

    def _tick(self, now):
        self._calls += 1
        if self._calls % _PRUNE_EVERY:
            return
        for (name, key) in list(self._events):
            self._recent(name, key, now)

    # -- public ----------------------------------------------------------
    def check(self, items):
        """items: [(name, key), ...]. Counts nothing. Returns the longest
        wait in seconds if ANY of them is at its limit, else None."""
        with self._lock:
            now = self._clock()
            self._tick(now)
            waits = [w for w in (self._wait(n, k, now) for n, k in items) if w]
            return max(waits) if waits else None

    def record(self, items):
        """Counts one event for each (name, key)."""
        with self._lock:
            now = self._clock()
            self._tick(now)
            for name, key in items:
                self._events.setdefault((name, key), deque()).append(now)

    def hit(self, items):
        """check() and, if not blocked, record() - in one step.
        Returns the wait in seconds if blocked (then nothing is counted)."""
        with self._lock:
            now = self._clock()
            self._tick(now)
            waits = [w for w in (self._wait(n, k, now) for n, k in items) if w]
            if waits:
                return max(waits)
            for name, key in items:
                self._events.setdefault((name, key), deque()).append(now)
            return None

    def clear(self, name, key):
        with self._lock:
            self._events.pop((name, key), None)

    def count(self, name, key):
        with self._lock:
            q = self._recent(name, key, self._clock())
            return 0 if q is None else len(q)

    def reset(self):
        with self._lock:
            self._events.clear()


def limiter():
    """The limiter of the running app (made the first time it is needed)."""
    ext = current_app.extensions
    lim = ext.get(_EXT_KEY)
    if lim is None:
        with _create_lock:
            lim = ext.get(_EXT_KEY)
            if lim is None:
                lim = ext[_EXT_KEY] = RateLimiter()
    return lim


def client_ip():
    """The address that connected to waitress. X-Forwarded-For is NOT used
    (anyone can fake it; the server has no proxy in front of it)."""
    return request.remote_addr or "unknown"


def email_key(email):
    return email.strip().lower() if isinstance(email, str) else ""


def wait_text(seconds):
    if seconds < 60:
        return f"{seconds} second" + ("" if seconds == 1 else "s")
    minutes = math.ceil(seconds / 60)
    return f"{minutes} minute" + ("" if minutes == 1 else "s")


def too_many(seconds):
    """HTTP 429 with a short message. Both 'error' and 'message' are set
    because the app reads 'message' on some screens and 'error' on others."""
    text = f"Too many tries. Please wait {wait_text(seconds)} and try again."
    resp = jsonify({"error": text, "message": text, "retry_after": seconds})
    resp.status_code = 429
    resp.headers["Retry-After"] = str(seconds)
    return resp
