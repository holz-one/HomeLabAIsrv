"""
App keys on the hub. They are read from the database every few seconds and checked in memory, so a request costs no
query; a key that is revoked stops working within that time. Also each key's limits: requests per minute and at once,
and what it may spend on vendors in a UTC day or month.

Vendors cost money, so a key reaches them only when its models name them (claude/*, gemini/gemini-3.6-flash): a key
without patterns, which may use every local model, may use no vendor's.
"""

import collections
import fnmatch
import hmac
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from .. import keys

logger = logging.getLogger("homelab_ai.hub")


@dataclass
class AppKey:
    id: str
    name: str
    hash: str
    models: list[str] = field(default_factory=list)
    priority: str = "interactive"
    rpm: int | None = None
    max_parallel: int | None = None
    keep_bodies: str = "none"
    usd_per_day: Decimal | None = None
    usd_per_month: Decimal | None = None

    def allows(self, *names: str, vendor: bool = False) -> bool:
        """Whether the key may use a model, by any of its names. No patterns = every local model, and no vendor's."""
        if not self.models:
            return not vendor
        return any(fnmatch.fnmatchcase(str(n).lower(), p.lower()) for n in names if n for p in self.models)

    @property
    def capped(self) -> bool:
        return self.usd_per_day is not None or self.usd_per_month is not None


class Spending:
    """What each key spent this UTC day and month: read from the requests at the start of each day, then counted here."""

    def __init__(self):
        self.day: dict[str, Decimal] = collections.defaultdict(Decimal)
        self.month: dict[str, Decimal] = collections.defaultdict(Decimal)
        self.loaded_for = None

    def due(self) -> bool:
        return self.loaded_for != datetime.now(UTC).date()

    def load(self, rows: list[dict[str, Any]]):
        self.day = collections.defaultdict(Decimal, {r["app_key_id"]: Decimal(r["day"]) for r in rows})
        self.month = collections.defaultdict(Decimal, {r["app_key_id"]: Decimal(r["month"]) for r in rows})
        self.loaded_for = datetime.now(UTC).date()

    def add(self, key_id: str, cost: Decimal):
        self.day[key_id] += cost
        self.month[key_id] += cost

    def over(self, app: AppKey) -> str | None:
        if app.usd_per_day is not None and self.day[app.id] >= app.usd_per_day:
            return f"This key has spent its ${app.usd_per_day} for today (UTC)"
        if app.usd_per_month is not None and self.month[app.id] >= app.usd_per_month:
            return f"This key has spent its ${app.usd_per_month} for this month (UTC)"
        return None


class AppKeys:
    def __init__(self):
        self.keys: dict[str, AppKey] = {}
        self.loaded = False
        self._calls: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self.running: dict[str, int] = collections.defaultdict(int)
        self.spending = Spending()

    def update(self, rows: list[dict[str, Any]]):
        self.keys = {r["id"]: AppKey(r["id"], r["name"], r["hash"], list(r["models"] or []), r["priority"], r["rpm"],
                                     r["max_parallel"], r["keep_bodies"], _decimal(r.get("usd_per_day")),
                                     _decimal(r.get("usd_per_month")))
                     for r in rows if r.get("revoked_at") is None}
        self.loaded = True

    def find(self, key: str) -> AppKey | None:
        key_id = keys.key_id(key)
        if not key_id or not key.startswith(keys.PREFIXES["app"] + "_"):
            return None
        app = self.keys.get(key_id)
        if app is None or not hmac.compare_digest(keys._hash(key), app.hash):
            return None
        return app

    def accepts(self, key: str, scope: dict[str, Any]) -> bool:
        """For the Guard: a valid app key, which it leaves in the request's state."""
        app = self.find(key)
        if app is not None:
            scope.setdefault("state", {})["app_key"] = app
        return app is not None

    def over_limit(self, app: AppKey) -> str | None:
        """Why this request goes over the key's limits, or None; counts it when it doesn't."""
        if app.max_parallel and self.running[app.id] >= app.max_parallel:
            return f"This key may make {app.max_parallel} request(s) at once"
        if app.rpm:
            calls, now = self._calls[app.id], time.monotonic()
            while calls and now - calls[0] >= 60:
                calls.popleft()
            if len(calls) >= app.rpm:
                return f"This key may make {app.rpm} request(s) a minute"
            calls.append(now)
        return None


def _decimal(value) -> Decimal | None:
    return Decimal(str(value)) if value is not None else None
