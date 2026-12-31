"""
App keys on the hub. They are read from the database every few seconds and checked in memory, so a request costs no
query; a key that is revoked stops working within that time. Also each key's limits: requests per minute and at once.
"""

import collections
import fnmatch
import hmac
import logging
import time
from dataclasses import dataclass, field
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

    def allows(self, *names: str) -> bool:
        """Whether the key may use a model, by any of its names. No patterns = every model."""
        if not self.models:
            return True
        return any(fnmatch.fnmatchcase(str(n).lower(), p.lower()) for n in names if n for p in self.models)


class AppKeys:
    def __init__(self):
        self.keys: dict[str, AppKey] = {}
        self.loaded = False
        self._calls: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self.running: dict[str, int] = collections.defaultdict(int)

    def update(self, rows: list[dict[str, Any]]):
        self.keys = {r["id"]: AppKey(r["id"], r["name"], r["hash"], list(r["models"] or []), r["priority"], r["rpm"],
                                     r["max_parallel"], r["keep_bodies"]) for r in rows if r.get("revoked_at") is None}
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
