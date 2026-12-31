"""
Records of requests, written to the database by a thread of their own, a batch at a time, so that a slow or absent
database never holds up a reply. While the database is away, records wait in memory (up to a limit, then the oldest go).
"""

import contextlib
import json
import logging
import queue
import threading
import time
from collections import deque
from typing import Any

import psycopg

from . import db

logger = logging.getLogger("homelab_ai.hub")

COLUMNS = ("started_at", "app_key_id", "app_name", "endpoint", "api", "model_requested", "model", "target_kind", "target",
           "target_model", "stream", "status", "error", "finish_reason", "prompt_tokens", "completion_tokens", "cached_tokens",
           "reasoning_tokens", "cache_write_tokens", "cache_write_1h_tokens", "cost_usd", "queue_ms", "first_token_ms",
           "total_ms", "attempts", "client_ip", "batch_id")
DEFAULTS = {"api": "openai", "stream": False, "attempts": 1}
INSERT = (f"INSERT INTO requests ({', '.join(COLUMNS)}) VALUES ({', '.join(['%s'] * len(COLUMNS))}) RETURNING id")


class UsageWriter:
    def __init__(self, dsn: str, max_kept: int = 10000):
        self.dsn = dsn
        self._queue: queue.Queue = queue.Queue()
        self._backlog: deque = deque(maxlen=max_kept)
        self._partitions: set[str] = set()
        self._conn = None
        self._thread: threading.Thread | None = None
        self.written = 0

    def start(self):
        self._thread = threading.Thread(target=self._run, name="usage-writer", daemon=True)
        self._thread.start()

    def stop(self, wait: float = 5):
        self._queue.put(None)
        if self._thread:
            self._thread.join(wait)

    def record(self, row: dict[str, Any]):
        """row: COLUMNS (the ones left out are NULL), and maybe bodies = {"request": ..., "reply": ...}."""
        self._queue.put(row)

    def flush(self, wait: float = 5) -> bool:
        """Waits until what was recorded so far is written (for tests and shutdown)."""
        if self._thread is None or not self._thread.is_alive():
            return not self._backlog and self._queue.empty()  # stopped: it wrote what it could before
        done = threading.Event()
        self._queue.put(done)
        return done.wait(wait)

    def _run(self):
        stopping = False
        while not stopping:
            try:  # with records left over from a failed write, try again every few seconds
                item = self._queue.get(timeout=5 if self._backlog else None)
            except queue.Empty:
                self._write()
                continue
            batch, events = [], []
            while True:
                if item is None:
                    stopping = True
                elif isinstance(item, threading.Event):
                    events.append(item)
                else:
                    batch.append(item)
                if len(batch) >= 200:
                    break
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
            self._backlog.extend(batch)
            self._write()
            for e in events:
                e.set()

    def _write(self):
        if not self._backlog:
            return
        rows = list(self._backlog)
        try:
            if self._conn is None or self._conn.closed:
                self._conn = db.connect(self.dsn)
            for row in rows:  # each partition is made in a transaction of its own (autocommit)
                for table in ("requests", "request_bodies"):
                    name = f"{table}_{row['started_at']:%Y_%m}"
                    if name not in self._partitions:
                        self._conn.execute(db.partition_sql(table, row["started_at"]))
                        self._partitions.add(name)
            with self._conn.transaction():
                for row in rows:
                    self._insert(row)
        except psycopg.OperationalError as e:  # the database is away: keep the records for the next try
            logger.error(f"Can't write {len(self._backlog)} usage record(s) to the database: {e}")
            self._partitions.clear()
            if self._conn is not None:
                with contextlib.suppress(Exception):
                    self._conn.close()
            self._conn = None
            time.sleep(1)
            return
        except psycopg.Error:  # a record the database refuses: write them one by one, and drop the bad ones
            self._partitions.clear()
            for row in rows:
                try:
                    with self._conn.transaction():
                        self._insert(row)
                    self.written += 1
                except psycopg.OperationalError:
                    return
                except psycopg.Error as e:
                    logger.error(f"Dropped a usage record the database refused: {e}")
                self._backlog.popleft()
            return
        for _ in rows:
            self._backlog.popleft()
        self.written += len(rows)

    def _insert(self, row: dict[str, Any]):
        request_id = self._conn.execute(INSERT, [row.get(c, DEFAULTS.get(c)) if row.get(c) is not None else DEFAULTS.get(c)
                                                for c in COLUMNS]).fetchone()["id"]
        bodies = row.get("bodies")
        if bodies:
            self._conn.execute("INSERT INTO request_bodies (request_id, started_at, request, reply) VALUES (%s, %s, %s, %s)",
                               (request_id, row["started_at"], json.dumps(bodies.get("request")), json.dumps(bodies.get("reply"))))
