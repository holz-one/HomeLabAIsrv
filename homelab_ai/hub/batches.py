"""
Batches, in the form of OpenAI's Batch API: an app uploads a .jsonl file of requests (/v1/files), makes a batch of it
(/v1/batches), and later fetches a file of the replies.

  1. The input file is checked when the batch is made: each line {"custom_id", "method": "POST", "url", "body"}, with
     the batch's endpoint as its url. Its requests are kept in batch_items.
  2. The runner sends them through the hub like any request (forward.py), as batch requests: they wait behind every
     interactive request, and at most batch_parallel at once, and no more for a model than its nodes have slots. With
     batch_window set, new requests start only in those hours.
  3. A request that couldn't run now (no node up with its model, every node busy, the key's limits) is tried again
     later, until the batch's completion window ends; one that a node or vendor refused is done, with that answer.
  4. When nothing is left, the replies go to an output file (status 200) and an error file (the rest), kept
     batch_keep_days, and the batch's requests are deleted.

The requests are in the database, so a batch carries on after the hub restarts; one that was on its way then is sent
again. Each request is recorded in the requests table like any other, with its batch_id, and costs what it costs:
vendors' own (cheaper) batch APIs aren't used yet.
"""

import asyncio
import json
import logging
import re
import secrets
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from psycopg.types.json import Jsonb

from .. import config
from .forward import Forwarder, HubError

logger = logging.getLogger("homelab_ai.hub")

ENDPOINTS = {"/v1/chat/completions": "chat", "/v1/completions": "completion", "/v1/embeddings": "embedding"}
MAX_REQUESTS = 50_000            # in one batch, as OpenAI
MAX_ERRORS = 100                 # problems of an input file reported, at most
MAX_WINDOW_HOURS = 168
LATER = {"no_node", "node_unreachable", "queue_full", "rate_limit_exceeded"}  # the hub's refusals worth another try
UPSTREAM_TRIES = 3               # a node's or vendor's 429 or 5xx is tried this many times
EVERY = 5                        # seconds between the runner's looks at the database, when nothing wakes it


class BatchError(Exception):
    def __init__(self, status: int, message: str, param: str | None = None, code: str | None = None):
        super().__init__(message)
        self.status, self.param, self.code = status, param, code

    def body(self) -> dict[str, Any]:
        return {"error": {"message": str(self), "type": "invalid_request_error", "param": self.param, "code": self.code}}


def new_id(prefix: str) -> str:
    return f"{prefix}{secrets.token_hex(12)}"


def unix(moment: datetime | None) -> int | None:
    return int(moment.timestamp()) if moment else None


def window_hours(text: Any) -> int:
    """'24h' -> 24. OpenAI takes only 24h; boards are slow, so the hub takes up to a week."""
    m = re.fullmatch(r"(\d+)h", str(text or ""))
    if not m or not 1 <= int(m.group(1)) <= MAX_WINDOW_HOURS:
        raise BatchError(400, f"completion_window must be hours such as 24h, at most {MAX_WINDOW_HOURS}h",
                         "completion_window")
    return int(m.group(1))


def in_window(spec: str, now: datetime) -> bool:
    """Whether now (the hub's time) is in batch_window, such as 22:00-07:00; an empty one is always open."""
    hours = config.parse_window(spec) if spec else None
    if hours is None:
        return True
    start, end = hours
    minute = now.hour * 60 + now.minute
    return start <= minute < end if start < end else minute >= start or minute < end


# -- What apps see ----------------------------------------------------------------------
def file_object(row: dict[str, Any]) -> dict[str, Any]:
    return {"id": row["id"], "object": "file", "bytes": row["bytes"], "created_at": unix(row["created_at"]),
            "expires_at": unix(row.get("expires_at")), "filename": row["filename"], "purpose": row["purpose"],
            "status": "processed", "status_details": None}


def batch_object(row: dict[str, Any]) -> dict[str, Any]:
    out = {"id": row["id"], "object": "batch", "endpoint": row["endpoint"], "errors": row["errors"],
           "input_file_id": row["input_file_id"], "completion_window": row["completion_window"], "status": row["status"],
           "output_file_id": row["output_file_id"], "error_file_id": row["error_file_id"],
           "request_counts": {"total": row["total"], "completed": row["completed"], "failed": row["failed"]},
           "metadata": row["metadata"]}
    for name in ("created_at", "in_progress_at", "expires_at", "finalizing_at", "completed_at", "failed_at", "expired_at",
                 "cancelling_at", "cancelled_at"):
        out[name] = unix(row[name])
    return out


# -- Checking an input file ---------------------------------------------------------------
def parse_input(content: bytes, endpoint: str) -> tuple[list[tuple[int, str, dict]], list[dict[str, Any]]]:
    """The requests of an input file, as (line, custom_id, body); and its problems, in OpenAI's form."""
    items, errors, seen = [], [], set()

    def problem(code: str, message: str, line: int | None, param: str | None = None):
        if len(errors) < MAX_ERRORS:
            errors.append({"code": code, "message": message, "param": param, "line": line})

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        problem("invalid_file", "The file isn't UTF-8 text", None)
        return [], errors
    for n, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            line = json.loads(raw)
        except ValueError:
            problem("invalid_json_line", "This line isn't JSON", n)
            continue
        if not isinstance(line, dict):
            problem("invalid_json_line", "Each line must be a JSON object", n)
            continue
        custom_id = line.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            problem("missing_required_parameter", "Each line needs a custom_id", n, "custom_id")
            continue
        if custom_id in seen:
            problem("duplicate_custom_id", f"The custom_id {custom_id!r} is on an earlier line too", n, "custom_id")
            continue
        seen.add(custom_id)
        if str(line.get("method", "")).upper() != "POST":
            problem("invalid_method", "method must be POST", n, "method")
            continue
        if line.get("url") != endpoint:
            problem("invalid_url", f"url must be the batch's endpoint, {endpoint}", n, "url")
            continue
        body = line.get("body")
        if not isinstance(body, dict) or not isinstance(body.get("model"), str):
            problem("invalid_request", "body must be a JSON object with a model", n, "body")
            continue
        items.append((n, custom_id, body))
    if not items and not errors:
        problem("empty_file", "The file has no requests", None)
    if len(items) > MAX_REQUESTS:
        problem("too_many_requests", f"A batch takes at most {MAX_REQUESTS} requests", None)
    return items, errors


# -- The database -----------------------------------------------------------------------
class Store:
    """The files and batches tables. run(work): runs work(conn) in the calling thread (the hub's Database.run)."""

    def __init__(self, run: Callable[[Callable[[Any], Any]], Any], keep_days: Callable[[], int]):
        self.run, self.keep_days = run, keep_days

    # files
    def add_file(self, app_id: str, filename: str, purpose: str, content: bytes) -> dict[str, Any]:
        return self.run(lambda c: c.execute(
            "INSERT INTO files (id, app_key_id, purpose, filename, bytes, content) VALUES (%s, %s, %s, %s, %s, %s) "
            "RETURNING id, purpose, filename, bytes, created_at, expires_at",
            (new_id("file-"), app_id, purpose, filename, len(content), content)).fetchone())

    def file(self, app_id: str, file_id: str, content: bool = False) -> dict[str, Any] | None:
        columns = "id, purpose, filename, bytes, created_at, expires_at" + (", content" if content else "")
        return self.run(lambda c: c.execute(
            f"SELECT {columns} FROM files WHERE id = %s AND app_key_id = %s AND (expires_at IS NULL OR expires_at > now())",
            (file_id, app_id)).fetchone())

    def files(self, app_id: str, purpose: str | None, limit: int, after: str | None, order: str) -> list[dict[str, Any]]:
        sign, direction = ("<", "DESC") if order == "desc" else (">", "ASC")
        where = ["app_key_id = %s", "(expires_at IS NULL OR expires_at > now())"]
        args: list[Any] = [app_id]
        if purpose:
            where.append("purpose = %s")
            args.append(purpose)
        if after:
            where.append(f"(created_at, id) {sign} (SELECT created_at, id FROM files WHERE id = %s AND app_key_id = %s)")
            args += [after, app_id]
        return self.run(lambda c: c.execute(
            f"SELECT id, purpose, filename, bytes, created_at, expires_at FROM files WHERE {' AND '.join(where)} "
            f"ORDER BY created_at {direction}, id {direction} LIMIT %s", (*args, limit + 1)).fetchall())

    def delete_file(self, app_id: str, file_id: str) -> bool:
        return self.run(lambda c: c.execute("DELETE FROM files WHERE id = %s AND app_key_id = %s",
                                            (file_id, app_id)).rowcount == 1)

    # batches
    def create(self, app_id: str, input_file_id: str, endpoint: str, window: str, metadata: dict | None) -> dict[str, Any]:
        """Checks the input file and makes the batch: in_progress, or failed with the file's problems."""
        if endpoint not in ENDPOINTS:
            raise BatchError(400, f"endpoint must be one of {', '.join(ENDPOINTS)}", "endpoint")
        hours = window_hours(window)
        if metadata is not None and (not isinstance(metadata, dict) or len(metadata) > 16
                                     or not all(isinstance(v, str) and len(v) <= 512 for v in metadata.values())):
            raise BatchError(400, "metadata must be at most 16 keys with text values", "metadata")
        found = self.file(app_id, input_file_id, content=True)
        if found is None:
            raise BatchError(404, f"No file called {input_file_id}", "input_file_id")
        if found["purpose"] != "batch":
            raise BatchError(400, f"File {input_file_id} isn't for batches (purpose {found['purpose']})", "input_file_id")
        items, errors = parse_input(bytes(found["content"]), endpoint)
        batch_id = new_id("batch_")

        def make(c):
            with c.transaction():
                if errors:
                    return c.execute(
                        "INSERT INTO batches (id, app_key_id, endpoint, input_file_id, completion_window, status, metadata, "
                        "errors, failed_at) VALUES (%s, %s, %s, %s, %s, 'failed', %s, %s, now()) RETURNING *",
                        (batch_id, app_id, endpoint, input_file_id, window, Jsonb(metadata) if metadata else None,
                         Jsonb({"object": "list", "data": errors}))).fetchone()
                row = c.execute(
                    "INSERT INTO batches (id, app_key_id, endpoint, input_file_id, completion_window, status, metadata, total, "
                    "in_progress_at, expires_at) VALUES (%s, %s, %s, %s, %s, 'in_progress', %s, %s, now(), "
                    "now() + make_interval(hours => %s)) RETURNING *",
                    (batch_id, app_id, endpoint, input_file_id, window, Jsonb(metadata) if metadata else None, len(items),
                     hours)).fetchone()
                with c.cursor().copy("COPY batch_items (batch_id, line, custom_id, body) FROM STDIN") as copy:
                    for line, custom_id, body in items:
                        copy.write_row((batch_id, line, custom_id, json.dumps(body, ensure_ascii=False)))
                return row
        return self.run(make)

    def batch(self, app_id: str | None, batch_id: str) -> dict[str, Any] | None:
        """app_id None: whichever key's (for the hub's commands)."""
        return self.run(lambda c: c.execute("SELECT * FROM batches WHERE id = %s AND (%s::text IS NULL OR app_key_id = %s)",
                                            (batch_id, app_id, app_id)).fetchone())

    def batches(self, app_id: str | None, limit: int, after: str | None = None) -> list[dict[str, Any]]:
        where, args = ["(%s::text IS NULL OR app_key_id = %s)"], [app_id, app_id]
        if after:
            where.append("(created_at, id) < (SELECT created_at, id FROM batches WHERE id = %s)")
            args.append(after)
        return self.run(lambda c: c.execute(f"SELECT * FROM batches WHERE {' AND '.join(where)} "
                                            "ORDER BY created_at DESC, id DESC LIMIT %s", (*args, limit + 1)).fetchall())

    def cancel(self, app_id: str | None, batch_id: str) -> dict[str, Any] | None:
        """Stops the batch: requests on their way finish, the rest aren't sent. None if there is no such batch."""
        def work(c):
            c.execute("UPDATE batches SET status = 'cancelling', cancelling_at = now() "
                      "WHERE id = %s AND (%s::text IS NULL OR app_key_id = %s) AND status = 'in_progress'",
                      (batch_id, app_id, app_id))
            return c.execute("SELECT * FROM batches WHERE id = %s AND (%s::text IS NULL OR app_key_id = %s)",
                             (batch_id, app_id, app_id)).fetchone()
        return self.run(work)

    # the runner's
    def pending(self, each: int) -> list[dict[str, Any]]:
        """Requests to send: the next few of each batch in progress whose window hasn't ended, oldest batch first.
        Of each batch, so that one long batch for a busy model doesn't hide the others."""
        return self.run(lambda c: c.execute(
            "SELECT i.batch_id, i.line, i.body, i.tries, b.app_key_id, b.endpoint FROM batches b "
            "CROSS JOIN LATERAL (SELECT batch_id, line, body, tries FROM batch_items i WHERE i.batch_id = b.id "
            "AND i.status = 'pending' AND (i.not_before IS NULL OR i.not_before <= now()) ORDER BY i.line LIMIT %s) i "
            "WHERE b.status = 'in_progress' AND b.expires_at > now() ORDER BY b.created_at, b.id, i.line", (each,)).fetchall())

    def done(self, batch_id: str, line: int, ok: bool, status_code: int | None, response: Any, error: dict | None):
        def work(c):
            with c.transaction():
                changed = c.execute(
                    "UPDATE batch_items SET status = %s, tries = tries + 1, status_code = %s, response = %s, error = %s "
                    "WHERE batch_id = %s AND line = %s AND status = 'pending'",
                    ("done" if ok else "failed", status_code, Jsonb(response) if response is not None else None,
                     Jsonb(error) if error else None, batch_id, line)).rowcount
                if changed:
                    column = "completed" if ok else "failed"
                    c.execute(f"UPDATE batches SET {column} = {column} + 1 WHERE id = %s", (batch_id,))
        self.run(work)

    def later(self, batch_id: str, line: int, seconds: float):
        self.run(lambda c: c.execute("UPDATE batch_items SET tries = tries + 1, not_before = now() + make_interval(secs => %s) "
                                     "WHERE batch_id = %s AND line = %s", (seconds, batch_id, line)))

    def ending(self) -> list[dict[str, Any]]:
        """Batches with nothing left to send: all done, cancelled, or out of time."""
        return self.run(lambda c: c.execute(
            "SELECT id, status FROM batches b WHERE status = 'cancelling' OR (status = 'in_progress' AND (expires_at <= now() "
            "OR NOT EXISTS (SELECT 1 FROM batch_items i WHERE i.batch_id = b.id AND i.status = 'pending')))").fetchall())

    def finish(self, batch_id: str):
        """Writes the output and error files of a batch, and ends it: completed, expired or cancelled."""
        def work(c):
            with c.transaction():
                batch = c.execute("SELECT * FROM batches WHERE id = %s FOR UPDATE", (batch_id,)).fetchone()
                if batch is None or batch["status"] not in ("in_progress", "cancelling"):
                    return
                c.execute("UPDATE batches SET finalizing_at = now() WHERE id = %s", (batch_id,))
                cancelled = batch["status"] == "cancelling"
                output, errors, counts = [], [], Counter()
                for item in c.execute("SELECT line, custom_id, status, status_code, response, error FROM batch_items "
                                      "WHERE batch_id = %s ORDER BY line", (batch_id,)):
                    counts[item["status"]] += 1
                    if item["status"] == "pending":
                        if cancelled:
                            continue  # never sent
                        item = {**item, "status_code": None, "response": None,
                                "error": {"code": "batch_expired", "message": "The batch's completion window ended first"}}
                    response = None if item["status_code"] is None else {
                        "status_code": item["status_code"], "request_id": new_id("req_"), "body": item["response"]}
                    line = {"id": new_id("batch_req_"), "custom_id": item["custom_id"], "response": response,
                            "error": item["error"]}
                    (output if item["status"] == "done" else errors).append(json.dumps(line, ensure_ascii=False))
                status = "cancelled" if cancelled else "expired" if counts["pending"] else "completed"
                ids = {}
                for kind, lines in (("output", output), ("error", errors)):
                    if lines:
                        data = ("\n".join(lines) + "\n").encode()
                        ids[kind] = c.execute(
                            "INSERT INTO files (id, app_key_id, purpose, filename, bytes, content, expires_at) "
                            "VALUES (%s, %s, 'batch_output', %s, %s, %s, now() + make_interval(days => %s)) RETURNING id",
                            (new_id("file-"), batch["app_key_id"], f"{batch_id}_{kind}.jsonl", len(data), data,
                             self.keep_days())).fetchone()["id"]
                failed = counts["failed"] + (0 if cancelled else counts["pending"])
                c.execute(f"UPDATE batches SET status = %s, {status}_at = now(), output_file_id = %s, error_file_id = %s, "
                          "completed = %s, failed = %s WHERE id = %s",
                          (status, ids.get("output"), ids.get("error"), counts["done"], failed, batch_id))
                c.execute("DELETE FROM batch_items WHERE batch_id = %s", (batch_id,))
                return status
        return self.run(work)

    def clean(self) -> int:
        """Deletes files whose time is up."""
        return self.run(lambda c: c.execute("DELETE FROM files WHERE expires_at <= now()").rowcount)


# -- The runner ---------------------------------------------------------------------------
@dataclass
class Running:
    batch_id: str
    line: int
    model: str
    task: asyncio.Task | None = None


class Runner:
    """Sends the batches' requests through the forwarder, a few at a time, while the hub runs."""

    def __init__(self, store: Store, forwarder: Forwarder, settings: Callable[[], dict[str, Any]],
                 now: Callable[[], datetime] = lambda: datetime.now().astimezone()):
        self.store, self.forwarder, self.settings, self.now = store, forwarder, settings, now
        self.registry, self.keys = forwarder.registry, forwarder.keys
        self.running: dict[tuple[str, int], Running] = {}
        self.wake = asyncio.Event()
        self.sent = 0
        self._cleaned: datetime | None = None

    def stats(self) -> dict[str, Any]:
        window = self.settings()["batch_window"]
        return {"running": len(self.running), "parallel": self.settings()["batch_parallel"], "window": window or "any time",
                "open": in_window(window, self.now()), "sent": self.sent}

    async def run(self):
        try:
            while True:
                try:
                    await self.step()
                except Exception as e:  # noqa: BLE001 - the database may be away; try again soon
                    logger.error(f"The batch runner couldn't go on: {e}")
                self.wake.clear()
                try:
                    await asyncio.wait_for(self.wake.wait(), EVERY)
                    await asyncio.sleep(0.05)  # requests that end together make one look, not many
                except TimeoutError:
                    pass
        finally:
            for r in list(self.running.values()):
                if r.task:
                    r.task.cancel()

    async def step(self):
        """One look: end the batches that are done, then start what may start."""
        for batch in await asyncio.to_thread(self.store.ending):
            if not any(r.batch_id == batch["id"] for r in self.running.values()):
                status = await asyncio.to_thread(self.store.finish, batch["id"])
                if status:
                    logger.info(f"Batch {batch['id']} {status}")
        now = self.now()
        if self._cleaned is None or now - self._cleaned > timedelta(hours=1):
            self._cleaned = now
            await asyncio.to_thread(self.store.clean)
        settings = self.settings()
        free = settings["batch_parallel"] - len(self.running)
        if free <= 0 or not in_window(settings["batch_window"], now):
            return
        candidates = await asyncio.to_thread(self.store.pending, len(self.running) + free + 20)
        per_model = Counter(r.model for r in self.running.values())
        for item in candidates:
            if free <= 0:
                break
            key = (item["batch_id"], item["line"])
            if key in self.running:
                continue
            model = item["body"].get("model", "")
            if per_model[model] >= self._room(model, item["endpoint"]):
                continue
            per_model[model] += 1
            free -= 1
            running = Running(item["batch_id"], item["line"], model)
            self.running[key] = running
            running.task = asyncio.create_task(self._send(item))

    def _room(self, model: str, endpoint: str) -> int:
        """How many of a model's requests may be on their way: the slots of the nodes that have it (at least 1, so
        that a model no node has now gets its answer, and is tried again later)."""
        return max(1, sum(t.slots for t in self.registry.targets(model, ENDPOINTS[endpoint] == "embedding")))

    async def _send(self, item: dict[str, Any]):
        batch_id, line, tries = item["batch_id"], item["line"], item["tries"]
        try:
            outcome = await self._outcome(item)
            if outcome[0] == "later":
                await asyncio.to_thread(self.store.later, batch_id, line, outcome[1])
            else:
                _, ok, status_code, response, error = outcome
                await asyncio.to_thread(self.store.done, batch_id, line, ok, status_code, response, error)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - the database was away: the request stays pending, and is sent again
            logger.error(f"Batch {batch_id}, line {line}: {e}")
            await asyncio.sleep(min(60, 5 * (tries + 1)))
        finally:
            self.running.pop((batch_id, line), None)
            self.wake.set()

    async def _outcome(self, item: dict[str, Any]) -> tuple:
        """("later", seconds), or ("done", ok, status_code, response, error)."""
        app = self.keys.keys.get(item["app_key_id"])
        if app is None:
            return "done", False, None, None, {"code": "invalid_api_key", "message": "The batch's app key was revoked"}
        body = {k: v for k, v in item["body"].items() if k not in ("stream", "stream_options")}
        tries = item["tries"]
        self.sent += 1
        try:
            answer = await self.forwarder.open(app, ENDPOINTS[item["endpoint"]], body, None, batch_id=item["batch_id"])
        except HubError as e:
            if e.code in LATER or (e.code == "model_not_found" and self._a_node_is_down()):
                return "later", min(300, 10 * 2 ** min(tries, 5))
            return "done", False, e.status, e.body(), {"code": e.code or e.kind, "message": str(e)}
        if answer.status == 200 and isinstance(answer.body, dict):
            return "done", True, 200, answer.body, None
        if (answer.status == 429 or answer.status >= 500) and tries + 1 < UPSTREAM_TRIES:
            return "later", 30 * (tries + 1)
        reply = answer.body if isinstance(answer.body, (dict, list)) else None
        message = (reply or {}).get("error", {}).get("message") if isinstance(reply, dict) and isinstance(reply.get("error"), dict) else None
        return "done", False, answer.status, reply, {"code": "request_failed",
                                                     "message": message or f"{answer.node} answered {answer.status}"}

    def _a_node_is_down(self) -> bool:
        """Whether an enabled node is down: the model may be on it, though the hub doesn't know it now."""
        return any(n.enabled and not n.up for n in self.registry.nodes.values() if not n.vendor)


# -- The addresses ------------------------------------------------------------------------
def routes(store: Store, runner: "Runner | None", settings: Callable[[], dict[str, Any]]) -> list:
    """/v1/files and /v1/batches, in OpenAI's form. Each app key sees only its own files and batches."""
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    def app_of(request: Request):
        return request.scope["state"]["app_key"]

    def refuse(e: BatchError) -> JSONResponse:
        return JSONResponse(e.body(), e.status)

    def not_found(what: str, name: str) -> JSONResponse:
        return refuse(BatchError(404, f"No {what} called {name}", None, "not_found"))

    def limit_of(request: Request, default: int, most: int) -> int:
        try:
            return max(1, min(most, int(request.query_params.get("limit", default))))
        except ValueError:
            raise BatchError(400, "limit must be a whole number", "limit") from None

    def page(rows: list[dict], limit: int, show: Callable[[dict], dict]) -> dict[str, Any]:
        data = [show(r) for r in rows[:limit]]
        return {"object": "list", "data": data, "has_more": len(rows) > limit,
                "first_id": data[0]["id"] if data else None, "last_id": data[-1]["id"] if data else None}

    async def upload(request: Request):
        most = settings()["max_file_mb"] * 1024 * 1024
        try:
            form = await request.form(max_files=1, max_fields=10)
        except Exception as e:  # noqa: BLE001 - starlette's own errors for a bad form
            return refuse(BatchError(400, f"Send the file as multipart/form-data: {e}", "file"))
        try:
            purpose, upload = form.get("purpose"), form.get("file")
            if purpose != "batch":
                return refuse(BatchError(400, "purpose must be batch: the hub keeps files only for batches", "purpose"))
            if upload is None or isinstance(upload, str):
                return refuse(BatchError(400, "Send the file in a field called file", "file"))
            if upload.size is not None and upload.size > most:
                return refuse(BatchError(413, f"The file is over {settings()['max_file_mb']} MB (max_file_mb)", "file"))
            content = await upload.read(most + 1)
            if len(content) > most:
                return refuse(BatchError(413, f"The file is over {settings()['max_file_mb']} MB (max_file_mb)", "file"))
            name = (upload.filename or "upload.jsonl").replace("\\", "/").rsplit("/", 1)[-1][:255] or "upload.jsonl"
        finally:
            await form.close()
        row = await asyncio.to_thread(store.add_file, app_of(request).id, name, "batch", content)
        return JSONResponse(file_object(row))

    async def list_files(request: Request):
        try:
            limit = limit_of(request, 100, 10000)
        except BatchError as e:
            return refuse(e)
        order = "asc" if request.query_params.get("order") == "asc" else "desc"
        rows = await asyncio.to_thread(store.files, app_of(request).id, request.query_params.get("purpose"), limit,
                                       request.query_params.get("after"), order)
        return JSONResponse(page(rows, limit, file_object))

    async def files(request: Request):
        if request.method == "POST":
            return await upload(request)
        return await list_files(request)

    async def one_file(request: Request):
        file_id, app_id = request.path_params["file_id"], app_of(request).id
        if request.method == "DELETE":
            if not await asyncio.to_thread(store.delete_file, app_id, file_id):
                return not_found("file", file_id)
            return JSONResponse({"id": file_id, "object": "file", "deleted": True})
        row = await asyncio.to_thread(store.file, app_id, file_id)
        return JSONResponse(file_object(row)) if row else not_found("file", file_id)

    async def file_content(request: Request):
        file_id = request.path_params["file_id"]
        row = await asyncio.to_thread(store.file, app_of(request).id, file_id, True)
        if row is None:
            return not_found("file", file_id)
        return Response(bytes(row["content"]), media_type="application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="{row["filename"]}"'})

    async def batches(request: Request):
        app = app_of(request)
        if request.method == "GET":
            try:
                limit = limit_of(request, 20, 100)
            except BatchError as e:
                return refuse(e)
            rows = await asyncio.to_thread(store.batches, app.id, limit, request.query_params.get("after"))
            return JSONResponse(page(rows, limit, batch_object))
        try:
            body = json.loads(await request.body() or b"null")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return refuse(BatchError(400, "The request must be a JSON object"))
        if not isinstance(body.get("input_file_id"), str):
            return refuse(BatchError(400, "input_file_id is required", "input_file_id"))
        try:
            row = await asyncio.to_thread(store.create, app.id, body["input_file_id"], body.get("endpoint"),
                                          body.get("completion_window", "24h"), body.get("metadata"))
        except BatchError as e:
            return refuse(e)
        if runner is not None:
            runner.wake.set()
        return JSONResponse(batch_object(row))

    async def one_batch(request: Request):
        batch_id = request.path_params["batch_id"]
        row = await asyncio.to_thread(store.batch, app_of(request).id, batch_id)
        return JSONResponse(batch_object(row)) if row else not_found("batch", batch_id)

    async def cancel(request: Request):
        batch_id = request.path_params["batch_id"]
        row = await asyncio.to_thread(store.cancel, app_of(request).id, batch_id)
        if row is None:
            return not_found("batch", batch_id)
        if runner is not None:
            runner.wake.set()
        return JSONResponse(batch_object(row))

    return [
        Route("/v1/files", files, methods=["GET", "POST"]),
        Route("/v1/files/{file_id}", one_file, methods=["GET", "DELETE"]),
        Route("/v1/files/{file_id}/content", file_content),
        Route("/v1/batches", batches, methods=["GET", "POST"]),
        Route("/v1/batches/{batch_id}", one_batch),
        Route("/v1/batches/{batch_id}/cancel", cancel, methods=["POST"]),
    ]
