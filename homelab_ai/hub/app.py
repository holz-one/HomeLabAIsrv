"""
The hub's web service: the one AI address for the lab's apps. Every address but /health needs an app key.

  /health                 is it up: the database, how many nodes are up, the queue
  /v1/models              the models of the nodes that are up, as local/<name>
  /v1/chat/completions, /v1/completions, /v1/embeddings
                          OpenAI's API; each request goes to a node that has the model (forward.py)
  /api/*                  Ollama's API, for apps written for Ollama (ollama.py)
  /v1/files, /v1/batches  OpenAI's Batch API: files of requests, run when nodes have time (batches.py)
  /console                the console, for admins: usage, nodes and vendors, app keys, prices, batches (console.py)
  /hub/status             the nodes, their models and slots, the queue, the batches, and the embedding guard's checks
"""

import asyncio
import contextlib
import json
import logging
import threading
from collections.abc import Callable
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from .. import VERSION, config
from ..security import Guard
from . import batches, console, db, ollama
from .auth import AppKeys
from .forward import Forwarder, HubError
from .prices import Prices
from .queue import Queue
from .registry import Registry, public_name
from .usage import UsageWriter
from .vendors import Account, Router, VendorTransport, url_of

logger = logging.getLogger("homelab_ai.hub")

KEYS_EVERY = 5  # seconds between readings of the app keys


class Database:
    """One connection for the hub's few queries (keys, nodes, models), made again when it breaks. Used from threads."""

    def __init__(self, dsn: str):
        self.dsn, self._conn, self._lock = dsn, None, threading.Lock()
        self.ok, self.error = False, "not connected yet"

    def run(self, work: Callable[[Any], Any]) -> Any:
        with self._lock:
            try:
                if self._conn is None or self._conn.closed:
                    self._conn = db.connect(self.dsn)
                result = work(self._conn)
                self.ok, self.error = True, None
                return result
            except Exception as e:
                self.ok, self.error = False, str(e).strip() or type(e).__name__
                if self._conn is not None:
                    with contextlib.suppress(Exception):
                        self._conn.close()
                self._conn = None
                raise

    def close(self):
        with self._lock:
            if self._conn is not None:
                with contextlib.suppress(Exception):
                    self._conn.close()


def _save_models(conn, node: str, models: list[dict[str, Any]]):
    with conn.transaction():
        conn.execute("DELETE FROM models WHERE node = %s", (node,))
        for m in models:
            conn.execute("INSERT INTO models (node, node_model, public_name, backend, capabilities, context_length, size_mb) "
                         "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                         (node, m["id"], public_name(m), m.get("backend"), list(m.get("capabilities") or []),
                          m.get("context_length"), m.get("size_mb")))


def create_app(cfg: dict[str, Any] | None = None, get_cfg: Callable[[], dict[str, Any]] | None = None,
               transport: httpx.AsyncBaseTransport | None = None,
               vendor_transport: httpx.AsyncBaseTransport | None = None) -> Any:
    """transport: how to reach the nodes, and vendor_transport the vendors, for tests; else the network."""
    state = {"cfg": cfg or config.load()}
    current = get_cfg or (lambda: state["cfg"])
    hub_cfg = lambda: current()["hub"]
    database = Database(hub_cfg()["database"])
    master: dict[str, str | None] = {"key": None}
    app_keys = AppKeys()
    ca = hub_cfg().get("ca_file") or ""
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=20)
    nodes_way = transport or httpx.AsyncHTTPTransport(verify=str(config.resolve(ca)) if ca else True, limits=limits)
    vendor_way = VendorTransport(vendor_transport)  # vendors are checked against the public CAs, not the lab's
    client = httpx.AsyncClient(transport=Router(nodes_way, vendor_way), limits=limits)
    prices = Prices()
    queue = Queue(hub_cfg()["max_waiting"])

    def master_key() -> str:
        if master["key"] is None:
            master["key"] = db.master_key(config.resolve(hub_cfg()["master_key_file"]))
        return master["key"]

    def load_nodes():
        key = master_key()
        def both(conn):
            return db.nodes(conn, key), db.vendors(conn, key)
        found, accounts = database.run(both)
        vendor_way.update([Account(a["name"], a["kind"], a["base_url"], a["max_parallel"]) for a in accounts if a["enabled"]])
        return [*found, *({"name": a["name"], "url": url_of(a["name"]), "key": a["key"], "priority": 0,
                           "enabled": a["enabled"], "vendor": a["kind"]} for a in accounts)]

    registry = Registry(client, load_nodes, queue.dispatch, lambda node, models: database.run(lambda c: _save_models(c, node, models)))
    usage = UsageWriter(hub_cfg()["database"])
    forwarder = Forwarder(client, registry, queue, app_keys, usage, lambda: hub_cfg()["queue_timeout_seconds"], prices)
    batch_db = Database(hub_cfg()["database"])  # a connection of its own: uploads and output files can be large
    store = batches.Store(batch_db.run, lambda: hub_cfg()["batch_keep_days"])
    runner = batches.Runner(store, forwarder, hub_cfg)
    ready = asyncio.Event()

    def client_ip(request: Request) -> str | None:
        ip = request.scope.get("state", {}).get("client_ip")
        return ip if ip and ip[0].isalnum() and ip != "testclient" else None

    async def refresh_keys():
        """The app keys and the prices; and, once a UTC day, what each key spent."""
        due = app_keys.spending.due()

        def read(conn):
            return db.app_keys(conn), db.prices(conn), db.spending(conn) if due else None
        rows, price_rows, spent = await asyncio.to_thread(database.run, read)
        app_keys.update(rows)
        prices.update(price_rows)
        if spent is not None:
            app_keys.spending.load(spent)

    async def start():
        """Brings the schema up to date, then keeps the keys and the nodes current. Waits for the database if it is away."""
        while True:
            try:
                await asyncio.to_thread(database.run, db.migrate)
                break
            except Exception as e:  # noqa: BLE001
                logger.error(f"The hub's database isn't ready ({e}); trying again in 10 seconds")
                await asyncio.sleep(10)
        await refresh_keys()
        await registry.refresh()
        ready.set()
        checker = asyncio.create_task(registry.run(hub_cfg()["node_check_seconds"]))
        batch_runner = asyncio.create_task(runner.run())
        try:
            while True:
                await asyncio.sleep(KEYS_EVERY)
                try:
                    await refresh_keys()
                except Exception as e:  # noqa: BLE001 - the keys known stay valid meanwhile
                    logger.error(f"Can't read the app keys: {e}")
        finally:
            checker.cancel()
            batch_runner.cancel()

    # -- Addresses ---------------------------------------------------------------
    async def health(request: Request):
        up = sum(1 for n in registry.nodes.values() if n.enabled and n.up)
        return JSONResponse({"status": "ok" if database.ok else "degraded", "role": "hub", "version": VERSION,
                             "public_url": hub_cfg()["public_url"], "database": "ok" if database.ok else "unreachable",
                             "nodes_up": up, "nodes": len(registry.nodes), "waiting": len(queue.waiting)})

    async def status(request: Request):
        return JSONResponse({"nodes": [n.public() for n in sorted(registry.nodes.values(), key=lambda n: (n.priority, n.name))],
                             "queue": queue.stats(), "batches": runner.stats(), "embedding_guard": registry.embedding_report(),
                             "database": database.error or "ok", "usage_records_written": usage.written})

    async def models(request: Request):
        app = request.scope["state"]["app_key"]
        listed = [m for m in registry.models() if app.allows(m["id"], m["id"].split("/", 1)[1], vendor=bool(m.get("vendor")))]
        return JSONResponse({"object": "list", "data": listed})

    async def forward(request: Request, endpoint: str):
        try:
            body = json.loads(await request.body() or b"null")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return JSONResponse({"error": {"message": "The request must be a JSON object", "type": "invalid_request_error",
                                           "code": None}}, 400)
        try:
            answer = await forwarder.open(request.scope["state"]["app_key"], endpoint, body, client_ip(request))
        except HubError as e:
            return JSONResponse(e.body(), e.status, headers=e.headers)
        headers = {"X-Served-By": answer.node or "", **answer.headers}
        if answer.stream is None:
            if isinstance(answer.body, (dict, list)):
                return JSONResponse(answer.body, answer.status, headers=headers)
            return JSONResponse({"error": {"message": "The node's answer wasn't JSON", "type": "server_error", "code": None}}, 502)
        relay = answer.stream

        async def sse():
            try:
                async for chunk in relay:
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                await relay.close()

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def chat_completions(request: Request):
        return await forward(request, "chat")

    async def completions(request: Request):
        return await forward(request, "completion")

    async def embeddings(request: Request):
        return await forward(request, "embedding")

    @contextlib.asynccontextmanager
    async def lifespan(app):
        usage.start()
        starter = asyncio.create_task(start())
        starter.add_done_callback(lambda t: t.cancelled() or t.exception() is None
                                  or logger.error("The hub stopped keeping its keys and nodes current", exc_info=t.exception()))
        try:
            yield
        finally:
            starter.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await starter
            await client.aclose()
            await asyncio.to_thread(usage.stop)
            database.close()
            batch_db.close()

    parts = type("Hub", (), {"registry": registry, "queue": queue, "keys": app_keys, "usage": usage, "ready": ready,
                             "database": database, "forwarder": forwarder, "prices": prices, "vendors": vendor_way,
                             "refresh_keys": staticmethod(refresh_keys), "batches": store, "runner": runner})
    app = Starlette(routes=[
        Route("/health", health),
        Route("/hub/status", status),
        Route("/v1/models", models),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/completions", completions, methods=["POST"]),
        Route("/v1/embeddings", embeddings, methods=["POST"]),
        *batches.routes(store, runner, hub_cfg),
        *console.routes(parts, database.run, hub_cfg, master_key),
        *ollama.routes(forwarder, registry, client_ip),
    ], lifespan=lifespan)
    guarded = Guard(app, hub_cfg, app_keys.accepts, own_login=("/console",))
    guarded.hub = parts  # for tests and commands
    return guarded
