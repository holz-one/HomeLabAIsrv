"""For the hub's tests: a PostgreSQL to test with, fake nodes, and a lab of a hub and its nodes."""

import asyncio
import contextlib
import glob
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import httpx
import psycopg
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from homelab_ai import keys
from homelab_ai.hub import db
from homelab_ai.hub.app import create_app as create_hub

LAB_IP = "192.168.1.50"


class Postgres:
    """A PostgreSQL server for the tests: HOMELAB_AI_TEST_DATABASE (an admin address), or one started in a temporary folder."""

    def __init__(self):
        self.dir = None
        admin = os.environ.get("HOMELAB_AI_TEST_DATABASE")
        if admin:
            self.admin = admin
            return
        found = sorted(glob.glob("/usr/lib/postgresql/*/bin/initdb")) or [shutil.which("initdb")]
        if not found or not found[-1]:
            raise RuntimeError("No PostgreSQL to test with: install it, or set HOMELAB_AI_TEST_DATABASE")
        bin_dir = Path(found[-1]).parent
        self.dir = tempfile.mkdtemp(prefix="homelab-ai-pg-")
        data = os.path.join(self.dir, "data")
        subprocess.run([bin_dir / "initdb", "-D", data, "-A", "trust", "-U", "postgres", "-E", "UTF8", "--no-sync"],
                       check=True, capture_output=True)
        self.pg_ctl = bin_dir / "pg_ctl"
        subprocess.run([self.pg_ctl, "-D", data, "-l", os.path.join(self.dir, "log"), "-w", "-o",
                        f"-k {self.dir} -c listen_addresses='' -c fsync=off -c full_page_writes=off", "start"],
                       check=True, capture_output=True)
        self.admin = f"postgresql://postgres@/postgres?host={self.dir}"

    def new_database(self) -> str:
        name = f"t_{uuid.uuid4().hex[:12]}"
        with psycopg.connect(self.admin, autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{name}"')
        return psycopg.conninfo.make_conninfo(self.admin, dbname=name)

    def stop(self):
        if self.dir:
            subprocess.run([self.pg_ctl, "-D", os.path.join(self.dir, "data"), "-m", "immediate", "stop"],
                           check=False, capture_output=True)
            shutil.rmtree(self.dir, ignore_errors=True)


def model(name, backend="ollama", capabilities=("completion",), aliases=None):
    """A model as a node lists it."""
    return {"id": f"ollama/{name}:latest" if backend == "ollama" else name, "object": "model", "backend": backend,
            "status": "ready", "context_length": 2048, "capabilities": list(capabilities),
            "aliases": [name] if aliases is None else aliases, "size_mb": 100.0, "owned_by": "x", "created": 0}


class FakeNode:
    """A node that answers like a real one, from a script: its models, slots, words, and what goes wrong."""

    def __init__(self, name, models, slots=1):
        self.name, self.models, self.slots = name, list(models), slots
        self.key, self.record = keys.new_key("node")
        self.calls: list[dict] = []
        self.words = ["Hel", "lo", "!"]
        self.fail_status = None     # answer every request with this status
        self.unreachable = False    # behave as if the machine were off
        self.gate: asyncio.Event | None = None  # hold replies until set
        self.stopped = False        # a streamed reply was cut off by the hub
        self.vector = lambda text, i: [0.1, 0.2, float(i)]  # the embedding of a text, the i-th of its request

    def app(self):
        def authorised(request):
            return request.headers.get("authorization") == f"Bearer {self.key}"

        async def status(request: Request):
            if not authorised(request):
                return JSONResponse({"error": {"message": "key"}}, 401)
            backends = sorted({m["backend"] for m in self.models})
            return JSONResponse({"name": self.name, "backends": [{"name": b, "available": True, "slots": self.slots} for b in backends],
                                 "loaded_models": [], "slots": self.slots * len(backends)})

        async def list_models(request: Request):
            if not authorised(request):
                return JSONResponse({"error": {"message": "key"}}, 401)
            return JSONResponse({"object": "list", "data": self.models})

        async def answer(request: Request):
            if not authorised(request):
                return JSONResponse({"error": {"message": "key"}}, 401)
            body = await request.json()
            self.calls.append({"path": request.url.path, **body})
            if self.fail_status:
                return JSONResponse({"error": {"message": f"failing with {self.fail_status}", "type": "x"}}, self.fail_status)
            if self.gate is not None:
                await self.gate.wait()
            if request.url.path == "/v1/embeddings":
                texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
                return JSONResponse({"object": "list", "model": body["model"],
                                     "data": [{"object": "embedding", "index": i, "embedding": self.vector(t, i)} for i, t in enumerate(texts)],
                                     "usage": {"prompt_tokens": 4 * len(texts), "total_tokens": 4 * len(texts)}})
            chat = request.url.path == "/v1/chat/completions"
            usage = {"prompt_tokens": 7, "completion_tokens": len(self.words), "total_tokens": 7 + len(self.words)}
            if not body.get("stream"):
                text = "".join(self.words)
                choice = {"index": 0, "message": {"role": "assistant", "content": text}} if chat else {"index": 0, "text": text}
                return JSONResponse({"id": "x", "object": "chat.completion", "model": body["model"], "usage": usage,
                                     "choices": [{**choice, "finish_reason": "stop"}]})

            async def lines():
                def line(**data):
                    return f"data: {json.dumps({'id': 'x', 'model': body['model'], **data})}\n\n"
                try:
                    yield line(choices=[{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
                    for w in self.words:
                        yield line(choices=[{"index": 0, "delta": {"content": w} if chat else None, "text": None if chat else w,
                                             "finish_reason": None}])
                        await asyncio.sleep(0)
                    yield line(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
                    if (body.get("stream_options") or {}).get("include_usage"):
                        yield line(choices=[], usage=usage)
                    yield "data: [DONE]\n\n"
                except (asyncio.CancelledError, GeneratorExit):
                    self.stopped = True
                    raise
            return StreamingResponse(lines(), media_type="text/event-stream")

        return Starlette(routes=[Route("/node/status", status), Route("/v1/models", list_models),
                                 Route("/v1/chat/completions", answer, methods=["POST"]),
                                 Route("/v1/completions", answer, methods=["POST"]),
                                 Route("/v1/embeddings", answer, methods=["POST"])])


class Nodes(httpx.AsyncBaseTransport):
    """Reaches the fake nodes by host name, as the network would: http://<name>.test:8801."""

    def __init__(self):
        self.nodes: dict[str, FakeNode] = {}
        self._transports: dict[str, httpx.ASGITransport] = {}

    def add(self, node: FakeNode):
        self.nodes[node.name] = node
        self._transports[node.name] = httpx.ASGITransport(app=node.app())

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        name = request.url.host.removesuffix(".test")
        node = self.nodes.get(name)
        if node is None or node.unreachable:
            raise httpx.ConnectError(f"no route to {request.url.host}", request=request)
        return await self._transports[name].handle_async_request(request)


class Lab:
    """A hub with its own database, fake nodes it reaches through Nodes, and app keys."""

    def __init__(self, cfg, dsn):
        self.cfg, self.dsn = cfg, dsn
        self.master = db.master_key(Path(cfg["hub"]["master_key_file"]), create=True)
        with db.connect(dsn) as conn:
            db.migrate(conn)
        self.network = Nodes()
        self.app = create_hub(cfg, transport=self.network)
        self.hub = self.app.hub
        self.client: TestClient | None = None

    def conn(self):
        return db.connect(self.dsn)

    def add_node(self, name, models, slots=1, priority=100) -> FakeNode:
        node = FakeNode(name, models, slots)
        self.network.add(node)
        with self.conn() as conn:
            db.put_node(conn, self.master, name, f"http://{name}.test:8801", node.key, priority)
        return node

    def app_key(self, name="testapp", **limits) -> str:
        with self.conn() as conn:
            key, _ = db.new_app_key(conn, name, **limits)
        return key

    def refresh(self):
        """What the hub does every few seconds: read keys and nodes, and ask the nodes."""
        self.client.portal.call(self.hub.refresh_keys)
        self.client.portal.call(self.hub.registry.refresh)
        self.client.portal.call(self.hub.registry.settle)  # the embedding guard's checks

    @contextlib.contextmanager
    def running(self):
        with TestClient(self.app, client=(LAB_IP, 40000)) as client:
            self.client = client
            client.portal.call(self.hub.ready.wait)
            self.refresh()
            yield client
        self.client = None

    def requests(self) -> list[dict]:
        assert self.hub.usage.flush(), "usage records weren't written"
        with self.conn() as conn:
            return conn.execute("SELECT * FROM requests ORDER BY id").fetchall()
