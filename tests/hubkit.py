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


def sse(events):
    """Server-sent events, as a vendor sends them: (event name or None, data)."""
    async def lines():
        for name, data in events:
            yield (f"event: {name}\n" if name else "") + f"data: {json.dumps(data)}\n\n"
            await asyncio.sleep(0)
    return StreamingResponse(lines(), media_type="text/event-stream")


class FakeAnthropic:
    """Anthropic's API, as far as the hub uses it: /v1/models and a streamed /v1/messages."""

    def __init__(self):
        self.models = [{"id": "claude-opus-5-6", "display_name": "Claude Opus 5.6", "max_input_tokens": 1_000_000,
                        "max_tokens": 128_000, "capabilities": {"image_input": {"supported": True}}},
                       {"id": "claude-unpriced-9", "max_input_tokens": 200_000, "max_tokens": 8000}]
        self.requests: list[dict] = []
        self.fail: tuple[int, dict, dict] | None = None  # status, body, headers
        self.tool = None  # (name, input) to call instead of answering

    def app(self):
        async def models(request: Request):
            if request.headers.get("x-api-key") != "sk-ant-test-key":
                return JSONResponse({"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}, 401)
            return JSONResponse({"data": self.models, "has_more": False, "first_id": None, "last_id": None})

        async def messages(request: Request):
            body = await request.json()
            self.requests.append({"headers": dict(request.headers), "body": body})
            if self.fail:
                status, error, headers = self.fail
                return JSONResponse(error, status, headers=headers)
            usage = {"input_tokens": 10, "output_tokens": 1, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 50,
                     "cache_creation": {"ephemeral_5m_input_tokens": 50, "ephemeral_1h_input_tokens": 0}}
            events = [("message_start", {"type": "message_start", "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": body["model"], "usage": usage}}),
                ("ping", {"type": "ping"}),
                ("content_block_start", {"type": "content_block_start", "index": 0,
                                         "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                         "delta": {"type": "thinking_delta", "thinking": "Hmm."}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                         "delta": {"type": "signature_delta", "signature": "EqQB"}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 0})]
            if self.tool:
                name, args = self.tool
                text = json.dumps(args)
                events += [("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {
                    "type": "tool_use", "id": "toolu_01", "name": name, "input": {}}}),
                    *[("content_block_delta", {"type": "content_block_delta", "index": 1,
                                               "delta": {"type": "input_json_delta", "partial_json": text[i:i + 5]}})
                      for i in range(0, len(text), 5)],
                    ("content_block_stop", {"type": "content_block_stop", "index": 1})]
                stop = "tool_use"
            else:
                events += [("content_block_start", {"type": "content_block_start", "index": 1,
                                                    "content_block": {"type": "text", "text": ""}}),
                           *[("content_block_delta", {"type": "content_block_delta", "index": 1,
                                                      "delta": {"type": "text_delta", "text": t}}) for t in ("Hel", "lo")],
                           ("content_block_stop", {"type": "content_block_stop", "index": 1})]
                stop = "end_turn"
            events += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                          "usage": {"output_tokens": 20}}),
                       ("message_stop", {"type": "message_stop"})]
            return sse(events)

        return Starlette(routes=[Route("/v1/models", models), Route("/v1/messages", messages, methods=["POST"])])


class FakeGemini:
    """Gemini's API: the models list, streamGenerateContent with alt=sse, and batchEmbedContents."""

    def __init__(self):
        self.requests: list[dict] = []
        self.tool = None

    def app(self):
        async def models(request: Request):
            if request.headers.get("x-goog-api-key") != "gemini-test-key":
                return JSONResponse({"error": {"code": 400, "message": "API key not valid", "status": "INVALID_ARGUMENT"}}, 400)
            return JSONResponse({"models": [
                {"name": "models/gemini-3.6-flash", "inputTokenLimit": 1_048_576, "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-embedding-2", "supportedGenerationMethods": ["embedContent", "batchEmbedContents"]},
                {"name": "models/imagen-x", "supportedGenerationMethods": ["predict"]}]})

        async def call(request: Request):
            model, _, method = request.path_params["rest"].partition(":")
            body = await request.json()
            self.requests.append({"model": model, "method": method, "query": dict(request.query_params), "body": body,
                                  "headers": dict(request.headers)})
            if method == "batchEmbedContents":
                texts = [r["content"]["parts"][0]["text"] for r in body["requests"]]
                return JSONResponse({"embeddings": [{"values": [float(len(t)), 1.0]} for t in texts],
                                     "usageMetadata": {"promptTokenCount": 3 * len(texts)}})
            parts = [{"text": "Planning.", "thought": True}]
            parts += [{"functionCall": {"name": self.tool[0], "args": self.tool[1]}, "thoughtSignature": "sig/1+=="}] \
                if self.tool else [{"text": "Hi"}]
            usage = {"promptTokenCount": 30, "cachedContentTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7,
                     "totalTokenCount": 42}
            return sse([(None, {"responseId": "r1", "candidates": [{"content": {"role": "model", "parts": parts[:1]}}]}),
                        (None, {"candidates": [{"content": {"role": "model", "parts": parts[1:]}, "finishReason": "STOP"}],
                                "usageMetadata": usage, "modelVersion": model})])

        return Starlette(routes=[Route("/v1beta/models", models), Route("/v1beta/models/{rest:path}", call, methods=["POST"])])


class FakeCompatible:
    """An OpenAI-format vendor (DeepSeek, Kimi): /models, a balance, and a streamed /chat/completions."""

    def __init__(self, kind):
        self.kind, self.requests, self.fail = kind, [], None
        self.key = f"{kind}-test-key"
        self.reasoning, self.tool = "Let me think.", None
        self.headers: dict[str, str] = {}
        prefix = "" if kind == "deepseek" else "/v1"
        self.prefix = prefix

    def app(self):
        def refused(request):
            if request.headers.get("authorization") != f"Bearer {self.key}":
                return JSONResponse({"error": {"message": "Authentication Fails", "type": "authentication_error"}}, 401)
            return None

        async def models(request: Request):
            if (no := refused(request)) is not None:
                return no
            if self.kind == "deepseek":
                data = [{"id": "deepseek-flash", "object": "model", "owned_by": "deepseek", "name": "DeepSeek-V4.1-Flash",
                         "context_window": 1048576, "input_modalities": ["text", "image"]},
                        {"id": "deepseek-v4-pro", "object": "model", "owned_by": "deepseek", "context_window": 1048576,
                         "input_modalities": ["text"]}]
            else:
                data = [{"id": "kimi-k3.2-flash", "object": "model", "context_length": 1048576, "supports_image_in": True},
                        {"id": "kimi-k3.1-pro", "object": "model", "context_length": 1048576, "supports_image_in": True}]
            return JSONResponse({"object": "list", "data": data})

        async def balance(request: Request):
            if self.kind == "deepseek":
                return JSONResponse({"is_available": True, "balance_infos": [
                    {"currency": "USD", "total_balance": "9.50", "granted_balance": "0", "topped_up_balance": "9.50"}]})
            return JSONResponse({"code": 0, "data": {"available_balance": 4.25, "voucher_balance": 0, "cash_balance": 4.25},
                                 "status": True})

        async def chat(request: Request):
            if (no := refused(request)) is not None:
                return no
            body = await request.json()
            self.requests.append({"headers": dict(request.headers), "body": body})
            if self.fail:
                status, error = self.fail
                return JSONResponse(error, status)
            base = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": body["model"]}
            deltas = [{"role": "assistant", "content": "", "reasoning_content": self.reasoning[:5]},
                      {"reasoning_content": self.reasoning[5:]}]
            if self.tool:
                deltas += [{"tool_calls": [{"index": 0, "id": self.tool[0], "type": "function",
                                            "function": {"name": self.tool[1], "arguments": ""}}]},
                           {"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(self.tool[2])}}]}]
                finish = "tool_calls"
            else:
                deltas += [{"content": "Hi "}, {"content": "there"}]
                finish = "stop"
            events = [(None, {**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]}) for d in deltas]
            events.append((None, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}))
            if self.kind == "deepseek":
                usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
                         "prompt_tokens_details": {"cached_tokens": 800}, "prompt_cache_hit_tokens": 800,
                         "prompt_cache_miss_tokens": 200, "completion_tokens_details": {"reasoning_tokens": 60}}
            else:
                usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
                         "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 300},
                         "completion_tokens_details": {"reasoning_tokens": 60}}
            events.append((None, {**base, "choices": [], "usage": usage}))
            response = sse(events)
            response.headers.update(self.headers)
            return response

        balance_path = "/user/balance" if self.kind == "deepseek" else "/v1/users/me/balance"
        return Starlette(routes=[Route(f"{self.prefix}/models", models), Route(balance_path, balance),
                                 Route(f"{self.prefix}/chat/completions", chat, methods=["POST"])])


class Vendors(httpx.AsyncBaseTransport):
    """Reaches the fake vendors by their real host names."""

    def __init__(self):
        self.anthropic, self.gemini = FakeAnthropic(), FakeGemini()
        self.deepseek, self.kimi = FakeCompatible("deepseek"), FakeCompatible("kimi")
        self._transports = {"api.anthropic.com": httpx.ASGITransport(app=self.anthropic.app()),
                            "generativelanguage.googleapis.com": httpx.ASGITransport(app=self.gemini.app()),
                            "api.deepseek.com": httpx.ASGITransport(app=self.deepseek.app()),
                            "api.moonshot.ai": httpx.ASGITransport(app=self.kimi.app())}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        transport = self._transports.get(request.url.host)
        if transport is None:
            raise httpx.ConnectError(f"no route to {request.url.host}", request=request)
        return await transport.handle_async_request(request)


class Lab:
    """A hub with its own database, fake nodes it reaches through Nodes, and app keys."""

    def __init__(self, cfg, dsn):
        self.cfg, self.dsn = cfg, dsn
        self.master = db.master_key(Path(cfg["hub"]["master_key_file"]), create=True)
        with db.connect(dsn) as conn:
            db.migrate(conn)
        self.network = Nodes()
        self.vendors = Vendors()
        self.app = create_hub(cfg, transport=self.network, vendor_transport=self.vendors)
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

    def add_vendor(self, name, kind, key=None, parallel=4):
        key = key or {"anthropic": "sk-ant-test-key", "gemini": "gemini-test-key", "deepseek": "deepseek-test-key",
                      "kimi": "kimi-test-key"}[kind]
        with self.conn() as conn:
            db.put_vendor(conn, self.master, name, kind, key, parallel)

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
