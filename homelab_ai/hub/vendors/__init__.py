"""
Vendors (Anthropic, Gemini, DeepSeek, Kimi) as the hub sees them: nodes that live inside the hub.

The hub reaches a vendor account at http://<account>.vendor.invalid, through VendorTransport. It answers the node API
(/node/status, /v1/models, /v1/chat/completions, /v1/embeddings) by calling the vendor's own API over the internet,
so the queue, the retries, streaming and usage records treat vendors and nodes alike. The account's API key arrives
as the request's bearer token, as a node's key does.

Each adapter turns OpenAI's request into the vendor's, and the vendor's stream into OpenAI's chunks. Replies are
always streamed from the vendor (a long reply can't time out); a request that didn't ask for a stream gets the
chunks put together into one reply.
"""

import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger("homelab_ai.hub")

HOST = ".vendor.invalid"
KINDS = ("anthropic", "gemini", "deepseek", "kimi")
APP_HEADER = "x-hub-app"  # the app key's id, from the forwarder: what a vendor's adapter may keep per app
MODELS_EVERY = 3600       # seconds between asking a vendor for its models
MODELS_RETRY = 60         # after a failure
UPSTREAM_TIMEOUT = httpx.Timeout(connect=10, read=600, write=60, pool=10)


def url_of(account: str) -> str:
    return f"http://{account}{HOST}"


class VendorError(Exception):
    """A request the hub refuses before it reaches the vendor, or a vendor's error, in OpenAI's form."""

    def __init__(self, status: int, message: str, kind: str = "invalid_request_error", code: str | None = None,
                 headers: dict | None = None):
        super().__init__(message)
        self.status, self.kind, self.code, self.headers = status, kind, code, headers or {}

    def response(self) -> httpx.Response:
        return httpx.Response(self.status, headers=self.headers,
                              json={"error": {"message": str(self), "type": self.kind, "code": self.code}})


def vendor_error(response_status: int, body: bytes, headers: httpx.Headers, vendor: str) -> VendorError:
    """A vendor's error reply, in OpenAI's form. 529 (overloaded) becomes 503."""
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        message, kind = str(error.get("message") or error), str(error.get("type") or error.get("status") or "api_error")
    else:
        message, kind = (body[:500].decode("utf-8", "replace") or f"{vendor} answered {response_status}"), "api_error"
    kept = {k: v for k, v in headers.items() if k.lower() in ("retry-after",)}
    status = 503 if response_status == 529 else response_status
    return VendorError(status, f"{vendor}: {message}", kind, None, kept)


def text_of(content: Any) -> str:
    """The text of an OpenAI message's content: a string, or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return ""


def parts_of(content: Any) -> list[dict[str, Any]]:
    """An OpenAI message's content as a list of parts."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        return [p for p in content if isinstance(p, dict)]
    return []


def data_url(url: str) -> tuple[str, str] | None:
    """(media type, base64 data) of a data: URL, or None."""
    if not url.startswith("data:") or ";base64," not in url:
        return None
    head, data = url[5:].split(";base64,", 1)
    return head or "application/octet-stream", data


def max_tokens_of(body: dict[str, Any], default: int) -> int:
    value = body.get("max_completion_tokens") or body.get("max_tokens")
    return int(value) if isinstance(value, int) and value > 0 else default


def chunk(reply_id: str, model: str, created: int, delta: dict | None = None, finish: str | None = None,
          usage: dict | None = None) -> dict[str, Any]:
    out = {"id": reply_id, "object": "chat.completion.chunk", "created": created, "model": model,
           "choices": [] if delta is None and finish is None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    if usage is not None:
        out["usage"] = usage
    return out


def usage_of(prompt: int, completion: int, cached: int = 0, cache_write: int = 0, cache_write_1h: int = 0,
             reasoning: int = 0) -> dict[str, Any]:
    """OpenAI's usage: prompt_tokens counts every input token, cached ones and cache writes included."""
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": cache_write,
                                      "cache_write_1h_tokens": cache_write_1h},
            "completion_tokens_details": {"reasoning_tokens": reasoning}}


async def put_together(chunks: AsyncIterator[dict[str, Any]]) -> dict[str, Any]:
    """OpenAI's chunks of one reply, as the reply a request without stream gets."""
    content, reasoning, calls = [], [], {}
    first, finish, usage = None, None, None
    async for c in chunks:
        if "error" in c:
            raise VendorError(502, str(c["error"].get("message")), "api_error")
        first = first or c
        usage = c.get("usage") or usage
        for choice in c.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            for t in delta.get("tool_calls") or []:
                call = calls.setdefault(t["index"], {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = t.get("id") or call["id"]
                fn = t.get("function") or {}
                call["function"]["name"] += fn.get("name") or ""
                call["function"]["arguments"] += fn.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content) if content or not calls else None}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    first = first or {}
    return {"id": first.get("id"), "object": "chat.completion", "created": first.get("created", int(time.time())),
            "model": first.get("model"), "choices": [{"index": 0, "message": message, "finish_reason": finish or "stop"}],
            "usage": usage}


class _Stream(httpx.AsyncByteStream):
    """OpenAI's chunks as server-sent events; closing it ends the vendor's stream too."""

    def __init__(self, chunks: AsyncIterator[dict[str, Any]], close: Callable):
        self.chunks, self._close = chunks, close

    async def __aiter__(self):
        try:
            async for c in self.chunks:
                yield f"data: {json.dumps(c)}\n\n".encode()
            yield b"data: [DONE]\n\n"
        except VendorError as e:
            yield f"data: {json.dumps({'error': {'message': str(e), 'type': e.kind, 'code': e.code}})}\n\n".encode()
        except httpx.HTTPError as e:
            message = f"the vendor stopped in the middle: {e or type(e).__name__}"
            yield f"data: {json.dumps({'error': {'message': message, 'type': 'server_error', 'code': None}})}\n\n".encode()

    async def aclose(self):
        await self._close()


@dataclass
class Account:
    name: str
    kind: str
    base_url: str | None = None
    slots: int = 4


class VendorTransport(httpx.AsyncBaseTransport):
    """Answers the node API for each vendor account, by calling the vendor. upstream: how to reach the vendors."""

    def __init__(self, upstream: httpx.AsyncBaseTransport | None = None):
        from . import anthropic, deepseek, gemini, kimi
        self.adapters = {"anthropic": anthropic, "gemini": gemini, "deepseek": deepseek.adapter, "kimi": kimi.adapter}
        self.accounts: dict[str, Account] = {}
        self.client = httpx.AsyncClient(transport=upstream, timeout=UPSTREAM_TIMEOUT)
        self._models: dict[str, tuple[float, list | VendorError]] = {}

    def update(self, accounts: list[Account]):
        self.accounts = {a.name: a for a in accounts}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        account = self.accounts.get(request.url.host.removesuffix(HOST))
        if account is None:
            return VendorError(404, f"No vendor account called {request.url.host}").response()
        key = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        adapter = self.adapters[account.kind]
        path = request.url.path
        try:
            if path == "/node/status":
                return httpx.Response(200, json={"name": account.name, "vendor": account.kind, "loaded_models": [],
                                                 "backends": [{"name": account.kind, "available": True, "slots": account.slots}],
                                                 "slots": account.slots})
            if path == "/v1/models":
                return httpx.Response(200, json={"object": "list", "data": await self._list(account, key, adapter)})
            await request.aread()
            body = json.loads(request.content or b"{}")
            if not isinstance(body, dict):
                raise VendorError(400, "The request must be a JSON object")
            if path == "/v1/chat/completions":
                return await self._chat(account, key, adapter, body, request.headers.get(APP_HEADER, ""))
            if path == "/v1/embeddings":
                return httpx.Response(200, json=await adapter.embed(self.client, account, key, body))
            if path == "/v1/completions":
                raise VendorError(400, "Vendors take chat requests only: send /v1/chat/completions")
            raise VendorError(404, f"{path} isn't served for vendors")
        except VendorError as e:
            return e.response()
        except ValueError:
            return VendorError(400, "The request must be JSON").response()

    async def _list(self, account: Account, key: str, adapter) -> list[dict[str, Any]]:
        """The account's models, asked for once an hour (the hub checks its nodes every few seconds)."""
        cache_key = f"{account.name}:{account.kind}:{account.base_url}:{hash(key)}"
        at, found = self._models.get(cache_key, (0.0, []))
        fresh = time.monotonic() - at < (MODELS_RETRY if isinstance(found, VendorError) else MODELS_EVERY)
        if not (at and fresh):
            try:
                found = await adapter.models(self.client, account, key)
            except VendorError as e:
                found = e
            except httpx.HTTPError as e:
                found = VendorError(503, f"{account.kind} can't be reached: {e or type(e).__name__}", "server_error")
            self._models[cache_key] = (time.monotonic(), found)
        if isinstance(found, VendorError):
            raise found
        return found

    async def _chat(self, account: Account, key: str, adapter, body: dict[str, Any], app: str) -> httpx.Response:
        from .compatible import Profile
        extra = {"scope": app} if isinstance(adapter, Profile) else {}
        upstream = await adapter.open_chat(self.client, account, key, body, **extra)  # raises VendorError on refusals
        chunks = adapter.chunks(upstream, body)
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(chunks, upstream.aclose))
        try:
            reply = await put_together(chunks)
        finally:
            await upstream.aclose()
        return httpx.Response(200, json=reply)

    async def aclose(self):
        await self.client.aclose()


class Router(httpx.AsyncBaseTransport):
    """The hub's way out: vendor accounts to VendorTransport, everything else to the nodes."""

    def __init__(self, nodes: httpx.AsyncBaseTransport, vendors: VendorTransport):
        self.nodes, self.vendors = nodes, vendors

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host.endswith(HOST):
            return await self.vendors.handle_async_request(request)
        return await self.nodes.handle_async_request(request)

    async def aclose(self):
        await self.nodes.aclose()
        await self.vendors.aclose()


async def sse_events(response: httpx.Response) -> AsyncIterator[tuple[str | None, Any]]:
    """(event name, parsed data) of a server-sent event stream."""
    event = None
    async for line in response.aiter_lines():
        if not line:
            event = None
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data = line[5:].strip()
            try:
                yield event, json.loads(data)
            except ValueError:
                continue
