"""
Sends an app's request to a node, and records it.

  1. The model: which nodes have it, and whether the app's key may use it.
  2. The key's limits: requests per minute and at once.
  3. The queue: waits for a free place on a node that is up (queue.py).
  4. The node: a node that can't be reached, or answers 429 or 503, is passed over for another that has the model,
     up to three tries.
  5. The reply: passed on as it comes; a streamed one a piece at a time. The usage (tokens, times, where it ran) goes to
     the requests table; with keep_bodies = full, the prompt and the reply as well.

The API of the app (OpenAI's or Ollama's) is turned into this module's form by its caller: a JSON body in OpenAI's form
in, and a JSON reply or a stream of OpenAI's chunks (as dicts) out.
"""

import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx

from .auth import AppKey, AppKeys
from .queue import NoTarget, Queue, QueueTimeout
from .registry import LOCAL, Registry, Target
from .usage import UsageWriter

logger = logging.getLogger("homelab_ai.hub")

PATHS = {"chat": "/v1/chat/completions", "completion": "/v1/completions", "embedding": "/v1/embeddings"}
VENDORS = {"claude", "anthropic", "gemini", "google", "openai"}  # phase 5
TRIES = 3
NODE_TIMEOUT = httpx.Timeout(connect=5, read=600, write=60, pool=5)  # read: a slow board may take minutes for a long reply


class HubError(Exception):
    def __init__(self, status: int, message: str, kind: str, code: str | None = None, headers: dict | None = None):
        super().__init__(message)
        self.status, self.kind, self.code, self.headers = status, kind, code, headers or {}

    def body(self) -> dict[str, Any]:
        return {"error": {"message": str(self), "type": self.kind, "code": self.code}}


@dataclass
class Answer:
    status: int
    body: Any = None                                   # the node's JSON reply, or its bytes if it wasn't JSON
    stream: AsyncIterator[dict[str, Any]] | None = None  # OpenAI's chunks, as dicts
    node: str | None = None


@dataclass
class Call:
    """One request on its way through the hub, and what is recorded about it."""
    app: AppKey
    endpoint: str
    api: str
    body: dict[str, Any]
    client_ip: str | None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    t0: float = field(default_factory=time.perf_counter)
    row: dict[str, Any] = field(default_factory=dict)
    counted: bool = False

    def ms(self) -> int:
        return round((time.perf_counter() - self.t0) * 1000)

    def take_usage(self, usage: Any):
        if not isinstance(usage, dict):
            return
        self.row["prompt_tokens"] = usage.get("prompt_tokens")
        self.row["completion_tokens"] = usage.get("completion_tokens")
        self.row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        self.row["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")


def _error_text(body: Any) -> str | None:
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return str(body["error"].get("message"))
    if isinstance(body, dict) and body.get("error"):
        return str(body["error"])
    return None


class Forwarder:
    def __init__(self, client: httpx.AsyncClient, registry: Registry, queue: Queue, keys: AppKeys, usage: UsageWriter,
                 queue_timeout=lambda: 120):
        self.client, self.registry, self.queue, self.keys, self.usage = client, registry, queue, keys, usage
        self.queue_timeout = queue_timeout

    # -- Bookkeeping -------------------------------------------------------------
    def _finish(self, call: Call, status: int, error: str | None = None, reply: Any = None):
        if call.counted:
            self.keys.running[call.app.id] -= 1
            call.counted = False
        row = call.row
        row.update(started_at=call.started_at, app_key_id=call.app.id, app_name=call.app.name, endpoint=call.endpoint,
                   api=call.api, stream=bool(row.get("stream")), status=status, error=error, total_ms=call.ms(),
                   client_ip=call.client_ip or None)
        if call.app.keep_bodies == "full":
            row["bodies"] = {"request": call.body, "reply": reply}
        self.usage.record(row)

    # -- The request ---------------------------------------------------------------
    async def open(self, app: AppKey, endpoint: str, body: dict[str, Any], client_ip: str | None, api: str = "openai") -> Answer:
        """Sends the request on. Raises HubError for what the hub itself refuses, after recording it."""
        call = Call(app, endpoint, api, body, client_ip)
        try:
            return await self._open(call)
        except HubError as e:
            self._finish(call, e.status, str(e))
            raise
        except BaseException:  # the app left while its request waited (CancelledError), or something broke
            self._finish(call, 499, "the app left")
            raise

    async def _open(self, call: Call) -> Answer:
        requested = call.body.get("model")
        if not isinstance(requested, str) or not requested.strip():
            raise HubError(400, "'model' is required", "invalid_request_error")
        call.row["model_requested"] = requested
        prefix = requested.split("/", 1)[0].lower()
        if "/" in requested and prefix in VENDORS:
            raise HubError(404, f"Vendors' models such as {requested} aren't served yet: the hub runs only the lab's own models",
                           "invalid_request_error", "model_not_found")
        if not self.registry.known(requested):
            raise HubError(404, f"No node has a model called {requested}. GET /v1/models lists them", "invalid_request_error",
                           "model_not_found")
        public = self.registry.public_of(requested)
        call.row["model"] = model = f"{LOCAL}/{public}"
        if not call.app.allows(requested, model, public):
            raise HubError(403, f"This key may not use {model}", "permission_error", "model_not_allowed")
        why = self.keys.over_limit(call.app)
        if why:
            raise HubError(429, why, "rate_limit_error", "rate_limit_exceeded", {"Retry-After": "5"})
        self.keys.running[call.app.id] += 1
        call.counted = True

        stream = bool(call.body.get("stream")) and call.endpoint != "embedding"
        call.row["stream"] = stream
        embedding = call.endpoint == "embedding"
        avoid: set[str] = set()
        queue_ms = 0
        for attempt in range(1, TRIES + 1):
            call.row["attempts"] = attempt
            waited = time.perf_counter()
            try:
                target = await self.queue.acquire(lambda: self.registry.targets(requested, embedding), call.app.priority,
                                                  self.queue_timeout(), frozenset(avoid))
            except NoTarget:
                raise HubError(503, f"No node that has {model} is up now", "server_error", "no_node") from None
            except QueueTimeout as e:
                raise HubError(429, f"Every node that has {model} is busy: {e}", "rate_limit_error", "queue_full",
                               {"Retry-After": "10"}) from None
            finally:
                queue_ms += round((time.perf_counter() - waited) * 1000)
                call.row["queue_ms"] = queue_ms
            call.row.update(target_kind="node", target=target.node, target_model=target.node_model)
            node = self.registry.nodes.get(target.node)
            payload = {**call.body, "model": target.node_model}
            if stream:  # the hub needs the usage at the end; the app gets it only if it asked
                payload["stream_options"] = {**(call.body.get("stream_options") or {}), "include_usage": True}
            def others(tried=frozenset(avoid | {target.node})):
                return [t for t in self.registry.targets(requested, embedding) if t.node not in tried]
            try:
                if node is None:
                    raise httpx.ConnectError("the node was removed")
                request = self.client.build_request("POST", node.url + PATHS[call.endpoint], json=payload,
                                                    headers=node.headers(), timeout=NODE_TIMEOUT)
                response = await self.client.send(request, stream=True)
            except httpx.HTTPError as e:
                self.queue.release(target)
                self.registry.mark_down(target.node, str(e) or type(e).__name__)
                avoid.add(target.node)
                if attempt < TRIES and others():
                    continue
                raise HubError(503, f"Node {target.node} didn't answer: {e or type(e).__name__}", "server_error",
                               "node_unreachable") from None
            except BaseException:
                self.queue.release(target)
                raise
            if response.status_code in (429, 503) and attempt < TRIES and others():
                logger.info(f"Node {target.node} answered {response.status_code} for {model}; trying another")
                await response.aclose()
                self.queue.release(target)
                avoid.add(target.node)
                continue
            break

        if response.status_code == 200 and stream:
            wants_usage = bool((call.body.get("stream_options") or {}).get("include_usage"))
            return Answer(200, stream=self._relay(call, response, target, wants_usage), node=target.node)
        try:
            content = await response.aread()
        finally:
            await response.aclose()
            self.queue.release(target)
        try:
            reply = json.loads(content)
        except ValueError:
            reply = content
        if response.status_code == 200 and isinstance(reply, dict):
            call.take_usage(reply.get("usage"))
            choices = reply.get("choices") or []
            call.row["finish_reason"] = choices[0].get("finish_reason") if choices and isinstance(choices[0], dict) else None
            reply["model"] = model
        call.row["first_token_ms"] = None
        kept = reply if call.endpoint != "embedding" else {"vectors": len((reply or {}).get("data") or [])} if isinstance(reply, dict) else None
        self._finish(call, response.status_code, _error_text(reply) if response.status_code != 200 else None, kept)
        return Answer(response.status_code, reply, node=target.node)

    def _relay(self, call: Call, response: httpx.Response, target: Target, wants_usage: bool) -> "Relay":
        return Relay(self, call, response, target, wants_usage)


class Relay:
    """
    A streamed reply on its way from a node to the app: OpenAI's chunks, as dicts. close() ends it, frees the node's
    place and records it, once; it runs when the reply ends, when the app leaves, and also when the reply was never
    read at all (the app left before it began).
    """

    def __init__(self, forwarder: Forwarder, call: Call, response: httpx.Response, target: Target, wants_usage: bool):
        self.forwarder, self.call, self.response, self.target, self.wants_usage = forwarder, call, response, target, wants_usage
        self.status, self.error, self.finished, self.closed = 200, None, False, False
        self.text: list[str] = []

    def __aiter__(self):
        return self._chunks()

    async def _chunks(self) -> AsyncIterator[dict[str, Any]]:
        call = self.call
        try:
            async for line in self.response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error"):
                    self.status, self.error = 502, _error_text(chunk)
                    yield chunk
                    continue
                for choice in chunk.get("choices") or []:
                    piece = choice.get("delta") or {}
                    said = choice.get("text") or piece.get("content") or piece.get("reasoning_content") or piece.get("tool_calls")
                    if said and call.row.get("first_token_ms") is None:
                        call.row["first_token_ms"] = call.ms()
                    words = choice.get("text") or piece.get("content")
                    if isinstance(words, str):
                        self.text.append(words)
                    if choice.get("finish_reason"):
                        call.row["finish_reason"] = choice["finish_reason"]
                if chunk.get("usage"):
                    call.take_usage(chunk["usage"])
                    if not chunk.get("choices") and not self.wants_usage:
                        continue
                chunk["model"] = call.row["model"]
                yield chunk
            self.finished = True
        except httpx.HTTPError as e:
            self.finished = True
            self.status, self.error = 502, f"Node {self.target.node} stopped in the middle: {e or type(e).__name__}"
            yield {"error": {"message": self.error, "type": "server_error", "code": None}}
        finally:
            await self.close()

    def _settle(self):
        if self.closed:
            return False
        self.closed = True
        self.forwarder.queue.release(self.target)
        if not self.finished:
            self.status, self.error = 499, "the app left before the reply was done"
        self.forwarder._finish(self.call, self.status, self.error, {"content": "".join(self.text)})
        return True

    async def close(self):
        if self._settle():
            await self.response.aclose()  # also tells the node to stop, if the app left

    def __del__(self):  # a reply nobody read nor closed: free the node's place at least
        with contextlib.suppress(Exception):
            self._settle()
