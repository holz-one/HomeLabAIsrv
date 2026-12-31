"""
Vendors whose API is already OpenAI's (DeepSeek, Kimi): the request goes on nearly as it came, with each vendor's
differences fixed (a Profile), and the reply's stream is passed back chunk by chunk.

Both want an earlier reply's reasoning_content back in later turns: DeepSeek refuses a request with tools (400) when
it is missing, and Kimi's K3 models are told to get the whole message back. Many apps drop it, so the hub keeps each
reply's reasoning for an hour, per app key, and puts it back into an assistant turn that comes without it: found by
the turn's tool call ids, or else by its text.
"""

import collections
import hashlib
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from . import Account, VendorError, data_url, parts_of, sse_events, text_of, usage_of, vendor_error

KEEP_REASONING = 3600   # seconds
KEEP_AT_MOST = 20_000   # replies


class Reasonings:
    """What each reply reasoned, kept for a while so it can go back in the conversation's next turn."""

    def __init__(self, keep=KEEP_REASONING, at_most=KEEP_AT_MOST):
        self.keep, self.at_most = keep, at_most
        self._kept: collections.OrderedDict[str, tuple[float, str]] = collections.OrderedDict()

    @staticmethod
    def key(scope: str, message: dict[str, Any]) -> str | None:
        ids = [t.get("id") for t in message.get("tool_calls") or [] if isinstance(t, dict) and t.get("id")]
        text = text_of(message.get("content"))
        if not ids and not text:
            return None
        what = "ids:" + ",".join(ids) if ids else "text:" + text
        return hashlib.sha256(f"{scope}\n{what}".encode()).hexdigest()

    def put(self, scope: str, message: dict[str, Any], reasoning: str):
        key = self.key(scope, message)
        if key and reasoning:
            self._kept[key] = (time.monotonic(), reasoning)
            self._kept.move_to_end(key)
            while len(self._kept) > self.at_most:
                self._kept.popitem(last=False)

    def get(self, scope: str, message: dict[str, Any]) -> str | None:
        key = self.key(scope, message)
        found = self._kept.get(key) if key else None
        if found is None:
            return None
        if time.monotonic() - found[0] > self.keep:
            del self._kept[key]
            return None
        return found[1]


@dataclass
class Profile:
    name: str                 # for messages: DeepSeek, Kimi
    kind: str
    base_url: str             # with the API's version, if its paths have one
    vision: Callable[[dict[str, Any]], bool]
    context: Callable[[dict[str, Any]], int | None]
    fix: Callable[[dict[str, Any]], None]                 # changes the outgoing request in place
    balance_path: str
    balance: Callable[[dict[str, Any]], str]
    cache_writes: Callable[[dict[str, Any], httpx.Headers], tuple[int, int]] = lambda usage, headers: (0, 0)
    reasonings: Reasonings = field(default_factory=Reasonings)

    def _base(self, account: Account) -> str:
        return (account.base_url or self.base_url).rstrip("/")

    @staticmethod
    def _headers(key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}", "content-type": "application/json"}

    # -- The node API ---------------------------------------------------------------
    async def models(self, client: httpx.AsyncClient, account: Account, key: str) -> list[dict[str, Any]]:
        r = await client.get(f"{self._base(account)}/models", headers=self._headers(key))
        if r.status_code != 200:
            raise vendor_error(r.status_code, r.content, r.headers, self.name)
        out = []
        for m in r.json().get("data") or []:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            out.append({"id": m["id"], "object": "model", "owned_by": account.name, "backend": self.kind,
                        "status": "ready", "created": 0, "aliases": [m["id"]], "size_mb": None,
                        "context_length": self.context(m), "display_name": m.get("name"),
                        "capabilities": ["completion", "tools"] + ["vision"] * bool(self.vision(m))})
        return out

    async def balance_of(self, client: httpx.AsyncClient, account: Account, key: str) -> str:
        r = await client.get(f"{self._base(account)}{self.balance_path}", headers=self._headers(key))
        if r.status_code != 200:
            raise vendor_error(r.status_code, r.content, r.headers, self.name)
        return self.balance(r.json())

    def request_of(self, body: dict[str, Any], scope: str) -> dict[str, Any]:
        out = {k: v for k, v in body.items() if k not in ("user", "stream_options")}
        out["stream"] = True
        out["stream_options"] = {"include_usage": True}
        messages = []
        for m in body.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "assistant" and not m.get("reasoning_content"):
                kept = self.reasonings.get(scope, m)
                if kept:
                    m = {**m, "reasoning_content": kept}
            messages.append(m)
        out["messages"] = messages
        self.fix(out)
        return out

    async def open_chat(self, client: httpx.AsyncClient, account: Account, key: str, body: dict[str, Any],
                        scope: str = "") -> httpx.Response:
        payload = self.request_of(body, f"{account.name}:{scope}")
        request = client.build_request("POST", f"{self._base(account)}/chat/completions", headers=self._headers(key),
                                       json=payload)
        response = await client.send(request, stream=True)
        if response.status_code != 200:
            content = await response.aread()
            await response.aclose()
            raise vendor_error(response.status_code, content, response.headers, self.name)
        response.extensions["hub_scope"] = f"{account.name}:{scope}"
        return response

    async def chunks(self, response: httpx.Response, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """The vendor's chunks, with the usage in the hub's form, and the reply's reasoning kept."""
        content, reasoning, calls = [], [], {}
        async for _, data in sse_events(response):
            if not isinstance(data, dict):
                continue
            if "error" in data:
                error = data["error"] if isinstance(data["error"], dict) else {"message": str(data["error"])}
                raise VendorError(502, f"{self.name}: {error.get('message')}", str(error.get("type") or "api_error"))
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
                for t in delta.get("tool_calls") or []:
                    if t.get("id"):
                        calls[t.get("index", 0)] = t["id"]
            if data.get("usage"):
                data = {**data, "usage": self._usage(data["usage"], response.headers)}
            yield data
        message = {"content": "".join(content), "tool_calls": [{"id": calls[i]} for i in sorted(calls)]}
        self.reasonings.put(response.extensions.get("hub_scope", ""), message, "".join(reasoning))

    def _usage(self, usage: dict[str, Any], headers: httpx.Headers) -> dict[str, Any]:
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or usage.get("cached_tokens") or 0
        write_5m, write_1h = self.cache_writes(usage, headers)
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        return usage_of(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), int(cached),
                        write_5m, write_1h, int(reasoning))

    async def embed(self, client, account, key, body):
        raise VendorError(400, f"{self.name} has no embedding models")


# -- Shared fixes -----------------------------------------------------------------------
def inline_images_only(out: dict[str, Any], vendor: str):
    for m in out.get("messages") or []:
        for p in parts_of(m.get("content")) if isinstance(m, dict) and isinstance(m.get("content"), list) else []:
            if p.get("type") == "image_url":
                url = p["image_url"].get("url") if isinstance(p.get("image_url"), dict) else p.get("image_url")
                if not (isinstance(url, str) and data_url(url)):
                    raise VendorError(400, f"{vendor} takes images only as data: URLs (base64), not as links")

