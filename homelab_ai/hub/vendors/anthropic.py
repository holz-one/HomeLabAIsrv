"""
Anthropic's Messages API (POST /v1/messages, API version 2026-10-21), from OpenAI's chat requests.

From OpenAI's request:
  system and developer messages    the system prompt
  user content parts               text, and images (data: URLs, or https URLs)
  assistant tool_calls             tool_use blocks; tool messages become tool_result blocks (one user turn per round)
  tools, tool_choice               tools (with strict), tool_choice (required -> any, a named function -> tool)
  response_format json_schema      output_config.format
  reasoning_effort                 output_config.effort (minimal -> low)
  max_tokens                       max_tokens; when not given, the model's own limit, at most DEFAULT_MAX
  stop                             stop_sequences
  temperature, top_p, top_k        left out: API version 2026-10-21 refuses them on every model

Thinking blocks can't make the trip through OpenAI's format (their signatures would be lost), so earlier turns are
sent without any; that is allowed, where sending only some of them isn't. The reply's thinking, when the model shows
it, comes back as reasoning_content.

Prompt caching: the request asks for automatic caching (top-level cache_control), so a conversation's earlier turns
are read from the cache on its next turn. Prompts shorter than the model's minimum aren't cached and cost nothing extra.
"""

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from . import Account, VendorError, chunk, data_url, max_tokens_of, parts_of, sse_events, text_of, usage_of, vendor_error

BASE_URL = "https://api.anthropic.com"
VERSION = "2026-10-21"
DEFAULT_MAX = 32000
EFFORTS = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}
FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls",
          "refusal": "content_filter", "schema_enforcement_failed": "content_filter", "pause_turn": "stop",
          "model_context_window_exceeded": "length"}

_limits: dict[str, int] = {}  # model -> its max output tokens, from the models list


def _headers(key: str) -> dict[str, str]:
    return {"x-api-key": key, "anthropic-version": VERSION, "content-type": "application/json"}


async def models(client: httpx.AsyncClient, account: Account, key: str) -> list[dict[str, Any]]:
    base = (account.base_url or BASE_URL).rstrip("/")
    out, after = [], None
    while True:
        params = {"limit": 1000, **({"after_id": after} if after else {})}
        r = await client.get(f"{base}/v1/models", headers=_headers(key), params=params)
        if r.status_code != 200:
            raise vendor_error(r.status_code, r.content, r.headers, "Anthropic")
        page = r.json()
        for m in page.get("data") or []:
            caps = m.get("capabilities") or {}
            vision = (caps.get("image_input") or {}).get("supported", True)
            if m.get("max_tokens"):
                _limits[m["id"]] = int(m["max_tokens"])
            out.append({"id": m["id"], "object": "model", "owned_by": account.name, "backend": "anthropic",
                        "status": "ready", "created": 0, "aliases": [m["id"]], "size_mb": None,
                        "context_length": m.get("max_input_tokens"), "display_name": m.get("display_name"),
                        "capabilities": ["completion", "tools"] + ["vision"] * bool(vision)})
        if not page.get("has_more") or not page.get("last_id"):
            return out
        after = page["last_id"]


# -- The request -------------------------------------------------------------------
def _image(part: dict[str, Any]) -> dict[str, Any]:
    url = (part.get("image_url") or {}).get("url") if isinstance(part.get("image_url"), dict) else part.get("image_url")
    if not isinstance(url, str):
        raise VendorError(400, "An image_url part needs a url")
    inline = data_url(url)
    if inline:
        return {"type": "image", "source": {"type": "base64", "media_type": inline[0], "data": inline[1]}}
    return {"type": "image", "source": {"type": "url", "url": url}}


def _user_blocks(content: Any) -> list[dict[str, Any]]:
    blocks = []
    for p in parts_of(content):
        if p.get("type") in ("text", "input_text") and p.get("text"):
            blocks.append({"type": "text", "text": p["text"]})
        elif p.get("type") == "image_url":
            blocks.append(_image(p))
    return blocks


def _arguments(text: Any) -> dict[str, Any]:
    if isinstance(text, dict):
        return text
    try:
        value = json.loads(text or "{}")
    except ValueError:
        raise VendorError(400, "A tool call's arguments must be JSON") from None
    return value if isinstance(value, dict) else {"value": value}


def request_of(body: dict[str, Any]) -> dict[str, Any]:
    """OpenAI's chat request as Anthropic's (without model and stream)."""
    system, messages = [], []

    def add(role: str, blocks: list[dict[str, Any]]):
        if not blocks:
            return
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)  # tool results of one round go back in one user turn
        else:
            messages.append({"role": role, "content": blocks})

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("system", "developer"):
            if text := text_of(m.get("content")):
                system.append(text)
        elif role == "user":
            add("user", _user_blocks(m.get("content")))
        elif role == "assistant":
            blocks = [{"type": "text", "text": t} for t in [text_of(m.get("content"))] if t]
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                blocks.append({"type": "tool_use", "id": call.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                               "name": fn.get("name"), "input": _arguments(fn.get("arguments"))})
            add("assistant", blocks)
        elif role == "tool":
            add("user", [{"type": "tool_result", "tool_use_id": m.get("tool_call_id"),
                          "content": text_of(m.get("content")) or json.dumps(m.get("content"))}])
    if not messages:
        raise VendorError(400, "A chat request needs at least one user message")

    out: dict[str, Any] = {"messages": messages, "cache_control": {"type": "ephemeral"}}
    if system:
        out["system"] = "\n\n".join(system)
    stop = body.get("stop")
    if stop:
        out["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    tools = []
    for t in body.get("tools") or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not fn:
            continue
        tool = {"name": fn["name"], "description": fn.get("description") or "",
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}}}
        if fn.get("strict"):
            tool["strict"] = True
        tools.append(tool)
    if tools:
        out["tools"] = tools
    choice = body.get("tool_choice")
    if choice == "none":
        out["tool_choice"] = {"type": "none"}
    elif choice == "required":
        out["tool_choice"] = {"type": "any"}
    elif isinstance(choice, dict) and (choice.get("function") or {}).get("name"):
        out["tool_choice"] = {"type": "tool", "name": choice["function"]["name"]}
    if body.get("parallel_tool_calls") is False and tools:
        out["tool_choice"] = {**out.get("tool_choice", {"type": "auto"}), "disable_parallel_tool_use": True}
    config = {}
    if (effort := EFFORTS.get(str(body.get("reasoning_effort") or "").lower())) is not None:
        config["effort"] = effort
    fmt = body.get("response_format") or {}
    if fmt.get("type") == "json_schema" and (fmt.get("json_schema") or {}).get("schema"):
        config["format"] = {"type": "json_schema", "schema": fmt["json_schema"]["schema"]}
    if config:
        out["output_config"] = config
    # body["user"] is left out: apps put names or e-mail addresses there, which vendors needn't see
    return out


async def open_chat(client: httpx.AsyncClient, account: Account, key: str, body: dict[str, Any]) -> httpx.Response:
    model = body.get("model")
    payload = {"model": model, "max_tokens": max_tokens_of(body, min(DEFAULT_MAX, _limits.get(model, DEFAULT_MAX))),
               "stream": True, **request_of(body)}
    base = (account.base_url or BASE_URL).rstrip("/")
    request = client.build_request("POST", f"{base}/v1/messages", headers=_headers(key), json=payload)
    response = await client.send(request, stream=True)
    if response.status_code != 200:
        content = await response.aread()
        await response.aclose()
        raise vendor_error(response.status_code, content, response.headers, "Anthropic")
    return response


# -- The reply -----------------------------------------------------------------------
async def chunks(response: httpx.Response, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
    """Anthropic's stream as OpenAI's chunks; the last carries the usage."""
    reply_id, created, model = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()), body.get("model")
    tools: dict[int, int] = {}  # Anthropic's block index -> OpenAI's tool call index
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    write_1h = 0
    stop = None
    started = False
    async for event, data in sse_events(response):
        kind = data.get("type") if isinstance(data, dict) else None
        if kind == "message_start":
            message = data.get("message") or {}
            reply_id = message.get("id") or reply_id
            usage.update({k: v for k, v in (message.get("usage") or {}).items() if isinstance(v, int)})
            write_1h = ((message.get("usage") or {}).get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0
            started = True
            yield chunk(reply_id, model, created, {"role": "assistant", "content": ""})
        elif kind == "content_block_start":
            block = data.get("content_block") or {}
            if block.get("type") == "tool_use":
                tools[data["index"]] = len(tools)
                yield chunk(reply_id, model, created, {"tool_calls": [{
                    "index": tools[data["index"]], "id": block.get("id"), "type": "function",
                    "function": {"name": block.get("name"), "arguments": ""}}]})
        elif kind == "content_block_delta":
            delta = data.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                yield chunk(reply_id, model, created, {"content": delta["text"]})
            elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                yield chunk(reply_id, model, created, {"reasoning_content": delta["thinking"]})
            elif delta.get("type") == "input_json_delta" and data.get("index") in tools and delta.get("partial_json"):
                yield chunk(reply_id, model, created, {"tool_calls": [{
                    "index": tools[data["index"]], "function": {"arguments": delta["partial_json"]}}]})
        elif kind == "message_delta":
            stop = (data.get("delta") or {}).get("stop_reason") or stop
            usage.update({k: v for k, v in (data.get("usage") or {}).items() if isinstance(v, int)})  # cumulative
            write_1h = ((data.get("usage") or {}).get("cache_creation") or {}).get("ephemeral_1h_input_tokens", write_1h) or 0
        elif kind == "error" or event == "error":
            error = data.get("error") or {}
            raise VendorError(503 if error.get("type") == "overloaded_error" else 502,
                              f"Anthropic: {error.get('message') or error}", error.get("type") or "api_error")
        elif kind == "message_stop":
            break
    if not started:
        raise VendorError(502, "Anthropic's reply ended before it began", "api_error")
    read, written = usage["cache_read_input_tokens"], usage["cache_creation_input_tokens"]
    yield chunk(reply_id, model, created, {}, FINISH.get(stop, "stop"))
    yield chunk(reply_id, model, created, usage=usage_of(
        usage["input_tokens"] + read + written, usage["output_tokens"], read, written - write_1h, write_1h))


async def embed(client, account, key, body):
    raise VendorError(400, "Anthropic has no embedding models: use a local model, or Gemini's")
