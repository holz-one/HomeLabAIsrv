"""
Gemini's generateContent API (v1beta, streamGenerateContent with alt=sse), and batchEmbedContents for embeddings.

From OpenAI's request:
  system and developer messages    systemInstruction
  user content parts               text, and images as data: URLs (inlineData)
  assistant tool_calls             functionCall parts; tool messages become functionResponse parts
  tools, tool_choice               functionDeclarations (parametersJsonSchema), toolConfig.functionCallingConfig
  response_format                  responseMimeType and responseJsonSchema
  reasoning_effort                 thinkingConfig.thinkingLevel
  max_tokens, stop, temperature, top_p   maxOutputTokens, stopSequences, temperature, topP

Thought signatures: Gemini signs the function calls it makes and wants the signature back with each call in later
turns. OpenAI's clients send a tool call's id back as they got it, so the signature travels in the id:
call_<random>.<signature, base64url>.
"""

import base64
import json
import secrets
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from . import Account, VendorError, chunk, data_url, max_tokens_of, parts_of, sse_events, text_of, usage_of, vendor_error

BASE_URL = "https://generativelanguage.googleapis.com"
LEVELS = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH"}
FINISH = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter", "RECITATION": "content_filter",
          "BLOCKLIST": "content_filter", "PROHIBITED_CONTENT": "content_filter", "SPII": "content_filter",
          "IMAGE_SAFETY": "content_filter", "LANGUAGE": "content_filter"}
EMBED_BATCH = 100  # texts per batchEmbedContents call


def _headers(key: str) -> dict[str, str]:
    return {"x-goog-api-key": key, "content-type": "application/json"}


def _base(account: Account) -> str:
    return (account.base_url or BASE_URL).rstrip("/") + "/v1beta"


async def models(client: httpx.AsyncClient, account: Account, key: str) -> list[dict[str, Any]]:
    out, token = [], None
    while True:
        params = {"pageSize": 1000, **({"pageToken": token} if token else {})}
        r = await client.get(f"{_base(account)}/models", headers=_headers(key), params=params)
        if r.status_code != 200:
            raise vendor_error(r.status_code, r.content, r.headers, "Gemini")
        page = r.json()
        for m in page.get("models") or []:
            methods = set(m.get("supportedGenerationMethods") or [])
            caps = (["completion", "tools", "vision"] if "generateContent" in methods else []) + \
                   (["embedding"] if methods & {"embedContent", "batchEmbedContents"} else [])
            if not caps:
                continue
            model_id = str(m.get("name") or "").removeprefix("models/")
            out.append({"id": model_id, "object": "model", "owned_by": account.name, "backend": "gemini", "status": "ready",
                        "created": 0, "aliases": [model_id], "size_mb": None, "context_length": m.get("inputTokenLimit"),
                        "display_name": m.get("displayName"), "capabilities": caps})
        token = page.get("nextPageToken")
        if not token:
            return out


# -- Thought signatures in tool call ids -----------------------------------------------
def call_id(signature: str | None) -> str:
    random = f"call_{secrets.token_hex(8)}"
    if not signature:
        return random
    return f"{random}.{base64.urlsafe_b64encode(signature.encode()).decode().rstrip('=')}"


def signature_of(tool_call_id: str | None) -> str | None:
    if not tool_call_id or "." not in tool_call_id:
        return None
    encoded = tool_call_id.split(".", 1)[1]
    try:
        return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode()
    except ValueError:
        return None


# -- The request -----------------------------------------------------------------------------
def _user_parts(content: Any) -> list[dict[str, Any]]:
    parts = []
    for p in parts_of(content):
        if p.get("type") in ("text", "input_text") and p.get("text"):
            parts.append({"text": p["text"]})
        elif p.get("type") == "image_url":
            url = (p.get("image_url") or {}).get("url") if isinstance(p.get("image_url"), dict) else p.get("image_url")
            inline = data_url(url or "")
            if not inline:
                raise VendorError(400, "Gemini takes images as data: URLs (base64)")
            parts.append({"inlineData": {"mimeType": inline[0], "data": inline[1]}})
    return parts


def request_of(body: dict[str, Any]) -> dict[str, Any]:
    """OpenAI's chat request as Gemini's."""
    system, contents, names = [], [], {}

    def add(role: str, parts: list[dict[str, Any]]):
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("system", "developer"):
            if text := text_of(m.get("content")):
                system.append({"text": text})
        elif role == "user":
            add("user", _user_parts(m.get("content")))
        elif role == "assistant":
            parts = [{"text": t} for t in [text_of(m.get("content"))] if t]
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else fn.get("arguments")
                except ValueError:
                    raise VendorError(400, "A tool call's arguments must be JSON") from None
                names[call.get("id")] = fn.get("name")
                part: dict[str, Any] = {"functionCall": {"name": fn.get("name"), "args": args or {}}}
                if signature := signature_of(call.get("id")):
                    part["thoughtSignature"] = signature
                parts.append(part)
            add("model", parts)
        elif role == "tool":
            text = text_of(m.get("content"))
            try:
                result = json.loads(text)
            except ValueError:
                result = text
            add("user", [{"functionResponse": {"name": names.get(m.get("tool_call_id")) or m.get("name") or "tool",
                                               "response": result if isinstance(result, dict) else {"result": result}}}])
    if not contents:
        raise VendorError(400, "A chat request needs at least one user message")

    out: dict[str, Any] = {"contents": contents}
    if system:
        out["systemInstruction"] = {"parts": system}
    declarations = [{"name": t["function"]["name"], "description": t["function"].get("description") or "",
                     **({"parametersJsonSchema": t["function"]["parameters"]} if t["function"].get("parameters") else {})}
                    for t in body.get("tools") or [] if isinstance(t, dict) and t.get("function")]
    if declarations:
        out["tools"] = [{"functionDeclarations": declarations}]
    choice = body.get("tool_choice")
    if choice in ("none", "auto", "required"):
        out["toolConfig"] = {"functionCallingConfig": {"mode": {"none": "NONE", "auto": "AUTO", "required": "ANY"}[choice]}}
    elif isinstance(choice, dict) and (choice.get("function") or {}).get("name"):
        out["toolConfig"] = {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [choice["function"]["name"]]}}
    config: dict[str, Any] = {}
    if body.get("max_completion_tokens") or body.get("max_tokens"):
        config["maxOutputTokens"] = max_tokens_of(body, 0)
    for theirs, ours in (("temperature", "temperature"), ("top_p", "topP")):
        if isinstance(body.get(theirs), int | float):
            config[ours] = body[theirs]
    stop = body.get("stop")
    if stop:
        config["stopSequences"] = ([stop] if isinstance(stop, str) else list(stop))[:5]
    fmt = body.get("response_format") or {}
    if fmt.get("type") in ("json_object", "json_schema"):
        config["responseMimeType"] = "application/json"
        if (fmt.get("json_schema") or {}).get("schema"):
            config["responseJsonSchema"] = fmt["json_schema"]["schema"]
    if level := LEVELS.get(str(body.get("reasoning_effort") or "").lower()):
        config["thinkingConfig"] = {"thinkingLevel": level}
    if config:
        out["generationConfig"] = config
    return out


async def open_chat(client: httpx.AsyncClient, account: Account, key: str, body: dict[str, Any]) -> httpx.Response:
    url = f"{_base(account)}/models/{body.get('model')}:streamGenerateContent"
    request = client.build_request("POST", url, params={"alt": "sse"}, headers=_headers(key), json=request_of(body))
    response = await client.send(request, stream=True)
    if response.status_code != 200:
        content = await response.aread()
        await response.aclose()
        raise vendor_error(response.status_code, content, response.headers, "Gemini")
    return response


# -- The reply ------------------------------------------------------------------------------
async def chunks(response: httpx.Response, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
    """Gemini's stream as OpenAI's chunks; the last carries the usage."""
    reply_id, created, model = f"chatcmpl-{secrets.token_hex(12)}", int(time.time()), body.get("model")
    meta: dict[str, Any] = {}
    finish, calls, started = None, 0, False
    async for _, data in sse_events(response):
        if not isinstance(data, dict):
            continue
        if "error" in data:
            error = data["error"] if isinstance(data["error"], dict) else {"message": data["error"]}
            raise VendorError(502, f"Gemini: {error.get('message')}", str(error.get("status") or "api_error"))
        if not started:
            reply_id = data.get("responseId") or reply_id
            started = True
            yield chunk(reply_id, model, created, {"role": "assistant", "content": ""})
        meta = data.get("usageMetadata") or meta
        if (data.get("promptFeedback") or {}).get("blockReason"):
            finish = "content_filter"
        for candidate in (data.get("candidates") or [])[:1]:
            for part in (candidate.get("content") or {}).get("parts") or []:
                if "functionCall" in part:
                    fn = part["functionCall"]
                    yield chunk(reply_id, model, created, {"tool_calls": [{
                        "index": calls, "id": call_id(part.get("thoughtSignature")), "type": "function",
                        "function": {"name": fn.get("name"), "arguments": json.dumps(fn.get("args") or {})}}]})
                    calls += 1
                elif part.get("text"):
                    yield chunk(reply_id, model, created, {"reasoning_content" if part.get("thought") else "content": part["text"]})
            if candidate.get("finishReason"):
                finish = FINISH.get(candidate["finishReason"], "stop" if candidate["finishReason"] == "STOP" else "content_filter")
    if not started:
        raise VendorError(502, "Gemini's reply ended before it began", "api_error")
    if calls and finish in (None, "stop"):
        finish = "tool_calls"
    thoughts = meta.get("thoughtsTokenCount") or 0
    yield chunk(reply_id, model, created, {}, finish or "stop")
    yield chunk(reply_id, model, created, usage=usage_of(
        (meta.get("promptTokenCount") or 0) + (meta.get("toolUsePromptTokenCount") or 0),
        (meta.get("candidatesTokenCount") or 0) + thoughts, meta.get("cachedContentTokenCount") or 0, reasoning=thoughts))


# -- Embeddings ----------------------------------------------------------------------------
async def embed(client: httpx.AsyncClient, account: Account, key: str, body: dict[str, Any]) -> dict[str, Any]:
    texts = body.get("input")
    texts = [texts] if isinstance(texts, str) else texts
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise VendorError(400, "'input' must be a text or a list of texts")
    model = body.get("model")
    config = {"outputDimensionality": body["dimensions"]} if isinstance(body.get("dimensions"), int) else {}
    vectors, tokens = [], 0
    for start in range(0, len(texts), EMBED_BATCH):
        requests = [{"model": f"models/{model}", "content": {"parts": [{"text": t}]},
                     **({"embedContentConfig": config} if config else {})} for t in texts[start:start + EMBED_BATCH]]
        r = await client.post(f"{_base(account)}/models/{model}:batchEmbedContents", headers=_headers(key),
                              json={"requests": requests})
        if r.status_code != 200:
            raise vendor_error(r.status_code, r.content, r.headers, "Gemini")
        reply = r.json()
        vectors.extend(e.get("values") or [] for e in reply.get("embeddings") or [])
        tokens += (reply.get("usageMetadata") or {}).get("promptTokenCount") or 0
    if len(vectors) != len(texts):
        raise VendorError(502, f"Gemini gave {len(vectors)} vectors for {len(texts)} texts", "api_error")
    return {"object": "list", "model": model, "data": [{"object": "embedding", "index": i, "embedding": v}
                                                     for i, v in enumerate(vectors)],
            "usage": usage_of(tokens, 0)}
