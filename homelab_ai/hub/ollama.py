"""
Ollama's own API on the hub (/api/chat, /api/generate, /api/embed, /api/tags, ...), for apps written for Ollama.
Each request is turned into OpenAI's form and goes the same way as /v1: the same keys, queue and usage records.
Ollama's clients send the app key as Ollama's do for a remote server: Authorization: Bearer <key>.
"""

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from .forward import Answer, Forwarder, HubError
from .registry import LOCAL, Registry

VERSION = "0.12.0"  # Ollama's clients check it to see what is supported


class BadRequest(Exception):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _ollama_name(entry: dict[str, Any]) -> str:
    name = entry["id"].removeprefix(f"{LOCAL}/")
    return name if ":" in name else f"{name}:latest"


def _entry(m: dict[str, Any]) -> dict[str, Any]:
    name = _ollama_name(m)
    family = name.split(":")[0].split("-")[0]
    return {"name": name, "model": name, "size": int((m.get("size_mb") or 0) * 1024 * 1024),
            "digest": hashlib.sha256(name.encode()).hexdigest(),
            "modified_at": datetime.fromtimestamp(m.get("created") or 0, UTC).isoformat(),
            "details": {"parent_model": "", "format": "", "family": family, "families": [family], "parameter_size": "",
                        "quantization_level": ""}}


def _openai_request(body: dict[str, Any]) -> dict[str, Any]:
    """The settings that /api/chat and /api/generate share, in OpenAI's form."""
    options = body.get("options") or {}
    if not isinstance(options, dict):
        raise BadRequest("'options' must be an object")
    out = {k: options[k] for k in ("temperature", "top_p", "top_k", "repeat_penalty", "presence_penalty", "frequency_penalty", "stop")
           if options.get(k) is not None}
    if out.get("top_k") == 0:  # Ollama: no limit
        out["top_k"] = 1000
    limit = options.get("num_predict")
    if limit is not None:  # negative means "until the context is full"
        out["max_tokens"] = 10**7 if isinstance(limit, int) and limit < 0 else limit
    if body.get("think") is not None:
        out["enable_thinking"] = bool(body["think"])
    fmt = body.get("format")
    if fmt == "json":
        out["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        out["response_format"] = {"type": "json_schema", "json_schema": {"schema": fmt}}
    elif fmt:
        raise BadRequest("'format' must be \"json\" or a JSON schema")
    return {**out, "model": body["model"]}


def _with_images(text: Any, images: Any) -> Any:
    """Ollama's list of base64 images as parts of a message in OpenAI's form."""
    if not images:
        return text
    if not isinstance(images, list) or not all(isinstance(i, str) for i in images):
        raise BadRequest("'images' must be a list of base64 texts")
    return ([{"type": "image_url", "image_url": {"url": f"data:image;base64,{i.split(';base64,')[-1]}"}} for i in images]
            + [{"type": "text", "text": text or ""}])


def _tool_call(call: dict[str, Any]) -> dict[str, Any]:
    fn = call.get("function") or {}
    try:
        args = json.loads(fn.get("arguments") or "")
    except (TypeError, ValueError):
        args = None
    return {"function": {"name": fn.get("name"), "arguments": args if isinstance(args, dict) else {"value": fn.get("arguments")}}}


def _pieces(choice: dict[str, Any]):
    """(kind, value) of an OpenAI choice, streamed (delta) or whole (message)."""
    part = choice.get("delta") or choice.get("message") or {}
    if part.get("reasoning_content"):
        yield "reasoning", part["reasoning_content"]
    if part.get("content"):
        yield "content", part["content"]
    if choice.get("text"):
        yield "content", choice["text"]
    for call in part.get("tool_calls") or []:
        yield "tool", call


def _chat_piece(kind: str, value: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": ""}
    if kind == "tool":
        message["tool_calls"] = [_tool_call(value)]
    else:
        message["thinking" if kind == "reasoning" else "content"] = value
    return {"message": message}


def _text_piece(kind: str, value: Any) -> dict[str, Any]:
    return {"response": "", "thinking": value} if kind == "reasoning" else {"response": value if isinstance(value, str) else json.dumps(value)}


def _error(e: Exception) -> JSONResponse:
    if isinstance(e, HubError):
        return JSONResponse({"error": str(e)}, e.status, headers=e.headers)
    return JSONResponse({"error": str(e)}, 400)


def routes(forwarder: Forwarder, registry: Registry, client_ip: Callable[[Request], str | None]) -> list[Route]:
    async def respond(request: Request, body: dict, openai: dict, piece, endpoint: str) -> Any:
        app = request.scope["state"]["app_key"]
        stream = body.get("stream", True)
        openai = {**openai, "stream": bool(stream)}
        if stream:  # for eval_count at the end
            openai["stream_options"] = {"include_usage": True}
        started = time.perf_counter_ns()
        answer: Answer = await forwarder.open(app, endpoint, openai, client_ip(request), api="ollama")
        if answer.status != 200:
            message = answer.body.get("error", {}).get("message") if isinstance(answer.body, dict) else None
            return JSONResponse({"error": message or "The node failed"}, answer.status)

        def line(kind, value, **extra):
            return {"model": body["model"], "created_at": _now(), **piece(kind, value), "done": False, **extra}

        def ending(usage: dict, reason: str | None, first_at: int):
            now = time.perf_counter_ns()
            return {"done": True, "done_reason": "length" if reason == "length" else "stop",
                    "total_duration": now - started, "load_duration": 0,
                    "prompt_eval_count": usage.get("prompt_tokens", 0), "prompt_eval_duration": first_at - started,
                    "eval_count": usage.get("completion_tokens", 0), "eval_duration": now - first_at}

        if answer.stream is not None:
            relay = answer.stream

            async def lines():
                usage, reason, first_at = {}, None, None
                try:
                    async for chunk in relay:
                        if chunk.get("error"):
                            yield json.dumps({"error": _error_text(chunk)}) + "\n"
                            continue
                        usage = chunk.get("usage") or usage
                        for choice in chunk.get("choices") or []:
                            reason = choice.get("finish_reason") or reason
                            for kind, value in _pieces(choice):
                                first_at = first_at or time.perf_counter_ns()
                                yield json.dumps(line(kind, value), ensure_ascii=False) + "\n"
                    yield json.dumps(line("content", "", **ending(usage, reason, first_at or time.perf_counter_ns())),
                                     ensure_ascii=False) + "\n"
                finally:
                    await relay.close()

            return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"X-Served-By": answer.node or ""})

        reply = answer.body if isinstance(answer.body, dict) else {}
        choice = (reply.get("choices") or [{}])[0]
        parts: dict[str, list] = {"content": [], "reasoning": [], "tool": []}
        for kind, value in _pieces(choice):
            parts[kind].append(value)
        now = time.perf_counter_ns()
        out = line("content", "".join(parts["content"]), **ending(reply.get("usage") or {}, choice.get("finish_reason"), now))
        target = out.get("message", out)
        if parts["reasoning"]:
            target["thinking"] = "".join(parts["reasoning"]).strip()
        if parts["tool"]:
            target["tool_calls"] = [_tool_call(c) for c in parts["tool"]]
        return JSONResponse(out, headers={"X-Served-By": answer.node or ""})

    def loaded_only(body: dict, piece) -> JSONResponse:
        """A request without a question loads or unloads a model in Ollama; the nodes do that by themselves here."""
        reason = "unload" if body.get("keep_alive") in (0, "0", "0s", "0m") else "load"
        return JSONResponse({"model": body["model"], "created_at": _now(), **piece("content", ""), "done": True, "done_reason": reason})

    def route(path: str, needs_model: bool = True, methods=("POST",)):
        def add(f):
            async def view(request: Request):
                body: dict[str, Any] = {}
                if needs_model:
                    try:
                        body = json.loads(await request.body() or b"null")  # Ollama's own examples send no content type
                    except ValueError:
                        body = None
                    if not isinstance(body, dict):
                        return JSONResponse({"error": "The request must be a JSON object"}, 400)
                    body["model"] = body.get("model") or body.get("name")
                    if not isinstance(body["model"], str) or not body["model"]:
                        return JSONResponse({"error": "model is required"}, 400)
                try:
                    return await f(request, body)
                except (HubError, BadRequest) as e:
                    return _error(e)
            return Route(path, view, methods=list(methods))
        return add

    async def chat(request, body):
        messages = body.get("messages")
        if not messages:
            return loaded_only(body, _chat_piece)
        if isinstance(messages, list):
            messages = [{**m, "content": _with_images(m.get("content"), m["images"])} if isinstance(m, dict) and m.get("images") else m
                        for m in messages]
        openai = {**_openai_request(body), "messages": messages}
        if body.get("tools"):
            openai["tools"] = body["tools"]
        return await respond(request, body, openai, _chat_piece, "chat")

    async def generate(request, body):
        prompt = body.get("prompt")
        if not prompt:
            return loaded_only(body, _text_piece)
        if not isinstance(prompt, str):
            raise BadRequest("'prompt' must be a text")
        for name in ("suffix", "template"):
            if body.get(name):
                raise BadRequest(f"'{name}' is not supported")
        if body.get("raw"):
            if body.get("images"):
                raise BadRequest("'raw' can't be combined with images")
            return await respond(request, body, {**_openai_request(body), "prompt": prompt}, _text_piece, "completion")
        messages = [{"role": "user", "content": _with_images(prompt, body.get("images"))}]
        if body.get("system"):
            messages.insert(0, {"role": "system", "content": body["system"]})
        return await respond(request, body, {**_openai_request(body), "messages": messages}, _text_piece, "chat")

    async def embed_texts(request, body, texts) -> tuple[list, dict]:
        openai = {"model": body["model"], "input": texts}
        if body.get("dimensions"):
            openai["dimensions"] = body["dimensions"]
        answer = await forwarder.open(request.scope["state"]["app_key"], "embedding", openai, client_ip(request), api="ollama")
        reply = answer.body if isinstance(answer.body, dict) else {}
        if answer.status != 200:
            raise HubError(answer.status, (reply.get("error") or {}).get("message") or "The node failed", "server_error")
        return [d["embedding"] for d in sorted(reply.get("data") or [], key=lambda d: d.get("index", 0))], reply.get("usage") or {}

    async def embed(request, body):
        texts = body.get("input")
        texts = [texts] if isinstance(texts, str) else texts
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            raise BadRequest("'input' must be a text or a list of texts")
        started = time.perf_counter_ns()
        vectors, usage = await embed_texts(request, body, texts)
        return JSONResponse({"model": body["model"], "embeddings": vectors, "total_duration": time.perf_counter_ns() - started,
                             "load_duration": 0, "prompt_eval_count": usage.get("prompt_tokens", 0)})

    async def embeddings(request, body):  # the older form of /api/embed
        if not isinstance(body.get("prompt"), str) or not body["prompt"]:
            raise BadRequest("'prompt' must be a text")
        vectors, _ = await embed_texts(request, body, [body["prompt"]])
        return JSONResponse({"embedding": vectors[0]})

    async def tags(request, _body):
        app = request.scope["state"]["app_key"]
        return JSONResponse({"models": [_entry(m) for m in registry.models()
                                        if app.allows(m["id"], m["id"].split("/", 1)[1], vendor=bool(m.get("vendor")))]})

    async def ps(request, _body):
        loaded = {model for _, model in registry.loaded()}
        names = {registry.public_of(m) for m in loaded}
        entries = [_entry(m) for m in registry.models() if m["id"].split("/", 1)[1] in names]
        return JSONResponse({"models": [{**e, "size_vram": e["size"], "expires_at": _now()} for e in entries]})

    async def show(request, body):
        name = registry.name_of(body["model"])
        entry = next((m for m in registry.models() if m["id"] == name), None)
        if entry is None:
            raise HubError(404, f"model '{body['model']}' not found", "invalid_request_error")
        details = _entry(entry)["details"]
        return JSONResponse({"modelfile": "", "parameters": "", "template": "", "details": details,
                             "modified_at": _entry(entry)["modified_at"],
                             "model_info": {"general.architecture": details["family"],
                                            f"{details['family']}.context_length": entry.get("context_length")},
                             "capabilities": entry.get("capabilities") or ["completion"]})

    async def version(request, _body):
        return JSONResponse({"version": VERSION})

    async def pull(request, _body):
        return JSONResponse({"error": "Models are added on the nodes, not through the hub"}, 501)

    return [
        route("/api/chat")(chat), route("/api/generate")(generate), route("/api/embed")(embed),
        route("/api/embeddings")(embeddings), route("/api/show")(show), route("/api/pull", needs_model=False)(pull),
        route("/api/tags", needs_model=False, methods=("GET",))(tags), route("/api/ps", needs_model=False, methods=("GET",))(ps),
        route("/api/version", needs_model=False, methods=("GET",))(version),
    ]


def _error_text(chunk: dict) -> str:
    err = chunk.get("error")
    return str(err.get("message") if isinstance(err, dict) else err)
