"""A node's OpenAI-style addresses: /v1/models, /v1/chat/completions, /v1/completions and /v1/embeddings."""

import base64
import struct
import threading
import time

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from ..backends import BadRequest, QueueFull
from ..engine import AIEngine
from .relay import Relay


def error(e: Exception) -> JSONResponse:
    """An exception of the engine as an OpenAI error, with its HTTP status."""
    if isinstance(e, BadRequest):
        body, status = {"message": str(e), "type": "invalid_request_error", "code": e.code}, 400
    elif isinstance(e, ValueError):
        body, status = {"message": str(e), "type": "invalid_request_error", "code": "model_not_found"}, 404
    elif isinstance(e, QueueFull):
        body, status = {"message": str(e), "type": "rate_limit_error", "code": "rate_limit_exceeded"}, 429
    else:
        body, status = {"message": str(e), "type": "server_error", "code": None}, 503
    return JSONResponse({"error": body}, status)


async def _body(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError:
        raise BadRequest("The request must be JSON") from None
    if not isinstance(body, dict):
        raise BadRequest("The request must be a JSON object")
    return body


def routes(engine: AIEngine) -> list:
    async def models(request: Request):
        found = await run_in_threadpool(engine.list_models)
        return JSONResponse({"object": "list", "data": [{
            "id": m["id"], "object": "model", "created": int(m.get("created") or 0), "owned_by": m["owned_by"],
            "backend": m["backend"], "status": m["status"], "context_length": m["context_length"],
            "capabilities": m.get("capabilities") or ["completion"],
            "aliases": m.get("aliases", []), "size_mb": m.get("disk_size_mb"),
        } for m in found]})

    async def complete(request: Request, chat: bool):
        try:
            body = await _body(request)
            if not isinstance(body.get("model"), str) or not body["model"]:
                raise BadRequest("'model' is required")
            if not chat and (not isinstance(body.get("prompt"), str) or not body["prompt"]):
                raise BadRequest("'prompt' must be a text")
            left = threading.Event()
            result = await run_in_threadpool(engine.chat_completion, body, None if chat else body["prompt"], left.is_set)
        except (RuntimeError, ValueError) as e:
            return error(e)
        if body.get("stream"):
            return StreamingResponse(Relay(left).stream(result), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return JSONResponse(result)

    async def chat_completions(request: Request):
        return await complete(request, chat=True)

    async def completions(request: Request):
        return await complete(request, chat=False)

    async def embeddings(request: Request):
        try:
            body = await _body(request)
            if not isinstance(body.get("model"), str) or not body["model"]:
                raise BadRequest("'model' is required")
            texts, dimensions = body.get("input"), body.get("dimensions")
            texts = [texts] if isinstance(texts, str) else texts
            if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
                raise BadRequest("'input' must be a text or a list of texts")
            if dimensions is not None and (type(dimensions) is not int or dimensions < 1):
                raise BadRequest("'dimensions' must be a whole number above 0")
            started = time.perf_counter()
            vectors, tokens = await run_in_threadpool(engine.embeddings, body["model"], texts, dimensions)
        except (RuntimeError, ValueError) as e:
            return error(e)
        if body.get("encoding_format") == "base64":  # what OpenAI's own Python library asks for
            vectors = [base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode("ascii") for v in vectors]
        return JSONResponse({
            "object": "list", "model": body["model"],
            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }, headers={"X-Duration-Ms": str(round((time.perf_counter() - started) * 1000))})

    return [
        Route("/v1/models", models),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/completions", completions, methods=["POST"]),
        Route("/v1/embeddings", embeddings, methods=["POST"]),
    ]
