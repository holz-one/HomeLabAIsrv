"""
The node's engine: picks this machine's backends (see backends/), lists their models, and answers OpenAI-style chat,
completion and embedding requests. It keeps no record of what it is asked; the hub does that.
"""

import json
import logging
import math
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

from .backends import BACKENDS, BadRequest, ModelBackend, Reply, backend_names

logger = logging.getLogger("homelab_ai.node")


class AIEngine:
    """Chat, embeddings and model listing across the selected backends."""

    def __init__(self, config: dict[str, Any]):
        """config: {"ai": node.ai settings, "storage": {"models_dir": ...}, "name": the node's name}."""
        self._backends = {name: cls(config) for name, cls in BACKENDS.items()}
        self.config = config

    @property
    def config(self) -> dict[str, Any]:
        return self._config

    @config.setter
    def config(self, config: dict[str, Any]):
        self._config = config
        for backend in self._backends.values():
            backend.config = config

    @property
    def backends(self) -> list[ModelBackend]:
        return [self._backends[name] for name in backend_names(self.config)]

    @property
    def is_available(self) -> bool:
        return any(b.unavailable_reason() is None for b in self.backends)

    def backend_status(self) -> list[dict[str, Any]]:
        result = []
        for b in self.backends:
            reason = b.unavailable_reason()
            result.append({"name": b.name, "label": b.label, "location": b.location,
                           "available": reason is None, "reason": reason, "slots": b.slots})
        return result

    # -- Models ------------------------------------------------------------
    def list_models(self) -> list[dict[str, Any]]:
        ai = self.config.get("ai", {})
        models = []
        for backend in self.backends:
            try:
                found = backend.list_models()
            except Exception as e:  # noqa: BLE001 - a broken model must not stop the others
                logger.error(f"Failed to list {backend.label} models: {e}")
                continue
            ready = backend.unavailable_reason() is None
            models += [{
                **m,
                "backend": backend.name,
                "owned_by": self.config.get("name") or "local",
                "status": "ready" if ready else "unavailable",
                "context_length": m.get("context_length", ai.get("default_context_length", 2048)),
                "default_max_tokens": ai.get("default_max_tokens", 256),
            } for m in found]
        return models

    def find_model(self, model_id: str) -> dict[str, Any] | None:
        """Finds a model by id, by the last part of its id, or by a name as Ollama writes it, like qwen3:1.7b."""
        models = self.list_models()
        plain = str(model_id).lower().strip().removesuffix(":latest").replace(":", "-")
        for match in (lambda m: m["id"] == model_id, lambda m: m["id"].endswith(f"/{model_id}"),
                      lambda m: plain in {m["id"].lower(), m["id"].lower().rsplit("/", 1)[-1], *m.get("aliases", ())}):
            for m in models:
                if match(m):
                    return m
        return None

    def get_loaded_models(self) -> list[str]:
        return [m for b in self._backends.values() for m in b.loaded_models()]

    def unload_all(self) -> int:
        count = sum(b.unload_all() for b in self._backends.values())
        logger.info(f"AI memory freed: unloaded {count} model(s) from RAM.")
        return count

    # -- Chat --------------------------------------------------------------
    def _runnable(self, model_id: str) -> tuple[dict[str, Any], ModelBackend]:
        """The model and its backend. Raises ValueError if there is no such model, RuntimeError if it cannot be run."""
        model = self.find_model(model_id)
        if not model:
            raise ValueError(f"Model '{model_id}' not found")
        backend = self._backends[model["backend"]]
        reason = backend.unavailable_reason()
        if reason:
            raise RuntimeError(reason)
        return model, backend

    def _options(self, request: dict[str, Any]) -> dict[str, Any]:
        ai = self.config.get("ai", {})
        limit = request.get("max_completion_tokens")
        limit = request.get("max_tokens") if limit is None else limit
        limit = ai.get("default_max_tokens", 256) if limit is None else limit
        if type(limit) is not int or limit < 1:
            raise BadRequest("'max_tokens' must be a whole number above 0")
        temperature = request.get("temperature")
        temperature = ai.get("default_temperature", 0.7) if temperature is None else temperature
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise BadRequest("'temperature' must be a number between 0 and 2")
        return {
            "max_tokens": limit,
            "temperature": temperature,
            "repetition_penalty": ai.get("repetition_penalty", 1.1),
            "context_length": ai.get("default_context_length", 2048),
            "request": request,
        }

    def generate(self, request: dict[str, Any], prompt: str | None = None,
                 cancelled: Callable[[], bool] = lambda: False) -> tuple[dict[str, Any], Iterator[tuple[str, Any]], dict[str, Any]]:
        """
        Answers a chat request in OpenAI's format, or continues `prompt`.
        Returns the model, an iterator over ("content" | "reasoning", text) and ("tool", call), and a dictionary that has
        prompt_tokens, completion_tokens and finish_reason once the iterator ends.
        cancelled: tells whether the client is gone, which ends the reply.
        Raises BadRequest, ValueError if there is no such model, RuntimeError if it cannot be run.
        """
        model, backend = self._runnable(request["model"])
        options, messages = self._options(request), request.get("messages")
        usage: dict[str, Any] = {}
        if prompt is None:
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                raise BadRequest("'messages' must be a list of messages")
            pieces = backend.chat(model, messages, options, usage)
        else:
            pieces = backend.complete(model, prompt, options, usage)

        def events():
            calls = 0
            for piece in pieces:
                kind, value = piece if isinstance(piece, tuple) else ("content", piece)
                calls += kind == "tool"
                yield kind, value
                if cancelled():
                    logger.info(f"The client left before {model['id']} was done")
                    pieces.close()
                    return
            reason = usage.get("finish_reason") or "stop"
            usage["finish_reason"] = "tool_calls" if calls and reason == "stop" else reason

        return model, Reply(events(), pieces), usage

    def chat_completion(self, request: dict[str, Any], prompt: str | None = None,
                        cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any] | Iterator[str]:
        """
        Answers /v1/chat/completions, or /v1/completions if there is a `prompt`: a response, or an iterator of SSE lines
        when streaming. Raises the same as generate().
        """
        model, events, usage = self.generate(request, prompt, cancelled)
        chat = prompt is None
        about = {"id": f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}", "created": int(time.time()), "model": model["id"]}

        def total():
            read, written = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            return {"prompt_tokens": read, "completion_tokens": written, "total_tokens": read + written}

        if request.get("stream"):
            options = request.get("stream_options")
            with_usage = isinstance(options, dict) and bool(options.get("include_usage"))

            def line(content, reason=None, **extra):
                choices = [] if content is None else [
                    {"index": 0, **({"delta": content} if chat else {"text": content}), "logprobs": None, "finish_reason": reason}]
                kind = "chat.completion.chunk" if chat else "text_completion"
                return f"data: {json.dumps({**about, 'object': kind, 'choices': choices, **extra})}\n\n"

            def stream():
                calls = 0
                try:
                    if chat:
                        yield line({"role": "assistant", "content": ""})
                    for kind, value in events:
                        if not chat:
                            yield line(value)
                        elif kind == "tool":
                            yield line({"tool_calls": [{"index": calls, **value}]})
                            calls += 1
                        else:
                            yield line({"reasoning_content" if kind == "reasoning" else "content": value})
                    yield line({} if chat else "", usage.get("finish_reason", "stop"))
                    if with_usage:
                        yield line(None, usage=total())
                    yield "data: [DONE]\n\n"
                except (RuntimeError, ValueError) as e:  # too late for an HTTP status
                    yield f"data: {json.dumps({'error': {'message': str(e), 'type': 'system_error'}})}\n\n"

            return Reply(stream(), events)

        parts: dict[str, list[Any]] = {"content": [], "reasoning": [], "tool": []}
        for kind, value in events:
            parts[kind].append(value)
        text, reason = "".join(parts["content"]), usage.get("finish_reason", "stop")
        if not chat:
            return {**about, "object": "text_completion", "usage": total(),
                    "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": reason}]}
        message: dict[str, Any] = {"role": "assistant", "content": text or (None if parts["tool"] else "")}
        if parts["reasoning"]:
            message["reasoning_content"] = "".join(parts["reasoning"]).strip()
        if parts["tool"]:
            message["tool_calls"] = parts["tool"]
        return {**about, "object": "chat.completion", "usage": total(),
                "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": reason}]}

    def load(self, model_id: str) -> dict[str, Any]:
        """Loads a model ahead of its first request."""
        model, backend = self._runnable(model_id)
        backend.load(model)
        return model

    # -- Embeddings --------------------------------------------------------
    def embeddings(self, model_id: str, texts: list[str], dimensions: int | None = None) -> tuple[list[list[float]], int]:
        """
        Returns a vector for each text, and how many tokens were read. The texts are not logged.
        dimensions: shortens the vectors, and scales them back to length 1.
        Raises ValueError if there is no such embedding model, RuntimeError if it cannot be run.
        """
        model, backend = self._runnable(model_id)
        usage: dict[str, int] = {}
        vectors = backend.embed(model, texts, usage)
        if dimensions:
            vectors = [v[:dimensions] for v in vectors]
            vectors = [[x / length for x in v] for v in vectors for length in [math.hypot(*v) or 1.0]]
        return vectors, usage.get("prompt_tokens", 0)
