"""
Models of an Ollama service on this machine, or the one at node.ai.ollama_url.

Requests come in OpenAI's format and go to Ollama's own API (/api/chat, /api/generate, /api/embed), which can do more
than its OpenAI one: thinking, and the context length of a request.
"""

import base64
import binascii
import json
import time
import urllib.error
import urllib.request
import uuid

from .base import BadRequest, ModelBackend

DEFAULT_URL = "http://127.0.0.1:11434"
STATUS_CACHE_SECONDS = 10
LOAD_SECONDS = 300  # a big model can take minutes to load before its first word
PASSED_OPTIONS = ("top_p", "top_k", "seed", "presence_penalty", "frequency_penalty", "min_p")


def _image(url):
    """The base64 data of an image sent as a data URL. Links are not fetched."""
    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
        raise BadRequest("Images must be sent as base64 data URLs (data:image/png;base64,...)", "invalid_image")
    data = url.split(";base64,", 1)[1]
    try:
        base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise BadRequest("An image is not valid base64", "invalid_image") from None
    return data


def _arguments(text):
    """OpenAI sends a tool call's arguments as a JSON text, Ollama as an object."""
    try:
        value = json.loads(text) if isinstance(text, str) else text
    except ValueError:
        value = None
    return value if isinstance(value, dict) else {"value": text}


def to_ollama_messages(messages):
    """OpenAI's messages in Ollama's form."""
    out, tool_names = [], {}
    for m in messages:
        role = "system" if m.get("role") == "developer" else m.get("role", "user")
        content, images = m.get("content"), []
        if isinstance(content, list):
            texts = []
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind == "text":
                    texts.append(str(part.get("text", "")))
                elif kind == "image_url":
                    images.append(_image((part.get("image_url") or {}).get("url")))
                else:
                    raise BadRequest(f"Unknown part of a message: {kind!r}")
            content = "\n".join(texts)
        message = {"role": role, "content": "" if content is None else str(content)}
        if images:
            message["images"] = images
        if m.get("tool_calls"):
            message["tool_calls"] = []
            for call in m["tool_calls"]:
                fn = call.get("function") or {}
                tool_names[call.get("id")] = fn.get("name")
                message["tool_calls"].append({"function": {"name": fn.get("name"), "arguments": _arguments(fn.get("arguments"))}})
        if role == "tool" and m.get("tool_call_id") in tool_names:
            message["tool_name"] = tool_names[m["tool_call_id"]]
        out.append(message)
    return out


def _tool_call(call):
    fn = call.get("function") or {}
    arguments = fn.get("arguments", {})
    return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
            "function": {"name": fn.get("name", ""), "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}}


class OllamaBackend(ModelBackend):
    name = "ollama"
    label = "Ollama"

    def __init__(self, config):
        super().__init__(config)
        self._status = (0.0, "", None)  # checked at, address, reason
        self._shown = {}  # name@digest -> what /api/show says

    def _setting(self, name, default=None):
        value = (self.config.get("ai") or {}).get(name)
        return default if value is None else value

    @property
    def location(self):
        return str(self._setting("ollama_url") or DEFAULT_URL).rstrip("/")

    @property
    def slots(self):
        return max(1, int(self._setting("ollama_parallel", 1)))  # keep it the same as Ollama's OLLAMA_NUM_PARALLEL

    def _request(self, path, body=None, timeout=3):
        if not self.location.startswith(("http://", "https://")):
            raise ValueError("node.ai.ollama_url must start with http:// or https://")
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.location + path, data=data, headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def _call(self, path, body, model, timeout=LOAD_SECONDS):
        """Sends a request. Ollama's errors become ours: 400 BadRequest, 404 ValueError (no such model), else RuntimeError."""
        try:
            return self._request(path, body, timeout)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                message = json.loads(raw).get("error") or raw
            except (ValueError, AttributeError):
                message = raw
            if e.code == 404:
                raise ValueError(f"Ollama has no model '{model}'") from None
            if e.code == 400:
                raise BadRequest(f"Ollama: {message[:300]}") from None
            raise RuntimeError(f"Ollama could not run {model}: {message[:300]}") from None
        except OSError as e:
            raise RuntimeError(f"Could not reach Ollama at {self.location}: {getattr(e, 'reason', e)}") from None

    def unavailable_reason(self):
        checked_at, location, reason = self._status
        if location != self.location or time.monotonic() - checked_at > STATUS_CACHE_SECONDS:
            try:
                self._request("/api/version").close()
                reason = None
            except (OSError, ValueError) as e:
                reason = f"No Ollama service at {self.location} ({getattr(e, 'reason', e)})"
            self._status = (time.monotonic(), self.location, reason)
        return reason

    # -- Models ------------------------------------------------------------
    def _show(self, m):
        """What Ollama knows about a model, asked once for each version of it."""
        key = f"{m['name']}@{m.get('digest', '')}"
        if key not in self._shown:
            try:
                with self._request("/api/show", {"model": m["name"]}, timeout=10) as resp:
                    self._shown[key] = json.load(resp)
            except (OSError, ValueError):
                return {}
        return self._shown[key]

    def list_models(self):
        if self.unavailable_reason():
            return []
        with self._request("/api/tags") as resp:
            models = json.load(resp).get("models", [])
        result = []
        for m in models:
            shown = self._show(m)
            info = shown.get("model_info") or {}
            context = next((v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)), None)
            details = m.get("details") or {}
            name = m["name"]
            result.append({
                "id": f"ollama/{name}",
                "variant_name": name,
                "directory_path": self.location,
                "model_type": details.get("family") or "ollama",
                "family": details.get("family"),
                "disk_size_mb": round(m.get("size", 0) / (1024 * 1024), 1),
                "aliases": [name.removesuffix(":latest").replace(":", "-").lower()],
                "capabilities": shown.get("capabilities") or ["completion"],
                **({"context_length": context} if context else {}),
            })
        return result

    @staticmethod
    def _can(model, capability):
        caps = model.get("capabilities")
        return caps is None or capability in caps

    # -- Requests ----------------------------------------------------------
    def _body(self, model, options):
        """What chat and completion requests share: the model, the settings, the format and thinking."""
        request = options.get("request") or {}
        if (request.get("n") or 1) != 1:
            raise BadRequest("'n' above 1 is not supported")
        settings = {"num_predict": options["max_tokens"], "temperature": options["temperature"],
                    "repeat_penalty": options["repetition_penalty"]}
        if self._setting("ollama_num_ctx"):
            settings["num_ctx"] = int(self._setting("ollama_num_ctx"))
        settings.update({name: request[name] for name in PASSED_OPTIONS if request.get(name) is not None})
        stop = request.get("stop")
        if stop is not None:
            stop = [stop] if isinstance(stop, str) else stop
            if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
                raise BadRequest("'stop' must be a text or a list of texts")
            settings["stop"] = stop
        body = {"model": model["variant_name"], "stream": True, "options": settings}

        fmt = request.get("response_format") or {}
        if fmt.get("type") == "json_object":
            body["format"] = "json"
        elif fmt.get("type") == "json_schema":
            body["format"] = (fmt.get("json_schema") or {}).get("schema") or "json"

        effort, thinking = request.get("reasoning_effort"), request.get("enable_thinking")
        if self._can(model, "thinking"):
            if effort in ("low", "medium", "high"):
                body["think"] = effort if "gpt-oss" in model["variant_name"] else True  # only gpt-oss takes a level
            elif effort == "none" or thinking is False:
                body["think"] = False
            elif thinking is True:
                body["think"] = True
        return body

    @staticmethod
    def _pieces(resp, usage, text_key):
        """The parts of Ollama's streamed answer: ("content", text), ("reasoning", text) and ("tool", call)."""
        with resp:
            for line in resp:
                if not line.strip():
                    continue
                part = json.loads(line)
                if part.get("error"):
                    raise RuntimeError(f"Ollama: {part['error']}")
                message = part.get("message") or {}
                if message.get("thinking") or part.get("thinking"):
                    yield "reasoning", message.get("thinking") or part.get("thinking")
                text = message.get("content") if text_key == "message" else part.get("response")
                if text:
                    yield "content", text
                for call in message.get("tool_calls") or []:
                    yield "tool", _tool_call(call)
                if part.get("done"):
                    usage["prompt_tokens"] = part.get("prompt_eval_count", 0)
                    usage["completion_tokens"] = part.get("eval_count", 0)
                    usage["finish_reason"] = "length" if part.get("done_reason") == "length" else "stop"

    def chat(self, model, messages, options, usage):
        if not self._can(model, "completion"):
            raise ValueError(f"Model '{model['id']}' makes embeddings and can't chat")
        request = options.get("request") or {}
        body = {**self._body(model, options), "messages": to_ollama_messages(messages)}
        if any(m.get("images") for m in body["messages"]) and not self._can(model, "vision"):
            raise BadRequest(f"Model '{model['id']}' can't read images; use a vision model", "model_not_vision")
        if request.get("tools"):
            if not self._can(model, "tools"):
                raise BadRequest(f"Model '{model['id']}' can't call tools")
            body["tools"] = request["tools"]
        return self._pieces(self._call("/api/chat", body, model["variant_name"]), usage, "message")

    def complete(self, model, prompt, options, usage):
        if not self._can(model, "completion"):
            raise ValueError(f"Model '{model['id']}' makes embeddings and can't write text")
        body = {**self._body(model, options), "prompt": prompt, "raw": True}
        return self._pieces(self._call("/api/generate", body, model["variant_name"]), usage, "response")

    def embed(self, model, texts, usage):
        if not self._can(model, "embedding"):
            raise ValueError(f"Model '{model['id']}' is a chat model and can't make embeddings")
        body = {"model": model["variant_name"], "input": texts, "truncate": True}
        with self._call("/api/embed", body, model["variant_name"]) as resp:
            result = json.load(resp)
        usage["prompt_tokens"] = result.get("prompt_eval_count", 0)
        return result["embeddings"]

    def load(self, model):
        self._call("/api/generate", {"model": model["variant_name"]}, model["variant_name"]).close()

    def _running(self):
        if self.unavailable_reason():
            return []
        try:
            with self._request("/api/ps") as resp:
                return [m["name"] for m in json.load(resp).get("models", [])]
        except (OSError, ValueError):
            return []

    def loaded_models(self):
        return [f"ollama/{name}" for name in self._running()]

    def unload_all(self):
        count = 0
        for name in self._running():
            try:
                self._request("/api/generate", {"model": name, "keep_alive": 0}, timeout=30).close()
                count += 1
            except OSError:
                pass
        return count
