"""The Ollama backend through a node, against a stand-in for Ollama's API."""

import base64
import io
import json
import urllib.error

import pytest

from homelab_ai.backends.ollama import to_ollama_messages

URL = "http://ollama.test:11434"
TAGS = {"models": [
    {"name": "qwen3:1.7b", "size": 1048576 * 1400, "digest": "a1", "details": {"family": "qwen3"}},
    {"name": "nomic-embed-text:latest", "size": 1048576 * 270, "digest": "b2", "details": {"family": "nomic-bert"}},
    {"name": "llava:7b", "size": 1048576 * 4700, "digest": "c3", "details": {"family": "llama"}},
]}
SHOW = {
    "qwen3:1.7b": {"capabilities": ["completion", "tools", "thinking"], "model_info": {"qwen3.context_length": 40960}},
    "nomic-embed-text:latest": {"capabilities": ["embedding"], "model_info": {"nomic-bert.context_length": 2048}},
    "llava:7b": {"capabilities": ["completion", "vision"], "model_info": {}},
}


class FakeOllama:
    def __init__(self):
        self.sent, self.lines, self.loaded, self.fail = [], [], ["qwen3:1.7b"], None

    def answer(self, *lines):
        self.lines = list(lines)

    def urlopen(self, req, timeout):
        path = req.full_url.removeprefix(URL)
        body = json.loads(req.data) if req.data else None
        self.sent.append((path, body))
        if self.fail and path in ("/api/chat", "/api/generate", "/api/embed"):
            code, message = self.fail
            raise urllib.error.HTTPError(req.full_url, code, "no", {}, io.BytesIO(json.dumps({"error": message}).encode()))
        if path == "/api/version":
            return io.BytesIO(b'{"version": "0.13.0"}')
        if path == "/api/tags":
            return io.BytesIO(json.dumps(TAGS).encode())
        if path == "/api/show":
            return io.BytesIO(json.dumps(SHOW[body["model"]]).encode())
        if path == "/api/ps":
            return io.BytesIO(json.dumps({"models": [{"name": n} for n in self.loaded]}).encode())
        if path == "/api/embed":
            return io.BytesIO(json.dumps({"embeddings": [[1, 2]] * len(body["input"]), "prompt_eval_count": 4}).encode())
        if path in ("/api/chat", "/api/generate"):
            if body.get("keep_alive") == 0:
                self.loaded.remove(body["model"])
            return io.BytesIO(b"\n".join(json.dumps(x).encode() for x in self.lines))
        raise AssertionError(path)

    def last(self, path):
        return next(body for p, body in reversed(self.sent) if p == path)


@pytest.fixture
def ollama(make_node, monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr("urllib.request.urlopen", fake.urlopen)
    fake.node = make_node(backends=["ollama"], ollama_url=URL + "/", ollama_parallel=2)
    fake.answer({"message": {"content": "he"}}, {"message": {"content": "llo"}},
                {"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 3, "eval_count": 2})
    return fake


def chat(ollama, **body):
    body = {"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}], **body}
    return ollama.node.post("/v1/chat/completions", body)


def test_models_and_what_they_can_do(ollama):
    models = {m["id"]: m for m in ollama.node.get("/v1/models").json()["data"]}
    assert set(models) == {"ollama/qwen3:1.7b", "ollama/nomic-embed-text:latest", "ollama/llava:7b"}
    assert models["ollama/qwen3:1.7b"]["capabilities"] == ["completion", "tools", "thinking"]
    assert models["ollama/qwen3:1.7b"]["context_length"] == 40960
    assert models["ollama/nomic-embed-text:latest"]["capabilities"] == ["embedding"]
    status = ollama.node.get("/node/status").json()
    assert status["slots"] == 2 and status["loaded_models"] == ["ollama/qwen3:1.7b"]
    ollama.node.get("/v1/models")
    assert sum(p == "/api/show" for p, _ in ollama.sent) == 3  # asked once per model


def test_chat(ollama):
    for name in ("ollama/qwen3:1.7b", "qwen3:1.7b", "qwen3-1.7b"):
        r = chat(ollama, model=name, max_tokens=8, temperature=0, stop="x", seed=7).json()
        assert r["choices"][0]["message"]["content"] == "hello" and r["choices"][0]["finish_reason"] == "stop"
        assert r["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    sent = ollama.last("/api/chat")
    assert sent["model"] == "qwen3:1.7b" and "think" not in sent
    assert sent["options"] == {"num_predict": 8, "temperature": 0, "repeat_penalty": 1.1, "stop": ["x"], "seed": 7}


def test_chat_streams(ollama):
    text = chat(ollama, stream=True).text
    assert '"content": "he"' in text and '"content": "llo"' in text and text.endswith("data: [DONE]\n\n")


def test_thinking_tools_and_length(ollama):
    ollama.answer({"message": {"thinking": "hm"}}, {"message": {"content": "", "tool_calls": [{"function": {"name": "f", "arguments": {"x": 1}}}]}},
                  {"done": True, "done_reason": "length", "prompt_eval_count": 1, "eval_count": 1})
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    r = chat(ollama, tools=tools, reasoning_effort="low").json()["choices"][0]
    assert r["message"]["reasoning_content"] == "hm"
    call = r["message"]["tool_calls"][0]
    assert call["function"] == {"name": "f", "arguments": '{"x": 1}'} and call["id"].startswith("call_")
    assert r["finish_reason"] == "length"
    sent = ollama.last("/api/chat")
    assert sent["think"] is True and sent["tools"] == tools
    chat(ollama, response_format={"type": "json_object"}, enable_thinking=False)
    assert ollama.last("/api/chat")["format"] == "json" and ollama.last("/api/chat")["think"] is False


def test_messages_become_ollamas():
    image = base64.b64encode(b"png").decode()
    messages = to_ollama_messages([
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "what is"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "22C"},
    ])
    assert messages == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "what is", "images": [image]},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {"x": 1}}}]},
        {"role": "tool", "content": "22C", "tool_name": "f"},
    ]


def test_what_a_model_cannot_do(ollama):
    picture = [{"type": "text", "text": "?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,cG5n"}}]
    assert chat(ollama, messages=[{"role": "user", "content": picture}]).status_code == 400  # qwen3 has no eyes
    assert chat(ollama, model="llava:7b", messages=[{"role": "user", "content": picture}]).status_code == 200
    link = [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]
    assert chat(ollama, model="llava:7b", messages=[{"role": "user", "content": link}]).status_code == 400
    r = chat(ollama, model="nomic-embed-text")
    assert r.status_code == 404 and "can't chat" in r.text
    r = chat(ollama, model="llava:7b", tools=[{"type": "function", "function": {"name": "f"}}])
    assert r.status_code == 400 and "tools" in r.text
    assert chat(ollama, n=2).status_code == 400


def test_completions(ollama):
    ollama.answer({"response": "1, 2"}, {"response": ", 3", "done": True, "prompt_eval_count": 2, "eval_count": 3})
    r = ollama.node.post("/v1/completions", {"model": "qwen3:1.7b", "prompt": "0,"}).json()
    assert r["choices"][0]["text"] == "1, 2, 3"
    assert ollama.last("/api/generate")["raw"] is True and ollama.last("/api/generate")["prompt"] == "0,"


def test_embeddings(ollama):
    r = ollama.node.post("/v1/embeddings", {"model": "nomic-embed-text", "input": ["a", "b"]}).json()
    assert [d["embedding"] for d in r["data"]] == [[1, 2], [1, 2]] and r["usage"]["prompt_tokens"] == 4
    assert ollama.last("/api/embed") == {"model": "nomic-embed-text:latest", "input": ["a", "b"], "truncate": True}
    r = ollama.node.post("/v1/embeddings", {"model": "qwen3:1.7b", "input": "a"})
    assert r.status_code == 404 and "can't make embeddings" in r.text


def test_ollamas_errors(ollama):
    for code, status in ((404, 404), (400, 400), (500, 503)):
        ollama.fail = (code, "nope")
        r = chat(ollama)
        assert r.status_code == status and r.json()["error"]["message"], code


def test_load_and_unload(ollama):
    assert ollama.node.post("/node/load", {"model": "qwen3:1.7b"}).json()["loaded"] == "ollama/qwen3:1.7b"
    assert ollama.node.post("/node/load", {}).status_code == 400
    assert ollama.node.post("/node/load", {"model": "missing"}).status_code == 404
    assert ollama.node.post("/node/unload", {}).json()["unloaded"] == 1
    assert ollama.last("/api/generate") == {"model": "qwen3:1.7b", "keep_alive": 0}


def test_no_ollama(make_node):
    node = make_node(backends=["ollama"], ollama_url="http://127.0.0.1:9")
    status = node.get("/node/status").json()["backends"][0]
    assert not status["available"] and "No Ollama service" in status["reason"]
    assert node.get("/v1/models").json()["data"] == []
