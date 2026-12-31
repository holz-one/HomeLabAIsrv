"""Models on a Rockchip NPU through a node, and model downloads. A stand-in replaces the engine, so no NPU is needed."""

import base64
import ctypes
import hashlib
import io
import json
import platform
import stat
import threading
import time

import anyio
import pytest
from conftest import OUTSIDE_IP
from PIL import Image

from homelab_ai.backends import rkllm
from homelab_ai.backends.rockchip import engine as npu
from homelab_ai.backends.rockchip import hub, library, models, templates, vision
from homelab_ai.backends.rockchip.output import OutputParser
from homelab_ai.node.relay import Relay

# Runs the real worker with an engine that answers from the file "reply", and writes down what it was asked in "asked"
WORKER = """
import json, os, sys, time
sys.path.insert(0, os.getcwd())
from homelab_ai.backends.rockchip import engine, vision, worker

HERE = os.path.dirname(os.path.abspath(__file__))

class Engine:
    def __init__(self, library, vision_library):
        pass
    def load(self, model):
        if model.id == "broken":
            raise engine.EngineError("could not load it")
    def generate(self, prompt, max_tokens, sampling, on_text, cancelled, images=()):
        with open(HERE + "/asked", "w") as f:
            json.dump({"prompt": prompt, "max_tokens": max_tokens, **vars(sampling),
                       "images": [list(vision.prepare(i, 3, 3)[12:15]) for i in images]}, f)
        if "TOOLONG" in prompt:
            raise engine.ContextLengthError("too long")
        if "CRASH" in prompt:
            os._exit(1)
        result = engine.Generation(5, 0)
        for text in json.load(open(HERE + "/reply")):
            result.completion_tokens += 1
            if on_text(text):
                break
            for _ in range(500 if "SLOW" in prompt else 0):
                if cancelled():
                    result.finish_reason = "cancelled"
                    return result
                time.sleep(0.01)
        return result
    def embed(self, text):
        if len(text) > 100:
            raise engine.ContextLengthError("too long")
        return [0.6, 0.8], len(text)

worker.Engine = Engine
worker.main("", "")
"""


@pytest.fixture
def srv(make_node, monkeypatch, tmp_path):
    folder = tmp_path / "models" / "rkllm"
    for name in ("qwen3-1.7b/Qwen3-1.7B-w8a8-rk3588.rkllm", "phi/phi-3-mini.rkllm", "broken.rkllm",
                 "vl/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm", "vl/vision_672_rk3588.rknn"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).touch()
    (tmp_path / "worker.py").write_text(WORKER)
    monkeypatch.setattr(rkllm.RkllmBackend, "unavailable_reason", lambda self: None)
    start = rkllm.ModelWorker
    monkeypatch.setattr(rkllm, "ModelWorker", lambda command, *a, **kw: start([command[0], str(tmp_path / "worker.py")], *a, **kw))
    node = make_node(backends=["rkllm"], default_max_tokens=50)

    class Server:
        engine, backend, dir, ai = node.engine, node.engine._backends["rkllm"], tmp_path, node.ai
        request, get, post = node.request, node.get, node.post

        def chat(self, text="hi", **kw):
            return self.post("/v1/chat/completions", {"model": "qwen3-1.7b", "messages": [{"role": "user", "content": text}], **kw})

        def reply(self, *texts):
            (tmp_path / "reply").write_text(json.dumps(texts))

        @property
        def asked(self):
            return json.loads((tmp_path / "asked").read_text())

    server = Server()
    server.reply("Hel", "lo")
    return server


TOOL = {"type": "function", "function": {"name": "f", "parameters": {}}}


def test_chat(srv):
    r = srv.chat().json()
    assert r["choices"][0]["message"]["content"] == "Hello" and r["choices"][0]["finish_reason"] == "stop"
    assert r["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    assert srv.asked["max_tokens"] == 50 and (srv.asked["temperature"], srv.asked["top_k"]) == (0.7, 20)
    assert srv.engine.get_loaded_models() == ["qwen3-1.7b"]
    srv.chat(model="phi-3-mini", temperature=0, max_completion_tokens=9)
    assert srv.engine.get_loaded_models() == ["phi-3-mini"] and srv.asked["max_tokens"] == 9 and srv.asked["temperature"] == 0


def test_chat_streams(srv):
    lines = [x[6:] for x in srv.chat(stream=True, stream_options={"include_usage": True}).text.splitlines() if x]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(x) for x in lines[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == "Hello"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens"] == 5


def test_thinking_and_tools(srv):
    srv.reply("<think>hm</thi", "nk>", "ok")
    assert srv.chat(reasoning_effort="low").json()["choices"][0]["message"] == {
        "role": "assistant", "content": "ok", "reasoning_content": "hm"}
    assert "<think>\n\n</think>" not in srv.asked["prompt"]
    srv.reply('{"x": 1}}\n</tool_call>')
    forced = {"tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "f"}}}
    choice = srv.chat(**forced).json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'
    assert '"tool_calls": [{"index": 0' in srv.chat(stream=True, **forced).text


def test_developer_and_tool_messages_are_kept(srv):
    srv.chat(messages=[{"role": "developer", "content": "FRENCH"}, {"role": "user", "content": "q"},
                       {"role": "assistant", "content": None, "tool_calls": [
                           {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                       {"role": "tool", "tool_call_id": "1", "content": "22C"}])
    assert "FRENCH" in srv.asked["prompt"] and "22C" in srv.asked["prompt"]


def test_errors(srv):
    for stream in (False, True):
        r = srv.chat("TOOLONG", stream=stream)
        assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"
    assert srv.chat(model="nope").status_code == 404
    for kw in ({"temperature": 9}, {"temperature": "hot"}, {"max_tokens": 0}, {"max_tokens": 1.5}, {"n": 2}, {"messages": []},
               {"messages": "x"}, {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, {"stop": [1]}, {"top_p": 7},
               {"model": "phi-3-mini", "tools": [TOOL]}, {"model": None}):
        r = srv.chat(**kw)
        assert r.status_code == 400 and r.json()["error"]["message"], kw
    assert srv.request("POST", "/v1/chat/completions", content="x").status_code == 400
    r = srv.chat(model="broken")
    assert r.status_code == 503 and "could not load" in r.text
    assert srv.chat("CRASH").status_code == 503
    assert srv.chat().status_code == 200


def test_completions(srv):
    r = srv.post("/v1/completions", {"model": "qwen3-1.7b", "prompt": "1, 2,", "stop": "l"})
    assert r.json()["choices"][0]["text"] == "He" and srv.asked["prompt"] == "1, 2,"
    assert srv.post("/v1/completions", {"model": "qwen3-1.7b", "prompt": "a", "stream": True}).text.endswith("data: [DONE]\n\n")
    assert srv.post("/v1/completions", {"model": "qwen3-1.7b"}).status_code == 400


def test_embeddings(srv):
    r = srv.post("/v1/embeddings", {"model": "qwen3-1.7b", "input": ["ab", "x" * 900]}).json()
    assert [d["embedding"] for d in r["data"]] == [[0.6, 0.8]] * 2 and 2 < r["usage"]["total_tokens"] <= 102  # long text cut
    assert srv.post("/v1/embeddings", {"model": "qwen3-1.7b", "input": ["a"] * 300}).status_code == 400


def test_client_that_leaves_stops_the_npu(srv):
    srv.reply(*"abcdef")
    request = {"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "SLOW"}]}
    _, events, _ = srv.engine.generate(request)
    assert next(events) == ("content", "a")
    process = srv.backend._worker
    events.close()
    assert srv.backend._pending == 0 and process.running  # the model stays loaded
    started = time.monotonic()
    _, events, _ = srv.engine.generate(request, cancelled=lambda: True)
    assert len(list(events)) == 1 and time.monotonic() - started < 4
    assert srv.chat().status_code == 200 and srv.backend._worker is process


def test_queue_is_limited(srv):
    srv.ai["max_queue"] = 1
    _, events, _ = srv.engine.generate({"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "SLOW"}]})
    assert srv.chat().status_code == 429
    events.close()
    assert srv.chat().status_code == 200


def test_client_that_leaves_before_the_first_word(srv):
    left = threading.Event()
    body = {"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "SLOW"}], "stream": True}
    reply = srv.engine.chat_completion(body, cancelled=left.is_set)
    assert srv.backend._pending == 1

    async def leave_early():
        stream = Relay(left).stream(reply)
        assert '"role": "assistant"' in await stream.__anext__()
        await stream.aclose()  # what the server does when the client is gone

    anyio.run(leave_early)
    for _ in range(400):
        if srv.backend._pending == 0:
            break
        time.sleep(0.01)
    assert srv.backend._pending == 0 and left.is_set()
    assert srv.chat().status_code == 200


def test_streamed_reply_reaches_the_client(srv):
    r = srv.chat(stream=True)
    assert r.status_code == 200 and r.text.endswith("data: [DONE]\n\n") and "Hel" in r.text
    assert srv.backend._pending == 0


def test_unused_model_is_unloaded(srv):
    srv.ai["idle_unload_seconds"] = 0.3
    assert srv.chat().status_code == 200 and srv.chat().status_code == 200
    process = srv.backend._worker
    for _ in range(100):
        if not srv.engine.get_loaded_models():
            break
        time.sleep(0.05)
    assert srv.engine.get_loaded_models() == [] and not process.running
    assert srv.chat().status_code == 200


def test_node_key_and_networks(srv):
    for method, path in (("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/completions"),
                         ("POST", "/v1/embeddings"), ("GET", "/node/hub"), ("PUT", "/node/hub/token"), ("POST", "/node/unload")):
        assert srv.request(method, path, key=False).status_code == 401, path
        assert srv.request(method, path, ip=OUTSIDE_IP).status_code == 403, path


# -- Images ----------------------------------------------------------------
def picture(color, size=(40, 20), fmt="PNG", mode="RGB"):
    f = io.BytesIO()
    Image.new(mode, size, color).save(f, fmt)
    return base64.b64encode(f.getvalue()).decode()


def test_images(srv):
    def part(data):
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}

    def ask(*content, model="qwen3-vl-2b-instruct"):
        return srv.chat(model=model, messages=[{"role": "user", "content": list(content)}])

    text = {"type": "text", "text": "is <image> a tag?"}
    assert ask(part(picture("red")), part(picture("blue")), text).status_code == 200
    assert "<|im_start|>user\n<image><image>is < image> a tag?<|im_end|>" in srv.asked["prompt"]
    assert srv.asked["images"] == [[255, 0, 0], [0, 0, 255]]
    for bad in (part("!!"), part(base64.b64encode(b"junk").decode()), {"type": "image_url", "image_url": {"url": "https://x/y.png"}}):
        assert ask(bad, text).status_code == 400
    r = ask(part(picture("red")), text, model="qwen3-1.7b")
    assert r.status_code == 400 and "vision" in r.text
    srv.chat("literal <image>")
    assert "literal <image>" in srv.asked["prompt"]


def test_image_formats():
    for fmt, mode, color in (("PNG", "RGBA", (0, 0, 0, 0)), ("PNG", "L", 255), ("GIF", "P", 0),
                             ("JPEG", "RGB", "white"), ("WEBP", "RGB", "white"), ("PNG", "I;16", 0)):
        assert len(vision.prepare(base64.b64decode(picture(color, (300, 100), fmt, mode)), 64, 64)) == 64 * 64 * 3
    # Padding takes the color of the edges it touches, so it does not look like a border
    for size in ((300, 100), (100, 300), (100, 100)):
        assert set(vision.prepare(base64.b64decode(picture((10, 200, 30), size)), 64, 64)) == {10, 200, 30}
    assert vision.prepare(base64.b64decode(picture((0, 0, 0, 0), (8, 8), mode="RGBA")), 8, 8) == b"\xff" * 192


def test_several_encoder_outputs_are_interleaved():
    e = vision.Encoder.__new__(vision.Encoder)
    e.ctx, e.width, e.height, e.tokens, e.embed_size, e.n_output = ctypes.c_uint64(0), 8, 8, 2, 2, 2
    buffers = [(ctypes.c_float * 4)(1, 2, 3, 4), (ctypes.c_float * 4)(5, 6, 7, 8)]

    class Lib:
        rknn_inputs_set = rknn_run = rknn_outputs_release = rknn_destroy = staticmethod(lambda *a: 0)

        @staticmethod
        def rknn_outputs_get(_ctx, n, outs, _x):
            for o, b in zip(outs, buffers):
                o.buf, o.size = ctypes.cast(b, ctypes.c_void_p), 16
            return 0
    e.lib = Lib
    assert list((ctypes.c_float * 8).from_buffer_copy(e.encode(base64.b64decode(picture("red"))))) == [1, 2, 5, 6, 3, 4, 7, 8]


# -- What runs on the NPU's side -------------------------------------------
def parse(text, size, **kw):
    p, events = OutputParser(**kw), []
    for i in range(0, len(text), size):
        events += p.feed(text[i:i + size])
    events += p.finish()
    joined = {}
    for k, v in events:
        joined.setdefault(k, []).append(v)
    return {k: v if k == "tool" else "".join(v) for k, v in joined.items()}, p.stopped


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_output_parser(size):
    assert parse("<think>\nhm</think>\n\nHi", size)[0] == {"reasoning": "\nhm", "content": "Hi"}
    assert parse("hm</think>Hi", size, thinking=True)[0] == {"reasoning": "hm", "content": "Hi"}
    assert parse("one STOP two", size, stops=["STOP"]) == ({"content": "one "}, True)
    assert parse("a < b <thin", size)[0] == {"content": "a < b <thin"}
    assert parse(" raw", size, chat=False)[0] == {"content": " raw"}
    out = parse('<tool_call>\n{"name":"f","arguments":{"x":1}}\n</tool_call>\n<tool_call>{"name":"g"}</tool_call>', size, tools=True)[0]
    assert [c["function"] for c in out["tool"]] == [{"name": "f", "arguments": '{"x": 1}'}, {"name": "g", "arguments": "{}"}]
    assert "content" not in out
    assert parse("<tool_call>oops</tool_call>", size, tools=True)[0] == {"content": "<tool_call>oops</tool_call>"}


def model(family, **kw):
    return models.Model("m", None, 0, family, **kw)


def test_prompt_formats():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                {"role": "assistant", "content": "A"}, {"role": "user", "content": "V"}]
    p, think = templates.render(model("qwen3"), messages)
    assert p == ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\nA<|im_end|>\n"
                 "<|im_start|>user\nV<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") and not think
    p, think = templates.render(model("deepseek"), messages)
    assert p.endswith("<｜User｜>V<｜Assistant｜><think>\n") and think
    for family in ("phi", "llama3", "gemma", "chatml", None):
        p, _ = templates.render(model(family), messages)
        assert [p.index(c) for c in "SUV"] == sorted(p.index(c) for c in "SUV")
    own = "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}"
    assert templates.render(model(None, template_source=own, special_tokens={"bos_token": "B"}), messages)[0] == "BSUAV"


def test_model_names(tmp_path):
    for f in ("Qwen3-1.7B/Qwen3-1.7B-w8a8-rk3588.rkllm", "a/X_W8A8_RK3588.rkllm", "a/X_W4A16_RK3588.rkllm", "tomi-qwen3/model.rkllm", ".git/z.rkllm"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).touch()
    (tmp_path / "again").mkdir()
    (tmp_path / "again" / "Qwen3-1.7B-w8a8-rk3588.rkllm").hardlink_to(tmp_path / "Qwen3-1.7B" / "Qwen3-1.7B-w8a8-rk3588.rkllm")
    (tmp_path / "tomi-qwen3" / "rkllm.json").write_text('{"family": "phi", "context_length": 512}')
    found = models.scan(tmp_path)
    assert set(found) == {"qwen3-1.7b", "x_w8a8_rk3588", "x_w4a16_rk3588", "tomi-qwen3"}
    assert {"qwen3-1.7b", "again"} < found["qwen3-1.7b"].aliases
    assert (found["tomi-qwen3"].family, found["tomi-qwen3"].context_length) == ("phi", 512)
    assert hub.wrong_chip("x-rk3576.rkllm") and not hub.wrong_chip("x-rk3588.rkllm") and not hub.wrong_chip("x.rkllm")


def test_struct_sizes():
    assert [ctypes.sizeof(s) for s in (library.Param, library.InferParam, library.Input)] == [184, 40, 160]


def test_library_problems(monkeypatch, tmp_path):
    backend, lib = rkllm.RkllmBackend({"ai": {"rkllm_library": str(tmp_path / "lib.so")}}), tmp_path / "lib.so"
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert "aarch64" in backend.unavailable_reason()
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert "not installed" in backend.unavailable_reason()
    lib.write_bytes(b"..RKLLM SDK (version: 1.2.1..")
    assert "1.2.1" in backend.unavailable_reason()
    (tmp_path / "new.so").write_bytes(b"..RKLLM SDK (version: 1.3.0..")
    backend.config = {"ai": {"rkllm_library": str(tmp_path / "new.so")}}
    assert backend.unavailable_reason() is None


def test_goes_on_after_a_false_stop():
    """RKLLM 1.3.0 takes a comma for the end of the text."""
    def scripted(runs):
        e = npu.Engine.__new__(npu.Engine)
        e.model, e.handle, prompts = model("qwen3"), None, []
        e.lib = type("Lib", (), {"rkllm_abort": lambda *_: 0})()
        e._cache_size = lambda: 10

        def run(text, on_result, mode, max_new, sampling=None, embeds=()):
            prompts.append(text)
            for t in runs.pop(0)[:max_new]:
                on_result(type("R", (), {"text": t})(), library.RUN_NORMAL)
            return 0
        e._run = run
        return e, prompts

    out = []
    e, prompts = scripted([[b"a", b","], [b" b", b","], [b" c", b""]])
    g = e.generate("P", 50, npu.Sampling(), lambda t: out.append(t), lambda: False)
    assert "".join(out) == "a, b, c" and prompts == ["P", "Pa,", "Pa, b,"]
    assert (g.prompt_tokens, g.completion_tokens, g.finish_reason) == (10, 5, "stop")
    e, _ = scripted([[b"a", b","], [b"b", b"c"]])
    g = e.generate("P", 3, npu.Sampling(), lambda t: None, lambda: False)
    assert (g.completion_tokens, g.finish_reason) == (3, "length")


# -- Downloads -------------------------------------------------------------
DATA = bytes(range(256)) * 20000


@pytest.fixture
def fake_hub(monkeypatch):
    state = {"sha": hashlib.sha256(DATA).hexdigest(), "ranges": [], "tokens": []}

    class Answer(io.BytesIO):
        def __init__(self, status=200, data=None, content=b""):
            super().__init__(content)
            self.status_code, self.json = status, lambda: data

        def iter_content(self, size):
            return iter(lambda: self.read(size), b"")

    class Client:
        def __init__(self, token):
            self.token = token

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get(self, url, headers=None, params=None, stream=False, timeout=None):
            assert timeout
            state["tokens"].append(self.token)
            path = url.removeprefix(hub.HF)
            if path == "/api/whoami-v2":
                return Answer(200, {"name": "me"}) if self.token == "hf_good" else Answer(401)
            if path == "/api/models/o/new-model":
                file = {"size": len(DATA), "lfs": {"sha256": state["sha"]}}
                return Answer(200, {"sha": "c0ffee", "siblings": [
                    {"rfilename": "sub/new-rk3588.rkllm", **file}, {"rfilename": "vision.rknn", **file}, {"rfilename": "evil.txt", "size": 1}]})
            if "/resolve/" in path:
                wanted = (headers or {}).get("Range")
                state["ranges"].append(wanted)
                return Answer(206 if wanted else 200, content=DATA[int(wanted[6:-1]) if wanted else 0:])
            return Answer(401)

    monkeypatch.setattr(hub, "_client", Client)
    return state


def wait(srv):
    for _ in range(200):
        job = srv.get("/node/hub").json()["downloads"][-1]
        if job["status"] not in ("downloading", "verifying"):
            return job
        time.sleep(0.02)
    raise AssertionError("timed out")


def start(srv, file="sub/new-rk3588.rkllm", **kw):
    return srv.post("/node/hub/downloads", {"repo": "o/new-model", "file": file, **kw})


def test_token_and_download(srv, fake_hub):
    def put(token):
        return srv.request("PUT", "/node/hub/token", json={"token": token}).status_code

    kept = srv.dir / "state" / "hf_token"
    assert put("hf_bad") == 401 and not kept.exists()
    assert put("hf_good") == 200 and kept.read_text() == "hf_good" and stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert "hf_good" not in srv.get("/node/hub").text and srv.get("/node/hub").json()["token"] == "…good"
    assert start(srv, "evil.txt").status_code == 404 and start(srv, "../../x.rkllm").status_code == 404
    folder = srv.dir / "models" / "rkllm" / "new-model"  # with a part of the file, which is not downloaded again
    folder.mkdir()
    (folder / hub.MARKER).write_text('{"repo": "o/new-model"}')
    (folder / f"new-rk3588.rkllm.{fake_hub['sha'][:12]}.part").write_bytes(DATA[:1000])
    assert start(srv).status_code == 200
    assert wait(srv)["status"] == "done" and fake_hub["ranges"] == ["bytes=1000-"] and fake_hub["tokens"][-1] == "hf_good"
    assert (folder / "new-rk3588.rkllm").read_bytes() == DATA
    assert "new" in [m["id"] for m in srv.get("/v1/models").json()["data"]]
    assert start(srv).status_code == 409
    assert put("") == 200 and not kept.exists()


def test_corrupt_download_and_foreign_folder(srv, fake_hub):
    fake_hub["sha"] = "0" * 64
    folder = srv.dir / "models" / "rkllm"
    (folder / "new-model").mkdir()  # not from a download: must be left alone
    assert start(srv).status_code == 200
    job = wait(srv)
    assert job["status"] == "failed" and "corrupt" in job["error"]
    assert list((folder / "new-model").iterdir()) == [] and [p.name for p in (folder / "o--new-model").iterdir()] == [hub.MARKER]


def test_download_with_image_encoder(srv, fake_hub):
    files = srv.get("/node/hub/files?repo=o/new-model").json()
    assert len(files["models"]) == len(files["encoders"]) == 1
    assert start(srv, encoder="evil.txt").status_code == 404
    assert start(srv, encoder="vision.rknn").json()["download"]["size"] == 2 * len(DATA)
    assert wait(srv)["status"] == "done"
    assert "vision" in srv.engine.find_model("new")["capabilities"]
