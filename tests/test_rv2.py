"""The ONNX (rv2) backend through a node, with stand-ins for the model runtimes, so no RV2 is needed."""

import base64
import importlib.util
import json
import platform
import struct
import types
from pathlib import Path

import pytest
from conftest import OUTSIDE_IP

from homelab_ai.backends import BACKENDS, backend_names, rv2

# Stands in for onnxruntime_genai in the process of a chat model
GENAI = """
import os, time

print("a message of the library itself")

class Model:
    def __init__(self, path):
        if os.path.exists(path + "/broken"):
            raise RuntimeError("broken model")

class Tokenizer:
    def __init__(self, model):
        pass
    def encode(self, text):
        return [ord(c) for c in text]
    def create_stream(self):
        return self
    def decode(self, token):
        return chr(token) if token > 1 else "\\ufffd"

class GeneratorParams:
    def __init__(self, model):
        pass
    def set_search_options(self, **options):
        pass

class Generator:
    def __init__(self, model, params):
        text = "".join(map(chr, params.input_ids))
        if "crash" in text:
            os._exit(1)
        self.slow = "slow" in text
        self.pending = [ord(c) for c in "hello"]
    def is_done(self):
        return not self.pending
    def compute_logits(self):
        if self.slow and len(self.pending) < 5:
            time.sleep(30)
    def generate_next_token(self):
        self.token = self.pending.pop(0)
    def get_next_tokens(self):
        return [self.token]
"""

TOKENIZERS = """
from types import SimpleNamespace

class Tokenizer:
    @staticmethod
    def from_file(path):
        assert path.endswith("vectors/tokenizer.json")
        return SimpleNamespace(no_padding=lambda: None, no_truncation=lambda: None,
                               encode=lambda text: SimpleNamespace(ids=[ord(c) for c in text] + [1]))
"""

ONNXRUNTIME = """
from types import SimpleNamespace
import numpy as np

class InferenceSession:
    def __init__(self, path, providers):
        assert path.endswith("vectors/model.onnx")

    def get_inputs(self):
        return [SimpleNamespace(name=n, shape=s) for n, s in (
            ("input_ids", ["b", "s"]), ("attention_mask", ["b", "t"]), ("past_key_values.0.key", ["b", 1, "p", 1]))]

    def run(self, outputs, inputs):
        # The vector of a text is (3, 4, how many tokens it has, its last token); earlier rows must not be used
        assert outputs == ["logits"] and inputs["past_key_values.0.key"].shape == (1, 1, 0, 1)
        tokens = inputs["input_ids"]
        assert inputs["attention_mask"].shape == tokens.shape
        output = np.zeros((1, tokens.size, 4), np.float32)
        output[0, -1] = 3, 4, tokens.size, tokens[0, -1]
        return [output]
"""


@pytest.fixture
def chat(make_node, monkeypatch, tmp_path):
    (tmp_path / "packages").mkdir()
    for name, code in (("onnxruntime_genai", GENAI), ("tokenizers", TOKENIZERS), ("onnxruntime", ONNXRUNTIME)):
        (tmp_path / "packages" / f"{name}.py").write_text(code)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "packages"))
    monkeypatch.setattr(rv2, "og", types.SimpleNamespace())
    model_dir = tmp_path / "models" / "rv2" / "Org" / "tiny"
    model_dir.mkdir(parents=True)
    (model_dir / "genai_config.json").write_text("{}")
    node = make_node(backends=["rv2"])

    def _post(ip="192.168.1.50", key=True, **body):
        body.setdefault("messages", [{"role": "user", "content": "hi"}])
        return node.post("/v1/chat/completions", body, ip=ip, key=key)

    _post.node = node
    return _post


def test_chat_completion(chat):
    for model in ("Org/tiny", "tiny"):
        r = chat(model=model)
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "hello"
        assert r.json()["usage"]["completion_tokens"] == 5
        assert r.json()["model"] == "Org/tiny"
    assert chat.node.engine.get_loaded_models() == ["Org/tiny"]
    assert chat.node.post("/node/unload", {}).json()["unloaded"] == 1


def test_end_token_is_not_part_of_the_reply(chat, tmp_path):
    settings = tmp_path / "models" / "rv2" / "Org" / "tiny" / "genai_config.json"
    for end in (ord("o"), [1, ord("o")]):
        settings.write_text(json.dumps({"model": {"eos_token_id": end}}))
        assert chat(model="tiny").json()["choices"][0]["message"]["content"] == "hell"


def _say(text):
    return [{"role": "user", "content": text}]


def test_chat_model_that_stops_is_loaded_again(chat):
    r = chat(model="tiny", messages=_say("crash"))
    assert r.status_code == 503 and "stopped" in r.text
    assert chat.node.engine.get_loaded_models() == []
    assert chat(model="tiny").status_code == 200


def test_chat_model_that_cannot_load(chat, tmp_path):
    (tmp_path / "models" / "rv2" / "Org" / "tiny" / "broken").touch()
    r = chat(model="tiny")
    assert r.status_code == 503 and "broken model" in r.text


def test_chat_stops_when_nobody_reads_it(chat, monkeypatch):
    engine = chat.node.engine
    backend = engine._backends["rv2"]
    options = {"max_tokens": 9, "context_length": 900, "temperature": 0, "repetition_penalty": 1}
    reply = backend.chat(engine.find_model("tiny"), _say("slow"), options, {})
    assert next(reply) == "h"
    monkeypatch.setattr(rv2, "CHAT_WAIT_SECONDS", 0.1)
    r = chat(model="tiny")  # meanwhile, another chat isn't kept waiting for ever
    assert r.status_code == 503 and "busy" in r.text
    assert engine.get_loaded_models() == ["Org/tiny"]
    reply.close()
    assert engine.get_loaded_models() == []
    assert chat(model="tiny").status_code == 200


def test_unloading_ends_a_chat(chat):
    engine = chat.node.engine
    options = {"max_tokens": 9, "context_length": 900, "temperature": 0, "repetition_penalty": 1}
    reply = engine._backends["rv2"].chat(engine.find_model("tiny"), _say("slow"), options, {})
    next(reply)
    assert engine.unload_all() == 1
    with pytest.raises(RuntimeError, match="unloaded"):
        next(reply)


def test_chat_that_is_too_long(chat):
    r = chat(model="tiny", messages=_say("x" * 3000))
    assert r.status_code == 503 and "default_context_length" in r.text
    assert chat(model="tiny").status_code == 200


def test_chat_completion_streams(chat):
    r = chat(model="tiny", stream=True)
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text.count("data: {") == 7 and r.text.count('"content"') == 6  # who writes, five letters, how it ended
    assert '"finish_reason": "stop"' in r.text
    assert r.text.endswith("data: [DONE]\n\n")


def test_chat_errors(chat):
    assert chat().status_code == 400
    assert chat(model="missing").status_code == 404
    assert chat(model="tiny", ip=OUTSIDE_IP).status_code == 403
    assert chat(model="tiny", key=False).status_code == 401
    assert chat.node.request("POST", "/v1/chat/completions", content=b"not json").status_code == 400


@pytest.fixture
def embed(chat, tmp_path):
    model_dir = tmp_path / "models" / "rv2" / "claude" / "vectors"
    model_dir.mkdir(parents=True)
    (model_dir / "genai_config.json").write_text(json.dumps({"model": {"vocab_size": 4, "eos_token_id": 1, "context_length": 10}}))

    def _post(**body):
        return chat.node.post("/v1/embeddings", body)

    _post.node = chat.node
    _post.chat = chat
    return _post


def test_openai_embeddings(embed):
    r = embed(model="vectors", input=["hey", "x" * 50]).json()
    assert [(d["index"], d["embedding"]) for d in r["data"]] == [(0, [3, 4, 4, 1]), (1, [3, 4, 10, 1])]  # long text cut, with its end marker
    assert r["usage"] == {"prompt_tokens": 14, "total_tokens": 14}
    r = embed(model="claude/vectors", input="hey", encoding_format="base64").json()
    assert struct.unpack("<4f", base64.b64decode(r["data"][0]["embedding"])) == (3, 4, 4, 1)
    r = embed(model="vectors", input="hey", dimensions=2).json()
    assert r["data"][0]["embedding"] == [pytest.approx(0.6), pytest.approx(0.8)]


def test_models_say_what_they_are_for(embed):
    models = {m["id"]: m for m in embed.node.get("/v1/models").json()["data"]}
    assert models["Org/tiny"]["capabilities"] == ["completion"]
    assert models["claude/vectors"]["capabilities"] == ["embedding"]
    assert models["claude/vectors"]["backend"] == "rv2" and models["claude/vectors"]["owned_by"] == "testnode"


def test_embedding_errors(embed):
    good = {"model": "vectors", "input": "hey"}
    for wrong in ({"model": None}, {"input": None}, {"input": []}, {"input": ["a", 1]}, {"input": [1, 2]},
                  {"dimensions": 0}, {"dimensions": True}, {"dimensions": "2"}):
        assert embed(**{**good, **wrong}).status_code == 400, wrong
    assert embed.node.post("/v1/embeddings", ["vectors"]).status_code == 400
    assert embed(model="missing", input="hey").status_code == 404
    r = embed(model="tiny", input="hey")
    assert r.status_code == 404 and "can't make embeddings" in r.text


def test_embedding_model_cannot_chat(embed):
    r = embed.chat(model="vectors")
    assert r.status_code == 404 and "can't chat" in r.text


def test_embedding_takes_limited_time(embed, monkeypatch):
    monkeypatch.setattr(rv2, "EMBED_SECONDS", 0)
    engine = embed.node.engine
    with engine._backends["rv2"]._load(engine.find_model("vectors"))._busy:  # another request is at work
        r = embed(model="vectors", input=["a", "b"])
    assert r.status_code == 503 and "0 of 2" in r.text
    assert embed(model="vectors", input="a").status_code == 200


def test_llama3_models_get_their_own_prompt_format(tmp_path):
    model, messages = {"directory_path": str(tmp_path)}, [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi "}]
    assert rv2.prompt_builder(model) is rv2.build_chatml_prompt
    (tmp_path / "tokenizer_config.json").write_text('{"chat_template": "<|start_header_id|>"}')
    assert rv2.prompt_builder(model)(messages) == (
        "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def test_models_dir_without_rv2_folder(tmp_path):
    (tmp_path / "Org" / "tiny").mkdir(parents=True)
    (tmp_path / "Org" / "tiny" / "genai_config.json").write_text("{}")
    models = BACKENDS["rv2"]({"storage": {"models_dir": str(tmp_path)}}).list_models()
    assert [m["id"] for m in models] == ["Org/tiny"]


# -- Choosing backends ---------------------------------------------------------
@pytest.mark.parametrize("machine,rockchip,ollama,ai,expected", [
    ("riscv64", False, False, {}, ["rv2"]),
    ("riscv64", False, True, {}, ["rv2", "ollama"]),
    ("aarch64", True, False, {"backends": "auto"}, ["rkllm"]),
    ("aarch64", False, True, {}, ["ollama"]),                               # an ARM board without a Rockchip NPU
    ("aarch64", True, False, {"ollama_url": "http://192.168.1.30:11434"}, ["rkllm", "ollama"]),
    ("x86_64", False, False, {}, ["huggingface"]),
    ("x86_64", False, True, {"backends": ["rv2", "nope"]}, ["rv2"]),
])
def test_backend_selection(monkeypatch, machine, rockchip, ollama, ai, expected):
    from homelab_ai import backends
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(backends, "is_rockchip", lambda: rockchip)
    monkeypatch.setattr(backends.shutil, "which", lambda name: "/usr/bin/ollama" if ollama else None)
    assert backend_names({"ai": ai}) == expected


def test_placeholder_says_so(make_node):
    node = make_node(backends=["huggingface"])
    status = node.get("/node/status").json()["backends"][0]
    assert not status["available"] and "not implemented" in status["reason"]
    assert node.post("/v1/chat/completions", {"model": "x", "messages": _say("hi")}).status_code == 404


# -- Converting models -------------------------------------------------------
@pytest.fixture
def converter():
    path = Path(__file__).parents[1] / "scripts" / "rv2" / "convert_model.py"
    spec = importlib.util.spec_from_file_location("convert_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_converter_only_runs_on_x86_64(converter, monkeypatch):
    assert converter.machine_problem("Linux", "x86_64", (3, 12)) is None
    for system, machine in (("Linux", "riscv64"), ("Linux", "aarch64"), ("Darwin", "x86_64"), ("Windows", "AMD64")):
        assert "Linux x86_64" in converter.machine_problem(system, machine, (3, 12))
    assert "Python" in converter.machine_problem("Linux", "x86_64", (3, 13))
    monkeypatch.setattr(platform, "machine", lambda: "riscv64")
    monkeypatch.setattr("sys.argv", ["convert_model.py", "qwen2.5:1.5b"])
    with pytest.raises(SystemExit, match="x86_64"):
        converter.main()


def test_converter_knows_what_fits(converter):
    assert converter.size_problem(6425, "bfloat16") is None  # llama3.2:3b
    assert "too big" not in (converter.size_problem(15200, "bfloat16") or "too big")  # qwen2.5:7b
    with pytest.raises(SystemExit, match="can't be converted"):
        converter.choose({"architectures": ["ViTForImageClassification"]})
