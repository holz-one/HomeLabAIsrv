import asyncio
import json
from datetime import UTC

import pytest
from hubkit import model

from homelab_ai.hub import db
from homelab_ai.hub.queue import NoTarget, Queue, QueueTimeout
from homelab_ai.hub.registry import Target


def auth(key):
    return {"Authorization": f"Bearer {key}"}


EMBED = model("nomic-embed-text", capabilities=["embedding"])
CHAT = model("Qwen3-1.7B", backend="rkllm", capabilities=["completion", "tools"], aliases=["qwen3-1.7b"])


def sse(response):
    """The chunks of a streamed reply, and whether it ended with [DONE]."""
    data = [line[6:] for line in response.text.split("\n") if line.startswith("data: ")]
    return [json.loads(d) for d in data if d != "[DONE]"], data[-1:] == ["[DONE]"]


# -- Keys --------------------------------------------------------------------------
def test_app_keys(lab):
    key = lab.app_key()
    node = lab.add_node("cpu", [EMBED])
    with lab.running() as c:
        assert c.get("/health").json()["database"] == "ok"
        assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers=auth(node.key)).status_code == 401  # a node's key is no app key
        assert c.get("/v1/models", headers=auth(key)).status_code == 200
        with lab.conn() as conn:
            assert db.revoke_app_key(conn, db.app_keys(conn)[0]["id"])
        lab.refresh()
        assert c.get("/v1/models", headers=auth(key)).status_code == 401


def test_keys_are_kept_safe(lab):
    node = lab.add_node("cpu", [EMBED])
    lab.app_key()
    with lab.conn() as conn:
        stored = conn.execute("SELECT key_enc FROM nodes").fetchone()["key_enc"]
        assert node.key.encode() not in bytes(stored)
        assert db.nodes(conn, lab.master)[0]["key"] == node.key
        with pytest.raises(Exception):  # noqa: B017 - pgcrypto refuses a wrong master key
            db.nodes(conn, "not the master key")
        assert "hla_" not in json.dumps([dict(r) for r in db.app_keys(conn)], default=str)


# -- Models and routing ---------------------------------------------------------------
def test_models_of_every_node_as_one_list(lab):
    key = lab.app_key()
    lab.add_node("cpu", [EMBED])
    lab.add_node("npu", [CHAT, EMBED])
    with lab.running() as c:
        listed = {m["id"]: m for m in c.get("/v1/models", headers=auth(key)).json()["data"]}
        assert set(listed) == {"local/nomic-embed-text", "local/qwen3-1.7b"}
        assert sorted(listed["local/nomic-embed-text"]["nodes"]) == ["cpu", "npu"]
        assert listed["local/qwen3-1.7b"]["capabilities"] == ["completion", "tools"]
    with lab.conn() as conn:
        assert conn.execute("SELECT count(*) AS n FROM models").fetchone()["n"] == 3


def test_chat_goes_to_the_node_and_is_recorded(lab):
    key = lab.app_key("notes")
    npu = lab.add_node("npu", [CHAT])
    with lab.running() as c:
        for name in ("local/qwen3-1.7b", "qwen3-1.7b", "Qwen3-1.7B", "npu/qwen3-1.7b"):
            r = c.post("/v1/chat/completions", headers=auth(key), json={"model": name, "messages": [{"role": "user", "content": "Hi"}]})
            assert r.status_code == 200, r.text
            assert r.json()["model"] == "local/qwen3-1.7b"
            assert r.json()["choices"][0]["message"]["content"] == "Hello!"
            assert r.headers["x-served-by"] == "npu"
        assert npu.calls[0]["model"] == "Qwen3-1.7B"  # the node's own id
    rows = lab.requests()
    assert len(rows) == 4
    row = rows[0]
    assert (row["app_name"], row["endpoint"], row["model"], row["target"], row["status"]) == ("notes", "chat", "local/qwen3-1.7b", "npu", 200)
    assert (row["prompt_tokens"], row["completion_tokens"], row["finish_reason"], row["stream"]) == (7, 3, "stop", False)
    assert row["total_ms"] >= 0 and row["queue_ms"] >= 0 and str(row["client_ip"]) == "192.168.1.50"


def test_streaming(lab):
    key = lab.app_key()
    lab.add_node("npu", [CHAT])
    with lab.running() as c:
        body = {"model": "local/qwen3-1.7b", "messages": [{"role": "user", "content": "Hi"}], "stream": True}
        r = c.post("/v1/chat/completions", headers=auth(key), json=body)
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        chunks, done = sse(r)
        assert done and "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks if ch["choices"]) == "Hello!"
        assert all(not ch.get("usage") for ch in chunks)  # the hub asked for the usage, the app didn't
        assert {ch["model"] for ch in chunks} == {"local/qwen3-1.7b"}
        r = c.post("/v1/chat/completions", headers=auth(key), json={**body, "stream_options": {"include_usage": True}})
        assert sse(r)[0][-1]["usage"]["completion_tokens"] == 3
        r = c.post("/v1/completions", headers=auth(key), json={"model": "qwen3-1.7b", "prompt": "Once", "stream": True})
        assert "".join(ch["choices"][0].get("text") or "" for ch in sse(r)[0] if ch["choices"]) == "Hello!"
    row = lab.requests()[0]
    assert row["stream"] and row["status"] == 200 and row["completion_tokens"] == 3 and row["first_token_ms"] is not None


def test_embeddings(lab):
    key = lab.app_key()
    lab.add_node("cpu", [EMBED])
    with lab.running() as c:
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "nomic-embed-text", "input": ["a", "b"]})
        assert r.status_code == 200 and [d["embedding"][2] for d in r.json()["data"]] == [0.0, 1.0]
    row = lab.requests()[0]
    assert (row["endpoint"], row["prompt_tokens"], row["model"]) == ("embedding", 8, "local/nomic-embed-text")


def test_the_least_busy_node_and_the_order_set(lab):
    key = lab.app_key()
    lab.add_node("cpu", [EMBED], priority=200)
    lab.add_node("rv2", [EMBED], priority=10)
    with lab.running() as c:
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "nomic-embed-text", "input": "a"})
        assert r.headers["x-served-by"] == "rv2"


def test_a_node_that_is_down_is_passed_over(lab):
    key = lab.app_key()
    cpu = lab.add_node("cpu", [EMBED], priority=10)
    lab.add_node("rv2", [EMBED], priority=20)
    with lab.running() as c:
        cpu.unreachable = True  # goes away after the hub checked it
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "nomic-embed-text", "input": "a"})
        assert r.status_code == 200 and r.headers["x-served-by"] == "rv2"
        assert not lab.hub.registry.nodes["cpu"].up
        lab.network.nodes["rv2"].unreachable = True
        lab.refresh()
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "nomic-embed-text", "input": "a"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "no_node"
        assert c.get("/health").json()["nodes_up"] == 0
    rows = lab.requests()
    assert rows[0]["attempts"] == 2 and rows[0]["target"] == "rv2" and rows[1]["status"] == 503


def test_a_busy_node_is_passed_over(lab):
    key = lab.app_key()
    npu = lab.add_node("npu", [CHAT], priority=10)
    lab.add_node("npu2", [CHAT], priority=20)
    with lab.running() as c:
        npu.fail_status = 429
        r = c.post("/v1/chat/completions", headers=auth(key), json={"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "x"}]})
        assert r.status_code == 200 and r.headers["x-served-by"] == "npu2"
        lab.network.nodes["npu2"].fail_status = 503
        r = c.post("/v1/chat/completions", headers=auth(key), json={"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "x"}]})
        assert r.status_code in (429, 503)  # every node failed: the last one's answer is passed on
    assert lab.hub.queue.stats()["busy"] == {}


def test_an_app_that_leaves_frees_the_node(lab):
    lab.app_key()
    npu = lab.add_node("npu", [CHAT])
    body = {"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "x"}], "stream": True}
    with lab.running():
        app = next(iter(lab.hub.keys.keys.values()))

        async def leave_early(read):
            answer = await lab.hub.forwarder.open(app, "chat", body, None)
            if read:
                async for _ in answer.stream:
                    read -= 1
                    if read <= 0:
                        break
            await answer.stream.close()
            return lab.hub.queue.stats(), lab.hub.keys.running[app.id]

        assert lab.client.portal.call(leave_early, 2) == ({"waiting": 0, "busy": {}}, 0)
        assert lab.client.portal.call(leave_early, 0) == ({"waiting": 0, "busy": {}}, 0)  # never read at all
    rows = lab.requests()
    assert [r["status"] for r in rows] == [499, 499] and npu.calls


def test_a_full_node_makes_others_wait_then_429(lab):
    key = lab.app_key()
    lab.add_node("npu", [CHAT])
    lab.cfg["hub"]["queue_timeout_seconds"] = 1
    body = {"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "x"}]}
    with lab.running() as c:
        app = lab.hub.keys.find(key)
        npu = lab.network.nodes["npu"]

        async def two_at_once():
            npu.gate = asyncio.Event()
            first = asyncio.create_task(lab.hub.forwarder.open(app, "chat", body, None))
            await asyncio.sleep(0.05)
            assert lab.hub.queue.stats()["busy"] == {"npu/rkllm": 1}
            try:
                await lab.hub.forwarder.open(app, "chat", body, None)
            except Exception as e:  # noqa: BLE001
                second = (e.status, e.headers.get("Retry-After"))
            npu.gate.set()
            return (await first).status, second

        assert c.portal.call(two_at_once) == (200, (429, "10"))
    rows = lab.requests()
    assert sorted(r["status"] for r in rows) == [200, 429] and max(r["queue_ms"] for r in rows) >= 900


def test_refusals(lab):
    key = lab.app_key(models=["local/nomic-*"])
    lab.add_node("cpu", [EMBED, CHAT])
    with lab.running() as c:
        def chat(name):
            return c.post("/v1/chat/completions", headers=auth(key), json={"model": name, "messages": [{"role": "user", "content": "x"}]})
        assert chat("no-such-model").status_code == 404
        assert "no vendor account called claude" in chat("claude/claude-sonnet-5-6").json()["error"]["message"]
        assert chat("qwen3-1.7b").status_code == 403
        assert c.post("/v1/chat/completions", headers=auth(key), content=b"not json").status_code == 400
        assert c.post("/v1/chat/completions", headers=auth(key), json={"messages": []}).status_code == 400
        assert [m["id"] for m in c.get("/v1/models", headers=auth(key)).json()["data"]] == ["local/nomic-embed-text"]
    assert [r["status"] for r in lab.requests()] == [404, 404, 403, 400]


def test_requests_per_minute(lab):
    key = lab.app_key(rpm=2)
    lab.add_node("cpu", [EMBED])
    with lab.running() as c:
        codes = [c.post("/v1/embeddings", headers=auth(key), json={"model": "nomic-embed-text", "input": "a"}).status_code
                 for _ in range(3)]
        assert codes == [200, 200, 429]


def test_prompts_are_kept_only_when_the_key_says(lab):
    keeps, doesnt = lab.app_key("keeps", keep_bodies="full"), lab.app_key("doesnt")
    lab.add_node("npu", [CHAT])
    with lab.running() as c:
        for key in (keeps, doesnt):
            c.post("/v1/chat/completions", headers=auth(key), json={"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "secret"}]})
    lab.requests()
    with lab.conn() as conn:
        bodies = conn.execute("SELECT * FROM request_bodies").fetchall()
    assert len(bodies) == 1 and bodies[0]["request"]["messages"][0]["content"] == "secret"
    assert bodies[0]["reply"]["choices"][0]["message"]["content"] == "Hello!"


# -- Ollama's API -------------------------------------------------------------------------
def test_ollama_api(lab):
    key = lab.app_key()
    lab.add_node("npu", [CHAT, EMBED])
    with lab.running() as c:
        tags = c.get("/api/tags", headers=auth(key)).json()["models"]
        assert {t["name"] for t in tags} == {"qwen3-1.7b:latest", "nomic-embed-text:latest"}
        r = c.post("/api/chat", headers=auth(key), json={"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "Hi"}]})
        lines = [json.loads(line) for line in r.text.splitlines()]
        assert "".join(line["message"]["content"] for line in lines) == "Hello!"
        assert lines[-1]["done"] and lines[-1]["eval_count"] == 3
        r = c.post("/api/generate", headers=auth(key), json={"model": "qwen3-1.7b", "prompt": "Hi", "stream": False})
        assert r.json()["response"] == "Hello!" and r.json()["done"]
        r = c.post("/api/embed", headers=auth(key), json={"model": "nomic-embed-text:latest", "input": ["a", "b"]})
        assert len(r.json()["embeddings"]) == 2 and r.json()["prompt_eval_count"] == 8
        r = c.post("/api/embeddings", headers=auth(key), json={"model": "nomic-embed-text", "prompt": "a"})
        assert r.json()["embedding"] == [0.1, 0.2, 0.0]
        assert c.post("/api/chat", headers=auth(key), json={"model": "nope", "messages": [{"role": "user", "content": "x"}]}).status_code == 404
        assert c.get("/api/version", headers=auth(key)).json()["version"]
        assert c.get("/api/tags").status_code == 401
    assert {r["api"] for r in lab.requests()} == {"ollama"}


# -- The queue -------------------------------------------------------------------------------
def place(node, slots=1, priority=100):
    return Target(node, "ollama", "m", slots, priority)


def test_queue_waits_for_a_free_slot_in_order():
    async def main():
        q = Queue()
        targets = [place("a")]
        first = await q.acquire(lambda: targets)
        order = []

        async def wait(name, priority):
            got = await q.acquire(lambda: targets, priority)
            order.append(name)
            q.release(got)
        tasks = [asyncio.create_task(wait("batch", "batch")), asyncio.create_task(wait("interactive", "interactive"))]
        await asyncio.sleep(0.01)
        assert q.stats()["waiting"] == 2 and order == []
        q.release(first)
        await asyncio.gather(*tasks)
        assert order == ["interactive", "batch"] and q.stats() == {"waiting": 0, "busy": {}}
    asyncio.run(main())


def test_queue_spreads_by_slots_and_times_out():
    async def main():
        q = Queue()
        targets = [place("a", slots=2), place("b", slots=1, priority=1)]
        got = [await q.acquire(lambda: targets) for _ in range(3)]
        assert sorted(t.node for t in got) == ["a", "a", "b"]
        with pytest.raises(QueueTimeout):
            await q.acquire(lambda: targets, timeout=0.05)
        with pytest.raises(NoTarget):
            await q.acquire(list)
        assert (await q.acquire(lambda: [place("c")], avoid=frozenset({"c"}))).node == "c"  # the only place left
    asyncio.run(main())


def test_queue_frees_the_place_of_a_request_that_left():
    async def main():
        q = Queue()
        targets = [place("a")]
        first = await q.acquire(lambda: targets)
        waiting = asyncio.create_task(q.acquire(lambda: targets))
        await asyncio.sleep(0.01)
        waiting.cancel()
        await asyncio.sleep(0.01)
        q.release(first)
        assert q.stats() == {"waiting": 0, "busy": {}}
    asyncio.run(main())


# -- The database ------------------------------------------------------------------------------
def test_migrations_and_partitions(lab):
    from datetime import datetime
    with lab.conn() as conn:
        db.migrate(conn)  # again: nothing to do
        assert conn.execute("SELECT version FROM schema_version").fetchone()["version"] == len(db.MIGRATIONS)
        conn.execute(db.partition_sql("requests", datetime(2026, 12, 31, 23, 0, tzinfo=UTC)))
        conn.execute(db.partition_sql("requests", datetime(2027, 1, 1, tzinfo=UTC)))
        names = {r["relname"] for r in conn.execute("SELECT relname FROM pg_class WHERE relname LIKE 'requests_20%' AND relkind = 'r'")}
        assert {"requests_2026_12", "requests_2027_01"} <= names


def test_usage_waits_for_the_database(lab):
    from datetime import datetime

    from homelab_ai.hub.usage import UsageWriter
    writer = UsageWriter("postgresql://nobody@/nowhere?host=/nonexistent&connect_timeout=1")
    writer.start()
    writer.record({"started_at": datetime.now(UTC), "endpoint": "chat", "status": 200})
    assert writer.flush(10) and writer.written == 0
    writer.dsn = lab.dsn
    assert writer.flush(10)
    writer.stop()
    assert writer.written == 1


# -- Commands ---------------------------------------------------------------------------------
def test_commands(lab, tmp_path, monkeypatch, capsys):
    import io

    import yaml

    from homelab_ai import __main__ as cli
    from homelab_ai import keys
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"role": "hub", "hub": {k: lab.cfg["hub"][k] for k in ("database", "master_key_file")}}))
    monkeypatch.setenv("HOMELAB_AI_CONFIG", str(path))
    assert cli.main(["hub", "init"]) == 0  # the lab made the master key
    monkeypatch.setitem(lab.cfg["hub"], "master_key_file", str(tmp_path / "none.key"))
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump({"role": "hub", "hub": {"database": lab.dsn, "master_key_file": str(tmp_path / "x" / "m.key")}}))
    monkeypatch.setenv("HOMELAB_AI_CONFIG", str(other))
    assert cli.main(["hub", "init"]) == 1
    assert cli.main(["hub", "init", "--make-key"]) == 0 and (tmp_path / "x" / "m.key").stat().st_mode & 0o777 == 0o600
    monkeypatch.setenv("HOMELAB_AI_CONFIG", str(path))
    assert cli.main(["app", "new", "notes", "--model", "local/*", "--rpm", "30"]) == 0
    out = capsys.readouterr().out
    key = next(w for w in out.split() if w.startswith("hla_"))
    assert keys.key_id(key)
    assert cli.main(["app", "list"]) == 0
    listed = capsys.readouterr().out
    assert "notes" in listed and "30/min" in listed and key not in listed
    node_key, _ = keys.new_key("node")
    monkeypatch.setattr("sys.stdin", io.StringIO(node_key + "\n"))
    assert cli.main(["hub", "add-node", "cpu", "http://127.0.0.1:9"]) == 0
    assert "doesn't answer" in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", io.StringIO("not a key\n"))
    assert cli.main(["hub", "add-node", "cpu", "http://127.0.0.1:9"]) == 2
    assert cli.main(["hub", "set-node", "cpu", "--disable"]) == 0
    assert cli.main(["hub", "nodes"]) == 0 and "disabled" in capsys.readouterr().out
    assert cli.main(["hub", "usage"]) == 0
    assert cli.main(["app", "revoke", keys.key_id(key)]) == 0
    assert cli.main(["app", "revoke", keys.key_id(key)]) == 1
    assert cli.main(["hub", "remove-node", "cpu"]) == 0


# -- Embedding consistency ----------------------------------------------------------------------
def test_embedding_agreement(tmp_path):
    import random

    from homelab_ai.hub import consistency
    rng = random.Random(1)
    base = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(60)]
    assert consistency.agreement(base, [v[:] for v in base])["verdict"] == "same"
    noisy = [[x + rng.gauss(0, 0.05) for x in v] for v in base]
    close = consistency.agreement(base, noisy)
    assert close["verdict"] == "close" and 0.99 < close["cosine_mean"] < 0.999
    other = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(60)]
    assert consistency.agreement(base, other)["verdict"] == "different"
    assert consistency.agreement(base, [v[:32] for v in base])["verdict"] == "different"
    path = tmp_path / "t.jsonl"
    path.write_text('{"text": "a", "embedding": [1, 0]}\n\n{"text": "b", "embedding": [0, 1]}\n')
    assert consistency.read_texts(path) == (["a", "b"], [[1, 0], [0, 1]])
    (tmp_path / "t.txt").write_text("a\nb\nc\n")
    assert consistency.read_texts(tmp_path / "t.txt", limit=2) == (["a", "b"], None)


def test_queue_prefers_the_best_priority_until_it_is_full():
    async def main():
        q = Queue()
        targets = [place("slow", slots=4, priority=50), place("npu", slots=2, priority=10)]
        got = [(await q.acquire(lambda: targets)).node for _ in range(4)]
        assert got == ["npu", "npu", "slow", "slow"]  # busy as it is, the NPU goes first
    asyncio.run(main())


def other_model(text, i):  # vectors of a different model: at right angles to the fake nodes' own
    return [0.2, -0.1, 0.0]


def test_embedding_guard_keeps_a_node_that_differs_out_of_the_pool(lab):
    key = lab.app_key()
    lab.add_node("rv2", [EMBED], priority=10)
    odd = lab.add_node("cpu", [EMBED], priority=20)
    odd.vector = other_model
    with lab.running() as c:
        assert odd.calls[0]["input"] and odd.calls[0]["model"] == EMBED["id"]  # checked with the probes
        status = c.get("/hub/status", headers=auth(key)).json()["embedding_guard"]
        assert status["nomic-embed-text"]["rv2"] == "reference"
        assert status["nomic-embed-text"]["cpu"].startswith("differs (cosine")
        registry = lab.hub.registry
        assert [t.node for t in registry.targets("local/nomic-embed-text", embedding=True)] == ["rv2"]
        assert {t.node for t in registry.targets("local/nomic-embed-text")} == {"rv2", "cpu"}  # chat isn't guarded
        served = {c.post("/v1/embeddings", headers=auth(key), json={"model": "local/nomic-embed-text", "input": "a"}
                         ).headers["x-served-by"] for _ in range(3)}
        assert served == {"rv2"}
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "cpu/nomic-embed-text", "input": "a"})
        assert r.status_code == 200 and r.headers["x-served-by"] == "cpu"  # asked by name, it still answers
        listed = c.get("/v1/models", headers=auth(key)).json()["data"][0]
        assert listed["embedding_check"]["cpu"].startswith("differs")


def test_embedding_guard_goes_with_the_nodes_that_agree(lab):
    key = lab.app_key()
    odd = lab.add_node("npu", [EMBED], priority=1)  # the best priority, but alone in what it makes
    odd.vector = other_model
    lab.add_node("rv2", [EMBED], priority=10)
    lab.add_node("cpu", [EMBED], priority=20)
    with lab.running() as c:
        assert lab.hub.registry.embedding_report()["nomic-embed-text"] == {
            "npu": "differs (cosine 0.00)", "rv2": "reference", "cpu": "agrees"}
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "nomic-embed-text", "input": "a"})
        assert r.headers["x-served-by"] == "rv2"
        r = c.post("/v1/chat/completions", headers=auth(key), json={"model": "nomic-embed-text", "messages": []})
        assert r.headers["x-served-by"] == "npu"  # the guard is only for embeddings


def test_embedding_guard_checks_a_replaced_model_again(lab):
    key = lab.app_key()
    lab.add_node("rv2", [EMBED], priority=10)
    cpu = lab.add_node("cpu", [EMBED], priority=20)
    with lab.running() as c:
        assert lab.hub.registry.embedding_report()["nomic-embed-text"]["cpu"] == "agrees"
        cpu.vector = other_model
        cpu.models = [{**EMBED, "size_mb": 621.0}]  # another model copied in under the name
        lab.refresh()
        assert lab.hub.registry.embedding_report()["nomic-embed-text"]["cpu"].startswith("differs")
        cpu.unreachable = True
        lab.network.nodes["rv2"].unreachable = True
        lab.refresh()
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "nomic-embed-text", "input": "a"})
        assert r.status_code == 503


def test_embedding_guard_verdicts():
    from homelab_ai.hub import guard

    def check(*vectors, error=None):
        return guard.Check((), 0.0, [list(v) for v in vectors] if vectors else None, error)
    assert guard.verdicts([("a", None), ("b", check(error="it answered 500"))]) == {
        "a": "checking", "b": "check failed: it answered 500"}
    assert guard.verdicts([("a", check([1, 0])), ("b", check([0.99, 0.05])), ("c", check([1, 0, 0]))]) == {
        "a": "reference", "b": "agrees", "c": "differs (cosine -1.00)"}  # another size is another model
    assert guard.similarity([[1, 0], [0, 1]], [[1, 0], [1, 0]]) == 0.0  # the worst probe counts
