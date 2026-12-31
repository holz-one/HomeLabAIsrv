"""The hub's Batch API: files, batches, and the runner that sends their requests when nodes have time."""

import asyncio
import json
import threading
import time
from datetime import datetime, timedelta

from hubkit import model

from homelab_ai.hub import batches

CHAT = model("Qwen3-1.7B", backend="rkllm", capabilities=["completion"], aliases=["qwen3-1.7b"])
EMBED = model("nomic-embed-text", capabilities=["embedding"])


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def lines(*requests, url="/v1/chat/completions"):
    return "".join(json.dumps({"custom_id": cid, "method": "POST", "url": url, "body": body}) + "\n" for cid, body in requests)


def chat(text, model_name="local/qwen3-1.7b"):
    return {"model": model_name, "messages": [{"role": "user", "content": text}]}


def upload(c, key, text, purpose="batch", name="in.jsonl"):
    return c.post("/v1/files", headers=auth(key), data={"purpose": purpose}, files={"file": (name, text.encode())})


def start(c, key, text, endpoint="/v1/chat/completions", **extra):
    file = upload(c, key, text)
    assert file.status_code == 200, file.text
    made = c.post("/v1/batches", headers=auth(key), json={"input_file_id": file.json()["id"], "endpoint": endpoint,
                                                         "completion_window": "24h", **extra})
    assert made.status_code == 200, made.text
    return made.json()


def wait_for(c, key, batch_id, *statuses, timeout=15):
    end = time.time() + timeout
    while True:
        b = c.get(f"/v1/batches/{batch_id}", headers=auth(key)).json()
        if b["status"] in statuses or time.time() > end:
            assert b["status"] in statuses, b
            return b
        time.sleep(0.05)


def content(c, key, file_id):
    r = c.get(f"/v1/files/{file_id}/content", headers=auth(key))
    assert r.status_code == 200, r.text
    return [json.loads(x) for x in r.text.splitlines()]


def wake(lab):
    lab.client.portal.call(lab.hub.runner.wake.set)


# -- Files --------------------------------------------------------------------------------
def test_files(lab):
    key, other = lab.app_key(), lab.app_key("other")
    with lab.running() as c:
        r = upload(c, key, lines(("a", chat("hi"))), name="../../my batch.jsonl")
        assert r.status_code == 200, r.text
        f = r.json()
        assert f["object"] == "file" and f["purpose"] == "batch" and f["filename"] == "my batch.jsonl" and f["id"].startswith("file-")
        assert c.get(f"/v1/files/{f['id']}", headers=auth(key)).json()["bytes"] == f["bytes"]
        assert c.get(f"/v1/files/{f['id']}/content", headers=auth(key)).text == lines(("a", chat("hi")))
        listed = c.get("/v1/files", headers=auth(key)).json()
        assert [x["id"] for x in listed["data"]] == [f["id"]] and listed["has_more"] is False
        # another key sees none of it
        assert c.get(f"/v1/files/{f['id']}", headers=auth(other)).status_code == 404
        assert c.get(f"/v1/files/{f['id']}/content", headers=auth(other)).status_code == 404
        assert c.get("/v1/files", headers=auth(other)).json()["data"] == []
        assert c.delete(f"/v1/files/{f['id']}", headers=auth(other)).status_code == 404
        assert upload(c, key, "x", purpose="fine-tune").status_code == 400
        assert c.post("/v1/files", headers=auth(key), json={"purpose": "batch"}).status_code == 400
        assert c.delete(f"/v1/files/{f['id']}", headers=auth(key)).json() == {"id": f["id"], "object": "file", "deleted": True}
        assert c.get(f"/v1/files/{f['id']}", headers=auth(key)).status_code == 404
        assert c.get("/v1/files").status_code == 401


def test_files_have_a_size_limit(lab):
    lab.cfg["hub"]["max_file_mb"] = 1
    key = lab.app_key()
    with lab.running() as c:
        r = upload(c, key, "x" * (1024 * 1024 + 1))
        assert r.status_code == 413 and "max_file_mb" in r.json()["error"]["message"]
        assert c.get("/v1/files", headers=auth(key)).json()["data"] == []


# -- Batches ------------------------------------------------------------------------------
def test_a_batch_runs_and_its_replies_come_back(lab):
    key = lab.app_key()
    node = lab.add_node("npu", [CHAT])
    with lab.running() as c:
        b = start(c, key, lines(("one", chat("1")), ("two", {**chat("2"), "stream": True}), ("three", chat("3"))),
                  metadata={"job": "test"})
        assert b["status"] == "in_progress" and b["request_counts"]["total"] == 3 and b["metadata"] == {"job": "test"}
        assert b["expires_at"] - b["created_at"] == 24 * 3600
        done = wait_for(c, key, b["id"], "completed")
        assert done["request_counts"] == {"total": 3, "completed": 3, "failed": 0}
        assert done["error_file_id"] is None and done["completed_at"] and done["finalizing_at"]
        out = content(c, key, done["output_file_id"])
        assert [x["custom_id"] for x in out] == ["one", "two", "three"]
        assert all(x["response"]["status_code"] == 200 and x["error"] is None for x in out)
        assert out[0]["response"]["body"]["choices"][0]["message"]["content"] == "Hello!"
        assert out[0]["response"]["body"]["model"] == "local/qwen3-1.7b"
        assert not any(call.get("stream") for call in node.calls)  # a batch's requests aren't streamed
        assert [call["messages"][0]["content"] for call in node.calls] == ["1", "2", "3"]
        out_file = c.get(f"/v1/files/{done['output_file_id']}", headers=auth(key)).json()
        assert out_file["purpose"] == "batch_output" and out_file["expires_at"]
        listed = c.get("/v1/batches", headers=auth(key)).json()
        assert [x["id"] for x in listed["data"]] == [b["id"]]
        rows = lab.requests()
        assert len(rows) == 3 and {r["batch_id"] for r in rows} == {b["id"]} and all(r["status"] == 200 for r in rows)
        with lab.conn() as conn:  # the requests themselves are gone once the files are made
            assert conn.execute("SELECT count(*) AS n FROM batch_items").fetchone()["n"] == 0


def test_embedding_batches(lab):
    key = lab.app_key()
    lab.add_node("cpu", [EMBED])
    with lab.running() as c:
        b = start(c, key, lines(("e1", {"model": "nomic-embed-text", "input": ["a", "b"]}), url="/v1/embeddings"),
                  endpoint="/v1/embeddings")
        done = wait_for(c, key, b["id"], "completed")
        [out] = content(c, key, done["output_file_id"])
        assert len(out["response"]["body"]["data"]) == 2


def test_a_bad_input_file_fails_the_batch(lab):
    key = lab.app_key()
    with lab.running() as c:
        text = (lines(("a", chat("1")), ("a", chat("2"))) + "not json\n" + lines(("b", chat("3")), url="/v1/embeddings")
                + json.dumps({"custom_id": "c", "method": "GET", "url": "/v1/chat/completions", "body": chat("4")}) + "\n"
                + json.dumps({"method": "POST", "url": "/v1/chat/completions", "body": chat("5")}) + "\n"
                + lines(("d", {"messages": []})))
        b = start(c, key, text)
        assert b["status"] == "failed" and b["failed_at"] and b["request_counts"]["total"] == 0
        assert [(e["code"], e["line"]) for e in b["errors"]["data"]] == [
            ("duplicate_custom_id", 2), ("invalid_json_line", 3), ("invalid_url", 4), ("invalid_method", 5),
            ("missing_required_parameter", 6), ("invalid_request", 7)]
        assert start(c, key, "\n\n")["errors"]["data"][0]["code"] == "empty_file"
        file_id = upload(c, key, lines(("a", chat("1")))).json()["id"]
        for wrong, param in (({"endpoint": "/v1/images"}, "endpoint"), ({"completion_window": "2d"}, "completion_window"),
                             ({"completion_window": "999h"}, "completion_window"), ({"input_file_id": "file-nope"}, "input_file_id"),
                             ({"metadata": {"n": 1}}, "metadata")):
            r = c.post("/v1/batches", headers=auth(key), json={"input_file_id": file_id, "endpoint": "/v1/chat/completions", **wrong})
            assert r.status_code in (400, 404) and r.json()["error"]["param"] == param, (wrong, r.text)
        long = c.post("/v1/batches", headers=auth(key), json={"input_file_id": file_id, "endpoint": "/v1/chat/completions",
                                                              "completion_window": "72h"}).json()
        assert long["expires_at"] - long["created_at"] == 72 * 3600


def test_requests_that_fail_go_to_the_error_file(lab):
    key = lab.app_key(models=["local/*"])
    lab.add_node("npu", [CHAT])
    lab.add_vendor("claude", "anthropic")
    with lab.running() as c:
        b = start(c, key, lines(("ok", chat("1")), ("nope", chat("2", "local/no-such-model")),
                                ("vendor", chat("3", "claude/claude-opus-5-6"))))
        done = wait_for(c, key, b["id"], "completed")
        assert done["request_counts"] == {"total": 3, "completed": 1, "failed": 2}
        assert [x["custom_id"] for x in content(c, key, done["output_file_id"])] == ["ok"]
        errors = {x["custom_id"]: x for x in content(c, key, done["error_file_id"])}
        assert errors["nope"]["error"]["code"] == "model_not_found" and errors["nope"]["response"]["status_code"] == 404
        assert errors["vendor"]["error"]["code"] == "model_not_allowed"


def test_another_key_cant_see_or_cancel_a_batch(lab):
    key, other = lab.app_key(), lab.app_key("other")
    lab.add_node("npu", [CHAT])
    with lab.running() as c:
        b = start(c, key, lines(("a", chat("1"))))
        assert c.get(f"/v1/batches/{b['id']}", headers=auth(other)).status_code == 404
        assert c.post(f"/v1/batches/{b['id']}/cancel", headers=auth(other)).status_code == 404
        assert c.get("/v1/batches", headers=auth(other)).json()["data"] == []
        b2 = start(c, other, lines(("a", chat("1"))))
        assert c.post("/v1/batches", headers=auth(key), json={"input_file_id": b2["input_file_id"],
                                                              "endpoint": "/v1/chat/completions"}).status_code == 404
        wait_for(c, key, b["id"], "completed")


def test_interactive_requests_go_first(lab):
    key = lab.app_key()
    node = lab.add_node("npu", [CHAT])
    node.gate = asyncio.Event()
    with lab.running() as c:
        b = start(c, key, lines(*((f"b{i}", chat(f"batch {i}")) for i in range(3))))
        end = time.time() + 5
        while len(node.calls) < 1 and time.time() < end:
            time.sleep(0.02)
        assert len(node.calls) == 1 and lab.hub.runner.stats()["running"] == 1  # no more than the node's one slot
        reply = {}
        asker = threading.Thread(target=lambda: reply.update(r=c.post("/v1/chat/completions", headers=auth(key),
                                                                      json=chat("interactive"))))
        asker.start()
        while len(lab.hub.queue.waiting) < 1 and time.time() < end:
            time.sleep(0.02)
        lab.client.portal.call(node.gate.set)
        asker.join(10)
        assert reply["r"].status_code == 200
        wait_for(c, key, b["id"], "completed")
        assert [call["messages"][0]["content"] for call in node.calls] == ["batch 0", "interactive", "batch 1", "batch 2"]


def test_cancelling_a_batch(lab):
    key = lab.app_key()
    node = lab.add_node("npu", [CHAT])
    node.gate = asyncio.Event()
    with lab.running() as c:
        b = start(c, key, lines(*((f"b{i}", chat(f"batch {i}")) for i in range(3))))
        end = time.time() + 5
        while len(node.calls) < 1 and time.time() < end:
            time.sleep(0.02)
        r = c.post(f"/v1/batches/{b['id']}/cancel", headers=auth(key)).json()
        assert r["status"] == "cancelling" and r["cancelling_at"]
        lab.client.portal.call(node.gate.set)
        done = wait_for(c, key, b["id"], "cancelled")
        assert done["request_counts"] == {"total": 3, "completed": 1, "failed": 0} and done["cancelled_at"]
        assert [x["custom_id"] for x in content(c, key, done["output_file_id"])] == ["b0"]
        assert len(node.calls) == 1  # the rest were never sent
        assert c.post(f"/v1/batches/{b['id']}/cancel", headers=auth(key)).json()["status"] == "cancelled"


def test_the_batch_window_and_running_out_of_time(lab):
    now = datetime.now().astimezone()
    lab.cfg["hub"]["batch_window"] = f"{(now + timedelta(hours=2)):%H:%M}-{(now + timedelta(hours=3)):%H:%M}"
    key = lab.app_key()
    node = lab.add_node("npu", [CHAT])
    with lab.running() as c:
        b = start(c, key, lines(("a", chat("1")), ("b", chat("2"))))
        wake(lab)
        time.sleep(0.3)
        assert node.calls == [] and lab.hub.runner.stats()["open"] is False
        assert c.get("/hub/status", headers=auth(key)).json()["batches"]["open"] is False
        with lab.conn() as conn:
            conn.execute("UPDATE batches SET expires_at = now() - interval '1 second' WHERE id = %s", (b["id"],))
        wake(lab)
        done = wait_for(c, key, b["id"], "expired")
        assert done["request_counts"] == {"total": 2, "completed": 0, "failed": 2} and done["output_file_id"] is None
        assert {x["error"]["code"] for x in content(c, key, done["error_file_id"])} == {"batch_expired"}


def test_a_request_with_no_node_up_waits_for_one(lab):
    key = lab.app_key()
    node = lab.add_node("npu", [CHAT])
    with lab.running() as c:
        node.unreachable = True
        lab.refresh()
        b = start(c, key, lines(("a", chat("1"))))
        end = time.time() + 5
        while time.time() < end:
            with lab.conn() as conn:
                item = conn.execute("SELECT tries, not_before FROM batch_items").fetchone()
            if item["tries"]:
                break
            time.sleep(0.05)
        assert item["tries"] == 1 and item["not_before"]  # tried again later, not failed
        assert c.get(f"/v1/batches/{b['id']}", headers=auth(key)).json()["status"] == "in_progress"
        node.unreachable = False
        lab.refresh()
        with lab.conn() as conn:
            conn.execute("UPDATE batch_items SET not_before = NULL")
        wake(lab)
        assert wait_for(c, key, b["id"], "completed")["request_counts"]["completed"] == 1


def test_the_window_helpers():
    at = lambda h, m: datetime(2026, 1, 1, h, m)
    assert batches.in_window("", at(12, 0))
    assert batches.in_window("22:00-07:00", at(23, 0)) and batches.in_window("22:00-07:00", at(6, 59))
    assert not batches.in_window("22:00-07:00", at(7, 0)) and not batches.in_window("22:00-07:00", at(12, 0))
    assert batches.in_window("09:00-17:30", at(17, 29)) and not batches.in_window("09:00-17:30", at(8, 59))
    assert batches.window_hours("24h") == 24


def test_hub_batches_commands(lab, monkeypatch, capsys):
    from homelab_ai import config
    from homelab_ai.__main__ import main

    monkeypatch.setattr(config, "load", lambda *a: lab.cfg)
    key = lab.app_key("reports")
    now = datetime.now().astimezone()
    lab.cfg["hub"]["batch_window"] = f"{(now + timedelta(hours=2)):%H:%M}-{(now + timedelta(hours=3)):%H:%M}"
    with lab.running() as c:
        b = start(c, key, lines(("a", chat("1"))))
    assert main(["hub", "batches"]) == 0
    out = capsys.readouterr().out
    assert b["id"] in out and "reports" in out and "in_progress" in out and "0/1 done" in out
    assert main(["hub", "cancel-batch", b["id"]]) == 0
    assert "cancelling" in capsys.readouterr().out
    assert main(["hub", "cancel-batch", "batch_nope"]) == 1


def test_a_long_batch_for_a_busy_model_doesnt_hold_up_another(lab):
    key = lab.app_key()
    npu = lab.add_node("npu", [CHAT])
    lab.add_node("cpu", [EMBED])
    npu.gate = asyncio.Event()
    with lab.running() as c:
        long = start(c, key, lines(*((f"c{i}", chat(str(i))) for i in range(250))))  # more than one look takes
        quick = start(c, key, lines(("e", {"model": "nomic-embed-text", "input": "x"}), url="/v1/embeddings"),
                      endpoint="/v1/embeddings")
        assert wait_for(c, key, quick["id"], "completed")["request_counts"]["completed"] == 1
        assert c.get(f"/v1/batches/{long['id']}", headers=auth(key)).json()["request_counts"]["completed"] == 0
        c.post(f"/v1/batches/{long['id']}/cancel", headers=auth(key))
        lab.client.portal.call(npu.gate.set)
        assert wait_for(c, key, long["id"], "cancelled")["request_counts"]["completed"] == 1
