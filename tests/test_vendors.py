import json
from datetime import date
from decimal import Decimal

from hubkit import model

from homelab_ai.hub import db
from homelab_ai.hub.prices import Prices, Usage
from homelab_ai.hub.vendors import gemini

CHAT = model("Qwen3-1.7B", backend="rkllm", capabilities=["completion"], aliases=["qwen3-1.7b"])


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def sse(response):
    chunks = []
    for line in response.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            chunks.append(json.loads(line[6:]))
    return chunks


def ask(c, key, model, **extra):
    return c.post("/v1/chat/completions", headers=auth(key),
                  json={"model": model, "messages": [{"role": "system", "content": "Be brief."},
                                                     {"role": "user", "content": "Hello"}], **extra})


def test_vendor_models_need_a_key_that_names_them(lab):
    lab.add_vendor("claude", "anthropic")
    lab.add_node("npu", [CHAT])
    every_local, named = lab.app_key("local"), lab.app_key("named", models=["claude/*", "local/*"])
    with lab.running() as c:
        ids = [m["id"] for m in c.get("/v1/models", headers=auth(every_local)).json()["data"]]
        assert ids == ["local/qwen3-1.7b"]
        r = ask(c, every_local, "claude/claude-opus-5-6")
        assert r.status_code == 403 and "claude/*" in r.json()["error"]["message"]
        ids = [m["id"] for m in c.get("/v1/models", headers=auth(named)).json()["data"]]
        assert ids == ["claude/claude-opus-5-6", "claude/claude-unpriced-9", "local/qwen3-1.7b"]
        assert ask(c, named, "claude-opus-5-6").status_code == 404  # a vendor only when the request names it
        assert ask(c, named, "local/claude-opus-5-6").status_code == 404
        assert ask(c, named, "gemini/gemini-3.6-flash").json()["error"]["message"].startswith("The hub has no vendor account")
    assert not lab.vendors.anthropic.requests


def test_anthropic_chat_is_translated_and_costed(lab, caplog):
    lab.add_vendor("claude", "anthropic")
    key = lab.app_key(models=["claude/*"])
    with lab.running() as c:
        r = ask(c, key, "claude/claude-opus-5-6", temperature=0.2, top_p=0.9, stop="END", reasoning_effort="high",
                user="someone@example.com")
        assert r.status_code == 200 and r.headers["x-served-by"] == "claude"
        reply = r.json()
    sent = lab.vendors.anthropic.requests[0]
    assert sent["headers"]["x-api-key"] == "sk-ant-test-key" and sent["headers"]["anthropic-version"] == "2026-10-21"
    body = sent["body"]
    assert body["stream"] is True and body["model"] == "claude-opus-5-6" and body["max_tokens"] == 32000
    assert "temperature" not in body and "top_p" not in body  # API version 2026-10-21 refuses them
    assert body["system"] == "Be brief." and body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
    assert body["stop_sequences"] == ["END"] and body["output_config"] == {"effort": "high"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert "someone@example.com" not in json.dumps(body)  # the app's user field stays in the lab
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    message = reply["choices"][0]["message"]
    assert message["content"] == "Hello" and message["reasoning_content"] == "Hmm."
    assert reply["model"] == "claude/claude-opus-5-6" and reply["choices"][0]["finish_reason"] == "stop"
    assert reply["usage"]["prompt_tokens"] == 160 and reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 100
    row = lab.requests()[0]
    assert (row["target_kind"], row["target"], row["target_model"], row["model"]) == (
        "vendor", "claude", "claude-opus-5-6", "claude/claude-opus-5-6")
    assert (row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"], row["cache_write_tokens"]) == (160, 20, 100, 50)
    # 10 plain x $4 + 100 cached x $0.20 + 50 written x $5 + 20 out x $20, per million
    assert row["cost_usd"] == Decimal("0.00071000")


def test_anthropic_streams_tool_calls_and_takes_their_results(lab):
    lab.add_vendor("claude", "anthropic")
    key = lab.app_key(models=["claude/*"])
    lab.vendors.anthropic.tool = ("get_weather", {"city": "Paris", "unit": "C"})
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    with lab.running() as c:
        r = ask(c, key, "claude/claude-opus-5-6", stream=True, tools=tools, tool_choice="required",
                stream_options={"include_usage": True})
        chunks = sse(r)
        calls = [t for ch in chunks for choice in ch["choices"] for t in choice["delta"].get("tool_calls") or []]
        assert calls[0]["id"] == "toolu_01" and calls[0]["function"]["name"] == "get_weather"
        assert json.loads("".join(t["function"]["arguments"] for t in calls)) == {"city": "Paris", "unit": "C"}
        assert [ch["choices"][0]["finish_reason"] for ch in chunks if ch["choices"]][-1] == "tool_calls"
        assert chunks[-1]["usage"]["completion_tokens"] == 20 and all(ch["model"] == "claude/claude-opus-5-6" for ch in chunks)
        lab.vendors.anthropic.tool = None
        r = c.post("/v1/chat/completions", headers=auth(key), json={"model": "claude/claude-opus-5-6", "tools": tools, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Weather?"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBO"}}]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "toolu_01", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
                {"id": "toolu_02", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}}]},
            {"role": "tool", "tool_call_id": "toolu_01", "content": "12 C"},
            {"role": "tool", "tool_call_id": "toolu_02", "content": "18 C"}]})
        assert r.status_code == 200
    first, second = lab.vendors.anthropic.requests
    assert first["body"]["tool_choice"] == {"type": "any"} and first["body"]["tools"][0]["input_schema"]["type"] == "object"
    messages = second["body"]["messages"]
    assert messages[0]["content"][1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}
    assert [b["type"] for b in messages[1]["content"]] == ["tool_use", "tool_use"]
    assert messages[1]["content"][0]["input"] == {"city": "Paris"}
    assert messages[2] == {"role": "user", "content": [  # one turn for the round's results
        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "12 C"},
        {"type": "tool_result", "tool_use_id": "toolu_02", "content": "18 C"}]}


def test_vendor_errors_come_back_in_openais_form(lab):
    lab.add_vendor("claude", "anthropic")
    key = lab.app_key(models=["claude/*"])
    with lab.running() as c:
        lab.vendors.anthropic.fail = (429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}},
                                      {"retry-after": "7"})
        r = ask(c, key, "claude/claude-opus-5-6")
        assert r.status_code == 429 and r.headers["retry-after"] == "7"
        assert r.json()["error"] == {"message": "Anthropic: slow down", "type": "rate_limit_error", "code": None}
        lab.vendors.anthropic.fail = (529, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}, {})
        assert ask(c, key, "claude/claude-opus-5-6", stream=True).status_code == 503
    rows = lab.requests()
    assert [r["status"] for r in rows] == [429, 503] and rows[0]["cost_usd"] is None


def test_a_vendor_key_that_is_refused_takes_the_account_down(lab):
    lab.add_vendor("claude", "anthropic", key="sk-ant-wrong")
    key = lab.app_key(models=["claude/*"])
    with lab.running() as c:
        status = c.get("/hub/status", headers=auth(key)).json()["nodes"][0]
        assert status["vendor"] == "anthropic" and not status["up"] and "invalid x-api-key" in status["error"]
        assert ask(c, key, "claude/claude-opus-5-6").status_code == 404


def test_gemini_chat_keeps_thought_signatures_and_embeds(lab):
    lab.add_vendor("gemini", "gemini")
    key = lab.app_key(models=["gemini/*"])
    fake = lab.vendors.gemini
    fake.tool = ("lookup", {"q": "x"})
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    with lab.running() as c:
        r = ask(c, key, "gemini/gemini-3.6-flash", tools=tools, max_tokens=100, temperature=0.3, reasoning_effort="low")
        reply = r.json()
        call = reply["choices"][0]["message"]["tool_calls"][0]
        assert reply["choices"][0]["finish_reason"] == "tool_calls" and reply["choices"][0]["message"]["reasoning_content"] == "Planning."
        assert gemini.signature_of(call["id"]) == "sig/1+=="
        assert reply["usage"]["prompt_tokens"] == 30 and reply["usage"]["completion_tokens"] == 12
        fake.tool = None
        r = c.post("/v1/chat/completions", headers=auth(key), json={"model": "gemini/gemini-3.6-flash", "messages": [
            {"role": "user", "content": "Look x up"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": '{"found": 3}'}]})
        assert r.json()["choices"][0]["message"]["content"] == "Hi"
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "gemini/gemini-embedding-2", "input": ["ab", "abcd"]})
        assert [d["embedding"] for d in r.json()["data"]] == [[2.0, 1.0], [4.0, 1.0]]
    first, second, embed = fake.requests
    assert first["method"] == "streamGenerateContent" and first["query"] == {"alt": "sse"}
    assert first["headers"]["x-goog-api-key"] == "gemini-test-key"
    assert first["body"]["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert first["body"]["generationConfig"] == {"maxOutputTokens": 100, "temperature": 0.3, "thinkingConfig": {"thinkingLevel": "LOW"}}
    assert first["body"]["tools"] == [{"functionDeclarations": [{"name": "lookup", "description": "", "parametersJsonSchema": {"type": "object"}}]}]
    model_turn, result_turn = second["body"]["contents"][1:]
    assert model_turn == {"role": "model", "parts": [{"functionCall": {"name": "lookup", "args": {"q": "x"}}, "thoughtSignature": "sig/1+=="}]}
    assert result_turn == {"role": "user", "parts": [{"functionResponse": {"name": "lookup", "response": {"found": 3}}}]}
    assert embed["method"] == "batchEmbedContents" and embed["body"]["requests"][0]["model"] == "models/gemini-embedding-2"
    rows = lab.requests()
    expected = lab.hub.prices.cost("gemini", "gemini-3.6-flash", Usage(30, 12, 10), rows[0]["started_at"].date())
    assert rows[0]["cost_usd"] == expected and expected > 0
    assert rows[2]["endpoint"] == "embedding" and rows[2]["prompt_tokens"] == 6 and rows[2]["cost_usd"] > 0


def test_spending_caps(lab):
    lab.add_vendor("claude", "anthropic")
    capped = lab.app_key("capped", models=["claude/*"], usd_per_day=0.0005)
    with lab.running() as c:
        assert ask(c, capped, "claude/claude-opus-5-6").status_code == 200  # costs $0.00071: over the cap after it
        r = ask(c, capped, "claude/claude-opus-5-6")
        assert r.status_code == 429 and r.json()["error"]["code"] == "spending_cap"
        r = ask(c, capped, "claude/claude-unpriced-9")
        assert r.status_code == 403 and r.json()["error"]["code"] == "no_price"
        lab.hub.keys.spending.loaded_for = None  # a new day: read from the requests again
        assert lab.hub.usage.flush()
        lab.refresh()
        assert lab.hub.keys.spending.day[lab.hub.keys.keys[capped.split("_")[1]].id] == Decimal("0.00071")
    assert len(lab.vendors.anthropic.requests) == 1


def test_prices():
    prices = Prices()
    prices.update([{**row, "valid_from": date.fromisoformat(row["valid_from"])} for row in __import__(
        "homelab_ai.hub.prices", fromlist=["SEED"]).SEED])
    assert prices.find("anthropic", "claude-haiku-4-5-20251001")["model"] == "claude-haiku-4-5"  # a dated id
    assert prices.find("anthropic", "claude-opus-5-7") is None  # no guessing from claude-opus-5
    # Haiku 5.5 costs more past 100,000 prompt tokens, for the whole request
    assert prices.cost("anthropic", "claude-haiku-5-5", Usage(100_000, 1000)) == Decimal("0.01050000")
    assert prices.cost("anthropic", "claude-haiku-5-5", Usage(100_001, 1000)) == Decimal("0.05250050")
    assert prices.cost("gemini", "gemini-3.6-flash", Usage(1_000_000, 0), date(2026, 12, 31)) == Decimal("0.75")
    assert prices.cost("gemini", "gemini-3.6-flash", Usage(1_000_000, 0), date(2027, 1, 1)) == Decimal("1.5")


def test_vendor_commands(lab, tmp_path, monkeypatch, capsys):
    from homelab_ai import __main__ as cli
    from homelab_ai import config
    monkeypatch.setattr(config, "load", lambda: lab.cfg)
    monkeypatch.setattr(cli, "_check_vendor", lambda kind, key, base_url: f"answers ({kind}, ...{key[-4:]})")
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO("sk-ant-a-key-1234\n"))
    assert cli.main(["hub", "add-vendor", "claude", "--kind", "anthropic", "--parallel", "2"]) == 0
    out = capsys.readouterr().out
    assert "answers (anthropic, ...1234)" in out and "sk-ant-a-key" not in out
    assert cli.main(["hub", "set-price", "anthropic", "claude-new", "--input", "1.5", "--output", "7"]) == 0
    assert cli.main(["hub", "prices", "--model", "claude-new"]) == 0
    assert "claude-new" in capsys.readouterr().out
    assert cli.main(["app", "new", "spender", "--model", "claude/*", "--usd-per-month", "20"]) == 0
    assert cli.main(["app", "list"]) == 0
    assert "$20.0000/month" in capsys.readouterr().out
    assert cli.main(["hub", "add-node", "claude", "http://x.test:8801"]) == 2  # the name is the vendor's
    with lab.conn() as conn:
        assert db.vendors(conn)[0]["max_parallel"] == 2
        assert db.vendors(conn, lab.master)[0]["key"] == "sk-ant-a-key-1234"
        raw = conn.execute("SELECT key_enc::text FROM vendor_accounts").fetchone()["key_enc"]
        assert "sk-ant" not in raw


def test_a_phase_4_database_is_brought_up_to_date(postgres):
    conn = db.connect(postgres.new_database())
    with conn.transaction():
        conn.execute("CREATE TABLE schema_version (version int NOT NULL)")
        conn.execute("INSERT INTO schema_version VALUES (1)")
        conn.execute(db.MIGRATIONS[0])
        conn.execute("INSERT INTO app_keys (id, name, hash) VALUES ('1a2b3c4d', 'old', 'x')")
    with conn:
        db.migrate(conn)
        db.migrate(conn)  # twice changes nothing
        assert conn.execute("SELECT version FROM schema_version").fetchone()["version"] == len(db.MIGRATIONS)
        old = db.app_keys(conn)[0]
        assert old["name"] == "old" and old["usd_per_day"] is None
        assert any(r["model"] == "claude-opus-5-6" for r in db.prices(conn))
    conn.close()


def test_deepseek_chat_streams_through_and_costs_by_the_hour(lab):
    lab.add_vendor("deepseek", "deepseek")
    key = lab.app_key(models=["deepseek/*"])
    fake = lab.vendors.deepseek
    with lab.running() as c:
        ids = [m["id"] for m in c.get("/v1/models", headers=auth(key)).json()["data"]]
        assert ids == ["deepseek/deepseek-flash", "deepseek/deepseek-v4-pro"]
        r = ask(c, key, "deepseek/deepseek-flash", stream=True, max_completion_tokens=500, user="someone@example.com")
        chunks = sse(r)
        assert "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks if ch["choices"]) == "Hi there"
        assert "".join(ch["choices"][0]["delta"].get("reasoning_content") or "" for ch in chunks if ch["choices"]) == "Let me think."
        assert all(ch["model"] == "deepseek/deepseek-flash" for ch in chunks)
        reply = ask(c, key, "deepseek/deepseek-v4-pro").json()
        assert reply["choices"][0]["message"]["reasoning_content"] == "Let me think."
        assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 800
        r = c.post("/v1/embeddings", headers=auth(key), json={"model": "deepseek/deepseek-flash", "input": "x"})
        assert r.status_code == 400 and "no embedding models" in r.json()["error"]["message"]
    sent = fake.requests[0]["body"]
    assert sent["max_tokens"] == 500 and "max_completion_tokens" not in sent and "user" not in sent
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert "x-hub-app" not in {k.lower() for k in fake.requests[0]["headers"]}  # stays inside the hub
    rows = lab.requests()
    assert (rows[0]["prompt_tokens"], rows[0]["cached_tokens"], rows[0]["completion_tokens"]) == (1000, 800, 100)
    at = rows[0]["started_at"]
    expected = lab.hub.prices.cost("deepseek", "deepseek-flash", Usage(1000, 100, 800), at)
    assert rows[0]["cost_usd"] == expected and expected > 0


def test_deepseek_peak_hours_cost_double():
    from datetime import UTC, datetime

    from homelab_ai.hub.prices import SEED, peak
    prices = Prices()
    prices.update([{**row, "valid_from": date.fromisoformat(row["valid_from"])} for row in SEED])
    usage = Usage(1_000_000, 1_000_000, 0)
    off = prices.cost("deepseek", "deepseek-flash", usage, datetime(2027, 1, 4, 5, 0, tzinfo=UTC))   # a Monday, 05:00
    on = prices.cost("deepseek", "deepseek-flash", usage, datetime(2027, 1, 4, 7, 30, tzinfo=UTC))   # 07:30
    weekend = prices.cost("deepseek", "deepseek-flash", usage, datetime(2027, 1, 2, 7, 30, tzinfo=UTC))
    assert (off, on, weekend) == (Decimal("0.75"), Decimal("1.5"), Decimal("0.75"))
    assert peak("1-5 01:00-04:00 06:00-10:00", datetime(2027, 1, 8, 9, 59, tzinfo=UTC))
    assert not peak("1-5 01:00-04:00 06:00-10:00", datetime(2027, 1, 8, 10, 0, tzinfo=UTC))


def test_the_hub_puts_reasoning_back_for_apps_that_drop_it(lab):
    lab.add_vendor("deepseek", "deepseek")
    one, other = lab.app_key("one", models=["deepseek/*"]), lab.app_key("other", models=["deepseek/*"])
    fake = lab.vendors.deepseek
    fake.tool = ("call_7", "lookup", {"q": "x"})
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    with lab.running() as c:
        call = ask(c, one, "deepseek/deepseek-flash", tools=tools).json()["choices"][0]["message"]["tool_calls"][0]
        fake.tool, fake.reasoning = None, "Second thoughts."
        dropped = {"role": "assistant", "content": None, "tool_calls": [call]}  # what many apps send back
        later = [{"role": "user", "content": "Look x up"}, dropped, {"role": "tool", "tool_call_id": "call_7", "content": "3"}]
        reply = c.post("/v1/chat/completions", headers=auth(one), json={
            "model": "deepseek/deepseek-flash", "tools": tools, "messages": later}).json()
        c.post("/v1/chat/completions", headers=auth(one), json={"model": "deepseek/deepseek-flash", "tools": tools,
               "messages": [*later, {"role": "assistant", "content": reply["choices"][0]["message"]["content"]},
                            {"role": "user", "content": "Thanks"}]})
        c.post("/v1/chat/completions", headers=auth(other), json={
            "model": "deepseek/deepseek-flash", "tools": tools, "messages": later})
    second, third, fourth = (r["body"]["messages"] for r in fake.requests[1:])
    assert second[1]["reasoning_content"] == "Let me think."
    assert third[1]["reasoning_content"] == "Let me think." and third[3]["reasoning_content"] == "Second thoughts."
    assert "reasoning_content" not in fourth[1]  # another app's key doesn't get it


def test_kimi_fixes_and_cache_writes(lab):
    lab.add_vendor("kimi", "kimi")
    key = lab.app_key(models=["kimi/*"])
    fake = lab.vendors.kimi
    fake.headers = {"Msh-Usage-Cache-Write-Tokens-1h": "100"}
    with lab.running() as c:
        r = ask(c, key, "kimi/kimi-k3.1-pro", temperature=0.2, top_p=0.5, n=1, max_tokens=300, reasoning_effort="medium")
        assert r.status_code == 200 and r.json()["usage"]["prompt_tokens_details"]["cache_write_1h_tokens"] == 100
        assert ask(c, key, "kimi/kimi-k3.2-flash").status_code == 200
        r = ask(c, key, "kimi/kimi-k3.2-flash", stop=["a", "b", "c", "d", "e", "f"])
        assert r.status_code == 400 and "5 stop" in r.json()["error"]["message"]
        r = c.post("/v1/chat/completions", headers=auth(key), json={"model": "kimi/kimi-k3.2-flash", "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]})
        assert r.status_code == 400 and "data: URLs" in r.json()["error"]["message"]
        fake.fail = (429, {"error": {"type": "exceeded_current_quota_error", "message": "Account balance is insufficient"}})
        r = ask(c, key, "kimi/kimi-k3.2-flash")
        assert r.status_code == 429 and r.json()["error"]["type"] == "exceeded_current_quota_error"
    pro, flash = fake.requests[0]["body"], fake.requests[1]["body"]
    assert not {"temperature", "top_p", "n", "max_tokens"} & set(pro)
    assert pro["max_completion_tokens"] == 300 and pro["reasoning_effort"] == "high"  # 3.1 takes low, high, max
    assert flash["reasoning_effort"] == "high"  # the hub's default: Kimi's own is max
    assert len(fake.requests) == 3  # the refused ones never left the hub
    row = lab.requests()[0]
    assert (row["cached_tokens"], row["cache_write_tokens"], row["cache_write_1h_tokens"]) == (600, 200, 100)
    assert row["cost_usd"] is None  # kimi-k3.1-pro's price isn't known yet


def test_balances_show_in_hub_vendors(lab):
    import asyncio

    import httpx

    from homelab_ai.hub import vendors

    async def balance(kind):
        transport = vendors.VendorTransport(lab.vendors)
        adapter = transport.adapters[kind]
        async with httpx.AsyncClient(transport=lab.vendors) as client:
            return await adapter.balance_of(client, vendors.Account("x", kind), f"{kind}-test-key")
    assert asyncio.run(balance("deepseek")) == "9.50 USD"
    assert asyncio.run(balance("kimi")) == "4.25 USD"
