"""The hub's console: signing in with an admin key and an authenticator app, its pages, and the changes made from them."""

import base64
import re
import time

from hubkit import model

from homelab_ai.hub import db, totp

CHAT = model("Qwen3-1.7B", backend="rkllm", capabilities=["completion"], aliases=["qwen3-1.7b"])


class Admin:
    def __init__(self, lab, key, secret, key_id):
        self.lab, self.key, self.secret, self.id = lab, key, secret, key_id

    def code(self, fresh=True):
        """The code the phone shows now. fresh: let it be used again (a test signs in more often than every 30 s)."""
        if fresh:
            with self.lab.conn() as conn:
                conn.execute("UPDATE admin_keys SET totp_step = NULL WHERE id = %s", (self.id,))
        return totp.code(self.secret, int(time.time() // totp.STEP))


def admin_key(lab, name="sam"):
    with lab.conn() as conn:
        key, secret, row = db.new_admin_key(conn, lab.master, name)
    return Admin(lab, key, secret, row["id"])


def sign_in(c, admin, **extra):
    r = c.post("/console/login", data={"key": admin.key, "code": admin.code(), **extra}, follow_redirects=False)
    assert r.status_code == 303, r.text
    return r


def token(c, path="/console/keys"):
    return re.search(r'name="token" value="([0-9a-f]{32})"', c.get(path).text).group(1)


def test_one_time_codes():
    secret = base64.b32encode(b"12345678901234567890").decode()  # RFC 6238's test secret
    assert totp.code(secret, 59 // 30) == "287082" and totp.code(secret, 1111111109 // 30) == "081804"
    assert totp.verify(secret, "287 082", now=59) == 1
    assert totp.verify(secret, "287082", now=59 + 30) == 1      # a step late still counts
    assert totp.verify(secret, "287082", now=59 + 90) is None   # three steps late doesn't
    assert totp.verify(secret, "287082", after_step=1, now=59) is None  # used already
    assert totp.verify(secret, "28708", now=59) is None
    assert totp.uri(secret, "sam").startswith("otpauth://totp/HomeLabAIsrv%20hub:sam?secret=")


def test_signing_in(lab):
    admin = admin_key(lab)
    app = lab.app_key()
    with lab.running() as c:
        r = c.get("/console/nodes", follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/console/login?next=/console/nodes"
        page = c.get("/console/login")
        assert page.status_code == 200 and "default-src 'none'" in page.headers["content-security-policy"]
        assert page.headers["x-frame-options"] == "DENY" and page.headers["cache-control"] == "no-store"
        assert 'name="key"' in page.text and 'name="code"' in page.text
        assert c.post("/console/login", data={"key": "hladm_12345678_" + "x" * 43, "code": "123456"}).status_code == 401
        refused = c.post("/console/login", data={"key": app, "code": "123456"})
        assert refused.status_code == 401 and "app key" in refused.text
        assert c.post("/console/login", data={"code": admin.code()}).status_code == 401  # a code alone, on a new browser
        wrong = c.post("/console/login", data={"key": admin.key, "code": "000000" if admin.code() != "000000" else "111111"})
        assert wrong.status_code == 401 and "code" in wrong.text
        r = c.post("/console/login", data={"key": admin.key, "code": admin.code(), "next": "/console/usage"},
                   follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/console/usage"
        cookies = {h.split("=", 1)[0]: h.lower() for h in r.headers.get_list("set-cookie")}
        assert set(cookies) == {"hub_console"}  # not remembered: the box wasn't sent
        cookie = cookies["hub_console"]
        assert "httponly" in cookie and "samesite=strict" in cookie and "path=/console" in cookie
        assert "secure" not in cookie  # plain http here; over https (or Caddy's X-Forwarded-Proto) it is Secure
        assert admin.key.lower() not in cookie  # the cookie is a session, not the key
        replay = c.post("/console/login", data={"key": admin.key, "code": admin.code(fresh=False)})
        assert replay.status_code == 401 and "used already" in replay.text  # a code works once
        r = c.post("/console/login", data={"key": admin.key, "code": admin.code(), "next": "//elsewhere.example/x"},
                   follow_redirects=False)
        assert r.headers["location"] == "/console/"
        for path in ("/console/", "/console/usage?days=30", "/console/nodes", "/console/keys", "/console/prices",
                     "/console/batches", "/console/log"):
            page = c.get(path)
            assert page.status_code == 200 and "sam" in page.text, path
        assert c.get("/console/style.css").headers["content-type"].startswith("text/css")
        assert c.get("/v1/models").status_code == 401  # the console's cookie is no app key
        c.post("/console/logout", data={"token": token(c)})
        assert c.get("/console/", follow_redirects=False).status_code == 303
    with lab.conn() as conn:
        assert [r["action"] for r in conn.execute("SELECT action FROM console_log ORDER BY id")] == ["signed in", "signed in", "signed out"]
        stored = conn.execute("SELECT totp_enc FROM admin_keys").fetchone()["totp_enc"]
        assert admin.secret.encode() not in bytes(stored)  # encrypted with the master key


def test_a_remembered_browser_needs_only_a_code(lab):
    admin = admin_key(lab)
    with lab.running() as c:
        r = sign_in(c, admin, remember="on")
        browser = [h for h in r.headers.get_list("set-cookie") if h.startswith("hub_console_browser=")]
        assert browser and "max-age=2592000" in browser[0].lower() and "httponly" in browser[0].lower()
        c.post("/console/logout", data={"token": token(c)})
        page = c.get("/console/login").text
        assert "As <strong>sam</strong>" in page and 'name="key"' not in page
        assert c.post("/console/login", data={"code": admin.code()}, follow_redirects=False).status_code == 303
        log = c.get("/console/log").text
        assert "with a code, on a remembered browser" in log and "(this one)" in log
        browser_id = re.search(r'name="id" value="([0-9a-f]{12})"', log).group(1)
        c.post("/console/browsers", data={"token": token(c), "id": browser_id})
        c.post("/console/logout", data={"token": token(c)})
        assert c.post("/console/login", data={"code": admin.code()}).status_code == 401  # forgotten: the key again
        sign_in(c, admin, remember="on")
        c.post("/console/logout", data={"token": token(c), "forget": "on"})
        assert 'name="key"' in c.get("/console/login").text


def test_wrong_codes_for_an_admin_wait(lab):
    admin = admin_key(lab)
    with lab.running() as c:
        right = admin.code()
        wrong = "000000" if right != "000000" else "111111"
        for _ in range(5):
            assert c.post("/console/login", data={"key": admin.key, "code": wrong}).status_code == 401
        assert c.post("/console/login", data={"key": admin.key, "code": right}).status_code == 429


def test_a_new_phone(lab):
    admin = admin_key(lab)
    with lab.running() as c:
        sign_in(c, admin, remember="on")
        with lab.conn() as conn:
            secret = db.new_admin_totp(conn, lab.master, admin.id)
        assert c.get("/console/", follow_redirects=False).status_code == 303  # signed out, and the browser forgotten
        assert c.post("/console/login", data={"key": admin.key, "code": admin.code()}).status_code == 401  # the old phone
        admin.secret = secret
        sign_in(c, admin)


def test_revoking_an_admin_key_signs_it_out(lab):
    admin = admin_key(lab)
    with lab.running() as c:
        sign_in(c, admin, remember="on")
        assert c.get("/console/").status_code == 200
        with lab.conn() as conn:
            assert db.revoke_admin_key(conn, admin.id)
            assert conn.execute("SELECT count(*) AS n FROM console_devices").fetchone()["n"] == 0
        assert c.get("/console/", follow_redirects=False).status_code == 303
        assert c.post("/console/login", data={"key": admin.key, "code": admin.code()}).status_code == 401


def test_too_many_wrong_keys_wait(lab):
    with lab.running() as c:
        for _ in range(10):
            assert c.post("/console/login", data={"key": "nope"}).status_code == 401
        assert c.post("/console/login", data={"key": "nope"}).status_code == 429


def test_forms_need_the_sessions_token(lab):
    admin = admin_key(lab)
    lab.add_node("npu", [CHAT])
    with lab.running() as c:
        sign_in(c, admin)
        assert c.post("/console/nodes", data={"name": "npu", "do": "disable"}).status_code == 403
        assert c.post("/console/nodes", data={"name": "npu", "do": "disable", "token": "0" * 32}).status_code == 403
        assert c.post("/console/nodes", data={"name": "npu", "do": "disable", "token": token(c)},
                      headers={"Origin": "http://evil.example"}).status_code == 403
        with lab.conn() as conn:
            assert db.nodes(conn)[0]["enabled"] is True


def test_the_network_check_still_applies(lab):
    from starlette.testclient import TestClient
    with lab.running():
        assert TestClient(lab.app, client=("203.0.113.40", 40000)).get("/console/login").status_code == 403


def test_app_keys_from_the_console(lab):
    admin = admin_key(lab)
    lab.add_node("npu", [CHAT])
    with lab.running() as c:
        sign_in(c, admin)
        made = c.post("/console/keys", data={"token": token(c), "do": "new", "name": "notes", "models": "local/*, claude/*",
                                             "priority": "interactive", "rpm": "30", "usd_per_day": "2.50", "keep_bodies": "none"})
        assert made.status_code == 200
        app = re.search(r"hla_[0-9a-f]{8}_[A-Za-z0-9_-]{43}", made.text).group(0)
        assert c.get("/v1/models", headers={"Authorization": f"Bearer {app}"}).status_code == 200  # works at once
        with lab.conn() as conn:
            row = db.app_keys(conn)[0]
        assert row["models"] == ["local/*", "claude/*"] and row["rpm"] == 30 and float(row["usd_per_day"]) == 2.5
        assert app not in c.get("/console/keys").text  # shown once
        with lab.conn() as conn:
            logged = conn.execute("SELECT detail FROM console_log WHERE action = 'made app key'").fetchone()["detail"]
        assert logged["name"] == "notes" and "hla_" not in str(logged)

        r = c.post("/console/keys", data={"token": token(c), "do": "save", "id": row["id"], "models": "", "priority": "batch",
                                          "rpm": "", "max_parallel": "2", "usd_per_day": "", "usd_per_month": "10",
                                          "keep_bodies": "full"})
        assert "changed" in r.text
        found = lab.hub.keys.keys[row["id"]]
        assert (found.models, found.priority, found.rpm, found.max_parallel, found.usd_per_day, float(found.usd_per_month),
                found.keep_bodies) == ([], "batch", None, 2, None, 10.0, "full")
        bad = c.post("/console/keys", data={"token": token(c), "do": "save", "id": row["id"], "rpm": "lots"})
        assert "whole number" in bad.text
        bad = c.post("/console/keys", data={"token": token(c), "do": "save", "id": row["id"], "usd_per_day": "-1"})
        assert "above 0" in bad.text

        c.post("/console/keys", data={"token": token(c), "do": "revoke", "id": row["id"]})
        assert c.get("/v1/models", headers={"Authorization": f"Bearer {app}"}).status_code == 401


def test_nodes_vendors_prices_and_batches_from_the_console(lab):
    admin = admin_key(lab)
    lab.add_node("npu", [CHAT])
    lab.add_vendor("claude", "anthropic")
    app = lab.app_key()
    with lab.running() as c:
        sign_in(c, admin)
        page = c.get("/console/nodes").text
        assert "npu" in page and "claude" in page and "sk-ant-test-key" not in page and "...-key" in page
        c.post("/console/nodes", data={"token": token(c), "name": "npu", "do": "save", "priority": "7"})
        c.post("/console/nodes", data={"token": token(c), "name": "claude", "kind": "vendor", "do": "disable"})
        c.post("/console/nodes", data={"token": token(c), "name": "claude", "kind": "vendor", "do": "save", "max_parallel": "2"})
        assert "There is no node" in c.post("/console/nodes", data={"token": token(c), "name": "nope", "do": "save"}).text
        with lab.conn() as conn:
            assert db.nodes(conn)[0]["priority"] == 7
            vendor = db.vendors(conn)[0]
            assert vendor["enabled"] is False and vendor["max_parallel"] == 2

        r = c.post("/console/prices", data={"token": token(c), "kind": "kimi", "model": "kimi-k3.1-pro", "valid_from": "2026-12-01",
                                            "input": "2", "output": "8", "cache_read": "0.2"})
        assert "kimi-k3.1-pro" in r.text
        assert lab.hub.prices.find("kimi", "kimi-k3.1-pro") is not None
        assert "is needed" in c.post("/console/prices", data={"token": token(c), "kind": "kimi", "model": "x", "input": "1"}).text

        file_id = c.post("/v1/files", headers={"Authorization": f"Bearer {app}"}, data={"purpose": "batch"},
                         files={"file": ("in.jsonl", (b'{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions", '
                                                     b'"body": {"model": "local/nope"}}\n'))}).json()["id"]
        lab.cfg["hub"]["batch_window"] = "00:00-00:01" if lab.hub.runner.now().hour else "12:00-12:01"  # keep it waiting
        batch = c.post("/v1/batches", headers={"Authorization": f"Bearer {app}"},
                       json={"input_file_id": file_id, "endpoint": "/v1/chat/completions"}).json()
        assert batch["id"] in c.get("/console/batches").text
        r = c.post("/console/batches", data={"token": token(c, "/console/batches"), "id": batch["id"]})
        assert "cancelling" in r.text or "cancelled" in r.text

        log = c.get("/console/log").text
        for action in ("changed node", "changed vendor", "set price", "cancelled batch"):
            assert action in log


def test_admin_key_commands(lab, monkeypatch, capsys):
    from homelab_ai import config
    from homelab_ai.__main__ import main

    monkeypatch.setattr(config, "load", lambda *a: lab.cfg)
    assert main(["hub", "new-admin-key", "sam"]) == 0
    out = capsys.readouterr().out
    key = re.search(r"hladm_[0-9a-f]{8}_\S+", out).group(0)
    key_id = key.split("_")[1]
    secret = re.search(r"type this secret into the app: ([A-Z2-7 ]+)", out).group(1).replace(" ", "")
    assert "█" in out or "▀" in out or "▄" in out  # the QR code
    admin = Admin(lab, key, secret, key_id)
    assert main(["hub", "admin-keys"]) == 0
    listed = capsys.readouterr().out
    assert key_id in listed and "never signed in" in listed and key not in listed
    with lab.running() as c:
        sign_in(c, admin)
        assert main(["hub", "new-admin-code", key_id]) == 0
        assert "stops working" in capsys.readouterr().out
        assert c.get("/console/", follow_redirects=False).status_code == 303
        assert main(["hub", "revoke-admin-key", key_id]) == 0
    assert main(["hub", "revoke-admin-key", key_id]) == 1
