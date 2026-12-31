import pytest

from homelab_ai import config, keys
from homelab_ai.security import client_ip, in_networks


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def test_node_health_needs_no_key(node, node_key):
    r = node().get("/health")
    assert r.status_code == 200
    assert r.json()["role"] == "node" and r.json()["name"] == "testnode" and r.json()["key_set"]


def test_node_refuses_other_networks(node, node_key):
    r = node("203.0.113.40").get("/health")
    assert r.status_code == 403
    assert r.json()["error"]["type"] == "permission_error"
    assert node("203.0.113.40").get("/v1/models", headers=auth(node_key)).status_code == 403


@pytest.mark.parametrize("path", ["/v1/models", "/node/status"])
def test_node_needs_its_key(node, node_key, path):
    assert node().get(path).status_code == 401
    assert node().get(path).headers["www-authenticate"] == "Bearer"
    other, _ = keys.new_key("node")
    assert node().get(path, headers=auth(other)).status_code == 401
    assert node().get(path, headers=auth(node_key)).status_code == 200


def test_node_without_a_key_lets_nobody_in(node):
    assert node().get("/health").json()["key_set"] is False
    assert node().get("/v1/models", headers=auth("hln_00000000_" + "x" * 43)).status_code == 401


def test_node_status_and_models(node, node_key):
    status = node().get("/node/status", headers=auth(node_key)).json()
    assert status["key_id"] == keys.key_id(node_key)
    assert status["memory"]["total_mb"] > 0 and status["cpus"] > 0
    assert node().get("/v1/models", headers=auth(node_key)).json() == {"object": "list", "data": []}


def test_new_node_key_works_without_a_restart(node, node_key, cfg):
    client = node()
    assert client.get("/v1/models", headers=auth(node_key)).status_code == 200
    new, record = keys.new_key("node")
    keys.write_record(config.resolve(cfg["node"]["key_file"]), record)
    assert client.get("/v1/models", headers=auth(node_key)).status_code == 401
    assert client.get("/v1/models", headers=auth(new)).status_code == 200


def test_hub_health_needs_no_key_but_the_rest_an_app_key(hub, node_key):
    r = hub().get("/health")
    assert r.status_code == 200 and r.json()["role"] == "hub"
    assert hub().get("/v1/models", headers=auth(node_key)).status_code == 401
    assert hub("203.0.113.40").get("/health").status_code == 403


def test_networks():
    assert in_networks("192.168.1.7", ["192.168.1.0/24"])
    assert in_networks("::ffff:192.168.1.7", ["192.168.1.0/24"])
    assert not in_networks("192.168.2.7", ["192.168.1.0/24"])
    assert not in_networks("testclient", ["192.168.1.0/24"])


def test_forwarded_for_only_from_trusted_proxies():
    headers = [(b"x-forwarded-for", b"203.0.113.9, 192.168.1.9")]
    proxies = ["127.0.0.1/32"]
    assert client_ip({"client": ("127.0.0.1", 1), "headers": headers}, proxies) == "192.168.1.9"
    assert client_ip({"client": ("192.168.1.5", 1), "headers": headers}, proxies) == "192.168.1.5"
    assert client_ip({"client": ("127.0.0.1", 1), "headers": []}, proxies) == "127.0.0.1"


def test_websockets_are_refused(node, node_key):
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect), node().websocket_connect("/health", headers=auth(node_key)):
        pass
