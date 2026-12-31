import pytest
from starlette.testclient import TestClient

from homelab_ai import config, keys
from homelab_ai.hub.app import create_app as create_hub
from homelab_ai.node.app import create_app as create_node

LAB = "192.168.1.0/24"
LAB_IP = "192.168.1.50"
OUTSIDE_IP = "203.0.113.40"


def make_cfg(tmp_path, **ai):
    """Settings for a test node: its own folders, the example lab network, and no backend that depends on this machine."""
    return config.validate(config._merge(config.DEFAULTS, {
        "node": {"name": "testnode", "key_file": str(tmp_path / "state" / "node_key.json"), "models_dir": str(tmp_path / "models"),
                 "allowed_cidrs": [LAB, *config.LOCAL_CIDRS], "ai": {"backends": ["huggingface"], **ai}},
        "hub": {"allowed_cidrs": [LAB, *config.LOCAL_CIDRS]},
    }))


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


@pytest.fixture
def node_key(cfg):
    key, record = keys.new_key("node")
    keys.write_record(config.resolve(cfg["node"]["key_file"]), record)
    return key


@pytest.fixture
def node(cfg):
    def client(ip=LAB_IP):
        return TestClient(create_node(cfg), client=(ip, 40000))
    return client


@pytest.fixture
def hub(cfg):
    def client(ip=LAB_IP):
        return TestClient(create_hub(cfg), client=(ip, 40000))
    return client


class Node:
    """A node with real backends, and a client that sends its key."""

    def __init__(self, tmp_path, **ai):
        self.cfg = make_cfg(tmp_path, **ai)
        self.key, record = keys.new_key("node")
        keys.write_record(config.resolve(self.cfg["node"]["key_file"]), record)
        self.app = create_node(self.cfg)
        self.engine = self.app.engine
        self.ai = self.cfg["node"]["ai"]  # changes here reach the backends at once

    def client(self, ip=LAB_IP, key=True):
        headers = {"Authorization": f"Bearer {self.key}"} if key else {}
        return TestClient(self.app, client=(ip, 40000), headers=headers)

    def request(self, method, path, ip=LAB_IP, key=True, **kw):
        return self.client(ip, key).request(method, path, **kw)

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, body, **kw):
        return self.request("POST", path, json=body, **kw)


@pytest.fixture
def make_node(tmp_path):
    made = []

    def make(**ai):
        made.append(Node(tmp_path, **ai))
        return made[-1]
    yield make
    for n in made:
        n.engine.unload_all()


# -- The hub -------------------------------------------------------------------------
@pytest.fixture(scope="session")
def postgres():
    from hubkit import Postgres
    server = Postgres()
    yield server
    server.stop()


@pytest.fixture
def lab(tmp_path, postgres):
    """A hub with a database of its own, ready for fake nodes and app keys (tests/hubkit.py)."""
    from hubkit import Lab
    cfg = make_cfg(tmp_path)
    cfg["hub"].update(database=postgres.new_database(), master_key_file=str(tmp_path / "state" / "hub_master.key"),
                      node_check_seconds=3600, queue_timeout_seconds=5)
    return Lab(cfg, cfg["hub"]["database"])
