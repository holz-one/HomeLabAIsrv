import pytest
from starlette.testclient import TestClient

from homelab_ai import config, keys
from homelab_ai.hub.app import create_app as create_hub
from homelab_ai.node.app import create_app as create_node

LAB = "192.168.1.0/24"
LAB_IP = "192.168.1.50"


@pytest.fixture
def cfg(tmp_path):
    c = config.validate(config._merge(config.DEFAULTS, {"node": {"name": "testnode", "key_file": str(tmp_path / "node_key.json"),
                                                               "allowed_cidrs": [LAB, *config.LOCAL_CIDRS]},
                                                      "hub": {"allowed_cidrs": [LAB, *config.LOCAL_CIDRS]}}))
    return c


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
