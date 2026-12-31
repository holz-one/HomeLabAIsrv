import socket

import pytest

from homelab_ai import config
from homelab_ai.__main__ import main


def test_defaults_without_a_file(tmp_path):
    cfg = config.load(tmp_path / "missing.yaml")
    assert cfg["role"] == "node"
    assert cfg["node"]["name"] == socket.gethostname().split(".")[0]
    assert config.parse_listen(cfg["node"]["listen"]) == ("0.0.0.0", 8801)
    assert config.parse_listen(cfg["hub"]["listen"]) == ("0.0.0.0", 8800)


def test_example_file_is_valid():
    cfg = config.load(config.BASE_DIR / "config.example.yaml")
    assert cfg["node"]["allowed_cidrs"] == cfg["hub"]["allowed_cidrs"] == config.LOCAL_CIDRS  # nobody's own network


@pytest.mark.parametrize("text, problem", [
    ("role: router", "role"),
    ("node: {listen: '8801'}", "listen"),
    ("hub: {allowed_cidrs: ['192.168.1.0/33']}", "allowed_cidrs"),
    ("node: {trusted_proxies: 'everyone'}", "trusted_proxies"),
    ("- a list", "mapping"),
    ("hub: {batch_window: '10pm-7am'}", "batch_window"),
    ("hub: {batch_window: '07:00-07:00'}", "batch_window"),
    ("hub: {batch_parallel: 0}", "batch_parallel"),
])
def test_bad_settings_are_named(tmp_path, text, problem):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    with pytest.raises(config.ConfigError, match=problem):
        config.load(path)


def test_listen_forms():
    assert config.parse_listen("[::]:8801") == ("::", 8801)
    assert config.parse_listen(":8801") == ("0.0.0.0", 8801)
    with pytest.raises(config.ConfigError):
        config.parse_listen("0.0.0.0:70000")


def test_setup_writes_then_only_changes_the_role(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.yaml"
    monkeypatch.setenv("HOMELAB_AI_CONFIG", str(path))
    assert main(["setup", "--role", "node", "--name", "gpu-node"]) == 0
    cfg = config.load()
    assert (cfg["role"], cfg["node"]["name"]) == ("node", "gpu-node")
    path.write_text(path.read_text().replace('"0.0.0.0:8801"', '"0.0.0.0:9801"'))  # a change of the user's own
    assert main(["setup", "--role", "both"]) == 0
    cfg = config.load()
    assert (cfg["role"], cfg["node"]["name"], cfg["node"]["listen"]) == ("both", "gpu-node", "0.0.0.0:9801")
    assert "# HomeLabAIsrv settings" in path.read_text()  # comments are kept


def test_node_key_commands(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(f"node: {{key_file: '{tmp_path / 'key.json'}'}}\n")
    monkeypatch.setenv("HOMELAB_AI_CONFIG", str(path))
    assert main(["node", "show"]) == 1
    main(["node", "init"])
    first = capsys.readouterr().out
    assert "hln_" in first
    main(["node", "init"])
    assert "already has a key" in capsys.readouterr().out
    main(["node", "new-key"])
    assert "hln_" in capsys.readouterr().out
    assert main(["node", "show"]) == 0
    assert "hln_" not in capsys.readouterr().out  # the key itself is never shown again


def test_setup_allows_networks_once(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    monkeypatch.setenv("HOMELAB_AI_CONFIG", str(path))
    main(["setup", "--role", "both", "--allow", "192.168.1.7/24", "--allow", "fd00::/8"])
    main(["setup", "--role", "both", "--allow", "192.168.1.0/24"])  # already there
    cfg = config.load()
    for section in ("node", "hub"):
        assert sorted(cfg[section]["allowed_cidrs"]) == sorted(["127.0.0.1/32", "::1/128", "192.168.1.0/24", "fd00::/8"])
    assert "# HomeLabAIsrv settings" in path.read_text()


@pytest.mark.parametrize("args", [["--allow", "192.168.1.0/33"], ["--allow", "lab"], ["--name", "Bad Name"], ["--name", 'x"y']])
def test_setup_refuses_bad_values(tmp_path, monkeypatch, args):
    path = tmp_path / "config.yaml"
    monkeypatch.setenv("HOMELAB_AI_CONFIG", str(path))
    assert main(["setup", "--role", "node", *args]) == 2
    assert not path.exists()


def test_setup_sets_the_models_folder(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    monkeypatch.setenv("HOMELAB_AI_CONFIG", str(path))
    main(["setup", "--role", "node", "--models-dir", "/data/models"])
    assert config.load()["node"]["models_dir"] == "/data/models"
    path.write_text('role: node\nnode:\n  name: "a"\n  key_file: "state/k.json"   # old file, without models_dir\n')
    main(["setup", "--role", "node", "--models-dir", "/other"])
    assert config.load()["node"]["models_dir"] == "/other" and config.load()["node"]["key_file"] == "state/k.json"
    assert main(["setup", "--role", "node", "--models-dir", 'a"b']) == 2


def test_example_has_every_ai_setting():
    example = config.load(config.BASE_DIR / "config.example.yaml")["node"]["ai"]
    assert set(example) == set(config.DEFAULTS["node"]["ai"])
