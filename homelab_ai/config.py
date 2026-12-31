"""
Settings, from config.yaml next to this package, or the file HOMELAB_AI_CONFIG names.
What the file leaves out comes from DEFAULTS. Relative paths are relative to the repo folder.
"""

import copy
import ipaddress
import os
import re
import socket
from pathlib import Path
from typing import Any

import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
ROLES = ("node", "hub", "both")

LOCAL_CIDRS = ["127.0.0.1/32", "::1/128"]  # only this machine, until the lab network is added (install.sh --allow)

DEFAULTS: dict[str, Any] = {
    "role": "node",
    "node": {
        "name": "",  # empty = this machine's host name
        "listen": "0.0.0.0:8801",
        "key_file": "state/node_key.json",
        "models_dir": "models",  # one folder per backend: rv2, rkllm, huggingface
        "ai": {
            "backends": "auto",           # auto, or a list from: rv2, rkllm, huggingface, ollama
            "ollama_url": "",             # empty = Ollama on this machine, if it is installed
            "ollama_parallel": 1,         # requests Ollama runs at once (its OLLAMA_NUM_PARALLEL)
            "ollama_num_ctx": 0,          # context length for Ollama's models; 0 = Ollama's own setting
            "default_context_length": 2048,
            "default_max_tokens": 256,
            "default_temperature": 0.7,
            "repetition_penalty": 1.1,
            "thinking": False,            # rkllm: whether models that can switch it think, if the request doesn't say
            "max_queue": 3,               # rkllm: requests that wait or run before others get a 429
            "idle_unload_seconds": 900,   # rkllm: free the NPU after this long unused; 0 = never
            "rkllm_library": "/usr/lib/librkllmrt.so",
            "rknn_library": "/usr/lib/librknnrt.so",
        },
        "allowed_cidrs": LOCAL_CIDRS,
        "trusted_proxies": LOCAL_CIDRS,  # whose X-Forwarded-For is believed
    },
    "hub": {
        "listen": "0.0.0.0:8800",
        "public_url": "https://ai.example.com",
        "allowed_cidrs": LOCAL_CIDRS,
        "trusted_proxies": LOCAL_CIDRS,
        "database": "postgresql:///homelab_ai",    # PostgreSQL, over this machine's socket as the service's user
        "master_key_file": "/etc/homelab-ai/hub_master.key",  # encrypts the nodes' keys in the database; outside the repo
        "ca_file": "",                    # CA certificate for nodes at https:// addresses; empty = the system's
        "node_check_seconds": 10,         # how often the hub asks each node how it is and what models it has
        "queue_timeout_seconds": 120,     # a request that waits longer for a free node gets 429
        "max_waiting": 100,               # requests that may wait at once; more get 429 at once
        "batch_parallel": 8,              # batch requests on their way at once, across all batches
        "batch_window": "",               # when batches run, such as 22:00-07:00 (the hub's time); empty = any time
        "batch_keep_days": 30,            # days a batch's output files are kept
        "max_file_mb": 100,               # the largest file an app may upload (for batches)
    },
}


class ConfigError(ValueError):
    pass


def config_path() -> Path:
    return Path(os.environ.get("HOMELAB_AI_CONFIG") or BASE_DIR / "config.yaml")


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def parse_listen(value: str) -> tuple:
    """'0.0.0.0:8801' or '[::]:8801' as (host, port)."""
    host, sep, port = str(value).rpartition(":")
    if not sep or not port.isdigit() or not 0 < int(port) < 65536:
        raise ConfigError(f"listen must look like 0.0.0.0:8801, not {value!r}")
    return host.strip("[]") or "0.0.0.0", int(port)


def _check_cidrs(section: str, name: str, values: Any):
    if not isinstance(values, list):
        raise ConfigError(f"{section}.{name} must be a list of networks")
    for v in values:
        try:
            ipaddress.ip_network(str(v), strict=False)
        except ValueError:
            raise ConfigError(f"{section}.{name}: {v!r} is not a network such as 192.168.1.0/24") from None


def parse_window(text: Any) -> tuple[int, int] | None:
    """'22:00-07:00' -> (1320, 420): minutes after midnight; None if it isn't one."""
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*", str(text))
    if not m:
        return None
    h1, m1, h2, m2 = map(int, m.groups())
    if h1 > 24 or h2 > 24 or m1 > 59 or m2 > 59:
        return None
    start, end = h1 * 60 + m1, h2 * 60 + m2
    return (start, end) if start != end else None


def validate(cfg: dict[str, Any]) -> dict[str, Any]:
    if cfg.get("role") not in ROLES:
        raise ConfigError(f"role must be one of {', '.join(ROLES)}, not {cfg.get('role')!r}")
    for section in ("node", "hub"):
        parse_listen(cfg[section]["listen"])
        for name in ("allowed_cidrs", "trusted_proxies"):
            _check_cidrs(section, name, cfg[section][name])
    ai = cfg["node"]["ai"]
    if not isinstance(ai, dict):
        raise ConfigError("node.ai must be a mapping")
    for name in ("default_context_length", "default_max_tokens", "max_queue", "ollama_parallel"):
        if type(ai.get(name)) is not int or ai[name] < 1:
            raise ConfigError(f"node.ai.{name} must be a whole number above 0")
    hub = cfg["hub"]
    for name in ("node_check_seconds", "queue_timeout_seconds", "max_waiting", "batch_parallel", "batch_keep_days", "max_file_mb"):
        if type(hub.get(name)) is not int or hub[name] < 1:
            raise ConfigError(f"hub.{name} must be a whole number above 0")
    if hub.get("batch_window") and not parse_window(hub["batch_window"]):
        raise ConfigError(f"hub.batch_window must be empty or hours such as 22:00-07:00, not {hub['batch_window']!r}")
    if not isinstance(hub.get("database"), str) or not hub["database"].strip():
        raise ConfigError("hub.database must be a PostgreSQL address such as postgresql:///homelab_ai")
    if not isinstance(ai.get("backends"), (str, list)):
        raise ConfigError("node.ai.backends must be auto or a list such as [rv2, ollama]")
    if not cfg["node"]["name"]:
        cfg["node"]["name"] = socket.gethostname().split(".")[0]
    return cfg


def load(path: Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else config_path()
    data: dict[str, Any] = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"{path} must hold a YAML mapping")
    return validate(_merge(DEFAULTS, data))


def resolve(path: str) -> Path:
    """A path from the settings, relative to the repo folder unless it is absolute."""
    p = Path(path)
    return p if p.is_absolute() else BASE_DIR / p


def backend_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The settings the model backends read, in the form they were written for."""
    return {"ai": cfg["node"]["ai"], "storage": {"models_dir": str(resolve(cfg["node"]["models_dir"]))}, "name": cfg["node"]["name"]}


def runs(cfg: dict[str, Any], role: str) -> bool:
    return cfg["role"] in (role, "both")
