"""
Settings, from config.yaml next to this package, or the file HOMELAB_AI_CONFIG names.
What the file leaves out comes from DEFAULTS. Relative paths are relative to the repo folder.
"""

import copy
import ipaddress
import os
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
        "allowed_cidrs": LOCAL_CIDRS,
        "trusted_proxies": LOCAL_CIDRS,  # whose X-Forwarded-For is believed
    },
    "hub": {
        "listen": "0.0.0.0:8800",
        "public_url": "https://ai.example.com",
        "allowed_cidrs": LOCAL_CIDRS,
        "trusted_proxies": LOCAL_CIDRS,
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


def validate(cfg: dict[str, Any]) -> dict[str, Any]:
    if cfg.get("role") not in ROLES:
        raise ConfigError(f"role must be one of {', '.join(ROLES)}, not {cfg.get('role')!r}")
    for section in ("node", "hub"):
        parse_listen(cfg[section]["listen"])
        for name in ("allowed_cidrs", "trusted_proxies"):
            _check_cidrs(section, name, cfg[section][name])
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


def runs(cfg: dict[str, Any], role: str) -> bool:
    return cfg["role"] in (role, "both")
