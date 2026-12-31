"""
python -m homelab_ai <command>

  setup --role node|hub|both [--name NAME] [--allow CIDR ...] [--models-dir PATH]
                                             write config.yaml, or set the role (and name, networks) in an existing one
  check                                      read config.yaml and say what is wrong with it
  serve node|hub                             run a service (what the systemd units run)
  node init                                  make this node's key if it has none, and show it once
  node new-key                               replace this node's key; the old one stops working at once
  node show                                  which key this node has, without the key itself
"""

import argparse
import ipaddress
import re
import sys
import time

import yaml

from . import config, keys


def _example_text() -> str:
    return (config.BASE_DIR / "config.example.yaml").read_text(encoding="utf-8")


NAME = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")


def _allow(text: str, cidr: str) -> str:
    """Adds a network to node.allowed_cidrs and hub.allowed_cidrs in the YAML text, keeping its comments."""
    data = yaml.safe_load(text) or {}
    for section in ("node", "hub"):
        if cidr in ((data.get(section) or {}).get("allowed_cidrs") or []):
            continue
        start = re.search(rf"(?m)^{section}:\s*(#.*)?$", text)
        found = start and re.compile(r"(?m)^(\s+)allowed_cidrs:.*$").search(text, start.end())
        if not found:
            raise config.ConfigError(f"Add {cidr} to {section}.allowed_cidrs in {config.config_path()} yourself")
        text = text[:found.end()] + f'\n{found.group(1)}  - "{cidr}"' + text[found.end():]
    return text


def setup(role: str, name: str = "", allow: tuple = (), models_dir: str = "") -> str:
    if name and not NAME.match(name):
        raise config.ConfigError(f"--name must be a host name such as gpu-node, not {name!r}")
    networks = []
    for cidr in allow:
        try:
            networks.append(str(ipaddress.ip_network(cidr, strict=False)))
        except ValueError:
            raise config.ConfigError(f"--allow wants a network such as 192.168.1.0/24, not {cidr!r}") from None
    path = config.config_path()
    text = path.read_text(encoding="utf-8") if path.exists() else _example_text()
    text, count = re.subn(r"(?m)^role:\s*\S+", f"role: {role}", text, count=1)
    if not count:
        text = f"role: {role}\n" + text
    if name:
        text = re.sub(r'(?m)^(\s+name:\s*)"[^"\n]*"', rf'\g<1>"{name}"', text, count=1)
    for cidr in networks:
        text = _allow(text, cidr)
    if models_dir:
        if '"' in models_dir or "\n" in models_dir:
            raise config.ConfigError("--models-dir can't hold quotes or line breaks")
        text, count = re.subn(r'(?m)^(\s+models_dir:\s*)"[^"\n]*"', rf'\g<1>"{models_dir}"', text, count=1)
        if not count:  # a config.yaml from before models_dir: add it after key_file
            text, count = re.subn(r'(?m)^(\s+)(key_file:.*)$', rf'\g<1>\g<2>\n\g<1>models_dir: "{models_dir}"', text, count=1)
        if not count:
            raise config.ConfigError(f"Set node.models_dir in {config.config_path()} yourself")
    config.validate(config._merge(config.DEFAULTS, yaml.safe_load(text) or {}))
    created = not path.exists()
    path.write_text(text, encoding="utf-8")
    return f"{'Wrote' if created else 'Updated'} {path} (role: {role})."


def _show_key(key: str, record: dict):
    print("This node's key. It is shown only now: give it to the hub when you add this node there.\n")
    print(f"  {key}\n")
    print(f"Key id {record['id']}. To replace it later: python -m homelab_ai node new-key")


def node_command(action: str) -> int:
    cfg = config.load()
    path = config.resolve(cfg["node"]["key_file"])
    record = keys.read_record(path)
    if action == "show":
        if not record:
            print("This node has no key yet: python -m homelab_ai node init")
            return 1
        made = time.strftime("%Y-%m-%d %H:%M", time.localtime(record.get("created", 0)))
        print(f"Node {cfg['node']['name']}: key id {record['id']}, made {made}, kept in {path}")
        return 0
    if action == "init" and record:
        print(f"This node already has a key (id {record['id']}). To replace it: python -m homelab_ai node new-key")
        return 0
    key, record = keys.new_key("node")
    keys.write_record(path, record)
    _show_key(key, record)
    return 0


def serve(role: str) -> int:
    import uvicorn

    cfg = config.load()
    if role == "node":
        from .node.app import create_app
    else:
        from .hub.app import create_app
    host, port = config.parse_listen(cfg[role]["listen"])
    uvicorn.run(create_app(cfg), host=host, port=port, proxy_headers=False, server_header=False,
                timeout_keep_alive=5, log_level="info")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m homelab_ai", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("setup")
    p.add_argument("--role", choices=config.ROLES, required=True)
    p.add_argument("--name", default="")
    p.add_argument("--allow", action="append", default=[], metavar="CIDR", help="a network that may connect, such as 192.168.1.0/24")
    p.add_argument("--models-dir", default="", metavar="PATH", help="where the models are: one folder per backend (rv2, rkllm)")
    sub.add_parser("check")
    p = sub.add_parser("serve")
    p.add_argument("role", choices=("node", "hub"))
    p = sub.add_parser("node")
    p.add_argument("action", choices=("init", "new-key", "show"))
    args = parser.parse_args(argv)

    try:
        if args.command == "setup":
            print(setup(args.role, args.name, tuple(args.allow), args.models_dir))
        elif args.command == "check":
            cfg = config.load()
            print(f"{config.config_path()} is fine (role: {cfg['role']}, node name: {cfg['node']['name']}).")
        elif args.command == "serve":
            return serve(args.role)
        elif args.command == "node":
            return node_command(args.action)
    except config.ConfigError as e:
        print(f"Error in the settings: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
