"""
python -m homelab_ai <command>

  setup --role node|hub|both [--name NAME] [--allow CIDR ...] [--models-dir PATH]
                                             write config.yaml, or set the role (and name, networks) in an existing one
  check                                      read config.yaml and say what is wrong with it
  serve node|hub                             run a service (what the systemd units run)
  node init                                  make this node's key if it has none, and show it once
  node new-key                               replace this node's key; the old one stops working at once
  node show                                  which key this node has, without the key itself

  hub init [--make-key]                      bring the hub's database tables up to date (install.sh runs it);
                                             --make-key: also make the master key if there is none
  hub add-node NAME URL [--priority N]       add a node, or give it a new address or key; the key is asked for
  hub nodes                                  the nodes, and whether each answers
  hub set-node NAME [--enable|--disable] [--priority N]
  hub remove-node NAME
  hub add-vendor NAME --kind anthropic|gemini|deepseek|kimi [--parallel N] [--base-url URL]
                                             add a vendor account (apps then ask for NAME/<model>); the key is asked for
  hub vendors                                the vendor accounts, and whether each answers
  hub set-vendor NAME [--enable|--disable] [--parallel N]
  hub remove-vendor NAME
  hub prices [--kind anthropic|gemini|deepseek|kimi] [--model TEXT]
                                             what vendors' models cost, per million tokens
  hub set-price KIND MODEL --input USD --output USD [--cache-read USD] [--cache-write USD] [--cache-write-1h USD]
                [--from DATE] [--peak-hours '1-5 01:00-04:00' --peak-factor 2]
  hub usage [--days N]                       requests, tokens and cost per app and model
  hub new-admin-key NAME                     a key to sign in to the hub's console (/console), and the QR code
                                             for an authenticator app on the phone; both shown once
  hub new-admin-code ID                      a new QR code for an admin key (a new phone); the old one stops working
  hub admin-keys                             the admin keys, without the keys themselves
  hub revoke-admin-key ID                    the key stops working, and is signed out of the console
  hub batches [--limit N]                    every app's batches: status, requests done and failed
  hub cancel-batch ID                        stop a batch: what is on its way finishes, the rest isn't sent
  hub check-embeddings MODEL --texts FILE    whether the nodes with an embedding model make the same vectors
  app new NAME [--model PATTERN ...] [--rpm N] [--parallel N] [--batch] [--keep-bodies none|full]
              [--usd-per-day N] [--usd-per-month N]
                                             make an app key, and show it once. Vendors' models only when
                                             a pattern names them, such as --model 'claude/*' 
  app list                                   the app keys, without the keys themselves
  app revoke ID                              the key stops working within seconds
"""

import argparse
import ipaddress
import json
import re
import sys
import time
from pathlib import Path

import yaml

from . import config, keys

KIND_CHOICES = ("anthropic", "gemini", "deepseek", "kimi")  # hub.vendors.KINDS, without importing the hub here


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


# -- The hub ------------------------------------------------------------------------
def _hub_db(cfg):
    from .hub import db
    return db, db.connect(cfg["hub"]["database"])


def _master(cfg, create=False):
    from .hub import db
    return db.master_key(config.resolve(cfg["hub"]["master_key_file"]), create=create)


def _read_secret(prompt: str) -> str:
    if sys.stdin.isatty():
        import getpass
        return getpass.getpass(prompt).strip()
    return sys.stdin.readline().strip()


def _check_node(url: str, key: str, cfg) -> str:
    import httpx
    ca = cfg["hub"].get("ca_file") or ""
    try:
        r = httpx.get(f"{url.rstrip('/')}/node/status", headers={"Authorization": f"Bearer {key}"}, timeout=10,
                      verify=str(config.resolve(ca)) if ca else True)
    except httpx.HTTPError as e:
        return f"doesn't answer ({e or type(e).__name__})"
    if r.status_code == 401:
        return "refuses this key"
    if r.status_code != 200:
        return f"answers {r.status_code}"
    status = r.json()
    return f"answers: {status.get('name')}, {len(status.get('backends') or [])} backend(s), {status.get('slots')} slot(s)"


def hub_command(args) -> int:
    cfg = config.load()
    if args.action == "init":
        path = config.resolve(cfg["hub"]["master_key_file"])
        existed = path.exists() and path.stat().st_size > 0
        if not existed and not args.make_key:
            print(f"There is no master key in {path}. install.sh makes it (sudo ./install.sh --role hub ...), "
                  "or run `hub init --make-key` as a user that may write there.", file=sys.stderr)
            return 1
        _master(cfg, create=True)
        db, conn = _hub_db(cfg)
        with conn:
            db.migrate(conn)
        print(f"Master key: {'kept' if existed else 'made'} in {path}. Keep a copy somewhere safe: without it, every node "
              "has to be added again.")
        print(f"Database {cfg['hub']['database']}: tables are up to date.")
        return 0
    db, conn = _hub_db(cfg)
    with conn:
        if args.action == "add-node":
            if not NAME.match(args.name):
                raise config.ConfigError(f"A node's name must be a host name such as gpu-node, not {args.name!r}")
            key = _read_secret(f"Key of node {args.name} (hln_..., from its install or `node new-key`): ")
            row = db.put_node(conn, _master(cfg), args.name, args.url, key, args.priority)
            print(f"Node {row['name']} at {row['url']} (key id {row['key_id']}): {_check_node(row['url'], key, cfg)}.")
            print("The hub picks it up within its next check of the nodes.")
        elif args.action == "nodes":
            rows = db.nodes(conn, _master(cfg))
            if not rows:
                print("No nodes yet: python -m homelab_ai hub add-node NAME URL")
            for r in rows:
                state = _check_node(r["url"], r["key"], cfg) if r["enabled"] else "disabled"
                print(f"{r['name']:<12} {r['url']:<40} priority {r['priority']:<4} key {r['key_id']}  {state}")
        elif args.action == "set-node":
            enabled = True if args.enable else False if args.disable else None
            if not db.set_node(conn, args.name, enabled, args.priority):
                print(f"There is no node {args.name}", file=sys.stderr)
                return 1
            print(f"Node {args.name} changed.")
        elif args.action == "remove-node":
            if not db.remove_node(conn, args.name):
                print(f"There is no node {args.name}", file=sys.stderr)
                return 1
            print(f"Node {args.name} removed.")
        elif args.action == "add-vendor":
            if not NAME.match(args.name):
                raise config.ConfigError(f"A vendor account's name must be like claude or gemini-work, not {args.name!r}")
            key = _read_secret(f"API key of the {args.kind} account {args.name}: ")
            print(f"{args.kind}: {_check_vendor(args.kind, key, args.base_url)}.")
            row = db.put_vendor(conn, _master(cfg), args.name, args.kind, key, args.parallel, args.base_url)
            print(f"Vendor account {row['name']} ({row['kind']}, key ...{row['key_hint']}, {row['max_parallel']} at once). "
                  f"Apps ask for {row['name']}/<model>; only keys whose --model names it may use it.")
        elif args.action == "vendors":
            rows = db.vendors(conn, _master(cfg))
            if not rows:
                print("No vendor accounts yet: python -m homelab_ai hub add-vendor claude --kind anthropic")
            for r in rows:
                state = _check_vendor(r["kind"], r["key"], r["base_url"]) if r["enabled"] else "disabled"
                print(f"{r['name']:<12} {r['kind']:<10} key ...{r['key_hint']}  {r['max_parallel']} at once  {state}")
        elif args.action == "set-vendor":
            enabled = True if args.enable else False if args.disable else None
            if not db.set_vendor(conn, args.name, enabled, args.parallel):
                print(f"There is no vendor account {args.name}", file=sys.stderr)
                return 1
            print(f"Vendor account {args.name} changed.")
        elif args.action == "remove-vendor":
            if not db.remove_vendor(conn, args.name):
                print(f"There is no vendor account {args.name}", file=sys.stderr)
                return 1
            print(f"Vendor account {args.name} removed.")
        elif args.action == "prices":
            rows = [r for r in db.prices(conn) if (not args.kind or r["kind"] == args.kind)
                    and (not args.model or args.model.lower() in r["model"].lower())]
            print(f"USD per million tokens. {'kind':<10} {'model':<26} {'from':<10} {'input':>8} {'output':>8} "
                  f"{'cached':>8} {'write 5m':>8} {'write 1h':>8}")
            for r in rows:
                cells = [f"{float(r[c]):>8g}" if r[c] is not None else f"{'-':>8}"
                         for c in ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h")]
                long = f"  over {r['long_from']:,} prompt tokens: {float(r['long_input']):g} / {float(r['long_output']):g}" \
                    if r["long_from"] else ""
                peak = f"  x{float(r['peak_factor']):g} at {r['peak_hours']} UTC" if r.get("peak_hours") else ""
                print(f"{'':<27}{r['kind']:<10} {r['model']:<26} {r['valid_from']!s:<10} {' '.join(cells)}{long}{peak}")
        elif args.action == "set-price":
            if args.peak_hours:
                from datetime import UTC, datetime

                from .hub.prices import peak
                try:
                    peak(args.peak_hours, datetime.now(UTC))
                except ValueError as e:
                    raise ValueError(f"--peak-hours is like '1-5 01:00-04:00 06:00-10:00', not {args.peak_hours!r}") from e
                if not args.peak_factor:
                    raise ValueError("--peak-hours needs --peak-factor too")
            row = db.set_price(conn, {"kind": args.kind, "model": args.model, "valid_from": args.valid_from,
                                      "input": args.input, "output": args.output, "cache_read": args.cache_read,
                                      "cache_write_5m": args.cache_write, "cache_write_1h": args.cache_write_1h,
                                      "peak_hours": args.peak_hours, "peak_factor": args.peak_factor,
                                      "source": "hub set-price"})
            print(f"{row['kind']} {row['model']} from {row['valid_from']}: {float(row['input']):g} in, "
                  f"{float(row['output']):g} out per million tokens. The hub uses it within seconds.")
        elif args.action == "check-embeddings":
            return _check_embeddings(cfg, conn, db, args)
        elif args.action == "new-admin-key":
            key, secret, row = db.new_admin_key(conn, _master(cfg), args.name)
            print(f"Admin key for {row['name']}. It is shown only now; keep it in a password manager:\n\n  {key}\n")
            _show_totp(secret, row["name"])
            print(f"Key id {row['id']}. At {cfg['hub']['public_url'].rstrip('/')}/console, a browser's first sign-in takes "
                  "the key and a code from the app; after that, for 30 days, a code is enough.")
        elif args.action == "new-admin-code":
            secret = db.new_admin_totp(conn, _master(cfg), args.id)
            if secret is None:
                print(f"There is no admin key {args.id} that works", file=sys.stderr)
                return 1
            name = conn.execute("SELECT name FROM admin_keys WHERE id = %s", (args.id,)).fetchone()["name"]
            _show_totp(secret, name)
            print("The old code in the app stops working now, and every browser needs the admin key again.")
        elif args.action == "admin-keys":
            rows = db.admin_keys(conn)
            if not rows:
                print("No admin keys yet: python -m homelab_ai hub new-admin-key NAME")
            for r in rows:
                state = f"revoked {r['revoked_at']:%Y-%m-%d}" if r["revoked_at"] else "works"
                seen = f"last signed in {r['last_login_at']:%Y-%m-%d %H:%M}" if r["last_login_at"] else "never signed in"
                print(f"{r['id']}  {r['name']:<20} made {r['created_at']:%Y-%m-%d}  {seen}  "
                      f"{r['browsers']} browser(s) remembered  {state}")
        elif args.action == "revoke-admin-key":
            if not db.revoke_admin_key(conn, args.id):
                print(f"There is no admin key {args.id} that works", file=sys.stderr)
                return 1
            print(f"Admin key {args.id} revoked, and signed out of the console.")
        elif args.action in ("batches", "cancel-batch"):
            from .hub.batches import Store
            store = Store(lambda work: work(conn), lambda: cfg["hub"]["batch_keep_days"])
            if args.action == "cancel-batch":
                row = store.cancel(None, args.id)
                if row is None:
                    print(f"There is no batch {args.id}", file=sys.stderr)
                    return 1
                print(f"Batch {args.id}: {row['status']}." + (" What is on its way finishes; the output files come then."
                                                              if row["status"] == "cancelling" else ""))
                return 0
            names = {r["id"]: r["name"] for r in db.app_keys(conn, include_revoked=True)}
            rows = store.batches(None, args.limit)[:args.limit]
            if not rows:
                print("No batches yet. Apps make them with POST /v1/batches (docs/batches.md).")
            for r in rows:
                print(f"{r['id']}  {names.get(r['app_key_id'], r['app_key_id'])[:16]:<16} {r['status']:<11} "
                      f"{r['completed']}/{r['total']} done, {r['failed']} failed  {r['endpoint']:<20} "
                      f"made {r['created_at']:%Y-%m-%d %H:%M}")
        elif args.action == "usage":
            rows = conn.execute(
                "SELECT coalesce(app_name, '-') AS app, coalesce(model, model_requested, '-') AS model, count(*) AS requests, "
                "count(*) FILTER (WHERE status <> 200) AS failed, coalesce(sum(prompt_tokens), 0) AS tokens_in, "
                "coalesce(sum(completion_tokens), 0) AS tokens_out, round(avg(total_ms)) AS avg_ms, sum(cost_usd) AS cost "
                "FROM requests WHERE started_at > now() - make_interval(days => %s) GROUP BY 1, 2 ORDER BY 3 DESC",
                (args.days,)).fetchall()
            print(f"The last {args.days} day(s):")
            print(f"{'app':<16} {'model':<28} {'requests':>8} {'failed':>6} {'tokens in':>10} {'tokens out':>10} {'avg ms':>7}"
                  f" {'USD':>9}")
            for r in rows:
                cost = f"{float(r['cost']):>9.4f}" if r["cost"] is not None else f"{'-':>9}"
                print(f"{r['app'][:16]:<16} {r['model'][:28]:<28} {r['requests']:>8} {r['failed']:>6} {r['tokens_in']:>10} "
                      f"{r['tokens_out']:>10} {r['avg_ms'] or 0:>7} {cost}")
    return 0


def _show_totp(secret: str, name: str):
    """The authenticator app's QR code, in the terminal; or the secret to type in, without the qrcode package."""
    from .hub.totp import uri
    link = uri(secret, name)
    print("Scan this with an authenticator app (Google Authenticator, Aegis, 1Password, ...):\n")
    try:
        import qrcode
        code = qrcode.QRCode(border=2)
        code.add_data(link)
        code.print_ascii(invert=True)
    except ImportError:
        print("  (no QR code: the qrcode package isn't installed)")
    print(f"\nOr type this secret into the app: {' '.join(secret[i:i + 4] for i in range(0, len(secret), 4))}")
    print("It is shown only now.\n")


def _check_vendor(kind: str, key: str, base_url: str | None) -> str:
    """Whether a vendor takes the key: its models list costs nothing."""
    import asyncio

    import httpx

    from .hub import vendors

    async def ask():
        adapter = vendors.VendorTransport().adapters[kind]
        account = vendors.Account("check", kind, base_url)
        async with httpx.AsyncClient(timeout=20) as client:
            found = await adapter.models(client, account, key)
            balance = None
            if hasattr(adapter, "balance_of"):  # the prepaid ones
                try:
                    balance = await adapter.balance_of(client, account, key)
                except (vendors.VendorError, httpx.HTTPError, ValueError) as e:
                    balance = f"unknown ({e})"
            return found, balance
    try:
        found, balance = asyncio.run(ask())
    except vendors.VendorError as e:
        return f"refused ({e})"
    except httpx.HTTPError as e:
        return f"can't be reached ({e or type(e).__name__})"
    return f"answers, {len(found)} models" + (f", balance {balance}" if balance else "")


def _check_embeddings(cfg, conn, db, args) -> int:
    import itertools

    import httpx

    from .hub import consistency
    from .hub.registry import names_of, plain
    texts, stored = consistency.read_texts(Path(args.texts), args.limit)
    texts = [args.prefix + t for t in texts]
    ca = cfg["hub"].get("ca_file") or ""
    client = httpx.Client(verify=str(config.resolve(ca)) if ca else True)
    found = {}
    for node in db.nodes(conn, _master(cfg)):
        if not node["enabled"]:
            continue
        try:
            r = client.get(f"{node['url']}/v1/models", headers={"Authorization": f"Bearer {node['key']}"}, timeout=10)
            models = r.json().get("data") or [] if r.status_code == 200 else []
        except httpx.HTTPError as e:
            print(f"{node['name']}: doesn't answer ({e})")
            continue
        match = next((m for m in models if plain(args.model) in names_of(m)), None)
        if match:
            found[node["name"]] = (node, match["id"])
    if not found:
        print(f"No node that answers has {args.model}")
        return 1
    print(f"{len(texts)} texts, {args.model} on {', '.join(found)}:")
    vectors = {}
    for name, (node, node_model) in found.items():
        try:
            vectors[name], per_text = consistency.embed_on(client, node, node_model, texts, args.batch)
        except (httpx.HTTPError, RuntimeError) as e:
            print(f"  {name}: failed: {e}")
            continue
        print(f"  {name}: {node_model}, {len(vectors[name][0])} dimensions, {per_text * 1000:.0f} ms a text")
    pairs = list(itertools.combinations(vectors, 2))
    if stored:
        pairs += [(name, "stored") for name in vectors]
        vectors["stored"] = stored
    results = {}
    for a, b in pairs:
        r = consistency.agreement(vectors[a], vectors[b], args.k)
        results[f"{a}~{b}"] = r
        if "cosine_mean" in r:
            print(f"  {a} ~ {b}: {r['verdict'].upper()}: cosine mean {r['cosine_mean']:.5f}, min {r['cosine_min']:.5f}; "
                  f"{r['neighbours_shared'] * 100:.1f}% of the {r['k']} nearest neighbours the same "
                  f"(worst text {r['neighbours_shared_min'] * 100:.0f}%). {r['why']}")
        else:
            print(f"  {a} ~ {b}: {r['verdict'].upper()}: {r['why']} {r['dimensions']}")
    if args.json:
        Path(args.json).write_text(json.dumps({"model": args.model, "texts": len(texts), "results": results}, indent=1))
    if len(vectors) < 2:
        print("Only one set of vectors: nothing to compare")
        return 1
    return 0 if all(r["verdict"] != "different" for r in results.values()) else 3


def app_command(args) -> int:
    cfg = config.load()
    db, conn = _hub_db(cfg)
    with conn:
        if args.action == "new":
            if not args.name:
                raise config.ConfigError("Give the app key a name: python -m homelab_ai app new NAME")
            key, row = db.new_app_key(conn, args.name, args.model, "batch" if args.batch else "interactive", args.rpm,
                                      args.parallel, args.keep_bodies, args.usd_per_day, args.usd_per_month)
            print(f"App key for {row['name']}. It is shown only now:\n\n  {key}\n")
            print(f"Key id {row['id']}. Apps send it as: Authorization: Bearer <key>. It works within seconds.")
        elif args.action == "list":
            rows = db.app_keys(conn, include_revoked=True)
            if not rows:
                print("No app keys yet: python -m homelab_ai app new NAME")
            for r in rows:
                limits = [f"models {','.join(r['models'])}" if r["models"] else "every local model", r["priority"]]
                limits += [f"${r['usd_per_day']}/day"] if r.get("usd_per_day") else []
                limits += [f"${r['usd_per_month']}/month"] if r.get("usd_per_month") else []
                limits += [f"{r['rpm']}/min"] if r["rpm"] else []
                limits += [f"{r['max_parallel']} at once"] if r["max_parallel"] else []
                limits += ["keeps prompts"] if r["keep_bodies"] == "full" else []
                state = f"revoked {r['revoked_at']:%Y-%m-%d}" if r["revoked_at"] else f"made {r['created_at']:%Y-%m-%d}"
                print(f"{r['id']}  {r['name']:<20} {state:<18} {'; '.join(limits)}")
        elif args.action == "revoke":
            if not args.name:
                raise config.ConfigError("Which key? python -m homelab_ai app revoke ID (app list shows the ids)")
            if not db.revoke_app_key(conn, args.name):
                print(f"There is no app key {args.name} that works", file=sys.stderr)
                return 1
            print(f"App key {args.name} revoked: it stops working within seconds.")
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
    p = sub.add_parser("hub")
    hub = p.add_subparsers(dest="action", required=True)
    q = hub.add_parser("init")
    q.add_argument("--make-key", action="store_true", help="make the master key too, if there is none")
    q = hub.add_parser("add-node")
    q.add_argument("name")
    q.add_argument("url", help="such as http://192.168.1.12:8801 or https://npu-node.ai.example.com")
    q.add_argument("--priority", type=int, default=100, help="lower goes first; the next only when it is full")
    hub.add_parser("nodes")
    q = hub.add_parser("set-node")
    q.add_argument("name")
    q.add_argument("--enable", action="store_true")
    q.add_argument("--disable", action="store_true")
    q.add_argument("--priority", type=int)
    q = hub.add_parser("remove-node")
    q.add_argument("name")
    q = hub.add_parser("check-embeddings", help="whether the nodes that have an embedding model make the same vectors")
    q.add_argument("model")
    q.add_argument("--texts", required=True, help=".jsonl of {\"text\": ...} (and maybe \"embedding\": a stored vector), or .txt")
    q.add_argument("--prefix", default="", help="put in front of every text, as the app does, such as 'search_document: '")
    q.add_argument("--limit", type=int, help="only the first N texts")
    q.add_argument("--batch", type=int, default=16)
    q.add_argument("-k", type=int, default=10, help="nearest neighbours to compare")
    q.add_argument("--json", help="also write the results to this file")
    q = hub.add_parser("add-vendor")
    q.add_argument("name", help="what apps put before the model: claude, gemini, ...")
    q.add_argument("--kind", choices=KIND_CHOICES, required=True)
    q.add_argument("--parallel", type=int, default=4, help="requests at once to this account")
    q.add_argument("--base-url", help="another address for the vendor's API; usually not needed")
    hub.add_parser("vendors")
    q = hub.add_parser("set-vendor")
    q.add_argument("name")
    q.add_argument("--enable", action="store_true")
    q.add_argument("--disable", action="store_true")
    q.add_argument("--parallel", type=int)
    q = hub.add_parser("remove-vendor")
    q.add_argument("name")
    q = hub.add_parser("prices")
    q.add_argument("--kind", choices=KIND_CHOICES)
    q.add_argument("--model")
    q = hub.add_parser("set-price", help="USD per million tokens, from a date on (today, if not given)")
    q.add_argument("kind", choices=KIND_CHOICES)
    q.add_argument("model")
    q.add_argument("--input", type=float, required=True)
    q.add_argument("--output", type=float, required=True)
    q.add_argument("--cache-read", type=float)
    q.add_argument("--cache-write", type=float, help="5-minute cache writes")
    q.add_argument("--cache-write-1h", type=float)
    q.add_argument("--from", dest="valid_from", default=time.strftime("%Y-%m-%d", time.gmtime()))
    q.add_argument("--peak-hours", help="when the prices are higher: ISO weekdays, then UTC times, such as "
                                        "'1-5 01:00-04:00 06:00-10:00'")
    q.add_argument("--peak-factor", type=float, help="the prices are times this at peak hours")
    q = hub.add_parser("usage")
    q.add_argument("--days", type=int, default=7)
    q = hub.add_parser("new-admin-key")
    q.add_argument("name", help="who it is for")
    q = hub.add_parser("new-admin-code")
    q.add_argument("id")
    hub.add_parser("admin-keys")
    q = hub.add_parser("revoke-admin-key")
    q.add_argument("id")
    q = hub.add_parser("batches")
    q.add_argument("--limit", type=int, default=50)
    q = hub.add_parser("cancel-batch")
    q.add_argument("id")
    p = sub.add_parser("app")
    p.add_argument("action", choices=("new", "list", "revoke"))
    p.add_argument("name", nargs="?", default="", help="new: the app's name. revoke: the key's id")
    p.add_argument("--model", action="append", default=[], metavar="PATTERN",
                   help="models the key may use, such as local/*, local/qwen3-* or claude/*; repeatable; "
                        "none = every local model (vendors' only when named)")
    p.add_argument("--usd-per-day", type=float, help="what it may spend on vendors in a UTC day")
    p.add_argument("--usd-per-month", type=float, help="what it may spend on vendors in a UTC month")
    p.add_argument("--rpm", type=int, help="requests per minute")
    p.add_argument("--parallel", type=int, help="requests at once")
    p.add_argument("--batch", action="store_true", help="its requests wait behind interactive ones")
    p.add_argument("--keep-bodies", choices=("none", "full"), default="none",
                   help="full: also keep its prompts and replies in the database")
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
        elif args.command == "hub":
            return hub_command(args)
        elif args.command == "app":
            return app_command(args)
    except config.ConfigError as e:
        print(f"Error in the settings: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"Error: {e}. On the hub, `python -m homelab_ai hub init` makes the master key.", file=sys.stderr)
        return 2
    except Exception as e:
        if type(e).__module__.startswith("psycopg"):
            print(f"The hub's database: {str(e).strip()}", file=sys.stderr)
            return 2
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
