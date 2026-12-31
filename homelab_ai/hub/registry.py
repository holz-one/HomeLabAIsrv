"""
The nodes the hub sends work to: which are up, which models each has, and how many requests each backend takes at once.

Every few seconds the hub reads the nodes table (so `hub add-node` works without a restart) and asks each node for
/node/status and /v1/models. A node that doesn't answer, or answers with an error, is down until it answers again.

Model names. Apps ask for:
  local/<name>    the model on any node that has it (what /v1/models lists)
  <name>          the same, for apps that only know a model's own name, such as nomic-embed-text or qwen3:1.7b
  <node>/<name>   the model on that node only
  <vendor>/<id>   a vendor's model, such as claude/claude-opus-5-6: vendor accounts (vendors/) are nodes that are
                  only ever used when a request names them
A model's <name> is its first alias on the node, or the last part of its id, without Ollama's ":latest".

When several nodes offer an embedding model under one name, the embedding guard (guard.py) checks that they make the
same vectors before it pools them.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from . import guard

logger = logging.getLogger("homelab_ai.hub")

LOCAL = "local"


def plain(name: str) -> str:
    """A model name in the form used to compare names: lower case, without :latest."""
    return str(name).strip().lower().removesuffix(":latest")


def public_name(model: dict[str, Any]) -> str:
    aliases = model.get("aliases") or []
    return plain(aliases[0] if aliases else str(model["id"]).rsplit("/", 1)[-1])


def names_of(model: dict[str, Any]) -> set[str]:
    """Every name a node's model can be asked for by."""
    model_id = str(model["id"])
    found = {public_name(model), plain(model_id), plain(model_id.rsplit("/", 1)[-1]), *(plain(a) for a in model.get("aliases") or [])}
    return found | {n.replace(":", "-") for n in found}


@dataclass
class Target:
    """One place a request can go: a model on a node, and the slots of its backend there."""
    node: str
    backend: str
    node_model: str
    slots: int
    priority: int

    @property
    def slot_key(self) -> tuple[str, str]:
        return self.node, self.backend


@dataclass
class Node:
    name: str
    url: str
    key: str
    priority: int = 100
    enabled: bool = True
    up: bool = False
    error: str | None = "not checked yet"
    checked_at: float = 0.0
    status: dict[str, Any] = field(default_factory=dict)
    models: list[dict[str, Any]] = field(default_factory=list)
    vendor: str | None = None  # anthropic, gemini: a vendor account, not a node

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"}

    def slots(self, backend: str) -> int:
        for b in self.status.get("backends") or []:
            if b.get("name") == backend:
                return max(1, int(b.get("slots") or 1)) if b.get("available") else 0
        return 1

    def public(self) -> dict[str, Any]:
        return {"name": self.name, "url": self.url, "vendor": self.vendor, "priority": self.priority, "enabled": self.enabled, "up": self.up,
                "error": self.error, "checked_at": self.checked_at, "models": [m["id"] for m in self.models],
                "slots": {b["name"]: b.get("slots") for b in self.status.get("backends") or [] if b.get("available")}}


class Registry:
    def __init__(self, client: httpx.AsyncClient, load_nodes, on_change=lambda: None, save_models=None):
        """
        load_nodes(): (blocking) the nodes table, with keys: [{name, url, key, priority, enabled}].
        on_change(): called when what can run changes, so waiting requests get another look.
        save_models(node, models): (blocking) keeps a node's models in the database.
        """
        self.client, self.load_nodes, self.on_change, self.save_models = client, load_nodes, on_change, save_models
        self.nodes: dict[str, Node] = {}
        self._seen_models: dict[str, list[str]] = {}
        self.checks: dict[tuple[str, str], guard.Check] = {}  # (node, node's model id): the embedding guard's check
        self._checking: dict[tuple[str, str], asyncio.Task] = {}
        self._said: dict[tuple[str, str], str] = {}  # (public name, node): the last verdict logged

    # -- Keeping up to date ------------------------------------------------------
    async def refresh(self):
        """Reads the nodes table, then checks every enabled node."""
        try:
            rows = await asyncio.to_thread(self.load_nodes)
        except Exception as e:  # noqa: BLE001 - the database being away must not stop the nodes that are known
            logger.error(f"Can't read the nodes from the database: {e}")
            rows = None
        if rows is not None:
            fresh = {}
            for row in rows:
                node = self.nodes.get(row["name"])
                if node is None or (node.url, node.key, node.vendor) != (row["url"].rstrip("/"), row["key"], row.get("vendor")):
                    node = Node(row["name"], row["url"].rstrip("/"), row["key"], vendor=row.get("vendor"))
                node.priority, node.enabled = row["priority"], row["enabled"]
                fresh[node.name] = node
            self.nodes = fresh
        await asyncio.gather(*(self.check(n) for n in self.nodes.values() if n.enabled))
        self._start_checks()
        self.on_change()

    async def check(self, node: Node):
        try:
            status, models = await asyncio.gather(
                self.client.get(f"{node.url}/node/status", headers=node.headers(), timeout=5),
                self.client.get(f"{node.url}/v1/models", headers=node.headers(), timeout=10))
            for r in (status, models):
                if r.status_code != 200:
                    try:
                        said = (r.json().get("error") or {}).get("message")
                    except (ValueError, AttributeError):
                        said = None
                    raise RuntimeError(f"{r.request.url.path} answered {r.status_code}" + (f": {said}" if said else ""))
            node.status, node.models = status.json(), models.json().get("data") or []
            node.up, node.error = True, None
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            if node.up or node.error != str(e):
                logger.warning(f"{'Vendor account' if node.vendor else 'Node'} {node.name} is down: {e or type(e).__name__}")
            node.up, node.error = False, str(e) or type(e).__name__
        node.checked_at = time.time()
        if node.up and self.save_models and not node.vendor:  # the models table is the nodes'; vendors list hundreds
            ids = sorted(m["id"] for m in node.models)
            if self._seen_models.get(node.name) != ids:
                try:
                    await asyncio.to_thread(self.save_models, node.name, node.models)
                    self._seen_models[node.name] = ids
                except Exception as e:  # noqa: BLE001
                    logger.error(f"Can't keep {node.name}'s models in the database: {e}")

    def mark_down(self, name: str, reason: str):
        node = self.nodes.get(name)
        if node and node.up:
            logger.warning(f"Node {name} is down: {reason}")
            node.up, node.error = False, reason
            self.on_change()

    # -- The embedding guard -----------------------------------------------------
    def _order(self, node: Node) -> tuple:
        return node.priority, node.name

    def _embedders(self, found: list[tuple[Node, dict[str, Any]]]) -> list[tuple[Node, dict[str, Any]]]:
        """The embedding models among found, on enabled nodes, best node first."""
        return sorted(((n, m) for n, m in found if n.enabled and "embedding" in (m.get("capabilities") or [])),
                      key=lambda nm: self._order(nm[0]))

    def _groups(self) -> dict[str, list[tuple[Node, dict[str, Any]]]]:
        """Embedding models that more than one node offers under one public name."""
        by_name: dict[str, list[tuple[Node, dict[str, Any]]]] = {}
        for node in self.nodes.values():
            for m in node.models if not node.vendor else []:
                by_name.setdefault(public_name(m), []).append((node, m))
        return {name: members for name, found in by_name.items() if len(members := self._embedders(found)) > 1}

    def _check_of(self, node: Node, m: dict[str, Any]) -> guard.Check | None:
        check = self.checks.get((node.name, m["id"]))
        return check if check is not None and check.fingerprint == guard.fingerprint(m) else None

    def _verdicts(self, members: list[tuple[Node, dict[str, Any]]]) -> dict[str, str]:
        return guard.verdicts([(n.name, self._check_of(n, m)) for n, m in members])

    def _start_checks(self):
        now = time.time()
        for members in self._groups().values():
            for node, m in members:
                key, check = (node.name, m["id"]), self._check_of(node, m)
                if node.up and (check is None or check.due(now)) and key not in self._checking:
                    task = asyncio.create_task(self._probe(node, m))
                    self._checking[key] = task
                    task.add_done_callback(lambda _, key=key: self._checking.pop(key, None))

    async def _probe(self, node: Node, m: dict[str, Any]):
        """Embeds the probes on the node, outside the queue: once per model, and in seconds."""
        check = guard.Check(guard.fingerprint(m), time.time())
        try:
            r = await self.client.post(f"{node.url}/v1/embeddings", headers=node.headers(), timeout=300,
                                       json={"model": m["id"], "input": guard.PROBES})
            if r.status_code != 200:
                raise RuntimeError(f"it answered {r.status_code}")
            data = sorted(r.json().get("data") or [], key=lambda d: d.get("index", 0))
            if len(data) != len(guard.PROBES):
                raise RuntimeError(f"it gave {len(data)} vectors for {len(guard.PROBES)} texts")
            check.vectors = [[float(x) for x in d["embedding"]] for d in data]
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as e:
            check.error = str(e) or type(e).__name__
        self.checks[(node.name, m["id"])] = check
        self._log_verdicts()
        self.on_change()

    def _log_verdicts(self):
        for name, members in self._groups().items():
            for node, verdict in self._verdicts(members).items():
                key, kind = (name, node), verdict.split(" ")[0]
                before = self._said.get(key)
                if kind == "checking" or kind == before:
                    continue
                self._said[key] = kind
                if not guard.pooled(verdict):
                    logger.warning(f"Embedding guard: {node}'s {name}: {verdict}. It gets no requests for local/{name}")
                elif before in ("differs", "check"):
                    logger.info(f"Embedding guard: {node}'s {name} is pooled again ({verdict})")

    async def settle(self):
        """Waits for the checks that are running (for tests, and for `hub check`)."""
        while self._checking:
            await asyncio.gather(*list(self._checking.values()), return_exceptions=True)

    def embedding_report(self) -> dict[str, dict[str, str]]:
        """{public name: {node: verdict}} for the embedding models that more than one node offers."""
        return {name: self._verdicts(members) for name, members in sorted(self._groups().items())}

    async def run(self, every: float):
        while True:
            try:
                await self.refresh()
            except Exception:
                logger.exception("Checking the nodes failed")
            await asyncio.sleep(every)

    # -- Finding models ----------------------------------------------------------
    def split(self, requested: str) -> tuple[str | None, str]:
        """'local/x' -> (None, 'x'); 'node/x' -> ('node', 'x'); 'x' -> (None, 'x')."""
        first, sep, rest = str(requested).partition("/")
        if sep and first == LOCAL:
            return None, plain(rest)
        if sep and first in self.nodes:
            return first, plain(rest)
        return None, plain(requested)

    def _matches(self, requested: str) -> list[tuple[Node, dict[str, Any]]]:
        pinned, name = self.split(requested)
        wanted = {name, name.replace(":", "-")}
        found = []
        for node in self.nodes.values():
            if (pinned and node.name != pinned) or (node.vendor and not pinned):
                continue  # a vendor only when the request names it
            for m in node.models:
                if wanted & names_of(m):
                    found.append((node, m))
                    break
        return found

    def known(self, requested: str) -> bool:
        """Whether any enabled node has, or last had, the model, up or not."""
        return any(node.enabled for node, _ in self._matches(requested))

    def public_of(self, requested: str) -> str | None:
        found = self._matches(requested)
        return public_name(found[0][1]) if found else None

    def name_of(self, requested: str) -> str | None:
        """The name the model is listed and recorded by: local/<name>, or <vendor>/<id> for a vendor's."""
        found = self._matches(requested)
        if not found:
            return None
        node, m = found[0]
        return f"{node.name}/{m['id']}" if node.vendor else f"{LOCAL}/{public_name(m)}"

    def vendor_of(self, requested: str) -> Node | None:
        """The vendor account a request names, if it names one."""
        node = self.nodes.get(self.split(requested)[0] or "")
        return node if node is not None and node.vendor else None

    def targets(self, requested: str, embedding: bool = False) -> list[Target]:
        """Where the model can run now: nodes that are up and enabled, and whose backend for it is available.
        embedding: for an embedding request, which the guard may keep from some nodes."""
        found = self._matches(requested)
        if embedding and self.split(requested)[0] is None:
            found = self._guarded(found)
        out = []
        for node, m in found:
            if not (node.enabled and node.up and m.get("status", "ready") == "ready"):
                continue
            slots = node.slots(m.get("backend", ""))
            if slots:
                out.append(Target(node.name, m.get("backend", ""), m["id"], slots, node.priority))
        return out

    def _guarded(self, found: list[tuple[Node, dict[str, Any]]]) -> list[tuple[Node, dict[str, Any]]]:
        members = self._embedders(found)
        if len(members) < 2:
            return found
        verdicts = self._verdicts(members)
        allowed = {n for n, v in verdicts.items() if guard.pooled(v)}
        if not allowed:  # nothing checked yet: the best node that is up serves alone
            allowed = {next((n.name for n, _ in members if n.up), members[0][0].name)}
        return [(n, m) for n, m in found if n.name in allowed]

    def models(self) -> list[dict[str, Any]]:
        """The models of the nodes that are up, one entry per public name, in OpenAI's form."""
        merged: dict[str, dict[str, Any]] = {}
        for node in sorted(self.nodes.values(), key=lambda n: (n.priority, n.name)):
            if not (node.enabled and node.up):
                continue
            if node.vendor:
                for m in node.models:
                    merged[f"{node.name}/{m['id']}"] = {
                        "id": f"{node.name}/{m['id']}", "object": "model", "created": 0, "owned_by": node.name,
                        "vendor": node.vendor, "display_name": m.get("display_name"),
                        "capabilities": m.get("capabilities") or [], "context_length": m.get("context_length"),
                        "size_mb": None, "nodes": [node.name]}
                continue
            for m in node.models:
                name = public_name(m)
                entry = merged.setdefault(name, {
                    "id": f"{LOCAL}/{name}", "object": "model", "created": int(m.get("created") or 0), "owned_by": LOCAL,
                    "capabilities": [], "context_length": m.get("context_length"), "size_mb": m.get("size_mb"), "nodes": []})
                entry["nodes"].append(node.name)
                entry["capabilities"] = sorted(set(entry["capabilities"]) | set(m.get("capabilities") or []))
                if m.get("context_length"):
                    entry["context_length"] = min(entry["context_length"] or m["context_length"], m["context_length"])
        for name, verdicts in self.embedding_report().items():
            if name in merged:
                merged[name]["embedding_check"] = verdicts
        return sorted(merged.values(), key=lambda e: e["id"])

    def loaded(self) -> list[tuple[str, str]]:
        """(node, model id) of the models that are in memory now."""
        return [(n.name, m) for n in self.nodes.values() if n.up for m in n.status.get("loaded_models") or []]
