"""
The nodes the hub sends work to: which are up, which models each has, and how many requests each backend takes at once.

Every few seconds the hub reads the nodes table (so `hub add-node` works without a restart) and asks each node for
/node/status and /v1/models. A node that doesn't answer, or answers with an error, is down until it answers again.

Model names. Apps ask for:
  local/<name>    the model on any node that has it (what /v1/models lists)
  <name>          the same, for apps that only know a model's own name, such as nomic-embed-text or qwen3:1.7b
  <node>/<name>   the model on that node only
A model's <name> is its first alias on the node, or the last part of its id, without Ollama's ":latest".
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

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

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"}

    def slots(self, backend: str) -> int:
        for b in self.status.get("backends") or []:
            if b.get("name") == backend:
                return max(1, int(b.get("slots") or 1)) if b.get("available") else 0
        return 1

    def public(self) -> dict[str, Any]:
        return {"name": self.name, "url": self.url, "priority": self.priority, "enabled": self.enabled, "up": self.up,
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
                if node is None or (node.url, node.key) != (row["url"].rstrip("/"), row["key"]):
                    node = Node(row["name"], row["url"].rstrip("/"), row["key"])
                node.priority, node.enabled = row["priority"], row["enabled"]
                fresh[node.name] = node
            self.nodes = fresh
        await asyncio.gather(*(self.check(n) for n in self.nodes.values() if n.enabled))
        self.on_change()

    async def check(self, node: Node):
        try:
            status, models = await asyncio.gather(
                self.client.get(f"{node.url}/node/status", headers=node.headers(), timeout=5),
                self.client.get(f"{node.url}/v1/models", headers=node.headers(), timeout=10))
            for r in (status, models):
                if r.status_code != 200:
                    raise RuntimeError(f"{r.request.url.path} answered {r.status_code}")
            node.status, node.models = status.json(), models.json().get("data") or []
            node.up, node.error = True, None
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            if node.up or node.error != str(e):
                logger.warning(f"Node {node.name} is down: {e or type(e).__name__}")
            node.up, node.error = False, str(e) or type(e).__name__
        node.checked_at = time.time()
        if node.up and self.save_models:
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
            if pinned and node.name != pinned:
                continue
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

    def targets(self, requested: str) -> list[Target]:
        """Where the model can run now: nodes that are up and enabled, and whose backend for it is available."""
        out = []
        for node, m in self._matches(requested):
            if not (node.enabled and node.up and m.get("status", "ready") == "ready"):
                continue
            slots = node.slots(m.get("backend", ""))
            if slots:
                out.append(Target(node.name, m.get("backend", ""), m["id"], slots, node.priority))
        return out

    def models(self) -> list[dict[str, Any]]:
        """The models of the nodes that are up, one entry per public name, in OpenAI's form."""
        merged: dict[str, dict[str, Any]] = {}
        for node in sorted(self.nodes.values(), key=lambda n: (n.priority, n.name)):
            if not (node.enabled and node.up):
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
        return sorted(merged.values(), key=lambda e: e["id"])

    def loaded(self) -> list[tuple[str, str]]:
        """(node, model id) of the models that are in memory now."""
        return [(n.name, m) for n in self.nodes.values() if n.up for m in n.status.get("loaded_models") or []]
