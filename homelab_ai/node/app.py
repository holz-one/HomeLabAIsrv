"""
A node's web service. Every address except /health needs the node's key, which only the hub has.
The model backends (onnx, rkllm, ollama, huggingface) come in phase 3; until then the node has no models.
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .. import VERSION, config, keys, system
from ..security import Guard


class NodeKey:
    """The node's key record, read again when its file changes, so a new key works without a restart."""

    def __init__(self, path: Path):
        self.path, self._seen, self._record = path, None, None

    def record(self) -> dict[str, Any] | None:
        try:
            stat = os.stat(self.path)
            seen = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            self._seen, self._record = None, None
            return None
        if seen != self._seen:
            self._seen, self._record = seen, keys.read_record(self.path)
        return self._record

    def accepts(self, key: str, _scope=None) -> bool:
        return keys.matches(key, self.record() or {})


def create_app(cfg: dict[str, Any] | None = None, get_cfg: Callable[[], dict[str, Any]] | None = None) -> Any:
    state = {"cfg": cfg or config.load()}
    current = get_cfg or (lambda: state["cfg"])
    node_key = NodeKey(config.resolve(current()["node"]["key_file"]))

    async def health(request: Request):
        c = current()
        return JSONResponse({"status": "ok", "role": "node", "name": c["node"]["name"], "version": VERSION,
                             "key_set": node_key.record() is not None})

    async def models(request: Request):
        return JSONResponse({"object": "list", "data": []})

    async def status(request: Request):
        c = current()
        record = node_key.record() or {}
        return JSONResponse({"name": c["node"]["name"], "version": VERSION, "key_id": record.get("id"),
                             "backends": [], "loaded_models": [], **system.info()})

    app = Starlette(routes=[
        Route("/health", health),
        Route("/v1/models", models),
        Route("/node/status", status),
    ])
    return Guard(app, lambda: current()["node"], node_key.accepts)
