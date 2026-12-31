"""
A node's web service. Every address except /health needs the node's key, which only the hub has.

  /health                 is it up
  /v1/*                   models, chat, completions and embeddings in OpenAI's format (api.py)
  /node/status            backends, loaded models, slots, memory and load
  /node/load, /node/unload
  /node/hub/*             finding and downloading .rkllm models (downloads.py)
"""

import contextlib
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .. import VERSION, config, keys, system
from ..backends import BadRequest
from ..engine import AIEngine
from ..security import Guard
from . import api, downloads

logger = logging.getLogger("homelab_ai.node")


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
    engine = AIEngine(config.backend_config(current()))
    key_file = config.resolve(current()["node"]["key_file"])
    hub_routes, model_downloads = downloads.routes(config.resolve(current()["node"]["models_dir"]), key_file.parent / "hf_token")

    async def health(request: Request):
        c = current()
        return JSONResponse({"status": "ok", "role": "node", "name": c["node"]["name"], "version": VERSION,
                             "key_set": node_key.record() is not None})

    async def status(request: Request):
        c = current()
        record = node_key.record() or {}
        backends = await run_in_threadpool(engine.backend_status)
        return JSONResponse({"name": c["node"]["name"], "version": VERSION, "key_id": record.get("id"),
                             "backends": backends, "loaded_models": engine.get_loaded_models(),
                             "slots": sum(b["slots"] for b in backends if b["available"]), **system.info()})

    async def load(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        name = body.get("model") if isinstance(body, dict) else None
        if not isinstance(name, str) or not name:
            return api.error(BadRequest("'model' is required"))
        try:
            model = await run_in_threadpool(engine.load, name)
        except (RuntimeError, ValueError) as e:
            return api.error(e)
        return JSONResponse({"status": "success", "loaded": model["id"]})

    async def unload(request: Request):
        return JSONResponse({"status": "success", "unloaded": await run_in_threadpool(engine.unload_all)})

    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        model_downloads.cancel_all()
        engine.unload_all()  # stops the models' processes

    app = Starlette(routes=[
        Route("/health", health),
        Route("/node/status", status),
        Route("/node/load", load, methods=["POST"]),
        Route("/node/unload", unload, methods=["POST"]),
        *api.routes(engine),
        *hub_routes,
    ], lifespan=lifespan)
    guarded = Guard(app, lambda: current()["node"], node_key.accepts)
    guarded.engine = engine  # for tests
    return guarded
