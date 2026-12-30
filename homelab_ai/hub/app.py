"""
The hub's web service. So far only /health: app keys arrive with the database in phase 4, and until then every
other address is refused.
"""

from collections.abc import Callable
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .. import VERSION, config
from ..security import Guard


def create_app(cfg: dict[str, Any] | None = None, get_cfg: Callable[[], dict[str, Any]] | None = None) -> Any:
    state = {"cfg": cfg or config.load()}
    current = get_cfg or (lambda: state["cfg"])

    async def health(request: Request):
        return JSONResponse({"status": "ok", "role": "hub", "version": VERSION, "public_url": current()["hub"]["public_url"]})

    app = Starlette(routes=[Route("/health", health)])
    return Guard(app, lambda: current()["hub"], lambda key, scope: False)
