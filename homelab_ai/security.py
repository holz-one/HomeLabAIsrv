"""Who may call: a network check, then a key. ASGI middleware, so that streamed replies pass through untouched."""

import ipaddress
import json
from collections.abc import Callable, Iterable
from typing import Any

from . import keys

OPEN_PATHS = {"/health"}  # answered without a key, but still only to allowed networks


def in_networks(ip: str, cidrs: Iterable[str]) -> bool:
    try:
        address = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    if address.version == 6 and address.ipv4_mapped:
        address = address.ipv4_mapped
    for cidr in cidrs:
        network = ipaddress.ip_network(cidr, strict=False)
        if address.version == network.version and address in network:
            return True
    return False


def client_ip(scope: dict[str, Any], trusted_proxies: list[str]) -> str:
    """The caller's address. X-Forwarded-For counts only when the connection comes from a trusted proxy."""
    peer = (scope.get("client") or ("", 0))[0] or ""
    if not in_networks(peer, trusted_proxies):
        return peer
    for name, value in scope.get("headers", []):
        if name == b"x-forwarded-for":
            # the last address that isn't a trusted proxy is the one that connected to them
            for hop in reversed([h.strip() for h in value.decode("latin-1").split(",") if h.strip()]):
                if not in_networks(hop, trusted_proxies):
                    return hop
    return peer


def _header(scope: dict[str, Any], wanted: bytes) -> str | None:
    for name, value in scope.get("headers", []):
        if name == wanted:
            return value.decode("latin-1")
    return None


async def _refuse(send, status: int, message: str, error_type: str):
    body = json.dumps({"error": {"message": message, "type": error_type, "code": None}}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    if status == 401:
        headers.append((b"www-authenticate", b"Bearer"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class Guard:
    """
    settings(): the config section (node or hub), read on each request.
    accepts(key, scope): whether a key may call; None when keys are not checked here.
    own_login: paths under these prefixes check who calls themselves (the hub's console, with its sessions); the
    network check still applies to them.
    """

    def __init__(self, app, settings: Callable[[], dict[str, Any]], accepts: Callable[[str, dict[str, Any]], bool] | None,
                 own_login: tuple[str, ...] = ()):
        self.app, self.settings, self.accepts, self.own_login = app, settings, accepts, own_login

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":  # nothing here uses them; refuse rather than let one past the checks
            return await send({"type": "websocket.close", "code": 1008})
        if scope["type"] != "http":  # lifespan
            return await self.app(scope, receive, send)
        settings = self.settings()
        ip = client_ip(scope, settings["trusted_proxies"])
        if not in_networks(ip, settings["allowed_cidrs"]):
            return await _refuse(send, 403, f"{ip} is not on an allowed network", "permission_error")
        path = scope["path"]
        own = any(path == p or path.startswith(p + "/") for p in self.own_login)
        if path not in OPEN_PATHS and not own and self.accepts is not None:
            key = keys.from_header(_header(scope, b"authorization"))
            if not key:
                return await _refuse(send, 401, "Send a key: Authorization: Bearer <key>", "authentication_error")
            if not self.accepts(key, scope):
                return await _refuse(send, 401, "This key is not valid here", "authentication_error")
        scope.setdefault("state", {})["client_ip"] = ip
        return await self.app(scope, receive, send)
