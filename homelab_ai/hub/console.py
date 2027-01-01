"""
The hub's console, at /console: usage and costs, the nodes and vendors, app keys, prices and batches, in a browser.

Signing in takes a code from an authenticator app, and on a browser that isn't remembered the admin key too (hladm_...,
made with `hub new-admin-key`, which also sets up the app). The admin key makes the browser remembered for DEVICE_DAYS,
so that then a code is enough. Signing in gives the browser a session cookie for SESSION_HOURS. Sessions are kept in the database (console_sessions), so a restart of the hub doesn't sign anyone out;
revoking the admin key signs it out at once. Every change made here is written to console_log.

Nodes' and vendors' own keys are never typed in here: those stay `hub add-node` and `hub add-vendor` in a terminal.
App keys made here are shown once, on the page that made them.

The pages are rendered on the hub, need no JavaScript, and load nothing from elsewhere. Forms are protected by a
SameSite=Strict cookie, a token of the session in each form, and the browser's Origin header.
"""

import asyncio
import collections
import hashlib
import hmac
import json
import logging
import secrets
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import jinja2
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

from .. import VERSION, keys
from . import db, totp
from .batches import Store

logger = logging.getLogger("homelab_ai.hub")

COOKIE = "hub_console"
SESSION_HOURS = 12
DEVICE_COOKIE = "hub_console_browser"
DEVICE_DAYS = 30       # a browser that signed in with the admin key needs only a code for this long
LOGIN_TRIES = 10       # failed sign-ins from one address in LOGIN_PERIOD, then it waits
LOGIN_PERIOD = 300
CODE_TRIES = 5         # wrong codes for one admin key in CODE_PERIOD, then it waits
CODE_PERIOD = 900
PAGES = Path(__file__).with_name("console_pages")
HEADERS = {  # nothing from elsewhere, no frames, nothing kept by the browser's cache
    "Content-Security-Policy": "default-src 'none'; style-src 'self'; img-src 'self'; form-action 'self'; "
                               "frame-ancestors 'none'; base-uri 'none'",
    "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin",
    "Cache-Control": "no-store",
}

_env = jinja2.Environment(loader=jinja2.FileSystemLoader(PAGES), autoescape=True, trim_blocks=True, lstrip_blocks=True)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def form_token(session: str) -> str:
    """The token each form carries: it comes from the session's cookie, which other sites can't read."""
    return hmac.new(session.encode(), b"console form", hashlib.sha256).hexdigest()[:32]


# -- Charts ---------------------------------------------------------------------------------
def columns(days: list[tuple[date, float]], width: int = 640, height: int = 140, unit: str = "") -> dict[str, Any]:
    """A column chart of one value a day, as shapes for the page's inline SVG."""
    top = max((v for _, v in days), default=0) or 1
    slot = width / max(1, len(days))
    bar = min(24, max(2, slot - 2))  # 2px of air between columns, and never wider than 24
    shapes = []
    for i, (day, value) in enumerate(days):
        h = value / top * (height - 4)
        x = i * slot + (slot - bar) / 2
        y = height - h
        r = min(4, bar / 2, h)
        # square at the baseline, rounded at the data end
        path = (f"M{x:.1f},{height} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + bar - r:.1f} "
                f"Q{x + bar:.1f},{y:.1f} {x + bar:.1f},{y + r:.1f} V{height} Z") if h > 0 else ""
        shapes.append({"x": i * slot, "w": slot, "path": path, "title": f"{day:%a %d %b}: {_number(value, unit)}"})
    return {"width": width, "height": height, "shapes": shapes, "top": _number(top if top != 1 or any(v for _, v in days) else 0, unit),
            "first": f"{days[0][0]:%d %b}" if days else "", "last": f"{days[-1][0]:%d %b}" if days else ""}


def _number(value: float, unit: str) -> str:
    if unit == "$":
        return f"${value:,.4f}" if value < 1 else f"${value:,.2f}"
    return f"{value:,.0f}"


# -- The pages' data ----------------------------------------------------------------------------
def overview(conn) -> dict[str, Any]:
    last_day = conn.execute(
        "SELECT count(*) AS requests, count(*) FILTER (WHERE status <> 200) AS failed, coalesce(sum(cost_usd), 0) AS cost, "
        "coalesce(sum(prompt_tokens), 0) + coalesce(sum(completion_tokens), 0) AS tokens "
        "FROM requests WHERE started_at > now() - interval '24 hours'").fetchone()
    month = conn.execute(
        "SELECT coalesce(sum(cost_usd), 0) AS cost FROM requests "
        "WHERE started_at >= date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'").fetchone()
    rows = conn.execute(
        "SELECT (started_at AT TIME ZONE 'UTC')::date AS day, count(*) AS requests, count(*) FILTER (WHERE status <> 200) AS failed, "
        "coalesce(sum(cost_usd), 0) AS cost, coalesce(sum(prompt_tokens), 0) + coalesce(sum(completion_tokens), 0) AS tokens "
        "FROM requests WHERE started_at >= (now() AT TIME ZONE 'UTC')::date - 29 GROUP BY 1").fetchall()
    found = {r["day"]: r for r in rows}
    today = datetime.now(UTC).date()
    daily = []
    for n in range(29, -1, -1):
        day = today - timedelta(days=n)
        r = found.get(day) or {"requests": 0, "failed": 0, "cost": 0, "tokens": 0}
        daily.append({"day": day, "requests": r["requests"], "failed": r["failed"], "cost": float(r["cost"]), "tokens": r["tokens"]})
    return {"last_day": last_day, "month_cost": month["cost"], "daily": daily,
            "requests_chart": columns([(d["day"], d["requests"]) for d in daily]),
            "cost_chart": columns([(d["day"], d["cost"]) for d in daily], unit="$")}


def usage(conn, days: int) -> dict[str, Any]:
    by_model = conn.execute(
        "SELECT coalesce(app_name, '-') AS app, coalesce(model, model_requested, '-') AS model, count(*) AS requests, "
        "count(*) FILTER (WHERE status <> 200) AS failed, coalesce(sum(prompt_tokens), 0) AS tokens_in, "
        "coalesce(sum(completion_tokens), 0) AS tokens_out, round(avg(total_ms)) AS avg_ms, "
        "round(avg(queue_ms)) AS avg_queue_ms, sum(cost_usd) AS cost, count(*) FILTER (WHERE batch_id IS NOT NULL) AS batched "
        "FROM requests WHERE started_at > now() - make_interval(days => %s) GROUP BY 1, 2 ORDER BY 3 DESC", (days,)).fetchall()
    by_target = conn.execute(
        "SELECT coalesce(target, '-') AS target, coalesce(target_kind, '-') AS kind, count(*) AS requests, "
        "count(*) FILTER (WHERE status <> 200) AS failed, round(avg(total_ms)) AS avg_ms, "
        "round(avg(first_token_ms)) AS avg_first_ms, sum(cost_usd) AS cost "
        "FROM requests WHERE started_at > now() - make_interval(days => %s) GROUP BY 1, 2 ORDER BY 3 DESC", (days,)).fetchall()
    errors = conn.execute(
        "SELECT started_at, app_name, model, target, status, error FROM requests "
        "WHERE started_at > now() - make_interval(days => %s) AND status <> 200 ORDER BY started_at DESC LIMIT 50",
        (days,)).fetchall()
    return {"by_model": by_model, "by_target": by_target, "errors": errors}


# -- Reading forms ----------------------------------------------------------------------------
class FormError(ValueError):
    pass


def _whole(form, name: str, label: str, low: int = 1) -> int | None:
    text = str(form.get(name) or "").strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError:
        raise FormError(f"{label} must be a whole number") from None
    if value < low:
        raise FormError(f"{label} must be {low} or more")
    return value


def _money(form, name: str, label: str, required: bool = False) -> Decimal | None:
    text = str(form.get(name) or "").strip().lstrip("$")
    if not text:
        if required:
            raise FormError(f"{label} is needed")
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise FormError(f"{label} must be a number, such as 2.50") from None
    if not value.is_finite() or value < 0 or (value == 0 and not required):
        raise FormError(f"{label} must be above 0" + ("" if required else ", or empty for no limit"))
    return value


def _patterns(form) -> list[str]:
    text = str(form.get("models") or "")
    return [p for p in (x.strip() for x in text.replace(",", "\n").splitlines()) if p]


def key_limits(form) -> dict[str, Any]:
    priority = form.get("priority") or "interactive"
    keep = form.get("keep_bodies") or "none"
    if priority not in db.PRIORITIES or keep not in db.KEEP_BODIES:
        raise FormError("Pick a priority and what to keep from the lists")
    return {"models": _patterns(form), "priority": priority, "rpm": _whole(form, "rpm", "Requests per minute"),
            "max_parallel": _whole(form, "max_parallel", "Requests at once"), "keep_bodies": keep,
            "usd_per_day": _money(form, "usd_per_day", "The daily cap"),
            "usd_per_month": _money(form, "usd_per_month", "The monthly cap")}


# -- The addresses -------------------------------------------------------------------------------
def routes(hub: Any, run: Callable[[Callable[[Any], Any]], Any], settings: Callable[[], dict[str, Any]],
           master: Callable[[], str]) -> list:
    """
    hub: the hub's parts (registry, queue, keys, runner, batches, refresh_keys).
    run(work): runs work(conn) on the hub's database, in the calling thread.
    master(): the hub's master key, which decrypts the admins' authenticator secrets.
    """
    failures: dict[str, collections.deque] = collections.defaultdict(collections.deque)        # by address
    code_failures: dict[str, collections.deque] = collections.defaultdict(collections.deque)   # by admin key

    async def query(work):
        return await asyncio.to_thread(run, work)

    def peer(request: Request) -> str | None:
        ip = request.scope.get("state", {}).get("client_ip")
        return ip if ip and ip[0].isalnum() and ip != "testclient" else None

    def https(request: Request) -> bool:
        if request.url.scheme == "https":
            return True
        from ..security import in_networks
        connected = (request.scope.get("client") or ("", 0))[0] or ""
        return (request.headers.get("x-forwarded-proto") == "https"
                and in_networks(connected, settings()["trusted_proxies"]))

    def page(request: Request, name: str, admin: dict | None, status: int = 200, **context) -> HTMLResponse:
        context = {"said": request.query_params.get("said"), "problem": request.query_params.get("problem"), **context}
        body = _env.get_template(name).render(
            admin=admin, path=request.url.path, token=form_token(request.cookies.get(COOKIE, "")) if admin else "",
            version=VERSION, **context)
        return HTMLResponse(body, status, headers=HEADERS)

    def back(to: str, said: str | None = None, problem: str | None = None) -> RedirectResponse:
        query = f"?said={quote(said)}" if said else f"?problem={quote(problem)}" if problem else ""
        return RedirectResponse(to + query, 303, headers=HEADERS)

    async def signed_in(request: Request) -> dict | None:
        token = request.cookies.get(COOKIE)
        if not token or len(token) > 100:
            return None
        return await query(lambda c: c.execute(
            "SELECT a.id, a.name FROM console_sessions s JOIN admin_keys a ON a.id = s.admin_key_id "
            "WHERE s.hash = %s AND s.expires_at > now() AND a.revoked_at IS NULL", (_hash(token),)).fetchone())

    def same_origin(request: Request) -> bool:
        """The browser says where a form came from; it must be this console."""
        origin = request.headers.get("origin")
        if not origin:
            referer = request.headers.get("referer")
            origin = f"{urlsplit(referer).scheme}://{urlsplit(referer).netloc}" if referer else None
        if origin is None:
            return True  # old browsers and tools: the SameSite cookie and the form's token still hold
        return urlsplit(origin).netloc == request.headers.get("host", "")

    def guarded(handler):
        """A page for signed-in admins. A form sent to it must carry the session's token."""
        async def wrapper(request: Request):
            admin = await signed_in(request)
            if admin is None:
                if request.method == "POST":
                    return back("/console/login", problem="Your session ended: sign in again")
                return RedirectResponse(f"/console/login?next={quote(request.url.path)}", 303, headers=HEADERS)
            form = None
            if request.method == "POST":
                form = await request.form(max_files=0, max_fields=50)
                sent = str(form.get("token") or "")
                if not same_origin(request) or not hmac.compare_digest(sent, form_token(request.cookies.get(COOKIE, ""))):
                    return Response("This form didn't come from the console", 403, headers=HEADERS)
            try:
                return await handler(request, admin, form)
            except FormError as e:
                return back(request.url.path, problem=str(e))
        return wrapper

    async def log(request: Request, admin: dict, action: str, **detail):
        logger.info(f"Console: {admin['name']} {action} {json.dumps(detail, default=str)}")
        await query(lambda c: c.execute(
            "INSERT INTO console_log (admin_key_id, admin_name, action, detail, client_ip) VALUES (%s, %s, %s, %s, %s)",
            (admin["id"], admin["name"], action, json.dumps(detail, default=str), peer(request))))

    async def keys_changed():
        await hub.refresh_keys()

    def nodes_changed():
        asyncio.get_running_loop().create_task(hub.registry.refresh())  # asks the nodes: may take a few seconds

    # -- Signing in and out ------------------------------------------------------------
    async def device_of(request: Request) -> dict | None:
        """The admin whose browser this is, if it signed in with the admin key in the last DEVICE_DAYS."""
        token = request.cookies.get(DEVICE_COOKIE)
        if not token or len(token) > 100:
            return None
        return await query(lambda c: c.execute(
            "SELECT a.id, a.name FROM console_devices d JOIN admin_keys a ON a.id = d.admin_key_id "
            "WHERE d.hash = %s AND d.expires_at > now() AND a.revoked_at IS NULL", (_hash(token),)).fetchone())

    def admin_with_secret(key_id: str) -> dict | None:
        return run(lambda c: c.execute(
            "SELECT id, name, hash, totp_step, pgp_sym_decrypt(totp_enc, %s) AS totp FROM admin_keys "
            "WHERE id = %s AND revoked_at IS NULL", (master(), key_id)).fetchone())

    def too_many(tries: collections.deque, most: int, period: float) -> bool:
        now = time.monotonic()
        while tries and now - tries[0] > period:
            tries.popleft()
        return len(tries) >= most

    async def login(request: Request):
        device = await device_of(request)
        with_key = not device or request.query_params.get("key") == "1"
        nxt = request.query_params.get("next", "")
        if request.method == "GET":
            if await signed_in(request):
                return RedirectResponse("/console/", 303, headers=HEADERS)
            return page(request, "login.html", None, device=device, with_key=with_key, next=nxt)
        form = await request.form(max_files=0, max_fields=6)
        nxt = str(form.get("next") or "")
        ip = peer(request) or "-"

        def refuse(problem: str, status: int = 401):
            return page(request, "login.html", None, status, problem=problem, device=device,
                        with_key=bool(form.get("key")) or not device, next=nxt)

        if too_many(failures[ip], LOGIN_TRIES, LOGIN_PERIOD):
            return refuse("Too many tries: wait a few minutes", 429)
        key = str(form.get("key") or "").strip()
        if key:
            key_id = keys.key_id(key)
            row = await asyncio.to_thread(admin_with_secret, key_id) \
                if key_id and key.startswith(keys.PREFIXES["admin"] + "_") else None
            if row is None or not hmac.compare_digest(keys._hash(key), row["hash"]):
                failures[ip].append(time.monotonic())
                logger.warning(f"Console: a sign-in from {ip} failed (key)")
                return refuse("That is an app key; the console takes an admin key (hladm_..., from `hub new-admin-key`)"
                              if key.startswith(keys.PREFIXES["app"] + "_") else "That key doesn't open the console")
        elif device:
            row = await asyncio.to_thread(admin_with_secret, device["id"])
            if row is None:
                return refuse("This browser's admin key was revoked")
        else:
            return refuse("This browser isn't remembered: type the admin key too")
        if too_many(code_failures[row["id"]], CODE_TRIES, CODE_PERIOD):
            return refuse(f"Too many wrong codes for {row['name']}: wait a few minutes", 429)
        step = totp.verify(row["totp"], str(form.get("code") or ""), row["totp_step"])
        used = step is not None and await query(lambda c: c.execute(
            "UPDATE admin_keys SET totp_step = %s, last_login_at = now() WHERE id = %s AND (totp_step IS NULL OR totp_step < %s)",
            (step, row["id"], step)).rowcount == 1)
        if not used:
            failures[ip].append(time.monotonic())
            code_failures[row["id"]].append(time.monotonic())
            logger.warning(f"Console: a sign-in from {ip} as {row['name']} failed (code)")
            return refuse("That code isn't right, or was used already: wait for the next one")
        session = secrets.token_urlsafe(32)
        remember = bool(key) and form.get("remember") == "on"
        browser = secrets.token_urlsafe(32) if remember else None

        def begin(c):
            with c.transaction():
                c.execute("DELETE FROM console_sessions WHERE expires_at < now()")
                c.execute("DELETE FROM console_devices WHERE expires_at < now()")
                c.execute("INSERT INTO console_sessions (hash, admin_key_id, expires_at, client_ip) "
                          "VALUES (%s, %s, now() + make_interval(hours => %s), %s)",
                          (_hash(session), row["id"], SESSION_HOURS, peer(request)))
                if browser:
                    c.execute("INSERT INTO console_devices (hash, admin_key_id, browser, expires_at, client_ip) "
                              "VALUES (%s, %s, %s, now() + make_interval(days => %s), %s)",
                              (_hash(browser), row["id"], request.headers.get("user-agent", "")[:300], DEVICE_DAYS, peer(request)))
                elif not key:
                    c.execute("UPDATE console_devices SET last_used_at = now() WHERE hash = %s",
                              (_hash(request.cookies.get(DEVICE_COOKIE, "")),))
        await query(begin)
        how = "with the admin key and a code" + (", and remembered this browser" if browser else "") if key \
            else "with a code, on a remembered browser"
        await log(request, row, "signed in", how=how)
        to = nxt if nxt.startswith("/console/") and "//" not in nxt else "/console/"
        response = RedirectResponse(to, 303, headers=HEADERS)
        secure = https(request)
        response.set_cookie(COOKIE, session, max_age=SESSION_HOURS * 3600, path="/console", httponly=True,
                            samesite="strict", secure=secure)
        if browser:
            response.set_cookie(DEVICE_COOKIE, browser, max_age=DEVICE_DAYS * 86400, path="/console", httponly=True,
                                samesite="strict", secure=secure)
        return response

    async def logout(request: Request, admin, form):
        token = request.cookies.get(COOKIE, "")
        await query(lambda c: c.execute("DELETE FROM console_sessions WHERE hash = %s", (_hash(token),)))
        forget = form.get("forget") == "on"
        if forget:
            await query(lambda c: c.execute("DELETE FROM console_devices WHERE hash = %s",
                                            (_hash(request.cookies.get(DEVICE_COOKIE, "")),)))
        await log(request, admin, "signed out" + (" and forgot this browser" if forget else ""))
        response = back("/console/login", said="Signed out" + (", and this browser is forgotten" if forget else ""))
        response.delete_cookie(COOKIE, path="/console")
        if forget:
            response.delete_cookie(DEVICE_COOKIE, path="/console")
        return response

    async def forget_browser(request: Request, admin, form):
        prefix = str(form.get("id") or "")
        if len(prefix) != 12 or not all(ch in "0123456789abcdef" for ch in prefix):
            raise FormError("Which browser?")
        gone = await query(lambda c: c.execute("DELETE FROM console_devices WHERE left(hash, 12) = %s", (prefix,)).rowcount)
        if not gone:
            raise FormError("That browser was forgotten already")
        await log(request, admin, "forgot a browser", id=prefix)
        return back("/console/log", said="That browser needs the admin key again")

    # -- Pages ------------------------------------------------------------------------------
    async def home(request: Request, admin, form):
        data = await query(overview)
        nodes = [n for n in hub.registry.nodes.values() if not n.vendor]
        vendors = [n for n in hub.registry.nodes.values() if n.vendor]
        return page(request, "overview.html", admin, data=data, nodes=nodes, vendors=vendors, queue=hub.queue.stats(),
                    batches=hub.runner.stats(), database=hub.database.error or "ok")

    async def nodes(request: Request, admin, form):
        if form is not None:
            name, kind = str(form.get("name") or ""), form.get("kind")
            enabled = {"enable": True, "disable": False}.get(str(form.get("do") or ""))
            if kind == "vendor":
                parallel = _whole(form, "max_parallel", "Requests at once")
                if not await query(lambda c: db.set_vendor(c, name, enabled, parallel)):
                    raise FormError(f"There is no vendor account {name}")
                await log(request, admin, "changed vendor", name=name, enabled=enabled, max_parallel=parallel)
            else:
                priority = _whole(form, "priority", "Priority", low=0)
                if not await query(lambda c: db.set_node(c, name, enabled, priority)):
                    raise FormError(f"There is no node {name}")
                await log(request, admin, "changed node", name=name, enabled=enabled, priority=priority)
            nodes_changed()
            return back("/console/nodes", said=f"{name} changed. The hub checks it again now")
        rows = await query(lambda c: (db.nodes(c), db.vendors(c)))
        live = hub.registry.nodes
        return page(request, "nodes.html", admin, nodes=rows[0], vendors=rows[1], live=live,
                    guard=hub.registry.embedding_report())

    async def app_keys(request: Request, admin, form):
        if form is not None:
            do = form.get("do")
            if do == "new":
                name = str(form.get("name") or "").strip()
                if not name:
                    raise FormError("Give the key a name, such as the app's")
                limits = key_limits(form)
                key, row = await query(lambda c: db.new_app_key(c, name, limits["models"], limits["priority"], limits["rpm"],
                                                                 limits["max_parallel"], limits["keep_bodies"],
                                                                 limits["usd_per_day"], limits["usd_per_month"]))
                await log(request, admin, "made app key", id=row["id"], name=name, **limits)
                await keys_changed()
                return page(request, "new_key.html", admin, key=key, row=row)
            key_id = str(form.get("id") or "")
            if do == "revoke":
                if not await query(lambda c: db.revoke_app_key(c, key_id)):
                    raise FormError(f"There is no app key {key_id} that works")
                await log(request, admin, "revoked app key", id=key_id)
                await keys_changed()
                return back("/console/keys", said=f"App key {key_id} revoked: it stopped working")
            limits = key_limits(form)
            try:
                changed = await query(lambda c: db.set_app_key(c, key_id, **limits))
            except ValueError as e:
                raise FormError(str(e)) from None
            if not changed:
                raise FormError(f"There is no app key {key_id} that works")
            await log(request, admin, "changed app key", id=key_id, **limits)
            await keys_changed()
            return back("/console/keys", said=f"App key {key_id} changed")
        rows = await query(lambda c: db.app_keys(c, include_revoked=True))
        spending = hub.keys.spending
        return page(request, "keys.html", admin, rows=rows, day=spending.day, month=spending.month,
                    running=hub.keys.running)

    async def usage_page(request: Request, admin, form):
        try:
            days = max(1, min(366, int(request.query_params.get("days", 7))))
        except ValueError:
            days = 7
        data = await query(lambda c: usage(c, days))
        return page(request, "usage.html", admin, days=days, **data)

    async def prices(request: Request, admin, form):
        from .vendors import KINDS
        if form is not None:
            kind, model = form.get("kind"), str(form.get("model") or "").strip()
            if kind not in KINDS or not model:
                raise FormError("Pick the vendor, and give the model's id")
            try:
                valid_from = date.fromisoformat(str(form.get("valid_from") or "") or datetime.now(UTC).date().isoformat())
            except ValueError:
                raise FormError("From must be a date such as 2027-01-31") from None
            row = {"kind": kind, "model": model, "valid_from": valid_from,
                   "input": _money(form, "input", "Input", required=True), "output": _money(form, "output", "Output", required=True),
                   "cache_read": _money(form, "cache_read", "Cached input"),
                   "cache_write_5m": _money(form, "cache_write_5m", "Cache writes (5 minutes)"),
                   "cache_write_1h": _money(form, "cache_write_1h", "Cache writes (1 hour)"), "source": "console"}
            await query(lambda c: db.set_price(c, row))
            await log(request, admin, "set price", **row)
            await keys_changed()  # reads the prices too
            return back("/console/prices", said=f"{kind} {model} costs that from {valid_from}")
        rows = await query(db.prices)
        return page(request, "prices.html", admin, rows=rows, kinds=KINDS, today=datetime.now(UTC).date())

    async def batch_page(request: Request, admin, form):
        store: Store = hub.batches
        if form is not None:
            batch_id = str(form.get("id") or "")
            row = await asyncio.to_thread(store.cancel, None, batch_id)
            if row is None:
                raise FormError(f"There is no batch {batch_id}")
            hub.runner.wake.set()
            await log(request, admin, "cancelled batch", id=batch_id)
            return back("/console/batches", said=f"Batch {batch_id}: {row['status']}")
        rows = await asyncio.to_thread(store.batches, None, 100)
        names = {r["id"]: r["name"] for r in await query(lambda c: db.app_keys(c, include_revoked=True))}
        return page(request, "batches.html", admin, rows=rows[:100], names=names, runner=hub.runner.stats())

    async def history(request: Request, admin, form):
        rows = await query(lambda c: c.execute("SELECT * FROM console_log ORDER BY id DESC LIMIT 200").fetchall())
        admins = await query(db.admin_keys)
        browsers = await query(lambda c: c.execute(
            "SELECT left(d.hash, 12) AS id, a.name, d.browser, d.created_at, d.last_used_at, d.expires_at, d.client_ip, "
            "d.hash = %s AS this FROM console_devices d JOIN admin_keys a ON a.id = d.admin_key_id "
            "WHERE d.expires_at > now() ORDER BY d.last_used_at DESC", (_hash(request.cookies.get(DEVICE_COOKIE, "")),)).fetchall())
        return page(request, "log.html", admin, rows=rows, admins=admins, browsers=browsers)

    async def style(request: Request):
        return Response((PAGES / "console.css").read_bytes(), media_type="text/css",
                        headers={"Cache-Control": "max-age=300", "X-Content-Type-Options": "nosniff"})

    async def root(request: Request):
        return RedirectResponse("/console/", 303, headers=HEADERS)

    both = ["GET", "POST"]
    return [
        Route("/console", root),
        Route("/console/login", login, methods=both),
        Route("/console/logout", guarded(logout), methods=["POST"]),
        Route("/console/style.css", style),
        Route("/console/", guarded(home)),
        Route("/console/nodes", guarded(nodes), methods=both),
        Route("/console/keys", guarded(app_keys), methods=both),
        Route("/console/usage", guarded(usage_page)),
        Route("/console/prices", guarded(prices), methods=both),
        Route("/console/batches", guarded(batch_page), methods=both),
        Route("/console/log", guarded(history)),
        Route("/console/browsers", guarded(forget_browser), methods=["POST"]),
    ]
