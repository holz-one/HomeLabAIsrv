"""
The hub's PostgreSQL database: its schema, and what the hub and its commands keep there.

  app_keys        one row per app key: a hash of the key, and its limits
  nodes           the nodes the hub sends work to, with their keys encrypted (pgcrypto, with the hub's master key)
  models          the models each node last said it has
  vendor_accounts the vendors' accounts (Anthropic, Gemini), with their API keys encrypted like the nodes' keys
  prices          what vendors' models cost, per million tokens, from a date on
  requests        one row per call, for usage and cost; partitioned by month
  request_bodies  prompts and replies, only for app keys whose keep_bodies is "full"
  files           files apps upload for batches, and the batches' output files
  batches, batch_items   batches of requests (OpenAI's Batch API), and their requests until the output is made
  admin_keys, console_devices, console_sessions, console_log
                  who may sign in to the console (a key and an authenticator app), the browsers they used, who is
                  signed in, and what they changed

The schema is made, and brought up to date, when the hub starts or `python -m homelab_ai hub init` runs.
"""

import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from .. import keys

PRIORITIES = ("interactive", "batch")
KEEP_BODIES = ("none", "full")

# Each step runs once, in order; the number of steps done is kept in schema_version.
MIGRATIONS = [
    """
    CREATE EXTENSION IF NOT EXISTS pgcrypto;

    CREATE TABLE app_keys (
        id          text PRIMARY KEY,
        name        text NOT NULL,
        hash        text NOT NULL,
        models      text[] NOT NULL DEFAULT '{}',     -- patterns such as local/* ; empty = every model
        priority    text NOT NULL DEFAULT 'interactive' CHECK (priority IN ('interactive', 'batch')),
        rpm         integer CHECK (rpm > 0),           -- requests per minute; NULL = no limit
        max_parallel integer CHECK (max_parallel > 0), -- requests at once; NULL = no limit
        keep_bodies text NOT NULL DEFAULT 'none' CHECK (keep_bodies IN ('none', 'full')),
        created_at  timestamptz NOT NULL DEFAULT now(),
        revoked_at  timestamptz
    );

    CREATE TABLE nodes (
        name        text PRIMARY KEY,
        url         text NOT NULL,
        key_id      text NOT NULL,
        key_enc     bytea NOT NULL,                    -- pgp_sym_encrypt(key, master key)
        priority    integer NOT NULL DEFAULT 100,      -- lower is tried first, when nodes are equally busy
        enabled     boolean NOT NULL DEFAULT true,
        added_at    timestamptz NOT NULL DEFAULT now()
    );

    CREATE TABLE models (
        node        text NOT NULL REFERENCES nodes (name) ON DELETE CASCADE,
        node_model  text NOT NULL,                     -- the node's own id for it
        public_name text NOT NULL,                     -- what apps call it, after local/
        backend     text,
        capabilities text[] NOT NULL DEFAULT '{}',
        context_length integer,
        size_mb     real,
        seen_at     timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (node, node_model)
    );

    CREATE SEQUENCE requests_id_seq;
    CREATE TABLE requests (
        id          bigint NOT NULL DEFAULT nextval('requests_id_seq'),
        started_at  timestamptz NOT NULL,
        app_key_id  text,
        app_name    text,
        endpoint    text NOT NULL,                     -- chat, completion, embedding
        api         text NOT NULL DEFAULT 'openai',    -- openai or ollama: which API the app spoke
        model_requested text,
        model       text,                              -- the public name it was sent as
        target_kind text,                              -- node (vendors come later)
        target      text,                              -- the node's name
        target_model text,
        stream      boolean NOT NULL DEFAULT false,
        status      integer NOT NULL,                  -- HTTP status; 499 = the app left first
        error       text,
        finish_reason text,
        prompt_tokens integer,
        completion_tokens integer,
        cached_tokens integer,
        reasoning_tokens integer,
        cost_usd    numeric(14, 8),                    -- filled in once prices exist (phase 5)
        queue_ms    integer,
        first_token_ms integer,
        total_ms    integer,
        attempts    integer NOT NULL DEFAULT 1,
        client_ip   inet,
        PRIMARY KEY (started_at, id)
    ) PARTITION BY RANGE (started_at);
    CREATE INDEX ON requests (app_key_id, started_at);

    CREATE TABLE request_bodies (
        request_id  bigint NOT NULL,
        started_at  timestamptz NOT NULL,
        request     jsonb,
        reply       jsonb,
        PRIMARY KEY (started_at, request_id)
    ) PARTITION BY RANGE (started_at);
    """,
    """
    CREATE TABLE vendor_accounts (
        name        text PRIMARY KEY,                  -- what apps put before the model: claude/claude-opus-5-6
        kind        text NOT NULL CHECK (kind IN ('anthropic', 'gemini')),
        base_url    text,                              -- NULL: the vendor's own address
        key_hint    text NOT NULL,                     -- the key's last 4 characters, to tell keys apart
        key_enc     bytea NOT NULL,                    -- pgp_sym_encrypt(key, master key)
        max_parallel integer NOT NULL DEFAULT 4 CHECK (max_parallel > 0),
        enabled     boolean NOT NULL DEFAULT true,
        added_at    timestamptz NOT NULL DEFAULT now()
    );

    CREATE TABLE prices (                              -- USD per million tokens
        kind        text NOT NULL,                     -- anthropic, gemini
        model       text NOT NULL,                     -- the vendor's model id
        valid_from  date NOT NULL,
        input       numeric(12, 6) NOT NULL,
        output      numeric(12, 6) NOT NULL,
        cache_read  numeric(12, 6),                    -- NULL: as input
        cache_write_5m numeric(12, 6),
        cache_write_1h numeric(12, 6),
        long_from   integer,                           -- past this many prompt tokens, the long_ prices apply
        long_input  numeric(12, 6),
        long_output numeric(12, 6),
        long_cache_read numeric(12, 6),
        long_cache_write_5m numeric(12, 6),
        long_cache_write_1h numeric(12, 6),
        source      text,
        PRIMARY KEY (kind, model, valid_from)
    );

    ALTER TABLE app_keys ADD COLUMN usd_per_day numeric(12, 4) CHECK (usd_per_day > 0),
                         ADD COLUMN usd_per_month numeric(12, 4) CHECK (usd_per_month > 0);
    ALTER TABLE requests ADD COLUMN cache_write_tokens integer, ADD COLUMN cache_write_1h_tokens integer;
    """,
    """
    ALTER TABLE vendor_accounts DROP CONSTRAINT vendor_accounts_kind_check,
        ADD CONSTRAINT vendor_accounts_kind_check CHECK (kind IN ('anthropic', 'gemini', 'deepseek', 'kimi'));
    ALTER TABLE prices ADD COLUMN peak_hours text,           -- such as 1-5 01:00-04:00 06:00-10:00 (ISO weekdays, UTC)
                       ADD COLUMN peak_factor numeric(6, 3); -- the prices are times this at peak hours
    """,
    """
    CREATE TABLE files (
        id          text PRIMARY KEY,                  -- file-<hex>
        app_key_id  text NOT NULL,                     -- only this key sees it
        purpose     text NOT NULL,                     -- batch (uploaded), batch_output (made by the hub)
        filename    text NOT NULL,
        bytes       integer NOT NULL,
        content     bytea NOT NULL,
        created_at  timestamptz NOT NULL DEFAULT now(),
        expires_at  timestamptz                        -- NULL: kept until deleted
    );
    CREATE INDEX ON files (app_key_id, created_at);

    CREATE TABLE batches (
        id          text PRIMARY KEY,                  -- batch_<hex>
        app_key_id  text NOT NULL,
        endpoint    text NOT NULL,                     -- /v1/chat/completions, /v1/completions, /v1/embeddings
        input_file_id text NOT NULL,
        completion_window text NOT NULL,
        status      text NOT NULL,                     -- failed, in_progress, cancelling, then completed, expired or cancelled
        metadata    jsonb,
        errors      jsonb,                             -- why the input file was refused
        output_file_id text,
        error_file_id text,
        total       integer NOT NULL DEFAULT 0,
        completed   integer NOT NULL DEFAULT 0,
        failed      integer NOT NULL DEFAULT 0,
        created_at  timestamptz NOT NULL DEFAULT now(),
        in_progress_at timestamptz,
        expires_at  timestamptz,
        finalizing_at timestamptz,
        completed_at timestamptz,
        failed_at   timestamptz,
        expired_at  timestamptz,
        cancelling_at timestamptz,
        cancelled_at timestamptz
    );
    CREATE INDEX ON batches (app_key_id, created_at);
    CREATE INDEX ON batches (status);

    CREATE TABLE batch_items (                         -- a batch's requests, until its output files are made
        batch_id    text NOT NULL REFERENCES batches (id) ON DELETE CASCADE,
        line        integer NOT NULL,                  -- its line in the input file, from 1
        custom_id   text NOT NULL,
        body        jsonb NOT NULL,
        status      text NOT NULL DEFAULT 'pending',   -- pending, done, failed
        tries       integer NOT NULL DEFAULT 0,
        not_before  timestamptz,                       -- a request tried again waits until then
        status_code integer,
        response    jsonb,
        error       jsonb,
        PRIMARY KEY (batch_id, line)
    );
    CREATE INDEX ON batch_items (batch_id, line) WHERE status = 'pending';

    ALTER TABLE requests ADD COLUMN batch_id text;   -- the batch it was part of
    """,
    """
    CREATE TABLE admin_keys (                          -- keys that sign in to the console
        id          text PRIMARY KEY,
        name        text NOT NULL,
        hash        text NOT NULL,
        totp_enc    bytea NOT NULL,                    -- the authenticator app's secret: pgp_sym_encrypt(it, master key)
        totp_step   bigint,                            -- the last code used, which can't be used again
        created_at  timestamptz NOT NULL DEFAULT now(),
        last_login_at timestamptz,
        revoked_at  timestamptz
    );

    CREATE TABLE console_devices (                     -- browsers that signed in with the admin key: then a code is enough
        hash        text PRIMARY KEY,                  -- SHA-256 of the browser's cookie
        admin_key_id text NOT NULL REFERENCES admin_keys (id) ON DELETE CASCADE,
        browser     text,                              -- its User-Agent, to tell them apart
        created_at  timestamptz NOT NULL DEFAULT now(),
        last_used_at timestamptz NOT NULL DEFAULT now(),
        expires_at  timestamptz NOT NULL,
        client_ip   inet
    );

    CREATE TABLE console_sessions (
        hash        text PRIMARY KEY,                  -- SHA-256 of the session's cookie
        admin_key_id text NOT NULL REFERENCES admin_keys (id) ON DELETE CASCADE,
        created_at  timestamptz NOT NULL DEFAULT now(),
        expires_at  timestamptz NOT NULL,
        client_ip   inet
    );

    CREATE TABLE console_log (                         -- what was changed in the console, and by whom
        id          bigserial PRIMARY KEY,
        at          timestamptz NOT NULL DEFAULT now(),
        admin_key_id text,
        admin_name  text,
        action      text NOT NULL,
        detail      jsonb,
        client_ip   inet
    );
    """,
]
PRICE_COLUMNS = ("kind", "model", "valid_from", "input", "output", "cache_read", "cache_write_5m", "cache_write_1h",
                 "long_from", "long_input", "long_output", "long_cache_read", "long_cache_write_5m", "long_cache_write_1h",
                 "peak_hours", "peak_factor", "source")


def migrate(conn: psycopg.Connection):
    """Brings the schema up to date. Safe to run from several processes: they wait for each other."""
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(4823001)")
        conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version integer NOT NULL)")
        row = conn.execute("SELECT version FROM schema_version").fetchone()
        done = row["version"] if row else 0
        if row is None:
            conn.execute("INSERT INTO schema_version VALUES (0)")
        for step in MIGRATIONS[done:]:
            conn.execute(step)
        conn.execute("UPDATE schema_version SET version = %s", (len(MIGRATIONS),))
        seed_prices(conn)


def connect(dsn: str) -> psycopg.Connection:
    return psycopg.connect(dsn, autocommit=True, row_factory=dict_row, connect_timeout=10)


# -- The master key ---------------------------------------------------------------
def master_key(path: Path, create: bool = False) -> str:
    """The hub's master key, from its file (only the hub's user can read it). create: make one if there is none."""
    path = Path(path)
    try:
        key = path.read_text(encoding="ascii").strip()
        if key:
            return key
    except OSError:
        if not create:
            raise
    if not create:
        raise OSError(f"{path} is empty")
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    key = secrets.token_urlsafe(32)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(key + "\n")
    return key


# -- Partitions of requests and request_bodies, one per month (UTC) -------------
def month_of(moment: datetime) -> tuple[datetime, datetime]:
    moment = moment.astimezone(UTC)
    start = datetime(moment.year, moment.month, 1, tzinfo=UTC)
    end = datetime(moment.year + (moment.month == 12), moment.month % 12 + 1, 1, tzinfo=UTC)
    return start, end


def partition_sql(table: str, moment: datetime) -> str:
    start, end = month_of(moment)
    return (f"CREATE TABLE IF NOT EXISTS {table}_{start:%Y_%m} PARTITION OF {table} "
            f"FOR VALUES FROM ('{start.isoformat()}') TO ('{end.isoformat()}')")


# -- App keys ---------------------------------------------------------------------
def new_app_key(conn, name: str, models: list[str] = (), priority: str = "interactive", rpm: int | None = None,
                max_parallel: int | None = None, keep_bodies: str = "none", usd_per_day: float | None = None,
                usd_per_month: float | None = None) -> tuple[str, dict[str, Any]]:
    """Makes an app key. Returns the key, which is shown once, and its row."""
    if not name.strip():
        raise ValueError("An app key needs a name, such as the app's")
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
    if keep_bodies not in KEEP_BODIES:
        raise ValueError(f"keep_bodies must be one of {', '.join(KEEP_BODIES)}")
    key, record = keys.new_key("app")
    row = conn.execute(
        "INSERT INTO app_keys (id, name, hash, models, priority, rpm, max_parallel, keep_bodies, usd_per_day, usd_per_month) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING *",
        (record["id"], name.strip(), record["hash"], list(models), priority, rpm, max_parallel, keep_bodies,
         usd_per_day, usd_per_month)).fetchone()
    return key, row


def app_keys(conn, include_revoked: bool = False) -> list[dict[str, Any]]:
    where = "" if include_revoked else "WHERE revoked_at IS NULL"
    return conn.execute(f"SELECT * FROM app_keys {where} ORDER BY created_at").fetchall()


APP_KEY_LIMITS = ("models", "priority", "rpm", "max_parallel", "keep_bodies", "usd_per_day", "usd_per_month")


def set_app_key(conn, key_id: str, **changes) -> bool:
    """Changes an app key's limits (APP_KEY_LIMITS); None is no limit, for the numbers."""
    unknown = set(changes) - set(APP_KEY_LIMITS)
    if unknown:
        raise ValueError(f"An app key has no {', '.join(sorted(unknown))}")
    if changes.get("priority", "interactive") not in PRIORITIES:
        raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
    if changes.get("keep_bodies", "none") not in KEEP_BODIES:
        raise ValueError(f"keep_bodies must be one of {', '.join(KEEP_BODIES)}")
    for name in ("rpm", "max_parallel", "usd_per_day", "usd_per_month"):
        if changes.get(name) is not None and changes[name] <= 0:
            raise ValueError(f"{name} must be above 0, or empty for no limit")
    if not changes:
        return True
    sets = ", ".join(f"{name} = %s" for name in changes)
    values = [list(v) if name == "models" else v for name, v in changes.items()]
    return conn.execute(f"UPDATE app_keys SET {sets} WHERE id = %s AND revoked_at IS NULL",
                        (*values, key_id)).rowcount == 1


def revoke_app_key(conn, key_id: str) -> bool:
    return conn.execute("UPDATE app_keys SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL",
                        (key_id,)).rowcount == 1


# -- Admin keys, for the console ------------------------------------------------------
def new_admin_key(conn, master: str, name: str) -> tuple[str, str, dict[str, Any]]:
    """Makes an admin key and its authenticator secret. Returns both, which are shown once, and its row."""
    from .totp import new_secret
    if not name.strip() or any(c in name for c in ":/?#"):
        raise ValueError("An admin key needs a name, such as the person's, without : / ? or #")
    key, record = keys.new_key("admin")
    secret = new_secret()
    row = conn.execute("INSERT INTO admin_keys (id, name, hash, totp_enc) VALUES (%s, %s, %s, pgp_sym_encrypt(%s, %s)) "
                       "RETURNING id, name, created_at", (record["id"], name.strip(), record["hash"], secret, master)).fetchone()
    return key, secret, row


def new_admin_totp(conn, master: str, key_id: str) -> str | None:
    """A new authenticator secret for an admin key (a new phone): the old one stops working, and so do its browsers."""
    from .totp import new_secret
    secret = new_secret()
    with conn.transaction():
        if conn.execute("UPDATE admin_keys SET totp_enc = pgp_sym_encrypt(%s, %s), totp_step = NULL "
                        "WHERE id = %s AND revoked_at IS NULL", (secret, master, key_id)).rowcount != 1:
            return None
        conn.execute("DELETE FROM console_devices WHERE admin_key_id = %s", (key_id,))
        conn.execute("DELETE FROM console_sessions WHERE admin_key_id = %s", (key_id,))
    return secret


def admin_keys(conn) -> list[dict[str, Any]]:
    return conn.execute(
        "SELECT id, name, created_at, last_login_at, revoked_at, (SELECT count(*) FROM console_devices d "
        "WHERE d.admin_key_id = a.id AND d.expires_at > now()) AS browsers FROM admin_keys a ORDER BY created_at").fetchall()


def revoke_admin_key(conn, key_id: str) -> bool:
    """Revokes the key, signs it out of the console, and forgets its browsers."""
    with conn.transaction():
        done = conn.execute("UPDATE admin_keys SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL",
                            (key_id,)).rowcount == 1
        conn.execute("DELETE FROM console_sessions WHERE admin_key_id = %s", (key_id,))
        conn.execute("DELETE FROM console_devices WHERE admin_key_id = %s", (key_id,))
    return done


# -- Nodes ------------------------------------------------------------------------
RESERVED = {"local"}


def put_node(conn, master: str, name: str, url: str, key: str, priority: int = 100) -> dict[str, Any]:
    """Adds a node, or replaces its address and key."""
    _name_free(conn, name, "nodes")
    key_id = keys.key_id(key)
    if not key_id or not key.startswith(keys.PREFIXES["node"] + "_"):
        raise ValueError("That is not a node key: they look like hln_1a2b3c4d_...")
    if not url.startswith(("http://", "https://")):
        raise ValueError("The node's address must start with http:// or https://")
    return conn.execute(
        "INSERT INTO nodes (name, url, key_id, key_enc, priority) VALUES (%s, %s, %s, pgp_sym_encrypt(%s, %s), %s) "
        "ON CONFLICT (name) DO UPDATE SET url = EXCLUDED.url, key_id = EXCLUDED.key_id, key_enc = EXCLUDED.key_enc, "
        "priority = EXCLUDED.priority, enabled = true "
        "RETURNING name, url, key_id, priority, enabled, added_at",
        (name, url.rstrip("/"), key_id, key, master, priority)).fetchone()


def set_node(conn, name: str, enabled: bool | None = None, priority: int | None = None) -> bool:
    if priority is not None and not 0 <= priority <= 1_000_000:
        raise ValueError("A node's priority is a number from 0 up; lower goes first")
    return conn.execute("UPDATE nodes SET enabled = coalesce(%s, enabled), priority = coalesce(%s, priority) WHERE name = %s",
                        (enabled, priority, name)).rowcount == 1


def remove_node(conn, name: str) -> bool:
    return conn.execute("DELETE FROM nodes WHERE name = %s", (name,)).rowcount == 1


def nodes(conn, master: str | None = None) -> list[dict[str, Any]]:
    """The nodes; with the master key, each with its key decrypted."""
    if master is None:
        return conn.execute("SELECT name, url, key_id, priority, enabled, added_at FROM nodes ORDER BY priority, name").fetchall()
    return conn.execute("SELECT name, url, key_id, priority, enabled, added_at, pgp_sym_decrypt(key_enc, %s) AS key "
                        "FROM nodes ORDER BY priority, name", (master,)).fetchall()


def _name_free(conn, name: str, table: str):
    """Nodes and vendor accounts share one set of names: apps put them before the model."""
    if not name or not all(c.isalnum() or c in "-_" for c in name) or name.lower() in RESERVED:
        raise ValueError(f"{name!r} can't be a name here: use letters, digits, - and _, and not 'local'")
    other = "vendor_accounts" if table == "nodes" else "nodes"
    if conn.execute(f"SELECT 1 FROM {other} WHERE name = %s", (name,)).fetchone():
        raise ValueError(f"There is a {'vendor account' if other == 'vendor_accounts' else 'node'} called {name} already")


# -- Vendor accounts ------------------------------------------------------------------
def put_vendor(conn, master: str, name: str, kind: str, key: str, max_parallel: int = 4,
               base_url: str | None = None) -> dict[str, Any]:
    """Adds a vendor account, or gives it a new key."""
    from .vendors import KINDS
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if len(key.strip()) < 8:
        raise ValueError("That doesn't look like an API key")
    if base_url and not base_url.startswith(("http://", "https://")):
        raise ValueError("The base URL must start with http:// or https://")
    _name_free(conn, name, "vendor_accounts")
    key = key.strip()
    return conn.execute(
        "INSERT INTO vendor_accounts (name, kind, base_url, key_hint, key_enc, max_parallel) "
        "VALUES (%s, %s, %s, %s, pgp_sym_encrypt(%s, %s), %s) "
        "ON CONFLICT (name) DO UPDATE SET kind = EXCLUDED.kind, base_url = EXCLUDED.base_url, key_hint = EXCLUDED.key_hint, "
        "key_enc = EXCLUDED.key_enc, max_parallel = EXCLUDED.max_parallel, enabled = true "
        "RETURNING name, kind, base_url, key_hint, max_parallel, enabled, added_at",
        (name, kind, base_url.rstrip("/") if base_url else None, key[-4:], key, master, max_parallel)).fetchone()


def set_vendor(conn, name: str, enabled: bool | None = None, max_parallel: int | None = None) -> bool:
    return conn.execute("UPDATE vendor_accounts SET enabled = coalesce(%s, enabled), max_parallel = coalesce(%s, max_parallel) "
                        "WHERE name = %s", (enabled, max_parallel, name)).rowcount == 1


def remove_vendor(conn, name: str) -> bool:
    return conn.execute("DELETE FROM vendor_accounts WHERE name = %s", (name,)).rowcount == 1


def vendors(conn, master: str | None = None) -> list[dict[str, Any]]:
    """The vendor accounts; with the master key, each with its key decrypted."""
    columns = "name, kind, base_url, key_hint, max_parallel, enabled, added_at"
    if master is None:
        return conn.execute(f"SELECT {columns} FROM vendor_accounts ORDER BY name").fetchall()
    return conn.execute(f"SELECT {columns}, pgp_sym_decrypt(key_enc, %s) AS key FROM vendor_accounts ORDER BY name",
                        (master,)).fetchall()


# -- Prices ---------------------------------------------------------------------------------
def seed_prices(conn):
    """The prices this version knows; a row that is there already is left as it is."""
    from .prices import SEED
    insert = (f"INSERT INTO prices ({', '.join(PRICE_COLUMNS)}) VALUES ({', '.join(['%s'] * len(PRICE_COLUMNS))}) "
              "ON CONFLICT DO NOTHING")
    with conn.cursor() as cur:
        cur.executemany(insert, [[row.get(c) for c in PRICE_COLUMNS] for row in SEED])


def prices(conn) -> list[dict[str, Any]]:
    return conn.execute("SELECT * FROM prices ORDER BY kind, model, valid_from").fetchall()


def set_price(conn, row: dict[str, Any]) -> dict[str, Any]:
    names = [c for c in PRICE_COLUMNS if c in row]
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in names if c not in ("kind", "model", "valid_from"))
    return conn.execute(f"INSERT INTO prices ({', '.join(names)}) VALUES ({', '.join(['%s'] * len(names))}) "
                        f"ON CONFLICT (kind, model, valid_from) DO UPDATE SET {updates} RETURNING *",
                        [row[c] for c in names]).fetchone()


def spending(conn) -> list[dict[str, Any]]:
    """What each app key spent this UTC day and month."""
    return conn.execute(
        "SELECT app_key_id, coalesce(sum(cost_usd) FILTER (WHERE started_at >= date_trunc('day', now() AT TIME ZONE 'UTC') "
        "AT TIME ZONE 'UTC'), 0) AS day, coalesce(sum(cost_usd), 0) AS month FROM requests "
        "WHERE started_at >= date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AND cost_usd IS NOT NULL "
        "GROUP BY app_key_id").fetchall()
