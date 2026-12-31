"""
The hub's PostgreSQL database: its schema, and what the hub and its commands keep there.

  app_keys        one row per app key: a hash of the key, and its limits
  nodes           the nodes the hub sends work to, with their keys encrypted (pgcrypto, with the hub's master key)
  models          the models each node last said it has
  requests        one row per call, for usage and cost; partitioned by month
  request_bodies  prompts and replies, only for app keys whose keep_bodies is "full"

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
]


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
                max_parallel: int | None = None, keep_bodies: str = "none") -> tuple[str, dict[str, Any]]:
    """Makes an app key. Returns the key, which is shown once, and its row."""
    if not name.strip():
        raise ValueError("An app key needs a name, such as the app's")
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
    if keep_bodies not in KEEP_BODIES:
        raise ValueError(f"keep_bodies must be one of {', '.join(KEEP_BODIES)}")
    key, record = keys.new_key("app")
    row = conn.execute(
        "INSERT INTO app_keys (id, name, hash, models, priority, rpm, max_parallel, keep_bodies) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING *",
        (record["id"], name.strip(), record["hash"], list(models), priority, rpm, max_parallel, keep_bodies)).fetchone()
    return key, row


def app_keys(conn, include_revoked: bool = False) -> list[dict[str, Any]]:
    where = "" if include_revoked else "WHERE revoked_at IS NULL"
    return conn.execute(f"SELECT * FROM app_keys {where} ORDER BY created_at").fetchall()


def revoke_app_key(conn, key_id: str) -> bool:
    return conn.execute("UPDATE app_keys SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL",
                        (key_id,)).rowcount == 1


# -- Nodes ------------------------------------------------------------------------
def put_node(conn, master: str, name: str, url: str, key: str, priority: int = 100) -> dict[str, Any]:
    """Adds a node, or replaces its address and key."""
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
