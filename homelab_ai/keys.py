"""
Access keys. A key looks like  hln_1a2b3c4d_<43 random characters>:

  hln_  a node's key, which only the hub uses
  hla_  an app's key for the hub
  hladm_  an admin's key, to sign in to the hub's console

The middle part names the key in logs and lists. Only a SHA-256 hash of the whole key is stored: the keys are random
and long, so a slow password hash adds nothing. The key itself is shown once, when it is made.
"""

import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

PREFIXES = {"node": "hln", "app": "hla", "admin": "hladm"}


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def new_key(kind: str) -> tuple[str, dict[str, Any]]:
    """A new key, and the record to keep: {id, kind, hash, created}."""
    prefix = PREFIXES[kind]
    key_id = secrets.token_hex(4)
    key = f"{prefix}_{key_id}_{secrets.token_urlsafe(32)}"
    return key, {"id": key_id, "kind": kind, "hash": _hash(key), "created": int(time.time())}


def key_id(key: str) -> str | None:
    """The id inside a key that looks right, or None."""
    parts = key.split("_", 2)
    if len(parts) != 3 or parts[0] not in PREFIXES.values() or len(parts[1]) != 8 or len(parts[2]) < 32:
        return None
    return parts[1]


def matches(key: str, record: dict[str, Any]) -> bool:
    if not key or not record or key_id(key) != record.get("id"):
        return False
    return hmac.compare_digest(_hash(key), str(record.get("hash", "")))


def from_header(value: str | None) -> str:
    """The key in an Authorization header: 'Bearer <key>'."""
    scheme, _, key = (value or "").partition(" ")
    return key.strip() if scheme.lower() == "bearer" else ""


# -- A node's own key, in a file only its user can read -----------------------
def read_record(path: Path) -> dict[str, Any] | None:
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("hash") else None


def write_record(path: Path, record: dict[str, Any]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(record, f)
    os.replace(temporary, path)
