"""
One-time codes from an authenticator app (RFC 6238, as Google Authenticator, Aegis or 1Password make them): six
digits from a shared secret and the time, a new one every 30 seconds. Standard library only.
"""

import base64
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote

STEP = 30      # seconds a code lasts
DIGITS = 6
DRIFT = 1      # codes a step early or late still count: phones' clocks are a little off


def new_secret() -> str:
    """160 random bits, in base32 as the apps take them."""
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def code(secret: str, step: int) -> str:
    key = base64.b32decode(secret.upper() + "=" * (-len(secret) % 8))
    digest = hmac.new(key, struct.pack(">Q", step), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    number = struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF
    return str(number % 10 ** DIGITS).zfill(DIGITS)


def verify(secret: str, given: str, after_step: int | None = None, now: float | None = None) -> int | None:
    """The step of the code if it is right now, and newer than after_step (so a code works once); else None."""
    given = "".join(c for c in str(given) if c.isdigit())
    if len(given) != DIGITS:
        return None
    current = int((time.time() if now is None else now) // STEP)
    for step in range(current - DRIFT, current + DRIFT + 1):
        if (after_step is None or step > after_step) and hmac.compare_digest(code(secret, step), given):
            return step
    return None


def uri(secret: str, account: str, issuer: str = "HomeLabAIsrv hub") -> str:
    """What the QR code holds: otpauth://totp/..."""
    return (f"otpauth://totp/{quote(issuer)}:{quote(account)}?secret={secret}&issuer={quote(issuer)}"
            f"&algorithm=SHA1&digits={DIGITS}&period={STEP}")
