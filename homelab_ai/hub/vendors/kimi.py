"""
Moonshot's Kimi API (https://api.moonshot.ai/v1, OpenAI's format): kimi-k3.2-flash, kimi-k3.1-pro, kimi-k3, ...

The K3 models always think, at reasoning_effort "max" unless told otherwise; the hub asks for "high" when the app
doesn't say, since max costs the most. They refuse temperature, top_p, n and the penalties except at their fixed
values, so the hub leaves those out. Other differences: max_completion_tokens (not max_tokens), at most 5 stop
sequences, images only as data: URLs. Cache reads and writes are reported (both inside prompt_tokens); writes for an
hour are told apart by a reply header. Kimi has no embedding models.
"""

from typing import Any

import httpx

from . import VendorError
from .compatible import Profile, inline_images_only

FIXED = ("temperature", "top_p", "n", "presence_penalty", "frequency_penalty")
EFFORT_FULL = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
               "max": "max"}
EFFORT_SHORT = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max",
                "max": "max"}  # the K3 models before 3.2 take low, high and max
DEFAULT_EFFORT = "high"


def _fix(out: dict[str, Any]):
    model = str(out.get("model") or "")
    if "max_tokens" in out:
        out.setdefault("max_completion_tokens", out.pop("max_tokens"))
    stop = out.get("stop")
    if isinstance(stop, list) and len(stop) > 5:
        raise VendorError(400, "Kimi takes at most 5 stop sequences")
    inline_images_only(out, "Kimi")
    if model.startswith("kimi-k3"):
        for name in (*FIXED, "thinking"):
            out.pop(name, None)
        efforts = EFFORT_FULL if model.startswith("kimi-k3.2") else EFFORT_SHORT
        out["reasoning_effort"] = efforts.get(str(out.get("reasoning_effort") or DEFAULT_EFFORT), DEFAULT_EFFORT)


def _cache_writes(usage: dict[str, Any], headers: httpx.Headers) -> tuple[int, int]:
    written = int((usage.get("prompt_tokens_details") or {}).get("cache_write_tokens") or 0)
    try:
        hour = min(written, int(headers.get("msh-usage-cache-write-tokens-1h") or 0))
    except ValueError:
        hour = 0
    return written - hour, hour


def _balance(data: dict[str, Any]) -> str:
    found = (data.get("data") or {}).get("available_balance")
    return f"{found} USD" if found is not None else "unknown"


adapter = Profile(
    name="Kimi", kind="kimi", base_url="https://api.moonshot.ai/v1",
    vision=lambda m: bool(m.get("supports_image_in")),
    context=lambda m: m.get("context_length"),
    fix=_fix, balance_path="/users/me/balance", balance=_balance, cache_writes=_cache_writes)
