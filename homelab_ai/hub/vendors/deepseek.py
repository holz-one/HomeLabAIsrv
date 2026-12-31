"""
DeepSeek's API (https://api.deepseek.com, OpenAI's format): deepseek-flash, deepseek-v4-pro.

Thinking is on unless reasoning_effort is "none"; while it thinks, temperature and top_p do nothing, and
tool_choice "required" or a named function is refused (400: let the app turn thinking off). JSON output is
response_format json_object only. Cache reads are reported (prompt_tokens includes them); writes cost nothing.
DeepSeek charges double at peak hours (prices.py). It has no embedding models.
"""

from typing import Any

from .compatible import Profile


def _fix(out: dict[str, Any]):
    if "max_completion_tokens" in out:
        out.setdefault("max_tokens", out.pop("max_completion_tokens"))


def _balance(data: dict[str, Any]) -> str:
    found = [f"{b.get('total_balance')} {b.get('currency')}" for b in data.get("balance_infos") or []]
    return (", ".join(found) or "unknown") + ("" if data.get("is_available", True) else " (not enough to use)")


adapter = Profile(
    name="DeepSeek", kind="deepseek", base_url="https://api.deepseek.com",
    vision=lambda m: "image" in (m.get("input_modalities") or []),
    context=lambda m: m.get("context_window"),
    fix=_fix, balance_path="/user/balance", balance=_balance)
