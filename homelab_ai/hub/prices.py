"""
What vendors' models cost, and the cost of each request.

Prices are USD per million tokens, per vendor (anthropic, gemini) and model, from a date on: a price that changes gets
a new row, so older requests keep the cost they had. The hub adds the prices below when it starts (a row that is
there already is left alone), and `hub set-price` adds or changes one.

A request's cost:
  (prompt - cached - cache writes) x input  +  cached x cache_read  +  cache writes x cache_write_5m / _1h
  +  completion x output
where completion includes thinking. Some models cost more for long prompts: past long_from prompt tokens, the long_
prices apply to the whole request. Some vendors (DeepSeek) charge more at peak hours: a row's prices are times
peak_factor at its peak_hours, such as "1-5 01:00-04:00 06:00-10:00" (ISO weekdays, Monday = 1, then UTC times).
Local models cost nothing, and their cost stays empty.
"""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

FIELDS = ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h")
_DATED = re.compile(r"-(\d{8}|\d{2}-\d{4}|latest)$")  # claude-haiku-4-5-20251001, ...-preview-09-2026

ANTHROPIC = "https://platform.claude.com/docs/en/about-claude/pricing (2026-12-31)"
GEMINI = "https://aistudio.google.com/docs/pricing (2026-12-31)"
DEEPSEEK = "https://api-docs.deepseek.com/quick_start/pricing (2026-12-31)"
KIMI = "https://platform.kimi.ai/docs/guide/kimi-k3-2-flash-quickstart.md (2026-12-31)"
SOURCES = {"anthropic": ANTHROPIC, "gemini": GEMINI, "deepseek": DEEPSEEK, "kimi": KIMI}
DEEPSEEK_PEAK = "1-5 01:00-04:00 06:00-10:00"  # Chinese public holidays are off-peak too; the hub doesn't know them
EPOCH = "2000-01-01"


def _p(kind, model, input, output, cache_read=None, cache_write_5m=None, cache_write_1h=None, valid_from=EPOCH,
       long_from=None, long=None, source=None, peak_hours=None, peak_factor=None):
    row = {"kind": kind, "model": model, "valid_from": valid_from, "input": input, "output": output,
           "cache_read": cache_read, "cache_write_5m": cache_write_5m, "cache_write_1h": cache_write_1h,
           "long_from": long_from, "peak_hours": peak_hours, "peak_factor": peak_factor,
           "source": source or SOURCES[kind]}
    for name, value in zip(FIELDS, long or (None,) * 5):
        row[f"long_{name}"] = value
    return row


# input, output, cache read, 5-minute cache write, 1-hour cache write
SEED = [
    _p("anthropic", "claude-fable-5-2", 8, 40, 0.20, 10, 16),
    _p("anthropic", "claude-mythos-5-2", 8, 40, 0.20, 10, 16),
    _p("anthropic", "claude-fable-5-1", 10, 50, 0.25, 12.50, 20),
    _p("anthropic", "claude-mythos-5-1", 10, 50, 0.25, 12.50, 20),
    _p("anthropic", "claude-fable-5", 10, 50, 1, 12.50, 20),
    _p("anthropic", "claude-mythos-5", 10, 50, 1, 12.50, 20),
    _p("anthropic", "claude-opus-5-6", 4, 20, 0.20, 5, 8),
    _p("anthropic", "claude-opus-5-5", 4, 20, 0.20, 5, 8),
    _p("anthropic", "claude-opus-5", 5, 25, 0.50, 6.25, 10),
    _p("anthropic", "claude-opus-4-8", 5, 25, 0.50, 6.25, 10),
    _p("anthropic", "claude-opus-4-7", 5, 25, 0.50, 6.25, 10),
    _p("anthropic", "claude-opus-4-6", 5, 25, 0.50, 6.25, 10),
    _p("anthropic", "claude-opus-4-5", 5, 25, 0.50, 6.25, 10),
    _p("anthropic", "claude-sonnet-5-6", 2, 10, 0.10, 2.50, 4),
    _p("anthropic", "claude-sonnet-5-5", 2, 10, 0.10, 2.50, 4),
    _p("anthropic", "claude-sonnet-5", 2, 10, 0.20, 2.50, 4),
    _p("anthropic", "claude-sonnet-4-6", 3, 15, 0.30, 3.75, 6),
    _p("anthropic", "claude-haiku-5-5", 0.10, 0.50, 0.01, 0.125, 0.20, long_from=100_000,
       long=(0.50, 2.50, 0.05, 0.625, 1)),
    _p("anthropic", "claude-haiku-4-5", 1, 5, 0.10, 1.25, 2),
    # Gemini: implicit caching only, so no cache writes
    _p("gemini", "gemini-4-carbon", 4, 20, 0.20),
    _p("gemini", "gemini-4-neon", 3, 15, 0.15),
    _p("gemini", "gemini-helium", 1.50, 7.50, 0.075),
    _p("gemini", "gemini-4-hydrogen", 1.50, 7.50, 0.075),
    _p("gemini", "gemini-3.8-flash", 0.75, 3.75, 0.075),
    _p("gemini", "gemini-3.8-flash", 1.50, 7.50, 0.15, valid_from="2027-01-01"),
    _p("gemini", "gemini-3.6-flash", 0.75, 3.75, 0.075),
    _p("gemini", "gemini-3.6-flash", 1.50, 7.50, 0.15, valid_from="2027-01-01"),
    _p("gemini", "gemini-3.5-flash-lite", 0.30, 2.50, 0.03),
    _p("gemini", "gemini-3.1-flash-lite", 0.25, 1.50, 0.025),
    _p("gemini", "gemini-3.1-pro-preview", 2, 12, 0.20, long_from=200_000, long=(4, 18, 0.40, None, None)),
    _p("gemini", "gemini-3-flash-preview", 0.50, 3, 0.05),
    _p("gemini", "gemini-2.5-flash-lite", 0.10, 0.40, 0.01),
    _p("gemini", "gemini-embedding-001", 0.15, 0),
    _p("gemini", "gemini-embedding-2", 0.20, 0),
    # DeepSeek: off-peak prices, twice that at peak hours; cache writes cost nothing extra
    _p("deepseek", "deepseek-flash", 0.15, 0.60, 0.003, peak_hours=DEEPSEEK_PEAK, peak_factor=2),
    _p("deepseek", "deepseek-v4-pro", 0.66, 1.98, 0.022, peak_hours=DEEPSEEK_PEAK, peak_factor=2),
    # Kimi: the only full price its docs gave; its cache writes are priced as input until known
    _p("kimi", "kimi-k3.2-flash", 0.30, 1.20, 0.006),
]


@dataclass
class Usage:
    prompt: int = 0
    completion: int = 0
    cached: int = 0
    cache_write: int = 0     # 5-minute cache writes
    cache_write_1h: int = 0


def _d(value) -> Decimal:
    return Decimal(str(value)) if value is not None else Decimal(0)


class Prices:
    """The price table, in memory; read again with the app keys."""

    def __init__(self):
        self.rows: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def update(self, rows: list[dict[str, Any]]):
        table: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in rows:
            table.setdefault((r["kind"], r["model"].lower()), []).append(r)
        for found in table.values():
            found.sort(key=lambda r: r["valid_from"])
        self.rows = table

    def find(self, kind: str, model: str, on: date | None = None) -> dict[str, Any] | None:
        """The price of a model on a day: by its id, or by its id without a date at the end."""
        model = model.lower()
        found = self.rows.get((kind, model)) or self.rows.get((kind, _DATED.sub("", model)))
        if not found:
            return None
        on = on or datetime.now(UTC).date()
        current = [r for r in found if _as_date(r["valid_from"]) <= on]
        return current[-1] if current else None

    def cost(self, kind: str, model: str, usage: Usage, on: date | datetime | None = None) -> Decimal | None:
        """on: when the request was made; a datetime, for the prices that change with the hour."""
        at = on if isinstance(on, datetime) else None
        price = self.find(kind, model, at.astimezone(UTC).date() if at else on)
        if price is None:
            return None
        long = price.get("long_from") is not None and usage.prompt > price["long_from"]
        p = {f: _d(price.get(f"long_{f}") if long and price.get(f"long_{f}") is not None else price.get(f)) for f in FIELDS}
        if p["cache_read"] == 0 and price.get("cache_read") is None:
            p["cache_read"] = p["input"]
        for write in ("cache_write_5m", "cache_write_1h"):
            if price.get(write) is None:
                p[write] = p["input"]
        plain = max(0, usage.prompt - usage.cached - usage.cache_write - usage.cache_write_1h)
        total = (plain * p["input"] + usage.cached * p["cache_read"] + usage.cache_write * p["cache_write_5m"]
                 + usage.cache_write_1h * p["cache_write_1h"] + usage.completion * p["output"])
        if price.get("peak_hours") and price.get("peak_factor") and at is not None and peak(price["peak_hours"], at):
            total *= _d(price["peak_factor"])
        return (total / Decimal(1_000_000)).quantize(Decimal("0.00000001"))


def peak(hours: str, at: datetime) -> bool:
    """Whether a time is in peak hours such as "1-5 01:00-04:00 06:00-10:00" (ISO weekdays, then UTC times)."""
    days, *spans = hours.split()
    first, _, last = days.partition("-")
    at = at.astimezone(UTC) if at.tzinfo else at.replace(tzinfo=UTC)
    if not int(first) <= at.isoweekday() <= int(last or first):
        return False
    now = at.strftime("%H:%M")
    return any(start <= now < end for start, _, end in (span.partition("-") for span in spans))


def _as_date(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))
