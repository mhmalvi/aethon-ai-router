"""Shared AI usage + cost ledger: one SQLite file, many concurrent cron writers.

Excerpt from the private module ``ai_usage``. Sanitized and trimmed:
  * kept: the never-raise contract, WAL + busy-timeout connection setup, the
    insert path, token costing (unknown model = $0, still logged), the
    zero-code ``prices.json`` overlay, and thinking-token accounting;
  * removed: most of the price table (a few representative rows remain), the
    image/request loggers' price tables, and the host path (now
    ``$AI_USAGE_DIR`` or a home-relative default).
  * renamed: gateway aliases are spelled ``task.<class>`` here; production
    uses a hyphen after ``task``.

Design contract:
    Logging MUST NEVER raise into the caller. A bug or a locked database in the
    tracker must never break a content/posting pipeline. Every public function
    swallows its own exceptions and (best-effort) notes them to ``ERROR_LOG``.

Pure stdlib (``sqlite3`` + ``json``) so it imports inside every pipeline's
virtualenv with no installs.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone

BASE_DIR = os.environ.get("AI_USAGE_DIR", os.path.expanduser("~/apps/scripts/ai-usage"))
DB_PATH = os.path.join(BASE_DIR, "usage.db")
ERROR_LOG = os.path.join(BASE_DIR, "ai_usage_errors.log")

# USD per 1,000,000 tokens. Keyed on the exact model id the router logs, so the
# ledger is provider-agnostic. Gateway ALIASES that route to a paid model are
# priced too: an unknown model costs 0, and before these rows existed hundreds
# of real cloud calls were logged at $0.00.
TOKEN_PRICES = {
    "cloud-flash":                              {"in": 0.10,  "out": 0.50},
    "cloud-mechanical":                         {"in": 0.075, "out": 0.20},
    "task.judgment":                            {"in": 0.30,  "out": 1.20},
    "task.brand-copy":                          {"in": 0.10,  "out": 0.50},
    # Keyed by the RESOLVED id (response header minus "openrouter/").
    "mistralai/mistral-small-3.2-24b-instruct": {"in": 0.075, "out": 0.20},
    "deepseek/deepseek-v4.1-flash":             {"in": 0.30,  "out": 1.20},
    "anthropic/claude-haiku-5.5":               {"in": 0.10,  "out": 0.50},
    "gemini-2.5-flash":                         {"in": 0.30,  "out": 2.50},
}


def _note_error(msg: str) -> None:
    """Best-effort append to the error log; never raises."""
    try:
        with open(ERROR_LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now(timezone.utc).isoformat()}\t{msg}\n")
    except Exception:
        pass


def _load_price_overlay() -> None:
    """Merge an on-disk ``prices.json`` over the defaults. Never raises.

    New providers/rates are added with zero code changes. Any error leaves the
    defaults untouched.
    """
    path = os.path.join(BASE_DIR, "prices.json")
    try:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        for model, price in (data.get("token_prices") or {}).items():
            if isinstance(price, dict) and "in" in price and "out" in price:
                TOKEN_PRICES[model] = {"in": float(price["in"]), "out": float(price["out"])}
    except Exception as exc:  # never break import / logging
        _note_error(f"price overlay load failed: {exc}")


def caller_script() -> str:
    """Best-effort name of the entry-point script, from ``sys.argv[0]``.

    ``AI_USAGE_SCRIPT`` overrides it for services whose entry point has a
    generic name.
    """
    try:
        override = os.environ.get("AI_USAGE_SCRIPT", "").strip()
        if override:
            return override
        name = os.path.basename(sys.argv[0] or "")
        if name.endswith(".py"):
            name = name[:-3]
        return name or "unknown"
    except Exception:
        return "unknown"


def _conn() -> sqlite3.Connection:
    """Open the ledger, creating dir/table/indexes on first use.

    WAL mode lets readers (the dashboard) and many writers (cron jobs) proceed
    together; the 5 s busy timeout absorbs a transient write lock instead of
    failing the insert.
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS usage (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            ts         REAL    NOT NULL,   -- unix epoch seconds (UTC)
            day        TEXT    NOT NULL,   -- YYYY-MM-DD (UTC)
            service    TEXT    NOT NULL,   -- local | openrouter | unknown-backend ...
            model      TEXT    NOT NULL,   -- model id or alias
            script     TEXT    NOT NULL,   -- which pipeline logged it
            unit       TEXT    NOT NULL,   -- tokens | image | request
            in_tokens  INTEGER NOT NULL DEFAULT 0,
            out_tokens INTEGER NOT NULL DEFAULT 0,
            qty        INTEGER NOT NULL DEFAULT 0,
            cost_usd   REAL    NOT NULL DEFAULT 0,
            meta       TEXT                -- optional JSON
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_day ON usage(day);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_script ON usage(script);")
    return conn


def _insert(service, model, script, unit,
            in_tokens=0, out_tokens=0, qty=0, cost_usd=0.0, meta=None) -> None:
    """Low-level parameterised insert. Never raises."""
    try:
        now = time.time()
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        meta_json = json.dumps(meta) if meta else None
        conn = _conn()
        try:
            conn.execute(
                "INSERT INTO usage "
                "(ts, day, service, model, script, unit, in_tokens, out_tokens, qty, cost_usd, meta) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (now, day, service, model, script, unit,
                 int(in_tokens or 0), int(out_tokens or 0), int(qty or 0),
                 float(cost_usd or 0.0), meta_json),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # tracking must never break the caller
        _note_error(f"insert failed ({service}/{model}/{script}): {exc}")


def token_cost(model: str, in_tokens: int, out_tokens: int) -> float:
    """USD cost for a token-billed call. Unknown models cost 0 (still logged)."""
    price = TOKEN_PRICES.get(model)
    if not price:
        return 0.0
    return (in_tokens / 1_000_000) * price["in"] + (out_tokens / 1_000_000) * price["out"]


def log_tokens(service: str, model: str, script: str,
               in_tokens: int = 0, out_tokens: int = 0, meta=None) -> None:
    """Record a token-billed call. Never raises.

    Args:
        service: attribution bucket, e.g. ``"local"`` or ``"openrouter"``.
        model:   exact model id (must match a ``TOKEN_PRICES`` key to be costed).
        script:  short pipeline name.
        in_tokens / out_tokens: from the API response's usage block.
        meta:    optional JSON-serialisable context.
    """
    cost = token_cost(model, in_tokens or 0, out_tokens or 0)
    _insert(service, model, script, "tokens",
            in_tokens=in_tokens, out_tokens=out_tokens, cost_usd=cost, meta=meta)


def parse_gemini_usage(resp: dict) -> tuple[int, int]:
    """Pull ``(in_tokens, out_tokens)`` out of a Gemini response. Never raises.

    ``thoughtsTokenCount`` is reported separately but billed at the OUTPUT rate,
    so it belongs in out_tokens. A call that thinks for 4,000 tokens and answers
    in 100 used to be recorded as 100.
    """
    try:
        um = (resp or {}).get("usageMetadata", {}) or {}
        return int(um.get("promptTokenCount", 0) or 0), \
            int(um.get("candidatesTokenCount", 0) or 0) + \
            int(um.get("thoughtsTokenCount", 0) or 0)
    except Exception:
        return 0, 0


_load_price_overlay()
