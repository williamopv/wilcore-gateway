import hashlib
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

DB_PATH = Path("/opt/wilcore/wilcore_billing.sqlite3")
PLANS = {
    "free": {"monthly_limit": 10000, "price_usd": 0.0, "rate_per_1k": 0.0},
    "pro": {"monthly_limit": 250000, "price_usd": 39.0, "rate_per_1k": 0.15},
    "enterprise": {"monthly_limit": 5000000, "price_usd": 299.0, "rate_per_1k": 0.06},
}

def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(DB_PATH), timeout=10)
    c.row_factory = sqlite3.Row
    return c

def init_billing() -> None:
    with _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS api_keys (
                key_hash TEXT PRIMARY KEY,
                key_prefix TEXT NOT NULL,
                owner TEXT NOT NULL,
                plan TEXT NOT NULL DEFAULT 'free',
                calls_used INTEGER NOT NULL DEFAULT 0,
                saved_usd REAL NOT NULL DEFAULT 0.0,
                created_at INTEGER NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS usage_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key_prefix TEXT NOT NULL,
                model_used TEXT NOT NULL,
                score REAL,
                cache_hit INTEGER NOT NULL DEFAULT 0,
                saved_usd REAL NOT NULL DEFAULT 0.0,
                ts INTEGER NOT NULL
            )
        """)

def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

def create_key(owner: str = "developer", plan: str = "free") -> dict[str, Any]:
    init_billing()
    p = plan if plan in PLANS else "free"
    raw = f"wc_live_{secrets.token_hex(16)}"
    kh = _hash_key(raw)
    prefix = raw[:15] + "..."
    now = int(time.time())
    with _conn() as c:
        c.execute(
            "INSERT INTO api_keys (key_hash, key_prefix, owner, plan, created_at) VALUES (?, ?, ?, ?, ?)",
            (kh, prefix, owner[:80], p, now),
        )
    return {"api_key": raw, "key_prefix": prefix, "owner": owner[:80], "plan": p, "monthly_limit": PLANS[p]["monthly_limit"]}

def authorize_and_record(raw_key: str, model_used: str, score: float | None, cache_hit: bool, saved_joules: float) -> tuple[bool, str, dict[str, Any]]:
    init_billing()
    if not raw_key or not raw_key.startswith("wc_live_"):
        return False, "invalid_key_format", {}
    kh = _hash_key(raw_key)
    with _conn() as c:
        row = c.execute("SELECT * FROM api_keys WHERE key_hash = ?", (kh,)).fetchone()
        if not row:
            return False, "unknown_key", {}
        plan = row["plan"] if row["plan"] in PLANS else "free"
        limit = PLANS[plan]["monthly_limit"]
        used = int(row["calls_used"])
        if used >= limit:
            return False, "monthly_quota_exceeded", {"plan": plan, "calls_used": used, "monthly_limit": limit}
        saved_usd = round((saved_joules / 3_600_000.0) * 18.0 + (0.0004 if cache_hit else 0.00015), 6)
        new_used = used + 1
        new_saved = round(float(row["saved_usd"]) + saved_usd, 6)
        c.execute("UPDATE api_keys SET calls_used = ?, saved_usd = ? WHERE key_hash = ?", (new_used, new_saved, kh))
        c.execute(
            "INSERT INTO usage_logs (key_prefix, model_used, score, cache_hit, saved_usd, ts) VALUES (?, ?, ?, ?, ?, ?)",
            (row["key_prefix"], model_used, score, int(bool(cache_hit)), saved_usd, int(time.time())),
        )
        return True, "ok", {"key_prefix": row["key_prefix"], "plan": plan, "calls_used": new_used, "monthly_limit": limit, "saved_usd": new_saved}

def get_usage_summary(raw_key: str) -> dict[str, Any] | None:
    init_billing()
    if not raw_key:
        return None
    kh = _hash_key(raw_key)
    with _conn() as c:
        row = c.execute("SELECT key_prefix, owner, plan, calls_used, saved_usd, created_at FROM api_keys WHERE key_hash = ?", (kh,)).fetchone()
        if not row:
            return None
        d = dict(row)
        cfg = PLANS.get(d["plan"], PLANS["free"])
        lim = int(cfg["monthly_limit"])
        used = int(d["calls_used"])
        base = float(cfg["price_usd"])
        rate = float(cfg["rate_per_1k"])
        ov_calls = max(0, used - lim)
        ov_usd = round((ov_calls / 1000.0) * rate, 4)
        due = round(base + ov_usd, 2)
        sav = round(float(d["saved_usd"]), 6)
        d.update({"monthly_limit": lim, "base_price_usd": base, "rate_per_1k": rate, "overage_calls": ov_calls, "overage_usd": ov_usd, "amount_due_usd": due, "net_benefit_usd": round(sav - due, 2)})
        return d

def upgrade_plan(owner_or_prefix: str, new_plan: str) -> dict[str, Any]:
    plan = new_plan.strip().lower()
    if plan not in PLANS:
        raise ValueError(f"Plan invalido: {plan}")
    init_billing()
    target = owner_or_prefix.strip()
    with _conn() as c:
        cur = c.execute(
            "UPDATE api_keys SET plan = ? WHERE owner = ? OR key_prefix LIKE ?",
            (plan, target, f"{target}%"),
        )
        updated = cur.rowcount
    return {"updated": updated, "target": target, "plan": plan, "monthly_limit": PLANS[plan]["monthly_limit"]}
