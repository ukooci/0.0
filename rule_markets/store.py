"""SQLite 存储（data/rule_markets.db）。每次运行的输入与结论都留档。"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS rule_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  market_slug TEXT NOT NULL,
  fetched_at TEXT NOT NULL,
  rule_text TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  event_rule_text TEXT,
  event_sha256 TEXT,
  matches_yaml INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS price_daily (
  ticker TEXT NOT NULL,
  date TEXT NOT NULL,
  close REAL NOT NULL,
  adj_basis TEXT NOT NULL,
  source TEXT,
  fetched_at TEXT,
  PRIMARY KEY (ticker, date, adj_basis)
);
CREATE TABLE IF NOT EXISTS trigger_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_at TEXT NOT NULL,
  market_slug TEXT NOT NULL,
  event_id TEXT NOT NULL,
  ticker TEXT,
  date TEXT NOT NULL,
  close REAL,
  ath REAL,
  ath_date TEXT,
  drawdown REAL,
  threshold REAL,
  distance REAL,
  price_to_trigger REAL,
  triggered INTEGER,
  first_trigger_date TEXT,
  last_cross_date TEXT,
  adj_basis TEXT,
  note TEXT
);
CREATE TABLE IF NOT EXISTS model_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_at TEXT NOT NULL,
  market_slug TEXT NOT NULL,
  scenario TEXT NOT NULL,
  p_model REAL NOT NULL,
  se REAL NOT NULL,
  n_paths INTEGER NOT NULL,
  seed INTEGER NOT NULL,
  params_json TEXT NOT NULL,
  marginals_json TEXT,
  combos_json TEXT,
  market_price_yes REAL
);
CREATE TABLE IF NOT EXISTS book_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  market_slug TEXT,
  outcome TEXT,
  token_id TEXT NOT NULL,
  fetched_at TEXT NOT NULL,
  best_bid REAL,
  best_ask REAL,
  fill_price REAL,
  fee_per_share REAL,
  size_usd REAL,
  illiquid INTEGER,
  depth_json TEXT
);
CREATE TABLE IF NOT EXISTS paper_signals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  market_slug TEXT NOT NULL,
  side TEXT NOT NULL,
  token_id TEXT,
  fill_price REAL NOT NULL,
  fee_per_share REAL,
  shares REAL,
  p_model_min REAL,
  p_model_max REAL,
  edge_robust REAL,
  annualized REAL,
  days_left INTEGER,
  size_usd REAL,
  scenarios_json TEXT,
  human_note TEXT,
  resolved_outcome TEXT,
  pnl REAL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(path: Path | str = DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def insert(con: sqlite3.Connection, table: str, row: dict) -> int:
    row = {k: (json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (dict, list)) else v)
           for k, v in row.items()}
    cols = ",".join(row)
    qs = ",".join("?" for _ in row)
    cur = con.execute(f"INSERT INTO {table} ({cols}) VALUES ({qs})", list(row.values()))
    return int(cur.lastrowid)


# ---------------------------------------------------------------- price cache
def upsert_prices(con: sqlite3.Connection, ticker: str, closes: pd.Series, adj_basis: str, source: str) -> None:
    now = utcnow()
    con.executemany(
        "INSERT OR REPLACE INTO price_daily (ticker,date,close,adj_basis,source,fetched_at) VALUES (?,?,?,?,?,?)",
        [(ticker, d.strftime("%Y-%m-%d"), float(c), adj_basis, source, now) for d, c in closes.items()],
    )


def load_prices(con: sqlite3.Connection, ticker: str, adj_basis: str) -> tuple[pd.Series, str | None]:
    rows = con.execute(
        "SELECT date, close, fetched_at FROM price_daily WHERE ticker=? AND adj_basis=? ORDER BY date",
        (ticker, adj_basis),
    ).fetchall()
    if not rows:
        return pd.Series(dtype=float), None
    s = pd.Series([r["close"] for r in rows], index=pd.to_datetime([r["date"] for r in rows]), name=ticker)
    return s, max(r["fetched_at"] for r in rows)


def latest_rule_snapshot(con: sqlite3.Connection, market_slug: str) -> sqlite3.Row | None:
    return con.execute(
        "SELECT * FROM rule_snapshots WHERE market_slug=? ORDER BY fetched_at DESC LIMIT 1", (market_slug,)
    ).fetchone()


def rows_to_df(rows: Iterable[sqlite3.Row]) -> pd.DataFrame:
    rows = list(rows)
    return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()
