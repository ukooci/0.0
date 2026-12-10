"""Gamma / CLOB 只读客户端（不含任何下单接口）。

字段名以实际返回为准：
- Gamma `GET /events?slug=...` 返回 event 列表，event["markets"] 内是各 market。
- market 中 `clobTokenIds` / `outcomes` / `outcomePrices` 是 JSON 字符串。
- 手续费读 market["feeSchedule"] = {"rate", "exponent", "takerOnly", "rebateRate"} 与 market["feesEnabled"]。
- CLOB `GET /book?token_id=...` 返回 {"bids": [{"price","size"}], "asks": [...]}（价格为字符串，顺序不保证）。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from ..config import CLOB_BASE, GAMMA_BASE

_UA = {"User-Agent": "rule-markets-research/0.1"}


def _get(url: str, params: dict | None = None, retries: int = 3, timeout: float = 20.0) -> Any:
    last: Exception | None = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=_UA, timeout=timeout)
            if r.status_code == 429:
                time.sleep(2 ** i)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:  # 网络抖动重试
            last = e
            time.sleep(1 + i)
    raise RuntimeError(f"GET {url} 失败: {last}")


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


# ---------------------------------------------------------------- Gamma
def fetch_event(event_slug: str) -> dict:
    data = _get(f"{GAMMA_BASE}/events", params={"slug": event_slug})
    if not data:
        raise RuntimeError(f"Gamma 没有找到 event slug={event_slug}")
    return data[0]


def find_market(event: dict, market_slug: str) -> dict:
    for m in event.get("markets", []):
        if m.get("slug") == market_slug:
            return m
    raise RuntimeError(f"event {event.get('slug')} 下没有 market slug={market_slug}")


@dataclass
class MarketInfo:
    slug: str
    question: str
    rule_text: str            # market.description
    event_rule_text: str      # event.description（可能含额外澄清）
    end_date: str
    condition_id: str
    outcomes: list[str]
    token_ids: dict[str, str]  # {"Yes": ..., "No": ...}
    outcome_prices: dict[str, float]
    closed: bool
    fee_schedule: dict = field(default_factory=dict)
    fees_enabled: bool = False
    raw: dict = field(default_factory=dict)

    def taker_fee_per_share(self, price: float) -> float:
        """官方文档：fee(USDC) = C × feeRate × p × (1 − p)，exponent 作用在价格项上。
        这里推广为 rate × (p(1−p))^exponent；文档只给出 exponent=1 的情形。"""
        if not self.fees_enabled or not self.fee_schedule:
            return 0.0
        rate = float(self.fee_schedule.get("rate", 0.0))
        exp = float(self.fee_schedule.get("exponent", 1))
        return rate * (price * (1.0 - price)) ** exp


def load_market(event_slug: str, market_slug: str) -> MarketInfo:
    ev = fetch_event(event_slug)
    m = find_market(ev, market_slug)
    outcomes = _maybe_json(m.get("outcomes")) or []
    tokens = _maybe_json(m.get("clobTokenIds")) or []
    prices = _maybe_json(m.get("outcomePrices")) or []
    return MarketInfo(
        slug=m["slug"],
        question=m.get("question", ""),
        rule_text=m.get("description", ""),
        event_rule_text=ev.get("description", ""),
        end_date=m.get("endDate", ""),
        condition_id=m.get("conditionId", ""),
        outcomes=list(outcomes),
        token_ids=dict(zip(outcomes, tokens)),
        outcome_prices={o: float(p) for o, p in zip(outcomes, prices)},
        closed=bool(m.get("closed")),
        fee_schedule=m.get("feeSchedule") or {},
        fees_enabled=bool(m.get("feesEnabled")),
        raw={"event": {k: v for k, v in ev.items() if k != "markets"}, "market": m},
    )


# ---------------------------------------------------------------- CLOB
def fetch_book(token_id: str) -> dict:
    return _get(f"{CLOB_BASE}/book", params={"token_id": token_id})


def fetch_prices_history(token_id: str, interval: str = "max", fidelity: int = 1440) -> list[dict]:
    data = _get(f"{CLOB_BASE}/prices-history",
                params={"market": token_id, "interval": interval, "fidelity": fidelity})
    return data.get("history", []) if isinstance(data, dict) else data
