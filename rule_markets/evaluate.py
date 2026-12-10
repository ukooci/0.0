"""结算后评估：补全 paper_signals 的 resolved_outcome / pnl，并对比模型与市场的 Brier 分数。

  python -m rule_markets.evaluate [--market ai-bubble-burst-in-2026]
"""
from __future__ import annotations

import argparse
import sys

from . import store
from .sources.polymarket import MarketInfo


def resolved_outcome(m: MarketInfo) -> str | None:
    if not m.closed:
        return None
    winners = [o for o, p in m.outcome_prices.items() if p >= 0.999]
    return winners[0] if len(winners) == 1 else None


def settle(con, market_slug: str, outcome: str) -> int:
    rows = con.execute("SELECT * FROM paper_signals WHERE market_slug=? AND resolved_outcome IS NULL",
                       (market_slug,)).fetchall()
    for r in rows:
        payout = r["shares"] * (1.0 if r["side"] == outcome else 0.0)
        pnl = payout - r["size_usd"] - (r["fee_per_share"] or 0.0) * r["shares"]
        con.execute("UPDATE paper_signals SET resolved_outcome=?, pnl=? WHERE id=?", (outcome, pnl, r["id"]))
    return len(rows)


def report(con, market_slug: str | None = None) -> str:
    q = "SELECT * FROM paper_signals WHERE resolved_outcome IS NOT NULL" + (" AND market_slug=?" if market_slug else "")
    sig = store.rows_to_df(con.execute(q, (market_slug,) if market_slug else ()).fetchall())
    lines = []
    if sig.empty:
        lines.append("暂无已结算的纸面信号。")
    else:
        hit = (sig.side == sig.resolved_outcome).mean()
        lines.append(f"已结算信号 {len(sig)} 个；命中率 {hit:.1%}；纸面盈亏合计 ${sig.pnl.sum():+.2f}"
                     + ("" if len(sig) >= 30 else f"（<30 个，样本不足，不讨论实盘）"))
    # Brier：同一时刻的 p_model 与市场价格，谁更接近最终结果
    runs = store.rows_to_df(con.execute(
        "SELECT m.market_slug, m.scenario, m.p_model, m.market_price_yes, "
        "(SELECT resolved_outcome FROM paper_signals p WHERE p.market_slug=m.market_slug AND resolved_outcome IS NOT NULL LIMIT 1) AS outcome "
        "FROM model_runs m WHERE m.market_price_yes IS NOT NULL").fetchall())
    res = store.rows_to_df(con.execute(
        "SELECT market_slug, outcome FROM market_resolutions").fetchall()) if _has_table(con, "market_resolutions") else None
    if res is not None and not res.empty and not runs.empty:
        runs = runs.drop(columns="outcome").merge(res, on="market_slug")
    if not runs.empty and "outcome" in runs and runs.outcome.notna().any():
        runs = runs[runs.outcome.notna()]
        y = (runs.outcome == "Yes").astype(float)
        runs["b_model"] = (runs.p_model - y) ** 2
        runs["b_mkt"] = (runs.market_price_yes - y) ** 2
        g = runs.groupby("scenario")[["b_model", "b_mkt"]].mean()
        lines.append("Brier（越小越好）:\n" + g.round(4).to_string())
    return "\n".join(lines)


def _has_table(con, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def record_resolution(con, market_slug: str, outcome: str) -> None:
    con.execute("CREATE TABLE IF NOT EXISTS market_resolutions (market_slug TEXT PRIMARY KEY, outcome TEXT, resolved_at TEXT)")
    con.execute("INSERT OR REPLACE INTO market_resolutions VALUES (?,?,?)", (market_slug, outcome, store.utcnow()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market")
    a = ap.parse_args(argv)
    with store.connect() as con:
        print(report(con, a.market))
    return 0


if __name__ == "__main__":
    sys.exit(main())
