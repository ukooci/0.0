"""入口：依次跑模块 1 → 4，全部写入 data/rule_markets.db。

  python -m rule_markets.run_daily                       # 跑 rules/ 下所有 YAML
  python -m rule_markets.run_daily rules/ai-bubble-burst-in-2026.yaml --paths 20000 --size-usd 20
  python -m rule_markets.run_daily --offline --skip-book  # 不联网（行情用缓存、跳过盘口）

退出码：0 正常；2 规则校验失败（仍会记录触发与模型，但不出信号）；1 运行错误。
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate, store
from .calendar import last_completed_session
from .config import MODEL_DEFAULTS, RULES_DIR, SIGNAL_DEFAULTS
from .model import format_results, price_tickers, run_scenarios
from .rules_fetch import check_rules, load_rules
from .signal import decide, format_decision, walk_book
from .sources import polymarket
from .sources.prices import default_source, load_panel
from .triggers import compute_triggers, format_table, status_rows

log = logging.getLogger("rule_markets")


def _hours_since(iso: str) -> float:
    t = datetime.fromisoformat(iso)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - t).total_seconds() / 3600.0


def data_quality(panel: dict[str, pd.Series], max_move: float = 0.25) -> list[str]:
    warns = []
    for t, s in panel.items():
        r = np.log(s).diff().tail(30)
        big = r[r.abs() > np.log(1 + max_move)]
        for d, v in big.items():
            warns.append(f"{t} {d:%Y-%m-%d} 单日变动 {np.exp(v) - 1:+.1%}，请核对是否为坏数据")
    return warns


def run_market(yaml_path: Path, a: argparse.Namespace) -> int:
    rules = load_rules(yaml_path)
    slug = rules["market_slug"]
    sig_params = {**SIGNAL_DEFAULTS, "size_usd": a.size_usd, "min_edge": a.min_edge,
                  "block_on_rule_uncertain": not a.allow_rule_uncertain}
    gates: list[str] = []
    print(f"\n{'=' * 100}\n{slug}  ({yaml_path.name})\n{'=' * 100}")

    # ---- 模块 1：规则校验
    market = None
    if a.offline:
        gates.append("离线模式：未校验规则原文")
    else:
        try:
            chk = check_rules(rules)
            market = chk.market
            for m in chk.messages:
                print(m)
            if not chk.ok:
                gates.append("规则原文哈希 / conditionId 与 YAML 不一致")
        except Exception as e:
            gates.append(f"规则拉取失败: {e}")
    with store.connect() as con:
        snap = store.latest_rule_snapshot(con, slug)
        if snap is None or not snap["matches_yaml"]:
            gates.append("没有与 YAML 一致的规则快照")
        elif _hours_since(snap["fetched_at"]) > sig_params["max_rule_age_h"]:
            gates.append(f"规则原文 {_hours_since(snap['fetched_at']):.0f}h 未校验（> {sig_params['max_rule_age_h']:g}h）")
    if not rules.get("reviewed", False):
        gates.append("规则 YAML 尚未人工审核（reviewed: false）")
    if market is not None and market.closed:
        gates.append("市场已关闭")

    # ---- 模块 2：触发距离
    tickers = price_tickers(rules)
    with store.connect() as con:
        src = default_source(con, offline=a.offline)
        panel = load_panel(src, tickers)
        asof = min(s.index.max() for s in panel.values())
        statuses = compute_triggers(rules, panel, asof=asof)
        run_at = store.utcnow()
        for row in status_rows(statuses, src.adj_basis, asof):
            store.insert(con, "trigger_snapshots", {"run_at": run_at, "market_slug": slug, **row})
        # 行情新鲜度
        last_bar = asof.date()
        expected = last_completed_session()
        if last_bar < expected:
            gates.append(f"行情过期：最新数据 {last_bar}，应有 {expected}")
        for t, used in src.used.items():
            if used == "db_cache":
                _, fetched = store.load_prices(con, t, src.adj_basis)
                if fetched and _hours_since(fetched) > sig_params["max_price_age_h"]:
                    gates.append(f"{t} 行情来自 {(_hours_since(fetched)):.0f}h 前的缓存（> {sig_params['max_price_age_h']:g}h）")
    print(format_table(statuses, src.adj_basis))
    print("行情来源: " + ", ".join(f"{t}={u}" for t, u in src.used.items()))
    for w in data_quality(panel):
        print("⚠ 数据质量: " + w)

    # ---- 模块 3：概率模型
    t0 = time.time()
    results = run_scenarios(rules, panel, asof, n_paths=a.paths, seed=a.seed,
                            vol_scales=a.vol_scales, interpretations=["A", "B"])
    print("\n" + format_results(results) + f"\n（{len(results)} 个场景，{time.time() - t0:.1f}s）")

    # ---- 模块 4：盘口与信号
    fills, mid_yes = {}, None
    if a.skip_book or market is None:
        print("\n跳过盘口（--skip-book 或离线）")
    else:
        fee_fn = market.taker_fee_per_share
        min_sh = float(market.raw["market"].get("orderMinSize") or 0)
        with store.connect() as con:
            for side in ("Yes", "No"):
                tok = market.token_ids[side]
                book = polymarket.fetch_book(tok)
                f = walk_book(book, a.size_usd, fee_fn, min_shares=min_sh)
                fills[side] = f
                store.insert(con, "book_snapshots", {
                    "market_slug": slug, "outcome": side, "token_id": tok, "fetched_at": store.utcnow(),
                    "best_bid": f.best_bid, "best_ask": f.best_ask, "fill_price": f.fill_price,
                    "fee_per_share": f.fee_per_share, "size_usd": a.size_usd, "illiquid": int(f.illiquid),
                    "depth_json": {"bids": book.get("bids", [])[-20:], "asks": book.get("asks", [])[-20:], "used": f.levels},
                })
        y = fills["Yes"]
        if y.best_bid is not None and y.best_ask is not None:
            mid_yes = (y.best_bid + y.best_ask) / 2

    with store.connect() as con:
        for r in results:
            store.insert(con, "model_runs", {
                "run_at": run_at, "market_slug": slug, "scenario": r.scenario, "p_model": r.p_model,
                "se": r.se, "n_paths": r.n_paths, "seed": r.seed, "params_json": r.params,
                "marginals_json": r.marginals, "combos_json": r.combos, "market_price_yes": mid_yes,
            })

    if fills:
        today = datetime.now(timezone.utc).date()
        dec = decide({r.scenario: r.p_model for r in results}, fills, today=today,
                     deadline=rules["resolution_deadline"], gates=gates,
                     p_by_interp_scale={(r.interpretation, r.vol_scale): r.p_model for r in results},
                     params=sig_params)
        print("\n" + format_decision(dec, a.size_usd))
        if dec.signal:
            with store.connect() as con:
                dup = con.execute("SELECT 1 FROM paper_signals WHERE market_slug=? AND side=? AND substr(created_at,1,10)=?",
                                  (slug, dec.side, today.isoformat())).fetchone()
                if dup:
                    print("今天已记录过同方向纸面信号，不重复写入")
                else:
                    f = fills[dec.side]
                    store.insert(con, "paper_signals", {
                        "created_at": store.utcnow(), "market_slug": slug, "side": dec.side,
                        "token_id": market.token_ids[dec.side], "fill_price": f.fill_price,
                        "fee_per_share": f.fee_per_share, "shares": f.shares, "p_model_min": dec.p_min,
                        "p_model_max": dec.p_max, "edge_robust": dec.edge_robust, "annualized": dec.annualized,
                        "days_left": dec.days_left, "size_usd": a.size_usd, "scenarios_json": dec.edges,
                        "human_note": a.human_note,
                    })
                    print("已写入纸面交易日志 paper_signals")
    elif gates:
        print("\n闸门: " + "; ".join(gates))

    # ---- 结算后评估
    if market is not None:
        out = evaluate.resolved_outcome(market)
        if out:
            with store.connect() as con:
                evaluate.record_resolution(con, slug, out)
                n = evaluate.settle(con, slug, out)
                print(f"\n市场已结算为 {out}，补全 {n} 条纸面信号\n" + evaluate.report(con, slug))
    return 2 if any("规则原文哈希" in g for g in gates) else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yaml", nargs="*", help="规则 YAML（默认 rules/*.yaml）")
    ap.add_argument("--paths", type=int, default=MODEL_DEFAULTS["n_paths"])
    ap.add_argument("--seed", type=int, default=MODEL_DEFAULTS["seed"])
    ap.add_argument("--vol-scales", type=float, nargs="+", default=MODEL_DEFAULTS["vol_scales"])
    ap.add_argument("--size-usd", type=float, default=SIGNAL_DEFAULTS["size_usd"])
    ap.add_argument("--min-edge", type=float, default=SIGNAL_DEFAULTS["min_edge"])
    ap.add_argument("--allow-rule-uncertain", action="store_true", help="A/B 差距大时仍允许出信号")
    ap.add_argument("--human-note", default=None, help="写入 paper_signals.human_note 的人工判断备注")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--skip-book", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    paths = [Path(p) for p in a.yaml] or sorted(RULES_DIR.glob("*.yaml"))
    code = 0
    for p in paths:
        try:
            code = max(code, run_market(p, a))
        except Exception:
            traceback.print_exc()
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
