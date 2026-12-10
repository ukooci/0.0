"""模块 4：盘口对比与纸面信号。

只有当模型概率在**所有**解释 × 压力档位下都与可成交价格拉开足够距离时才出信号；
任何一个场景不成立、或任何一道闸门（规则、数据新鲜度、流动性）不通过，就不提示。
只写纸面交易日志，不调用任何下单接口。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from .config import SIGNAL_DEFAULTS


@dataclass
class Fill:
    fill_price: float | None     # 吃单均价（USDC/股，不含手续费）
    shares: float
    fee_per_share: float         # 按成交档位加权的 taker 手续费（USDC/股）
    best_bid: float | None
    best_ask: float | None
    illiquid: bool
    levels: list[dict] = field(default_factory=list)


def _levels(side: list[dict]) -> list[tuple[float, float]]:
    return [(float(x["price"]), float(x["size"])) for x in side if float(x["size"]) > 0]


def walk_book(book: dict, size_usd: float, fee_fn: Callable[[float], float] = lambda p: 0.0,
              min_shares: float = 0.0) -> Fill:
    """用 size_usd 买入（吃 asks，价格从低到高），返回均价。深度不够吃完 → illiquid。"""
    asks = sorted(_levels(book.get("asks", [])))
    bids = sorted(_levels(book.get("bids", [])), reverse=True)
    best_ask = asks[0][0] if asks else None
    best_bid = bids[0][0] if bids else None
    remaining, shares, fee_usd, used = size_usd, 0.0, 0.0, []
    for price, size in asks:
        if remaining <= 1e-12:
            break
        take_usd = min(remaining, price * size)
        q = take_usd / price
        shares += q
        fee_usd += fee_fn(price) * q
        remaining -= take_usd
        used.append({"price": price, "shares": round(q, 6), "usd": round(take_usd, 6)})
    illiquid = remaining > 1e-9 or shares <= 0 or shares < min_shares
    fill = size_usd / shares if shares > 0 and not remaining > 1e-9 else None
    return Fill(fill, shares, (fee_usd / shares) if shares else 0.0, best_bid, best_ask, illiquid, used)


@dataclass
class Decision:
    signal: bool
    side: str | None                 # "Yes" / "No"
    edge_robust: float | None
    edges: dict[str, dict[str, float]]  # side -> scenario -> edge
    p_min: float
    p_max: float
    days_left: int
    annualized: float | None
    rule_uncertain: bool
    blocked: list[str]
    fills: dict[str, Fill]


def decide(p_by_scenario: dict[str, float], fills: dict[str, Fill], *, today: date, deadline: date,
           gates: list[str] | None = None, p_by_interp_scale: dict[tuple[str, float], float] | None = None,
           params: dict | None = None) -> Decision:
    prm = {**SIGNAL_DEFAULTS, **(params or {})}
    blocked = list(gates or [])
    edges: dict[str, dict[str, float]] = {"Yes": {}, "No": {}}
    for side, f in fills.items():
        if f.illiquid or f.fill_price is None:
            blocked.append(f"{side} 盘口深度不足以成交 ${prm['size_usd']:g}（illiquid）")
            continue
        for sc, p in p_by_scenario.items():
            prob = p if side == "Yes" else 1.0 - p
            edges[side][sc] = prob - f.fill_price - f.fee_per_share
    robust = {s: min(e.values()) for s, e in edges.items() if e}
    side = max(robust, key=robust.get) if robust else None
    edge_robust = robust.get(side) if side else None

    rule_uncertain = False
    if p_by_interp_scale:
        for (i, v), p in p_by_interp_scale.items():
            for (i2, v2), p2 in p_by_interp_scale.items():
                if v == v2 and i != i2 and abs(p - p2) > prm["rule_uncertain_gap"]:
                    rule_uncertain = True
    if rule_uncertain and prm.get("block_on_rule_uncertain", True):
        blocked.append(f"规则不确定：同一压力档下解释 A/B 概率相差 > {prm['rule_uncertain_gap']:.0%}")

    days_left = max((deadline - today).days, 1)
    annualized = None
    if side and edge_robust is not None and fills[side].fill_price:
        annualized = edge_robust / fills[side].fill_price * 365.0 / days_left
    if edge_robust is None or edge_robust < prm["min_edge"]:
        blocked.append(f"edge_robust {edge_robust if edge_robust is not None else float('nan'):+.3f} < min_edge {prm['min_edge']:.2f}")
    ps = list(p_by_scenario.values())
    return Decision(signal=not blocked, side=side, edge_robust=edge_robust, edges=edges,
                    p_min=min(ps), p_max=max(ps), days_left=days_left, annualized=annualized,
                    rule_uncertain=rule_uncertain, blocked=blocked, fills=fills)


def format_decision(d: Decision, size_usd: float) -> str:
    lines = ["盘口（买入 ${:g} 的可成交均价，不用中间价）".format(size_usd)]
    for side, f in d.fills.items():
        fp = f"{f.fill_price:.4f}" if f.fill_price else "n/a"
        lines.append(f"  {side:<4} best_bid={f.best_bid} best_ask={f.best_ask} fill={fp} "
                     f"fee/股={f.fee_per_share:.4f} shares={f.shares:.1f}{'  ILLIQUID' if f.illiquid else ''}")
    lines.append(f"p_model 区间 [{d.p_min:.2%}, {d.p_max:.2%}]，剩余 {d.days_left} 天")
    for side, e in d.edges.items():
        if e:
            lines.append(f"  edge_{side.lower():<3} " + "  ".join(f"{k}:{v:+.3f}" for k, v in e.items())
                         + f"   → 最不利 {min(e.values()):+.3f}")
    if d.side:
        ann = f"{d.annualized:+.1%}" if d.annualized is not None else "n/a"
        lines.append(f"edge_robust = {d.edge_robust:+.3f}（{d.side}），年化 {ann}")
    lines.append("信号: " + ("✅ 发出纸面信号 " + str(d.side) if d.signal else "— 不提示"))
    for b in d.blocked:
        lines.append(f"  · {b}")
    return "\n".join(lines)
