from datetime import date

import pytest

from rule_markets.signal import decide, walk_book
from rule_markets.sources.polymarket import MarketInfo

# 固定订单簿样本（CLOB 返回的 asks 是从高到低，这里故意打乱顺序）
BOOK = {
    "bids": [{"price": "0.08", "size": "500"}, {"price": "0.09", "size": "300"}],
    "asks": [{"price": "0.15", "size": "1000"}, {"price": "0.10", "size": "100"}, {"price": "0.12", "size": "50"}],
}


def fee_fn(p):
    m = MarketInfo("s", "q", "", "", "", "", ["Yes", "No"], {}, {}, False,
                   fee_schedule={"rate": 0.05, "exponent": 1}, fees_enabled=True)
    return m.taker_fee_per_share(p)


def test_fill_price_matches_hand_calc():
    # $20：0.10×100 股 = $10，0.12×50 股 = $6，剩 $4 / 0.15 = 26.6667 股
    f = walk_book(BOOK, 20.0, fee_fn)
    shares = 100 + 50 + 4 / 0.15
    assert f.shares == pytest.approx(shares)
    assert f.fill_price == pytest.approx(20 / shares)              # 0.113208
    assert f.fill_price == pytest.approx(0.113208, abs=1e-6)
    fee = (100 * 0.05 * 0.10 * 0.90 + 50 * 0.05 * 0.12 * 0.88 + (4 / 0.15) * 0.05 * 0.15 * 0.85) / shares
    assert f.fee_per_share == pytest.approx(fee)
    assert f.best_ask == 0.10 and f.best_bid == 0.09 and not f.illiquid


def test_illiquid_when_depth_insufficient():
    f = walk_book({"bids": [], "asks": [{"price": "0.5", "size": "10"}]}, 20.0)
    assert f.illiquid and f.fill_price is None


def test_fee_formula_matches_docs():
    # 官方文档表格：100 股，rate 0.05，p=0.5 → $1.25；p=0.1 → $0.45
    assert 100 * fee_fn(0.5) == pytest.approx(1.25)
    assert 100 * fee_fn(0.1) == pytest.approx(0.45)


def _fills(yes_px, no_px):
    y = walk_book({"asks": [{"price": str(yes_px), "size": "1e6"}]}, 20)
    n = walk_book({"asks": [{"price": str(no_px), "size": "1e6"}]}, 20)
    return {"Yes": y, "No": n}


def test_signal_requires_all_scenarios():
    ps = {"A@1": 0.20, "A@2": 0.30, "B@1": 0.22, "B@2": 0.35}
    d = decide(ps, _fills(0.10, 0.91), today=date(2026, 11, 24), deadline=date(2026, 12, 31))
    assert d.signal and d.side == "Yes"
    assert d.edge_robust == pytest.approx(0.20 - 0.10)
    assert d.annualized == pytest.approx(0.10 / 0.10 * 365 / 37)
    # 一个场景不成立 → 不提示
    ps2 = {**ps, "A@1": 0.12}
    d2 = decide(ps2, _fills(0.10, 0.91), today=date(2026, 11, 24), deadline=date(2026, 12, 31))
    assert not d2.signal and d2.edge_robust == pytest.approx(0.02)


def test_no_side_and_gates():
    ps = {"A@1": 0.02, "B@1": 0.03}
    d = decide(ps, _fills(0.10, 0.88), today=date(2026, 11, 24), deadline=date(2026, 12, 31))
    assert d.signal and d.side == "No" and d.edge_robust == pytest.approx(1 - 0.03 - 0.88)
    d2 = decide(ps, _fills(0.10, 0.88), today=date(2026, 11, 24), deadline=date(2026, 12, 31),
                gates=["行情过期"])
    assert not d2.signal and "行情过期" in d2.blocked


def test_rule_uncertain_blocks():
    ps = {(("A", 1.0)): 0.20, ("B", 1.0): 0.40}
    d = decide({"A@1": 0.20, "B@1": 0.40}, _fills(0.05, 0.96), today=date(2026, 11, 24),
               deadline=date(2026, 12, 31), p_by_interp_scale=ps)
    assert d.rule_uncertain and not d.signal
    d2 = decide({"A@1": 0.20, "B@1": 0.40}, _fills(0.05, 0.96), today=date(2026, 11, 24),
                deadline=date(2026, 12, 31), p_by_interp_scale=ps, params={"block_on_rule_uncertain": False})
    assert d2.signal


def test_illiquid_blocks_signal():
    fills = _fills(0.10, 0.91)
    fills["Yes"] = walk_book({"asks": [{"price": "0.1", "size": "5"}]}, 20)
    d = decide({"A@1": 0.5}, fills, today=date(2026, 11, 24), deadline=date(2026, 12, 31))
    assert not d.signal
