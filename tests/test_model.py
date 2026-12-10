"""概率模型的合理性测试（规格「概率模型的合理性测试」一节）。"""
import time

import pandas as pd
import pytest

from rule_markets import store
from rule_markets.config import DB_PATH
from rule_markets.model import price_tickers, simulate, with_overrides
from rule_markets.sources.prices import SPLIT_ADJ
from tests.conftest import ASOF, make_panel

N = 4000


@pytest.fixture(scope="module")
def panel():
    return make_panel()


def run(rules, panel, manual, **kw):
    kw.setdefault("n_paths", N)
    kw.setdefault("regime_scaling", False)   # 合成数据尾段刻意平稳，关闭 20 日波动缩放
    return simulate(rules, panel, ASOF, manual=manual, series_override={"siliconData_h100_rental": pd.Series(dtype=float, index=pd.DatetimeIndex([]))}, **kw)


@pytest.mark.parametrize("interp", ["B"])
def test_threshold_zero_gives_one(rules, panel, empty_manual, interp):
    r = run(with_overrides(rules, threshold=0.0), panel, empty_manual, interpretation=interp)
    assert r.p_model == 1.0


def test_threshold_zero_crossing_interpretation_is_degenerate(rules, panel, empty_manual):
    """解释 A 下阈值 0 永远满足、从不“穿越”，所以 p=0 —— 这是穿越式定义的必然结果，记录在案。"""
    r = run(with_overrides(rules, threshold=0.0), panel, empty_manual, interpretation="A")
    assert r.p_model == 0.0


@pytest.mark.parametrize("interp", ["A", "B"])
def test_threshold_99_gives_near_zero(rules, panel, empty_manual, interp):
    r = run(with_overrides(rules, threshold=0.99), panel, empty_manual, interpretation=interp, vol_scale=2.0)
    assert r.p_model < 0.005


@pytest.mark.parametrize("interp", ["A", "B"])
def test_k_monotone(rules, panel, empty_manual, interp):
    base = with_overrides(rules, threshold=0.25)
    ps = [run(with_overrides(base, k=k), panel, empty_manual, interpretation=interp, vol_scale=1.5).p_model
          for k in (3, 2, 1)]
    assert ps[0] <= ps[1] <= ps[2]
    assert ps[2] > ps[0]


def test_joint_beats_independent(rules, panel, empty_manual):
    base = with_overrides(rules, threshold=0.25)
    pj = run(base, panel, empty_manual, interpretation="B", vol_scale=1.5).p_model
    pi = run(base, panel, empty_manual, interpretation="B", vol_scale=1.5, joint=False).p_model
    assert pj > 0.02
    assert pi < 0.75 * pj, (pj, pi)


def test_seed_reproducible(rules, panel, empty_manual):
    a = run(rules, panel, empty_manual, seed=11, vol_scale=2.0)
    b = run(rules, panel, empty_manual, seed=11, vol_scale=2.0)
    assert a.p_model == b.p_model and a.marginals == b.marginals and a.combos == b.combos


def test_hazard_adds_probability(rules, panel, empty_manual):
    r0 = run(with_overrides(rules, threshold=0.25), panel, empty_manual, vol_scale=1.5)
    hz = with_overrides(rules, threshold=0.25)
    for e in hz["events"]:
        if e["id"] in ("E3", "E4"):
            e["hazard_per_month"] = 0.5
    r1 = run(hz, panel, empty_manual, vol_scale=1.5)
    assert r1.p_model > r0.p_model
    assert r1.marginals["E3"] > 0.3


def test_manual_event_in_window_counts(rules, panel, empty_manual):
    """历史事件与模拟放在同一时间轴：已发生的 E3、E4 + 任一价格事件即 Yes。"""
    manual = pd.concat([empty_manual, pd.DataFrame({
        "event_id": ["E3", "E4"], "date": [pd.Timestamp("2026-11-02"), pd.Timestamp("2026-11-10")],
        "status": ["occurred", "occurred"], "note": ["", ""], "source_url": ["", ""]})])
    r = run(with_overrides(rules, threshold=0.0), panel, manual, interpretation="B")
    assert r.p_model == 1.0
    # 阈值 99%：价格事件不会发生，只有 2 个离散事件 < 3
    assert run(with_overrides(rules, threshold=0.99), panel, manual).p_model == 0.0
    # 太早的事件（窗口外）不算
    old = manual.assign(date=[pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-02")])
    r_old = run(with_overrides(rules, threshold=0.0), panel, old, interpretation="B")
    assert r_old.p_model == 1.0  # 3 个价格事件本身就满足
    r_old1 = run(with_overrides(with_overrides(rules, threshold=0.0), k=4), panel, old, interpretation="B")
    assert r_old1.p_model == 0.0


def test_runtime_20000_paths(rules, panel, empty_manual):
    t0 = time.time()
    run(rules, panel, empty_manual, n_paths=20_000)
    assert time.time() - t0 < 60


@pytest.mark.skipif(not DB_PATH.exists(), reason="需要先运行一次 run_daily 缓存行情")
def test_real_data_joint_vs_independent(rules, empty_manual):
    with store.connect() as con:
        real = {t: store.load_prices(con, t, SPLIT_ADJ)[0] for t in price_tickers(rules)}
    if any(s.empty for s in real.values()):
        pytest.skip("缓存里没有行情")
    asof = min(s.index.max() for s in real.values())
    kw = dict(n_paths=N, interpretation="A", vol_scale=1.5, manual=empty_manual)
    pj = simulate(rules, real, asof, **kw).p_model
    pi = simulate(rules, real, asof, joint=False, **kw).p_model
    assert pi < pj, (pj, pi)
