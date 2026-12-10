from datetime import date

import numpy as np
import pandas as pd
import pytest

from rule_markets import store
from rule_markets.calendar import is_trading_day, last_completed_session, nyse_holidays, trading_days
from rule_markets.config import DB_PATH
from rule_markets.sources.prices import SPLIT_ADJ, clean_closes, split_adjust
from rule_markets.triggers import (compute_triggers, crossings, drawdown_frame, streak_state,
                                   ticker_status)


def s(vals, start="2026-01-05"):
    return pd.Series(vals, index=trading_days(date.fromisoformat(start), date(2027, 12, 31))[:len(vals)], dtype=float)


def test_drawdown_ath_and_trigger_price():
    c = s([100, 120, 90, 60, 130, 65])
    st = ticker_status("E1", "X", c, 0.5, c.index[-1], c.index[0])
    assert st.ath == 130 and st.ath_date == c.index[4]
    assert st.drawdown == pytest.approx(0.5)
    assert st.triggered                                   # 恰好 50% 也算
    assert st.price_to_trigger == pytest.approx(65)
    assert st.distance == pytest.approx(0.0)
    assert st.first_trigger_date == c.index[3]           # 60/120 = 50% 第一次满足
    assert st.last_cross_date == c.index[5]


def test_asof_ignores_future_data():
    c = s([100, 120, 50, 200])
    st = ticker_status("E1", "X", c, 0.5, c.index[2], c.index[0])
    assert st.ath == 120 and st.triggered and st.date == c.index[2]


def test_split_adjustment_avoids_false_crash():
    raw = s([1000, 1100, 1050, 110, 112])               # 第 4 天 1 拆 10
    splits = pd.Series([10.0], index=[raw.index[3]])
    adj = split_adjust(raw, splits)
    assert adj.iloc[0] == pytest.approx(100) and adj.iloc[3] == pytest.approx(110)
    st = ticker_status("E1", "X", adj, 0.5, adj.index[-1], adj.index[0])
    assert not st.triggered and st.drawdown == pytest.approx(1 - 112 / 112)
    # 未复权数据会误判为暴跌
    assert ticker_status("E1", "X", raw, 0.5, raw.index[-1], raw.index[0]).triggered


def test_missing_data_cleaning():
    idx = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-06", "2026-01-07", "2026-01-08"]).tz_localize("America/New_York")
    c = clean_closes(pd.Series([100, np.nan, 101, 0.0, 99], index=idx))
    assert list(c.values) == [100, 101, 99] and c.index.tz is None


def test_nyse_holidays_and_trading_days():
    h = nyse_holidays(2026)
    for d in ["2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
              "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"]:
        assert date.fromisoformat(d) in h, d
    assert not is_trading_day(date(2026, 11, 26))                  # 感恩节
    td = trading_days(date(2026, 11, 24), date(2026, 12, 31))
    assert pd.Timestamp("2026-11-26") not in td and pd.Timestamp("2026-12-25") not in td
    assert len(td) == 26                                          # 11 月 4 天 + 12 月 22 天
    assert date(2027, 12, 31) not in nyse_holidays(2027)           # 2028 元旦落周六不补休


def test_last_completed_session():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    assert last_completed_session(datetime(2026, 11, 27, 9, 0, tzinfo=et)) == date(2026, 11, 25)
    assert last_completed_session(datetime(2026, 11, 24, 19, 0, tzinfo=et)) == date(2026, 11, 24)
    assert last_completed_session(datetime(2026, 11, 30, 8, 0, tzinfo=et)) == date(2026, 11, 27)


def test_holiday_gap_does_not_break_drawdown():
    c = pd.Series([100.0, 80.0, 40.0], index=pd.to_datetime(["2026-11-25", "2026-11-27", "2026-11-30"]))
    st = ticker_status("E1", "X", c, 0.5, c.index[-1], c.index[0])
    assert st.triggered and st.first_trigger_date == pd.Timestamp("2026-11-30")


def test_crossings_and_streak():
    cond = pd.Series([False, True, True, False, True])
    assert list(crossings(cond)) == [False, True, False, False, True]
    ser = pd.Series([1.2, 0.9, 1.0, 0.95, 0.99, 1.0, 1.1], index=pd.date_range("2026-11-01", periods=7))
    st = streak_state(ser, 1.0, 5)
    assert list(st) == [False] * 5 + [True, False]


def test_compute_triggers_any_of_and_manual(rules, empty_manual):
    from tests.conftest import TICKERS
    idx = trading_days(date(2026, 1, 2), date(2026, 11, 23))
    panel = {t: pd.Series(np.linspace(100, 90, len(idx)), index=idx) for t in TICKERS}
    panel["SMCI"] = pd.Series(np.linspace(100, 30, len(idx)), index=idx)
    manual = pd.concat([empty_manual, pd.DataFrame({"event_id": ["E4"], "date": [pd.Timestamp("2026-10-01")],
                                                    "status": ["occurred"], "note": [""], "source_url": [""]})])
    st = {e.event_id: e for e in compute_triggers(rules, panel, manual=manual)}
    assert st["E6"].triggered and not st["E1"].triggered
    assert st["E4"].triggered and st["E4"].occurrence_dates == [pd.Timestamp("2026-10-01")]
    assert not st["E3"].triggered


@pytest.mark.skipif(not DB_PATH.exists(), reason="需要先运行一次 run_daily 缓存行情")
def test_backcalc_2026_11_05(rules):
    """验收：2026-11-05 回算 SOXX ≈ 39.6%（误差 < 1pp）。
    NVDA 在 11-05 收盘为 24.1%，公开报道的 ~22% 对应 11-06 收盘（22.0%），属报道日期差而非价格口径问题。"""
    with store.connect() as con:
        panel = {t: store.load_prices(con, t, SPLIT_ADJ)[0] for t in ["NVDA", "SOXX"]}
    if any(p.empty for p in panel.values()):
        pytest.skip("缓存里没有行情")
    st = lambda t, d: ticker_status("E", t, panel[t], 0.5, pd.Timestamp(d), pd.Timestamp("2026-01-01"))
    assert abs(st("SOXX", "2026-11-05").drawdown - 0.396) < 0.01
    assert abs(st("NVDA", "2026-11-06").drawdown - 0.22) < 0.01
    assert abs(st("NVDA", "2026-11-05").drawdown - 0.241) < 0.01
