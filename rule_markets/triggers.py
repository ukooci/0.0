"""模块 2：触发距离追踪。

每天收盘后计算每个事件离触发还差多少、是否已触发、触发日期。

  python -m rule_markets.triggers rules/ai-bubble-burst-in-2026.yaml [--asof 2026-11-05] [--offline]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, MANUAL_EVENTS_CSV

EPS = 1e-12


# ---------------------------------------------------------------- 价格类
def drawdown_frame(closes: pd.Series) -> pd.DataFrame:
    """截至每天的历史最高收盘价（含当天）、ATH 日期与回撤。"""
    closes = closes.sort_index()
    ath = closes.cummax()
    is_new_high = closes >= ath
    ath_date = pd.Series(closes.index.where(is_new_high), index=closes.index).ffill()
    return pd.DataFrame({"close": closes, "ath": ath, "ath_date": ath_date,
                         "drawdown": 1.0 - closes / ath})


def crossings(cond: pd.Series) -> pd.Series:
    """从“未满足”到“满足”的穿越日（解释 A）。"""
    prev = cond.shift(1, fill_value=False).astype(bool)
    return cond.astype(bool) & ~prev


@dataclass
class TickerStatus:
    event_id: str
    ticker: str
    date: pd.Timestamp
    close: float
    ath: float
    ath_date: pd.Timestamp
    drawdown: float
    threshold: float
    distance: float              # threshold − drawdown（正数=还要再跌多少）
    price_to_trigger: float      # ath × (1 − threshold)
    triggered: bool
    first_trigger_date: pd.Timestamp | None   # 观察期内第一次满足条件的交易日
    last_cross_date: pd.Timestamp | None      # 全历史中最近一次穿越（解释 A 关心）
    stale_days: int = 0                       # 该标的最后数据日早于 asof 的交易日数


def ticker_status(event_id: str, ticker: str, closes: pd.Series, threshold: float,
                  asof: pd.Timestamp, obs_start: pd.Timestamp) -> TickerStatus:
    s = closes[closes.index <= asof]
    if s.empty:
        raise ValueError(f"{ticker} 在 {asof.date()} 前没有数据")
    df = drawdown_frame(s)
    cond = df["drawdown"] >= threshold - EPS
    cross = crossings(cond)
    last = df.iloc[-1]
    in_obs = cond[cond.index >= obs_start]
    first = in_obs[in_obs].index.min() if in_obs.any() else None
    last_cross = cross[cross].index.max() if cross.any() else None
    return TickerStatus(
        event_id=event_id, ticker=ticker, date=df.index[-1], close=float(last.close),
        ath=float(last.ath), ath_date=pd.Timestamp(last.ath_date), drawdown=float(last.drawdown),
        threshold=threshold, distance=float(threshold - last.drawdown),
        price_to_trigger=float(last.ath * (1 - threshold)), triggered=bool(cond.iloc[-1]),
        first_trigger_date=first, last_cross_date=last_cross,
    )


# ---------------------------------------------------------------- 人工录入类
def load_manual_events(path: Path = MANUAL_EVENTS_CSV) -> pd.DataFrame:
    cols = ["event_id", "date", "status", "note", "source_url"]
    if not Path(path).exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, comment="#", dtype=str).fillna("")
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少列 {missing}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["status"] = df["status"].str.strip().str.lower()
    return df


def manual_occurrence_dates(manual: pd.DataFrame, event_id: str, asof: pd.Timestamp) -> list[pd.Timestamp]:
    m = manual[(manual.event_id == event_id) & (manual.status == "occurred") & manual.date.notna()]
    return sorted(d for d in m.date if d <= asof)


def load_series_csv(series: str) -> pd.Series:
    """E5 等手动录入的数值序列：data/<series>.csv，列 date,price。"""
    path = DATA_DIR / f"{series}.csv"
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    if not path.exists():
        return empty
    df = pd.read_csv(path, comment="#")
    if df.empty:
        return empty
    s = pd.Series(df["price"].astype(float).values, index=pd.to_datetime(df["date"]))
    return s.sort_index()


def streak_state(series: pd.Series, level: float, days: int) -> pd.Series:
    """连续 `days` 个数据点 ≤ level 的状态序列（在第 days 个点当天变为 True）。"""
    below = (series <= level + EPS).astype(int)
    return below.rolling(days, min_periods=days).sum().eq(days)


# ---------------------------------------------------------------- 汇总
@dataclass
class EventStatus:
    event_id: str
    kind: str
    triggered: bool
    tickers: list[TickerStatus] = field(default_factory=list)
    occurrence_dates: list[pd.Timestamp] = field(default_factory=list)  # 非价格事件
    note: str = ""


def compute_triggers(rules: dict, panel: dict[str, pd.Series], asof: pd.Timestamp | None = None,
                     manual: pd.DataFrame | None = None) -> list[EventStatus]:
    manual = load_manual_events() if manual is None else manual
    if asof is None:
        asof = max(s.index.max() for s in panel.values())
    asof = pd.Timestamp(asof)
    obs_start = pd.Timestamp(rules.get("observation_start") or "1900-01-01")
    out: list[EventStatus] = []
    for ev in rules["events"]:
        kind = ev["kind"]
        if kind == "drawdown_from_ath":
            ts = []
            for t in ev["tickers"]:
                st = ticker_status(ev["id"], t, panel[t], float(ev["threshold"]), asof, obs_start)
                st.stale_days = max(0, len(pd.bdate_range(st.date, asof)) - 1)
                ts.append(st)
            trig = any(x.triggered for x in ts) if ev.get("any_of") or len(ts) == 1 else all(x.triggered for x in ts)
            out.append(EventStatus(ev["id"], kind, trig, tickers=ts))
        elif kind == "discrete_manual":
            ds = manual_occurrence_dates(manual, ev["id"], asof)
            out.append(EventStatus(ev["id"], kind, bool(ds), occurrence_dates=ds,
                                   note=ev.get("description", "")))
        elif kind == "streak_below":
            series = load_series_csv(ev["series"])
            series = series[series.index <= asof]
            ds = manual_occurrence_dates(manual, ev["id"], asof)
            note = "manual_events.csv"
            if not series.empty:
                state = streak_state(series, float(ev["level"]), int(ev["days"]))
                ds = sorted(set(ds) | set(state[state].index))
                note = f"{ev['series']}.csv 最新 {series.index.max().date()} = {series.iloc[-1]:.2f}"
            out.append(EventStatus(ev["id"], kind, bool(ds), occurrence_dates=ds, note=note))
    return out


def status_rows(statuses: list[EventStatus], adj_basis: str, asof: pd.Timestamp) -> list[dict]:
    """asof：快照日期（非价格事件行用它作为 date）。"""
    rows = []
    for es in statuses:
        if es.tickers:
            for t in es.tickers:
                rows.append({
                    "event_id": es.event_id, "ticker": t.ticker, "date": t.date.strftime("%Y-%m-%d"),
                    "close": t.close, "ath": t.ath, "ath_date": t.ath_date.strftime("%Y-%m-%d"),
                    "drawdown": t.drawdown, "threshold": t.threshold, "distance": t.distance,
                    "price_to_trigger": t.price_to_trigger, "triggered": int(t.triggered),
                    "first_trigger_date": t.first_trigger_date.strftime("%Y-%m-%d") if t.first_trigger_date is not None else None,
                    "last_cross_date": t.last_cross_date.strftime("%Y-%m-%d") if t.last_cross_date is not None else None,
                    "adj_basis": adj_basis, "note": f"stale {t.stale_days}d" if t.stale_days else None,
                })
        else:
            rows.append({
                "event_id": es.event_id, "ticker": None, "date": pd.Timestamp(asof).strftime("%Y-%m-%d"), "close": None, "ath": None,
                "ath_date": None, "drawdown": None, "threshold": None, "distance": None,
                "price_to_trigger": None, "triggered": int(es.triggered),
                "first_trigger_date": es.occurrence_dates[0].strftime("%Y-%m-%d") if es.occurrence_dates else None,
                "last_cross_date": es.occurrence_dates[-1].strftime("%Y-%m-%d") if es.occurrence_dates else None,
                "adj_basis": None, "note": es.note,
            })
    return rows


def format_table(statuses: list[EventStatus], adj_basis: str) -> str:
    hdr = (f"{'event':<6}{'ticker':<7}{'date':<12}{'ath':>9}  {'ath_date':<11}{'close':>9}"
           f"{'drawdown':>10}{'threshold':>10}{'distance':>10}{'trigger@':>10}  {'triggered':<10}{'first_in_obs':<12}")
    lines = [hdr, "-" * len(hdr)]
    for es in statuses:
        if es.tickers:
            for t in es.tickers:
                lines.append(
                    f"{es.event_id:<6}{t.ticker:<7}{t.date:%Y-%m-%d}  {t.ath:>9.2f}  {t.ath_date:%Y-%m-%d} {t.close:>9.2f}"
                    f"{t.drawdown:>9.1%} {t.threshold:>9.1%} {100 * t.distance:>8.1f}pp{t.price_to_trigger:>10.2f}  "
                    f"{'YES' if t.triggered else 'no':<10}{t.first_trigger_date.strftime('%Y-%m-%d') if t.first_trigger_date is not None else '-':<12}"
                    + (f"  ⚠ 数据滞后 {t.stale_days} 个工作日" if t.stale_days else ""))
        else:
            d = ", ".join(x.strftime("%Y-%m-%d") for x in es.occurrence_dates) or "-"
            lines.append(f"{es.event_id:<6}{'—':<7}{'(manual)':<12}{'':>9}  {'':<11}{'':>9}{'':>10}{'':>10}{'':>10}{'':>10}  "
                         f"{'YES' if es.triggered else 'no':<10}{d}   {es.note}")
    lines.append(f"价格口径: {adj_basis}（拆股调整、不含分红的收盘价；ATH = 截至当日历史最高收盘价）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from . import store
    from .rules_fetch import load_rules
    from .sources.prices import default_source, load_panel

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yaml_path")
    ap.add_argument("--asof", help="回算日期 YYYY-MM-DD（默认最新）")
    ap.add_argument("--offline", action="store_true", help="只用本地缓存")
    a = ap.parse_args(argv)
    rules = load_rules(a.yaml_path)
    tickers = sorted({t for e in rules["events"] if e["kind"] == "drawdown_from_ath" for t in e["tickers"]})
    with store.connect() as con:
        src = default_source(con, offline=a.offline)
        panel = load_panel(src, tickers)
    st = compute_triggers(rules, panel, asof=pd.Timestamp(a.asof) if a.asof else None)
    print(format_table(st, src.adj_basis))
    return 0


if __name__ == "__main__":
    sys.exit(main())
