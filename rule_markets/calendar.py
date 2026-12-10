"""NYSE 交易日历（常规全天休市规则；不含临时休市，例如国葬日）。"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")


def _easter(y: int) -> date:
    a = y % 19; b = y // 100; c = y % 100; d = b // 4; e = b % 4
    f = (b + 8) // 25; g = (b - f + 1) // 3; h = (19 * a + b - d - g + 15) % 30
    i = c // 4; k = c % 4; l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return date(y, month, day)


def _nth_weekday(y: int, m: int, wd: int, n: int) -> date:
    d = date(y, m, 1)
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(y: int, m: int, wd: int) -> date:
    d = date(y, m + 1, 1) - timedelta(days=1) if m < 12 else date(y, 12, 31)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def nyse_holidays(y: int) -> frozenset[date]:
    hs = {
        _nth_weekday(y, 1, 0, 3),           # MLK
        _nth_weekday(y, 2, 0, 3),           # Presidents
        _easter(y) - timedelta(days=2),     # Good Friday
        _last_weekday(y, 5, 0),             # Memorial
        _observed(date(y, 7, 4)),
        _nth_weekday(y, 9, 0, 1),           # Labor
        _nth_weekday(y, 11, 3, 4),          # Thanksgiving
        _observed(date(y, 12, 25)),
    }
    ny = date(y, 1, 1)
    if ny.weekday() != 5:                   # 元旦落在周六时不补休（NYSE 规则）
        hs.add(_observed(ny))
    if y >= 2022:
        hs.add(_observed(date(y, 6, 19)))   # Juneteenth
    return frozenset(hs)


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def trading_days(start: date, end: date) -> pd.DatetimeIndex:
    """[start, end] 内的交易日（含两端）。"""
    days = pd.bdate_range(start, end)
    return pd.DatetimeIndex([d for d in days if is_trading_day(d.date())])


def last_completed_session(now: datetime | None = None, grace_h: float = 2.0) -> date:
    """最近一个已收盘且数据应已可得的交易日（收盘 16:00 ET + grace）。"""
    now = (now or datetime.now(tz=ET)).astimezone(ET)
    d = now.date()
    cutoff = datetime.combine(d, time(16, 0), tzinfo=ET) + timedelta(hours=grace_h)
    if not (is_trading_day(d) and now >= cutoff):
        d -= timedelta(days=1)
        while not is_trading_day(d):
            d -= timedelta(days=1)
    return d
