"""行情源：PriceSource 接口 + yfinance 实现 + 本地数据库缓存兜底。

价格口径（adj_basis）默认 "split_adj_no_div"：拆股调整、不含分红的收盘价
（即 yfinance auto_adjust=False 时的 Close 列）。必须拉全部历史，否则 ATH 会算错。
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

import pandas as pd

log = logging.getLogger(__name__)

SPLIT_ADJ = "split_adj_no_div"


def clean_closes(s: pd.Series) -> pd.Series:
    """统一为 tz-naive 日期索引、去重、去 NaN/非正值、升序。"""
    s = s.copy()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = pd.to_numeric(s, errors="coerce")
    return s[(s > 0) & s.notna()].astype(float)


def split_adjust(raw_close: pd.Series, splits: pd.Series) -> pd.Series:
    """把未复权收盘价调成拆股调整口径：拆股日之前的价格除以之后所有拆股比例的乘积。
    splits：index=生效日，value=比例（例如 10 表示 1 拆 10）。"""
    raw_close = raw_close.sort_index()
    factor = pd.Series(1.0, index=raw_close.index)
    for d, ratio in splits[splits > 0].items():
        factor[factor.index < pd.Timestamp(d)] *= float(ratio)
    return raw_close / factor


class PriceSource(ABC):
    name = "abstract"
    adj_basis = SPLIT_ADJ

    @abstractmethod
    def history(self, ticker: str) -> pd.Series:
        """返回该标的全部历史日线收盘价（index=日期，tz-naive，升序）。"""


class YFinanceSource(PriceSource):
    name = "yfinance"

    def __init__(self, retries: int = 3):
        self.retries = retries

    def history(self, ticker: str) -> pd.Series:
        import yfinance as yf

        last: Exception | None = None
        for i in range(self.retries):
            try:
                h = yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=True)
                if h is None or h.empty:
                    raise RuntimeError(f"yfinance 返回空数据 {ticker}")
                return clean_closes(h["Close"]).rename(ticker)
            except Exception as e:  # yfinance 会抛各种异常（含限流）
                last = e
                time.sleep(2 * (i + 1))
        raise RuntimeError(f"yfinance 拉取 {ticker} 失败: {last}")


class DbCacheSource(PriceSource):
    """读 price_daily 表里上次成功拉取的数据。"""
    name = "db_cache"

    def __init__(self, con):
        self.con = con

    def history(self, ticker: str) -> pd.Series:
        from ..store import load_prices

        s, _ = load_prices(self.con, ticker, self.adj_basis)
        if s.empty:
            raise RuntimeError(f"本地缓存没有 {ticker}")
        return s


class FallbackSource(PriceSource):
    """依次尝试多个源；成功的在线数据写回缓存。记录每个标的最终用了哪个源。"""
    name = "fallback"

    def __init__(self, sources: list[PriceSource], con=None):
        self.sources = sources
        self.con = con
        self.used: dict[str, str] = {}

    def history(self, ticker: str) -> pd.Series:
        errors = []
        for src in self.sources:
            try:
                s = src.history(ticker)
                self.used[ticker] = src.name
                if self.con is not None and src.name != "db_cache":
                    from ..store import upsert_prices
                    upsert_prices(self.con, ticker, s, self.adj_basis, src.name)
                return s
            except Exception as e:
                errors.append(f"{src.name}: {e}")
                log.warning("行情源 %s 失败 %s: %s", src.name, ticker, e)
        raise RuntimeError(f"所有行情源都失败 {ticker}: {errors}")


def default_source(con=None, offline: bool = False) -> FallbackSource:
    srcs: list[PriceSource] = [] if offline else [YFinanceSource()]
    if con is not None:
        srcs.append(DbCacheSource(con))
    return FallbackSource(srcs, con=con)


def load_panel(source: PriceSource, tickers: list[str]) -> dict[str, pd.Series]:
    return {t: source.history(t) for t in tickers}
