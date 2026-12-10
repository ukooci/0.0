import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rule_markets.calendar import trading_days  # noqa: E402
from rule_markets.rules_fetch import load_rules  # noqa: E402

TICKERS = ["NVDA", "SOXX", "TSM", "ASML", "AVGO", "ANET", "SMCI"]
ASOF = pd.Timestamp("2026-11-23")


@pytest.fixture(scope="session")
def rules():
    return load_rules(ROOT / "rules" / "ai-bubble-burst-in-2026.yaml")


@pytest.fixture
def empty_manual():
    return pd.DataFrame({"event_id": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                         "status": pd.Series(dtype=str), "note": pd.Series(dtype=str),
                         "source_url": pd.Series(dtype=str)})


def make_panel(rho: float = 0.8, vol: float = 0.03, years: int = 4, end_drawdown: float = 0.15,
               seed: int = 7, tail: int = 100) -> dict[str, pd.Series]:
    """合成的强相关日线面板。
    - 前段：相关随机游走，整体压在 90 以下；
    - 最后 `tail` 天：从 ATH=100 平滑（带小噪声的布朗桥）走到 100×(1−end_drawdown)，
      且回撤不超过 end_drawdown+5%，保证历史上不会提前触发 25% 阈值。"""
    days = trading_days((ASOF - pd.DateOffset(years=years)).date(), ASOF.date())
    n, j = len(days), len(TICKERS)
    rng = np.random.default_rng(seed)
    cov = vol ** 2 * (rho * np.ones((j, j)) + (1 - rho) * np.eye(j))
    r = rng.multivariate_normal(np.zeros(j), cov, size=n - 1)
    lp = np.vstack([np.zeros(j), np.cumsum(r, axis=0)])
    head = lp[: n - tail]
    lp[: n - tail] = head - head.max(axis=0) + np.log(90)
    noise = np.cumsum(0.3 * r[-tail:], axis=0)
    w = np.linspace(0, 1, tail)[:, None]
    bridge = noise - w * noise[-1]
    lo, hi = np.log(100 * (1 - end_drawdown - 0.05)), np.log(100)
    lp[n - tail:] = np.clip(hi + w * (np.log(1 - end_drawdown)) + bridge, lo, hi)
    lp[n - tail] = hi
    lp[-1] = np.log(100 * (1 - end_drawdown))
    return {t: pd.Series(np.exp(lp[:, k]), index=days, name=t) for k, t in enumerate(TICKERS)}
