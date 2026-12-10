"""路径与默认参数。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULES_DIR = ROOT / "rules"
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "rule_markets.db"
MANUAL_EVENTS_CSV = DATA_DIR / "manual_events.csv"

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"

# 模块 3 默认值
MODEL_DEFAULTS = {
    "n_paths": 20_000,
    "seed": 20261231,
    "block_len": 10,
    "lookback_years": 3,
    "vol_window": 20,
    "regime_scaling": True,       # 用 20 日实现波动 / 样本期波动 缩放
    "vol_scales": [1.0, 1.5, 2.0],
    "interpretations": ["A", "B"],
}

# 模块 4 默认值
SIGNAL_DEFAULTS = {
    "min_edge": 0.05,
    "size_usd": 20.0,
    "max_rule_age_h": 24.0,
    "max_price_age_h": 30.0,
    "rule_uncertain_gap": 0.10,   # |p_A - p_B| 超过此值记为“规则不确定”
}
