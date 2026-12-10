"""模块 3：联合蒙特卡洛概率模型。

- 收益率：过去 N 年所有标的的**联合**日对数收益率做块自助法（整行抽取，保留相关性与波动聚集）。
- 波动率缩放：r' = μ + (r − μ) × (vol20 / vol_sample) × vol_scale（按标的）。
- 路径：从 asof 收盘价模拟到结算日；路径中创新高时 ATH 同步更新。
- 离散事件：按 hazard_per_month 每个交易日独立抽取；E5 第一阶段用固定概率。
- 判定：历史（窗口最多回看 window_days−1 天）与模拟放在同一条时间轴，枚举所有滑动窗口。
  解释 A（穿越式）：窗口内发生“未满足→满足”的穿越；多标的事件任一标的穿越即算。
  解释 B（状态式）：窗口内任一交易日收盘满足条件。

  python -m rule_markets.model rules/ai-bubble-burst-in-2026.yaml [--offline] [--paths 20000]
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from .calendar import trading_days
from .config import MODEL_DEFAULTS
from .triggers import EPS, crossings, drawdown_frame, load_manual_events, load_series_csv, streak_state


@dataclass
class ModelResult:
    scenario: str
    interpretation: str
    vol_scale: float
    p_model: float
    se: float
    n_paths: int
    seed: int
    marginals: dict[str, float]
    combos: list[tuple[str, float]]
    params: dict = field(default_factory=dict)


def price_tickers(rules: dict) -> list[str]:
    seen: list[str] = []
    for e in rules["events"]:
        if e["kind"] == "drawdown_from_ath":
            for t in e["tickers"]:
                if t not in seen:
                    seen.append(t)
    return seen


def _joint_returns(panel: dict[str, pd.Series], tickers: list[str], asof: pd.Timestamp,
                   lookback_years: float) -> pd.DataFrame:
    df = pd.concat({t: panel[t][panel[t].index <= asof] for t in tickers}, axis=1, join="inner").sort_index()
    df = df[df.index > asof - pd.DateOffset(years=lookback_years) - pd.Timedelta(days=1)]
    r = np.log(df).diff().dropna()
    if len(r) < 60:
        raise ValueError(f"联合收益率样本太少（{len(r)} 行），检查数据缺失")
    return r


def _bootstrap_index(rng: np.random.Generator, n_rows: int, n_paths: int, horizon: int,
                     block_len: int, n_cols: int | None = None) -> np.ndarray:
    """返回 [N, H] 的行号；n_cols 给定时返回 [N, H, n_cols]（各列独立抽块）。"""
    block_len = max(1, min(block_len, n_rows))
    n_blocks = -(-horizon // block_len)
    shape = (n_paths, n_blocks) if n_cols is None else (n_paths, n_blocks, n_cols)
    starts = rng.integers(0, n_rows - block_len + 1, size=shape)
    offs = np.arange(block_len)
    if n_cols is None:
        idx = (starts[:, :, None] + offs).reshape(n_paths, -1)
        return idx[:, :horizon]
    idx = (starts[:, :, None, :] + offs[None, None, :, None]).reshape(n_paths, n_blocks * block_len, n_cols)
    return idx[:, :horizon, :]


def _map_dates_to_timeline(dates, timeline: pd.DatetimeIndex) -> np.ndarray:
    """事件日期映射到时间轴上（非交易日顺延到下一个交易日）；返回 [T] 布尔。"""
    out = np.zeros(len(timeline), dtype=bool)
    for d in dates:
        pos = timeline.searchsorted(pd.Timestamp(d))
        if pos < len(timeline) and (pos > 0 or pd.Timestamp(d) >= timeline[0]):
            out[pos] = True
    return out


def simulate(rules: dict, panel: dict[str, pd.Series], asof: pd.Timestamp | None = None, *,
             interpretation: str = "B", vol_scale: float = 1.0, n_paths: int | None = None,
             seed: int | None = None, block_len: int | None = None, lookback_years: float | None = None,
             vol_window: int | None = None, regime_scaling: bool | None = None, joint: bool = True,
             manual: pd.DataFrame | None = None, series_override: dict[str, pd.Series] | None = None,
             top_combos: int = 3) -> ModelResult:
    d = MODEL_DEFAULTS
    n_paths = n_paths or d["n_paths"]
    seed = d["seed"] if seed is None else seed
    block_len = block_len or d["block_len"]
    lookback_years = lookback_years or d["lookback_years"]
    vol_window = vol_window or d["vol_window"]
    regime_scaling = d["regime_scaling"] if regime_scaling is None else regime_scaling
    if interpretation not in ("A", "B"):
        raise ValueError("interpretation 必须是 A 或 B")
    manual = load_manual_events() if manual is None else manual

    tickers = price_tickers(rules)
    if asof is None:
        asof = min(panel[t].index.max() for t in tickers)
    asof = pd.Timestamp(asof)
    deadline = pd.Timestamp(rules["resolution_deadline"])
    k = int(rules["combinator"]["k"])
    window_days = int(rules["combinator"]["window_days"])
    obs_start = pd.Timestamp(rules.get("observation_start") or "1900-01-01")

    # ---- 时间轴：历史回看 + 未来交易日
    hist_start = max(obs_start, asof - pd.Timedelta(days=window_days - 1))
    hist_idx = pd.DatetimeIndex(sorted(set().union(*[panel[t].index for t in tickers])))
    hist_days = hist_idx[(hist_idx >= hist_start) & (hist_idx <= asof)]
    fut_days = trading_days((asof + pd.Timedelta(days=1)).date(), deadline.date()) if deadline > asof else pd.DatetimeIndex([])
    timeline = hist_days.append(fut_days)
    Th, H, T = len(hist_days), len(fut_days), len(hist_days) + len(fut_days)
    if T == 0:
        raise ValueError("时间轴为空")
    rng_root = np.random.SeedSequence(seed)
    rng_price, rng_disc, rng_e5 = (np.random.default_rng(s) for s in rng_root.spawn(3))

    # ---- 价格路径
    cond_by_ticker: dict[str, dict[float, np.ndarray]] = {}
    params_extra: dict = {}
    if tickers and H > 0:
        R = _joint_returns(panel, tickers, asof, lookback_years)
        Rv = R.to_numpy()
        mu = Rv.mean(axis=0)
        sample_vol = Rv.std(axis=0, ddof=1)
        recent_vol = Rv[-vol_window:].std(axis=0, ddof=1)
        ratio = recent_vol / sample_vol if regime_scaling else np.ones(len(tickers))
        scale = ratio * vol_scale
        params_extra["vol_ratio"] = dict(zip(tickers, np.round(ratio, 3).tolist()))
        params_extra["sample_rows"] = int(len(R))
        params_extra["sample_start"] = R.index[0].strftime("%Y-%m-%d")
        if joint:
            idx = _bootstrap_index(rng_price, len(Rv), n_paths, H, block_len)
            sim = Rv[idx]                                            # [N, H, J]
        else:
            idx = _bootstrap_index(rng_price, len(Rv), n_paths, H, block_len, n_cols=len(tickers))
            sim = np.take_along_axis(Rv[None, :, :], idx.reshape(n_paths * H, -1)[None], axis=1)
            sim = sim.reshape(n_paths, H, len(tickers))
        sim = mu + (sim - mu) * scale
        log_paths = np.cumsum(sim, axis=1)
    else:
        log_paths = np.zeros((n_paths, 0, len(tickers)))

    def ticker_cond(t: str, j: int, thr: float) -> np.ndarray:
        """[N, T+1] 布尔：第 0 列是时间轴前一天的状态（用于穿越判定）。"""
        s = panel[t][panel[t].index <= asof]
        dd = drawdown_frame(s)
        cond_full = (dd["drawdown"] >= thr - EPS)
        # 时间轴上缺数据的日子（个别标的停牌/缺失）沿用前一日状态
        cond_h = cond_full.reindex(hist_idx[hist_idx <= asof]).ffill().fillna(False).astype(bool)
        prev_mask = cond_h.index < hist_start
        prev = bool(cond_h[prev_mask].iloc[-1]) if prev_mask.any() else False
        h = cond_h.reindex(hist_days).to_numpy(dtype=bool)
        out = np.empty((n_paths, T + 1), dtype=bool)
        out[:, 0] = prev
        out[:, 1:Th + 1] = h
        if H > 0:
            p0, ath0 = float(s.iloc[-1]), float(dd["ath"].iloc[-1])
            px = p0 * np.exp(log_paths[:, :, j])
            ath = np.maximum(ath0, np.maximum.accumulate(px, axis=1))
            out[:, Th + 1:] = (1.0 - px / ath) >= thr - EPS
        return out

    # ---- 各事件在时间轴上的“发生”矩阵 [E, N, T]
    events = rules["events"]
    occ = np.zeros((len(events), n_paths, T), dtype=bool)
    p_day = None
    for e_i, ev in enumerate(events):
        kind = ev["kind"]
        if kind == "drawdown_from_ath":
            thr = float(ev["threshold"])
            parts = []
            for t in ev["tickers"]:
                c = ticker_cond(t, tickers.index(t), thr)
                parts.append(c[:, 1:] & ~c[:, :-1] if interpretation == "A" else c[:, 1:])
            if ev.get("any_of", True) or len(parts) == 1:
                occ[e_i] = np.logical_or.reduce(parts)
            else:
                occ[e_i] = np.logical_and.reduce(parts)
        elif kind == "discrete_manual":
            hist = _map_dates_to_timeline(
                [x for x in manual[(manual.event_id == ev["id"]) & (manual.status == "occurred")].date
                 if pd.notna(x) and x <= asof], timeline)
            occ[e_i] |= hist[None, :]
            h = float(ev.get("hazard_per_month", 0.0))
            if H > 0 and h > 0:
                p_day = 1.0 - (1.0 - h) ** (12.0 / 252.0)
                occ[e_i, :, Th:] |= rng_disc.random((n_paths, H)) < p_day
        elif kind == "streak_below":
            series = (series_override or {}).get(ev["series"])
            series = load_series_csv(ev["series"]) if series is None else series
            series = series[series.index <= asof]
            dates = [x for x in manual[(manual.event_id == ev["id"]) & (manual.status == "occurred")].date
                     if pd.notna(x) and x <= asof]
            if not series.empty:
                st = streak_state(series, float(ev["level"]), int(ev["days"]))
                st = crossings(st) if interpretation == "A" else st
                dates += list(st[st].index)
            occ[e_i] |= _map_dates_to_timeline(dates, timeline)[None, :]
            q = float(ev.get("sim_prob_to_deadline", 0.0))
            if H > 0 and q > 0:
                hit = rng_e5.random(n_paths) < q
                day = rng_e5.integers(0, H, size=n_paths)
                occ[e_i, hit, Th + day[hit]] = True

    # ---- 滑动窗口：窗口以每个交易日为终点，覆盖 [date − (window_days−1), date]
    starts = timeline.searchsorted(timeline - pd.Timedelta(days=window_days - 1))
    cs = np.zeros((len(events), n_paths, T + 1), dtype=np.int32)
    np.cumsum(occ, axis=2, out=cs[:, :, 1:])
    in_win = (cs[:, :, 1:] - cs[:, :, starts]) > 0                     # [E, N, T]
    count = in_win.sum(axis=0)                                          # [N, T]
    hit = count >= k
    yes = hit.any(axis=1)
    p = float(yes.mean())
    se = float(np.sqrt(p * (1 - p) / n_paths))

    marg = {ev["id"]: float(occ[i].any(axis=1).mean()) for i, ev in enumerate(events)}
    combos: list[tuple[str, float]] = []
    if yes.any():
        t_star = hit.argmax(axis=1)[yes]
        sets = in_win[:, yes, :][:, np.arange(yes.sum()), t_star]       # [E, n_yes]
        keys = ["+".join(ev["id"] for i, ev in enumerate(events) if sets[i, n]) for n in range(sets.shape[1])]
        combos = [(c, n / n_paths) for c, n in Counter(keys).most_common(top_combos)]

    params = {
        "asof": asof.strftime("%Y-%m-%d"), "deadline": deadline.strftime("%Y-%m-%d"),
        "interpretation": interpretation, "vol_scale": vol_scale, "block_len": block_len,
        "lookback_years": lookback_years, "vol_window": vol_window, "regime_scaling": regime_scaling,
        "joint": joint, "k": k, "window_days": window_days, "hist_days": Th, "future_days": H,
        "hazard_day_prob": p_day, **params_extra,
    }
    return ModelResult(f"{interpretation}@{vol_scale:g}", interpretation, vol_scale, p, se,
                       n_paths, seed, marg, combos, params)


def run_scenarios(rules: dict, panel: dict[str, pd.Series], asof=None, *, vol_scales=None,
                  interpretations=None, **kw) -> list[ModelResult]:
    vol_scales = vol_scales or MODEL_DEFAULTS["vol_scales"]
    interpretations = interpretations or MODEL_DEFAULTS["interpretations"]
    return [simulate(rules, panel, asof, interpretation=i, vol_scale=v, **kw)
            for i in interpretations for v in vol_scales]


def with_overrides(rules: dict, *, threshold: float | None = None, k: int | None = None) -> dict:
    r = copy.deepcopy(rules)
    if k is not None:
        r["combinator"]["k"] = k
    if threshold is not None:
        for e in r["events"]:
            if e["kind"] == "drawdown_from_ath":
                e["threshold"] = threshold
    return r


def format_results(results: list[ModelResult]) -> str:
    lines = []
    interps = sorted({r.interpretation for r in results})
    scales = sorted({r.vol_scale for r in results})
    by = {(r.interpretation, r.vol_scale): r for r in results}
    lines.append("敏感性表  p_model ± se（A=穿越式 B=状态式）")
    lines.append(f"{'vol_scale':<10}" + "".join(f"{'解释 ' + i:>22}" for i in interps))
    for v in scales:
        lines.append(f"{v:<10g}" + "".join(
            f"{by[(i, v)].p_model:>14.2%} ± {by[(i, v)].se:.2%}" if (i, v) in by else f"{'-':>22}" for i in interps))
    base = [r for r in results if r.vol_scale == min(scales)]
    for r in base:
        lines.append(f"\n[{r.scenario}] 各事件边际触发概率（时间轴内至少发生一次）: "
                     + ", ".join(f"{k}={v:.1%}" for k, v in r.marginals.items()))
        if r.combos:
            lines.append(f"[{r.scenario}] 最常见的 Yes 事件组合: "
                         + ", ".join(f"{c} ({p:.2%})" for c, p in r.combos))
    if base:
        pr = base[0].params
        lines.append(f"\n时间轴: 回看 {pr['hist_days']} 个交易日 + 未来 {pr['future_days']} 个交易日"
                     f"（asof {pr['asof']} → {pr['deadline']}）；自助样本 {pr.get('sample_rows')} 行起于 {pr.get('sample_start')}"
                     f"；块长 {pr['block_len']}；20 日/样本期波动比 {pr.get('vol_ratio')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from . import store
    from .rules_fetch import load_rules
    from .sources.prices import default_source, load_panel

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yaml_path")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--paths", type=int, default=MODEL_DEFAULTS["n_paths"])
    ap.add_argument("--seed", type=int, default=MODEL_DEFAULTS["seed"])
    ap.add_argument("--asof")
    a = ap.parse_args(argv)
    rules = load_rules(a.yaml_path)
    with store.connect() as con:
        panel = load_panel(default_source(con, offline=a.offline), price_tickers(rules))
    t0 = time.time()
    res = run_scenarios(rules, panel, pd.Timestamp(a.asof) if a.asof else None, n_paths=a.paths, seed=a.seed)
    print(format_results(res))
    print(f"\n6 个场景耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
