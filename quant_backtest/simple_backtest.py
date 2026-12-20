from __future__ import annotations

import numpy as np
import pandas as pd


def _infer_periods_per_year(index: pd.Index) -> float:
    if isinstance(index, pd.DatetimeIndex) and len(index) >= 3:
        deltas = index.to_series().diff().dropna().dt.total_seconds()
        median = float(deltas.median()) if not deltas.empty else float("nan")
        if np.isfinite(median) and median > 0:
            return float((365.25 * 24.0 * 3600.0) / median)
    # Fallback assumes hourly bars, matching the original default.
    return 365.25 * 24.0


def _causal_time_series_groups(score: pd.Series, n_quantiles: int) -> pd.Series:
    """Assign quantile groups using only information available up to each bar."""
    min_periods = max(30, int(n_quantiles) * 10)
    pct = score.expanding(min_periods=min_periods).rank(pct=True)
    raw = np.floor(pct.to_numpy(dtype=float) * n_quantiles)
    raw = np.clip(raw, 0, n_quantiles - 1)
    groups = pd.Series(raw, index=score.index, name="group")
    groups = groups.where(pct.notna())
    return groups


def _cross_section_groups(score: pd.Series, n_quantiles: int) -> pd.Series:
    """Per-timestamp quantile groups. Uses only the current cross-section."""

    def _qcut(s: pd.Series) -> pd.Series:
        valid = s.dropna()
        if valid.nunique() < 2 or len(valid) < n_quantiles:
            return pd.Series(np.nan, index=s.index)
        try:
            g = pd.qcut(valid, q=n_quantiles, labels=False, duplicates="drop")
        except ValueError:
            return pd.Series(np.nan, index=s.index)
        out = pd.Series(np.nan, index=s.index)
        out.loc[g.index] = g.astype(float)
        return out

    if isinstance(score.index, pd.MultiIndex):
        level = 0
        return score.groupby(level=level, group_keys=False).apply(_qcut)
    return score.groupby(level=0, group_keys=False).apply(_qcut)


def run_backtest(
    pred_scores: pd.Series,
    future_returns: pd.Series,
    n_quantiles: int = 5,
    cost_bp: float = 5.0,
    periods_per_year: float | None = None,
) -> dict:
    data = pd.concat([pred_scores, future_returns], axis=1).dropna()
    data.columns = ["score", "ret"]
    if data.empty:
        empty = pd.Series(dtype=float)
        return {
            "long_ret": float("nan"),
            "short_ret": float("nan"),
            "ls_ret": float("nan"),
            "ann_return": float("nan"),
            "ann_vol": float("nan"),
            "sharpe": float("nan"),
            "equity": empty,
            "group_stats": {},
            "ls_tstat": float("nan"),
            "ls_win_rate": float("nan"),
            "n": 0,
        }

    is_panel = bool(data.index.has_duplicates) or isinstance(data.index, pd.MultiIndex)
    if is_panel:
        data["group"] = _cross_section_groups(data["score"], n_quantiles)
    else:
        data["group"] = _causal_time_series_groups(data["score"], n_quantiles)

    valid = data.dropna(subset=["group"]).copy()
    if valid.empty:
        equity = pd.Series(1.0, index=data.index, name="equity")
        return {
            "long_ret": float("nan"),
            "short_ret": float("nan"),
            "ls_ret": 0.0,
            "ann_return": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "equity": equity,
            "group_stats": {},
            "ls_tstat": 0.0,
            "ls_win_rate": 0.0,
            "n": 0,
        }

    gmax = valid["group"].max()
    gmin = valid["group"].min()
    long_mask = valid["group"] == gmax
    short_mask = valid["group"] == gmin

    long_ret = float(valid.loc[long_mask, "ret"].mean()) if long_mask.any() else float("nan")
    short_ret = float(valid.loc[short_mask, "ret"].mean()) if short_mask.any() else float("nan")

    pos = pd.Series(0.0, index=data.index)
    pos.loc[valid.index[long_mask.to_numpy()]] = 1.0
    pos.loc[valid.index[short_mask.to_numpy()]] = -1.0

    if is_panel:
        # One long-short return per timestamp: mean(long) - mean(short).
        ts_level = 0
        long_ts = valid.loc[long_mask, "ret"].groupby(level=ts_level).mean()
        short_ts = valid.loc[short_mask, "ret"].groupby(level=ts_level).mean()
        gross = (long_ts - short_ts).reindex(valid.index.get_level_values(ts_level).unique()).fillna(0.0)
        # Position proxy for turnover: +1 / -1 / 0 at each timestamp if any name is held.
        pos_ts = pd.Series(0.0, index=gross.index)
        pos_ts.loc[long_ts.index] = pos_ts.loc[long_ts.index] + 1.0
        pos_ts.loc[short_ts.index] = pos_ts.loc[short_ts.index] - 1.0
        turnover = pos_ts.diff().abs().fillna(pos_ts.abs())
        cost = turnover * (float(cost_bp) / 10000.0)
        ls_series = gross - cost
        equity = (1.0 + ls_series).cumprod()
        equity.name = "equity"
    else:
        gross = pos * data["ret"]
        turnover = pos.diff().abs().fillna(pos.abs())
        # cost_bp is a one-way cost; turnover of 1 is a one-sided change, 2 is a flip.
        cost = turnover * (float(cost_bp) / 10000.0)
        ls_series = (gross - cost).fillna(0.0)
        equity = (1.0 + ls_series).cumprod()
        equity.name = "equity"

    # per-quantile stability stats
    stats_src = valid.copy()
    stats_src["ts"] = stats_src.index.get_level_values(0) if isinstance(stats_src.index, pd.MultiIndex) else stats_src.index
    group_ret = stats_src.groupby(["ts", "group"])["ret"].mean().unstack("group")
    group_stats = {}
    for g in group_ret.columns:
        s = group_ret[g].dropna()
        if s.empty:
            continue
        mean = float(s.mean())
        std = float(s.std())
        n = len(s)
        tstat = mean / (std / np.sqrt(n)) if std > 0 else 0.0
        group_stats[int(g)] = {
            "mean": mean,
            "std": std,
            "tstat": tstat,
            "win_rate": float((s > 0).mean()),
            "n": int(n),
        }

    ls_std = float(ls_series.std())
    n_obs = int(ls_series.notna().sum())
    ls_tstat = float(ls_series.mean() / (ls_std / np.sqrt(n_obs))) if ls_std > 0 and n_obs > 1 else 0.0
    ls_win_rate = float((ls_series > 0).mean()) if n_obs else 0.0
    ls_ret = float(ls_series.mean()) if n_obs else 0.0

    ann_factor = float(periods_per_year) if periods_per_year else _infer_periods_per_year(ls_series.index)
    ann_return = float((1.0 + ls_ret) ** ann_factor - 1.0) if np.isfinite(ls_ret) else float("nan")
    ann_vol = float(np.sqrt(ann_factor) * ls_std) if ls_std == ls_std else float("nan")
    sharpe = float((ls_series.mean() / ls_std) * np.sqrt(ann_factor)) if ls_std > 0 else 0.0

    return {
        "long_ret": long_ret,
        "short_ret": short_ret,
        "ls_ret": ls_ret,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "equity": equity,
        "group_stats": group_stats,
        "ls_tstat": ls_tstat,
        "ls_win_rate": ls_win_rate,
        "n": n_obs,
        "periods_per_year": ann_factor,
    }
