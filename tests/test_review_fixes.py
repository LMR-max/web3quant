from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_factor_panel, make_hourly_ohlcv

ROOT = Path(__file__).resolve().parents[1]


def test_kurtosis_skipped_for_lookback_3():
    from machine_learning.config import Config
    from machine_learning.features import build_features

    df = make_hourly_ohlcv(200).set_index("timestamp")
    feats = build_features(df, Config())
    assert "ret_kurt_3" not in feats.columns
    assert "ret_kurt_6" in feats.columns
    assert feats["ret_kurt_6"].notna().sum() > 0
    cleaned = feats.replace([np.inf, -np.inf], np.nan).dropna()
    assert len(cleaned) > 0


def test_walk_forward_no_overlap_and_embargo():
    from machine_learning.splits import walk_forward_splits

    splits = list(
        walk_forward_splits(
            n_samples=200,
            min_train_size=50,
            test_size=20,
            step_size=20,
            embargo_bars=3,
        )
    )
    assert splits
    seen = set()
    for train, test in splits:
        assert train.stop == test.start - 3
        test_idx = set(range(test.start, test.stop))
        assert seen.isdisjoint(test_idx)
        seen |= test_idx


def test_sequence_windows_include_current_bar():
    from machine_learning.train import _make_sequences, _make_test_sequences

    x = np.arange(20, dtype=float).reshape(20, 1)
    y = np.arange(20, dtype=float)
    x_seq, y_seq = _make_sequences(x, y, seq_len=5)
    # Last value of the first window should equal the label index.
    assert x_seq[0, -1, 0] == y_seq[0]
    x_test_seq, y_test_seq = _make_test_sequences(x[:10], x[10:], y[10:], seq_len=5)
    assert x_test_seq[0, -1, 0] == y_test_seq[0]


def test_timestamp_units():
    from machine_learning.data_loader import _to_datetime

    seconds = pd.Series([1_704_067_200, 1_704_070_800])
    millis = seconds * 1000
    nanos = millis * 1_000_000
    for s in (seconds, millis, nanos):
        dt = _to_datetime(s)
        assert dt.dt.year.iloc[0] == 2024


def test_rolling_spearman_and_rmse():
    from machine_learning.metrics import rmse, rolling_spearman

    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=150))
    y = x * 0.5 + rng.normal(scale=0.1, size=150)
    ic = rolling_spearman(x, y, 30)
    assert ic.notna().sum() > 50
    assert float(ic.dropna().mean()) > 0.5
    assert rmse([1.0, 2.0], [1.0, 2.0]) == 0.0


def test_backtest_not_constant_minus_cost():
    from quant_backtest.simple_backtest import run_backtest

    idx = pd.date_range("2024-01-01", periods=400, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    score = pd.Series(rng.normal(size=400), index=idx)
    ret = pd.Series(rng.normal(scale=0.01, size=400), index=idx)
    bt = run_backtest(score, ret, n_quantiles=5, cost_bp=5.0)
    equity = bt["equity"]
    rets = equity.pct_change().dropna()
    assert rets.nunique() > 5
    assert np.isfinite(bt["ls_tstat"])
    assert abs(bt["ls_tstat"]) < 1e6
    assert np.isfinite(bt["sharpe"])
    # Costs are charged on turnover, so a constant position is cheaper than paying every bar.
    const_score = pd.Series(np.linspace(-1, 1, 400), index=idx)
    bt2 = run_backtest(const_score, ret, cost_bp=5.0)
    assert bt2["equity"].iloc[-1] != pytest.approx((0.999) ** 400, rel=1e-3)


def test_backtest_groups_are_causal():
    from quant_backtest.simple_backtest import _causal_time_series_groups

    idx = pd.date_range("2024-01-01", periods=120, freq="h", tz="UTC")
    score = pd.Series(np.linspace(0, 1, 120), index=idx)
    g_full = _causal_time_series_groups(score, 5)
    g_half = _causal_time_series_groups(score.iloc[:80], 5)
    overlap = g_full.iloc[:80]
    both = overlap.notna() & g_half.notna()
    assert (overlap[both] == g_half[both]).all()


def test_winsorize_and_zscore_are_causal():
    from alphagen_style.dsl import winsorize
    from alphagen_style.evaluation import _zscore_series

    idx = pd.RangeIndex(200)
    s = pd.Series(np.linspace(0, 1, 200), index=idx)
    s.iloc[-1] = 100.0
    df = pd.DataFrame({"x": s})
    w_full = winsorize(df, s, 0.05)
    w_head = winsorize(df.iloc[:150], s.iloc[:150], 0.05)
    assert np.allclose(w_full.iloc[:150].fillna(0), w_head.fillna(0), equal_nan=True)

    z_full = _zscore_series(s)
    z_head = _zscore_series(s.iloc[:150])
    assert np.allclose(z_full.iloc[40:150], z_head.iloc[40:150], equal_nan=True)


def test_holdout_split_and_abs_ic_default():
    from alphagen_style.evaluation import RewardConfig, compute_reward
    from alphagen_style.holdout import split_panel_by_time

    panel = make_factor_panel(200)
    split = split_panel_by_time(panel)
    assert split.meta["n_train"] + split.meta["n_val"] + split.meta["n_locked"] == 200
    assert split.search.index.max() < split.locked.index.min()
    assert RewardConfig().use_abs_ic is False
    reward = compute_reward(
        {"summary": {"ret_fwd_log": {"ic": -0.2, "ic_ir": 0.0, "n": 100}}, "targets": ["ret_fwd_log"]},
        cfg=RewardConfig(min_n=0, w_missing=0, w_low_n=0, w_fold_instability=0, w_regime_instability=0),
    )
    assert reward["components"]["ic"] == pytest.approx(-0.2)
    assert reward["reward"] < 0


def test_llm_diversity_skips_missing_columns(tmp_path):
    from alphagen_style.scripts.llm_propose_and_score import _select_diverse

    panel = make_factor_panel(120)
    ranked = [("close", 1.0), ("funding_rate", -10.0)]
    details = {
        "close": {"expr_info": {"warmup_bars": 0, "columns": ["close"]}, "reward_components": {}},
        "funding_rate": {
            "expr_info": {"warmup_bars": 0, "columns": ["funding_rate"]},
            "reward_components": {"error": "missing"},
        },
    }
    selected = _select_diverse(
        panel,
        ranked,
        details=details,
        topk=2,
        corr_thr=0.99,
        corr_method="pearson",
        min_overlap=10,
        candidate_multiplier=2,
        family_mode="set",
        max_per_family=0,
        structure_dedupe=False,
        drop_error=False,
    )
    exprs = [row[0] for row in selected]
    assert "close" in exprs
    assert "funding_rate" not in exprs


def test_genetic_mutation_keeps_window_literals():
    from alphagen_style.dsl import analyze_expr
    from alphagen_style.scripts.evolve_expr import GeneticOptimizer
    from alphagen_style.masking import Call, Col, Scalar

    opt = GeneticOptimizer(columns=["close", "volume"], ops=["ts_corr", "ts_std", "ts_mean"])
    node = Call("ts_corr", [Call("ts_std", [Col("close"), Scalar(5.0)]), Col("volume"), Scalar(20.0)])
    for _ in range(40):
        node = opt.mutate(node)
        expr = node.to_expr()
        if opt.is_valid(node):
            analyze_expr(expr)


def test_path_containment_rejects_prefix_sibling(tmp_path):
    from web_app import _path_is_within, _web_run_settings

    root = tmp_path / "data_manager_storage"
    sibling = tmp_path / "data_manager_storage_xxx"
    root.mkdir()
    sibling.mkdir()
    target = sibling / "secret.txt"
    target.write_text("x")
    assert str(target.resolve()).startswith(str(root.resolve()))
    assert not _path_is_within(target, root)
    host, port, debug = _web_run_settings()
    assert host == "127.0.0.1"
    assert debug is False
    assert port == 5000


def test_ml_import_without_torch():
    code = r"""
import builtins
real = builtins.__import__
def fake(name, *a, **k):
    if name == "torch" or name.startswith("torch."):
        raise ImportError("blocked")
    return real(name, *a, **k)
builtins.__import__ = fake
import machine_learning.train as t
print("ok", t.torch)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout


def test_github_workflow_permissions_and_query_env():
    text = (ROOT / ".github/workflows/run-agents.yml").read_text(encoding="utf-8")
    assert "contents: read" in text
    assert "contents: write" not in text
    assert "QUERY: ${{ github.event_name == 'workflow_dispatch' && inputs.query || '' }}" in text
    assert 'QUERY="${{ github.event_name' not in text


def test_factor_research_pca_fits_on_train_only():
    from factor_research.factor_research import FactorResearch

    rng = np.random.default_rng(0)
    idx = pd.RangeIndex(100)
    factors = {
        "a": pd.Series(rng.normal(size=100), index=idx),
        "b": pd.Series(rng.normal(size=100), index=idx),
    }
    fr = FactorResearch()
    c1 = fr.create_factor_composite(factors, method="pca", train_frac=0.6)
    factors2 = {k: v.copy() for k, v in factors.items()}
    factors2["a"].iloc[-1] = 50.0
    c2 = fr.create_factor_composite(factors2, method="pca", train_frac=0.6)
    # Changing a locked/tail point must not rewrite the training-segment composite via refit of the whole sample.
    assert np.allclose(c1.iloc[:60], c2.iloc[:60])
