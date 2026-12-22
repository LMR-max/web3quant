from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_hourly_ohlcv(n: int = 960, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rets = rng.normal(0.0, 0.01, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.002, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.002, size=n))
    volume = rng.uniform(10.0, 100.0, size=n)
    df = pd.DataFrame(
        {
            "timestamp": idx,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    return df


def make_factor_panel(n: int = 960, seed: int = 7) -> pd.DataFrame:
    ohlcv = make_hourly_ohlcv(n=n, seed=seed).set_index("timestamp")
    ohlcv["ret_1"] = ohlcv["close"].pct_change()
    ohlcv["ret_fwd_log"] = np.log(ohlcv["close"]).diff().shift(-1)
    ohlcv["vol_60"] = ohlcv["ret_1"].rolling(60).std()
    return ohlcv


@pytest.fixture
def hourly_ohlcv() -> pd.DataFrame:
    return make_hourly_ohlcv()


@pytest.fixture
def factor_panel() -> pd.DataFrame:
    return make_factor_panel()
