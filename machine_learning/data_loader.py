from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _infer_epoch_unit(series: pd.Series) -> str:
    """Infer epoch unit from magnitude, matching spot_loader seconds-vs-ms logic.

    Also accepts microseconds and nanoseconds so those values are not parsed as
    milliseconds (which produced 1970 dates or OutOfBoundsDatetime).
    """
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return "ms"
    median = float(numeric.abs().median())
    if not np.isfinite(median) or median <= 0:
        return "ms"
    # spot_loader treats values below 1e12 as seconds.
    if median < 1_000_000_000_000:
        return "s"
    if median < 1_000_000_000_000_000:
        return "ms"
    if median < 1_000_000_000_000_000_000:
        return "us"
    return "ns"


def _to_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_integer_dtype(series) or pd.api.types.is_float_dtype(series):
        unit = _infer_epoch_unit(series)
        return pd.to_datetime(series, unit=unit, utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")


def load_parquet(path: Path, time_col: str = "timestamp") -> pd.DataFrame:
    df = pd.read_parquet(path)
    if time_col in df.columns:
        df[time_col] = _to_datetime(df[time_col])
        df = df.sort_values(time_col)
        df = df.set_index(time_col)
    else:
        df = df.sort_index()
    return df
