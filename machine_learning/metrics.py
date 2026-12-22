from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y_true, y_pred) -> float:
    """Root mean squared error that works across scikit-learn versions."""
    from sklearn.metrics import mean_squared_error

    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def rolling_spearman(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    """Rolling Spearman correlation.

    pandas 3 removed the ``method`` argument from ``Rolling.corr``, so this
    ranks each window and then computes Pearson correlation.
    """
    left = pd.to_numeric(x, errors="coerce")
    right = pd.to_numeric(y, errors="coerce")
    aligned = pd.concat([left.rename("x"), right.rename("y")], axis=1)
    n = len(aligned)
    out = np.full(n, np.nan, dtype=float)
    xv = aligned["x"].to_numpy()
    yv = aligned["y"].to_numpy()
    min_obs = max(5, window // 5)

    for i in range(window - 1, n):
        a = xv[i - window + 1 : i + 1]
        b = yv[i - window + 1 : i + 1]
        mask = np.isfinite(a) & np.isfinite(b)
        if int(mask.sum()) < min_obs:
            continue
        sa = pd.Series(a[mask])
        sb = pd.Series(b[mask])
        if sa.nunique(dropna=True) < 2 or sb.nunique(dropna=True) < 2:
            continue
        corr = sa.corr(sb, method="spearman")
        if corr == corr:
            out[i] = float(corr)

    return pd.Series(out, index=aligned.index, name="ic")
