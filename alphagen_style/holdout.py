from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd


@dataclass(frozen=True)
class TimeHoldout:
    """Chronological train / validation / locked-test split.

    Search and selection must use ``search`` (train + validation) only.
    ``locked`` stays unused until a final evaluation.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    locked: pd.DataFrame
    search: pd.DataFrame
    meta: Dict[str, object]


def cap_recent_rows(df: pd.DataFrame, panel_rows: Optional[int]) -> pd.DataFrame:
    """Keep the most recent ``panel_rows`` so a locked tail is not discarded."""
    if panel_rows is None:
        return df
    n = int(panel_rows)
    if n <= 0 or len(df) <= n:
        return df
    return df.iloc[-n:].copy()


def split_panel_by_time(
    df: pd.DataFrame,
    *,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    lock_months: Optional[int] = None,
) -> TimeHoldout:
    """Split a time-ordered panel.

    Default is 60/20/20 by row count. If ``lock_months`` is set and the index
    spans at least that many months, the most recent ``lock_months`` are locked
    and the remainder is split 75/25 into train/validation.
    """
    if df.empty:
        raise ValueError("Cannot split an empty panel")

    ordered = df.sort_index()
    n = len(ordered)
    if n < 10:
        raise ValueError(f"Need at least 10 rows to create a locked holdout, got {n}")

    used_lock_months = False
    if lock_months and isinstance(ordered.index, pd.DatetimeIndex):
        cutoff = ordered.index.max() - pd.DateOffset(months=int(lock_months))
        if ordered.index.min() < cutoff:
            locked = ordered.loc[ordered.index >= cutoff]
            rest = ordered.loc[ordered.index < cutoff]
            if len(locked) >= 1 and len(rest) >= 8:
                cut = max(1, int(len(rest) * 0.75))
                if cut >= len(rest):
                    cut = len(rest) - 1
                train = rest.iloc[:cut]
                val = rest.iloc[cut:]
                used_lock_months = True

    if not used_lock_months:
        i_train = max(1, int(n * float(train_frac)))
        i_val = max(i_train + 1, int(n * float(train_frac + val_frac)))
        if i_val >= n:
            i_val = n - 1
        if i_train >= i_val:
            i_train = max(1, i_val - 1)
        train = ordered.iloc[:i_train]
        val = ordered.iloc[i_train:i_val]
        locked = ordered.iloc[i_val:]

    search = pd.concat([train, val]).sort_index()
    meta = {
        "n_total": int(n),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_search": int(len(search)),
        "n_locked": int(len(locked)),
        "train_frac": float(train_frac),
        "val_frac": float(val_frac),
        "lock_months": int(lock_months) if lock_months else None,
        "used_lock_months": bool(used_lock_months),
        "train_start": str(train.index.min()) if len(train) else None,
        "train_end": str(train.index.max()) if len(train) else None,
        "val_start": str(val.index.min()) if len(val) else None,
        "val_end": str(val.index.max()) if len(val) else None,
        "locked_start": str(locked.index.min()) if len(locked) else None,
        "locked_end": str(locked.index.max()) if len(locked) else None,
    }
    return TimeHoldout(train=train, val=val, locked=locked, search=search, meta=meta)


def write_trial_log(path: Path | str, trials: Sequence[Dict[str, object]]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in trials:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return out


def trial_record(
    expr: str,
    *,
    status: str,
    reward: Optional[float] = None,
    error: Optional[str] = None,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "expr": expr,
        "status": status,
        "reward": reward,
        "error": error,
    }
    if extra:
        row.update(extra)
    return row


def summarize_trials(trials: Iterable[Dict[str, object]]) -> Dict[str, int]:
    counts = {"n_trials": 0, "n_ok": 0, "n_failed": 0}
    for row in trials:
        counts["n_trials"] += 1
        status = str(row.get("status") or "")
        if status in {"ok", "selected"}:
            counts["n_ok"] += 1
        else:
            counts["n_failed"] += 1
    return counts
