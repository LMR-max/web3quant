from __future__ import annotations

from typing import Iterator, Tuple


def walk_forward_splits(
    n_samples: int,
    min_train_size: int,
    test_size: int,
    step_size: int,
    train_window: int | None = None,
    embargo_bars: int = 0,
) -> Iterator[Tuple[slice, slice]]:
    """Yield non-overlapping or stepped walk-forward slices.

    ``embargo_bars`` drops the last N training rows so labels that look
    ``horizon`` bars ahead cannot leak into the test window.
    """
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    if test_size <= 0:
        raise ValueError("test_size must be positive")

    embargo = max(int(embargo_bars or 0), 0)
    start_train = 0
    start_test = min_train_size

    while start_test + test_size <= n_samples:
        train_end = start_test - embargo
        if train_window:
            start_train = max(train_end - train_window, 0)
        if train_end - start_train < 1:
            start_test += step_size
            continue
        train_slice = slice(start_train, train_end)
        test_slice = slice(start_test, start_test + test_size)
        yield train_slice, test_slice
        start_test += step_size
