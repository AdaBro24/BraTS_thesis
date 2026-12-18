"""Write a training history (dict of per-epoch lists) to CSV, so every run leaves a table to redraw its curves from."""

from pathlib import Path

import pandas as pd


def save_history(history: dict[str, list[float]], path: Path | str) -> None:
    """Overwrite `path` with one row per epoch (epoch column starts at 1); lists of unequal length are padded with NaN."""
    df = pd.DataFrame({k: pd.Series(v, dtype="float64") for k, v in history.items()})
    df.insert(0, "epoch", range(1, len(df) + 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
