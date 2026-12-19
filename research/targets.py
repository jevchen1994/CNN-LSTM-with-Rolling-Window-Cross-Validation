import numpy as np
import pandas as pd


def binary_next_day_target(
    prices: pd.Series,
    threshold: float = 0.0,
) -> pd.Series:
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices must have a DatetimeIndex")
    if prices.index.has_duplicates:
        raise ValueError("prices index contains duplicates")

    future_returns = prices.pct_change(fill_method=None).shift(-1)
    target = pd.Series(np.nan, index=prices.index, dtype=float)
    valid_returns = future_returns.notna()
    target.loc[valid_returns] = (
        future_returns.loc[valid_returns] >= threshold
    ).astype(int)
    target.name = "target"
    return target


def align_features_and_target(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    if features.index.has_duplicates or target.index.has_duplicates:
        raise ValueError("features and target indices must be unique")

    common_index = features.index.intersection(target.index)
    aligned_features = features.loc[common_index].dropna()
    aligned_target = target.loc[aligned_features.index].dropna()
    aligned_features = aligned_features.loc[aligned_target.index]

    if aligned_features.empty:
        raise ValueError("No aligned, non-null observations remain")

    return aligned_features, aligned_target.astype(int)
