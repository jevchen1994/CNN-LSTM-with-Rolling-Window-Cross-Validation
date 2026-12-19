from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    transaction_cost: float = 0.001
    periods_per_year: int = 252


def run_backtest(
    signals: pd.Series,
    prices: pd.Series,
    config: BacktestConfig | None = None,
) -> pd.DataFrame:
    config = config or BacktestConfig()
    if not isinstance(signals, pd.Series) or not isinstance(prices, pd.Series):
        raise TypeError("signals and prices must be pandas Series")
    if signals.index.has_duplicates or prices.index.has_duplicates:
        raise ValueError("signals and prices indices must be unique")
    if config.initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if config.transaction_cost < 0:
        raise ValueError("transaction_cost cannot be negative")

    common_index = signals.index.intersection(prices.index).sort_values()
    aligned_signals = signals.loc[common_index].astype(float)
    aligned_prices = prices.loc[common_index].astype(float)
    if aligned_signals.isna().any() or aligned_prices.isna().any():
        raise ValueError("signals and prices must not contain missing values")
    if not aligned_signals.isin([0.0, 1.0]).all():
        raise ValueError("signals must contain only 0 or 1")

    position = aligned_signals.shift(1).fillna(0.0)
    asset_return = aligned_prices.pct_change(fill_method=None).fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    strategy_return = (
        position * asset_return
        - turnover * config.transaction_cost
    )

    result = pd.DataFrame(
        {
            "signal": aligned_signals,
            "position": position,
            "asset_return": asset_return,
            "strategy_return": strategy_return,
            "turnover": turnover,
        },
        index=common_index,
    )
    result["equity"] = config.initial_capital * (
        1.0 + result["strategy_return"]
    ).cumprod()
    result["benchmark_equity"] = config.initial_capital * (
        1.0 + result["asset_return"]
    ).cumprod()
    return result


def backtest_summary(
    backtest: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> dict[str, Any]:
    config = config or BacktestConfig()
    returns = backtest["strategy_return"].astype(float)
    equity = backtest["equity"].astype(float)
    benchmark = backtest["benchmark_equity"].astype(float)

    n_periods = len(returns)
    if n_periods == 0:
        raise ValueError("backtest is empty")

    final_equity = float(equity.iloc[-1])
    benchmark_final = float(benchmark.iloc[-1])
    total_return = final_equity / config.initial_capital - 1.0
    benchmark_return = benchmark_final / config.initial_capital - 1.0
    annualization = config.periods_per_year / n_periods
    annualized_return = (1.0 + total_return) ** annualization - 1.0
    annualized_volatility = float(
        returns.std(ddof=1) * np.sqrt(config.periods_per_year)
    )
    sharpe = (
        float(returns.mean() * np.sqrt(config.periods_per_year))
        / annualized_volatility
        if annualized_volatility > 0
        else 0.0
    )

    running_max = equity.cummax()
    max_drawdown = float(((equity / running_max) - 1.0).min())

    return {
        "n_periods": n_periods,
        "total_return": float(total_return),
        "benchmark_return": float(benchmark_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": annualized_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "n_trades": int((backtest["turnover"] > 0.0).sum()),
        "final_equity": final_equity,
    }
