"""Reusable data, feature, and preprocessing helpers for the project."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats.mstats import winsorize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler, StandardScaler

class _UnavailableDependency:
    def __init__(self, package, feature, error):
        self.package = package
        self.feature = feature
        self.error = error

    def _raise(self):
        raise ImportError(
            f"{self.package} is required for {self.feature}. Install "
            f"{self.package} before using this feature."
        ) from self.error

    def __getattr__(self, name):
        self._raise()

    def __call__(self, *args, **kwargs):
        self._raise()


try:
    import pandas_ta as ta
except ImportError as exc:
    try:
        import pandas_ta_classic as ta
    except ImportError:
        ta = _UnavailableDependency(
            "pandas-ta",
            "technical indicators",
            exc,
        )

try:
    import yfinance as yf
except ImportError as exc:
    yf = _UnavailableDependency(
        "yfinance",
        "market-data downloads",
        exc,
    )


class DataHandler:
    def __init__(
        self,
        tickers: Sequence[str],
        start_date: str,
        end_date: str,
    ):
        if not tickers:
            raise ValueError("tickers must not be empty")
        self.tickers = list(tickers)
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        if self.start_date >= self.end_date:
            raise ValueError("start_date must be earlier than end_date")
        self.data: pd.DataFrame | None = None

    def download_data(self) -> pd.DataFrame:
        """Download Yahoo Finance data and align it to a business-day index."""
        raw = yf.download(
            self.tickers,
            start=self.start_date,
            end=self.end_date,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )
        if raw.empty:
            raise ValueError("Yahoo Finance returned no data")

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [
                "_".join(str(part) for part in col[::-1])
                for col in raw.columns
            ]
        else:
            raise ValueError(
                "Expected Yahoo Finance to return MultiIndex columns for "
                "multiple tickers"
            )

        raw = raw.sort_index()
        if not isinstance(raw.index, pd.DatetimeIndex):
            raise ValueError("Yahoo Finance returned a non-datetime index")
        if raw.index.has_duplicates:
            raise ValueError("Yahoo Finance returned duplicate dates")

        business_dates = pd.date_range(
            start=self.start_date,
            end=self.end_date,
            freq="B",
        )
        self.data = raw.reindex(business_dates).ffill()
        if self.data.isna().all(axis=1).any():
            raise ValueError(
                "Data contains business dates with no source observation "
                "before or after them"
            )
        return self.data

    def _require_data(self) -> pd.DataFrame:
        if self.data is None:
            raise RuntimeError(
                "download_data() must be called before feature generation"
            )
        return self.data

    def generate_features(
        self,
        momentum_lag: int = 5,
        threshold: float = 0.0025,
    ) -> pd.DataFrame:
        """Generate ENB technical features and cross-asset returns."""
        if momentum_lag <= 0:
            raise ValueError("momentum_lag must be positive")
        if not isinstance(threshold, (int, float)):
            raise TypeError("threshold must be numeric")

        data = self._require_data()
        required = {
            "ENB.TO_Open",
            "ENB.TO_Close",
            "ENB.TO_High",
            "ENB.TO_Low",
            "ENB.TO_Adj Close",
            "CADUSD=X_Adj Close",
            "CL=F_Adj Close",
            "XIU.TO_Adj Close",
            "XEG.TO_Adj Close",
        }
        missing = sorted(required.difference(data.columns))
        if missing:
            raise KeyError(f"Missing required columns: {missing}")

        data["ENB_Open_Close"] = data["ENB.TO_Open"] - data["ENB.TO_Close"]
        data["ENB_High_Low"] = data["ENB.TO_High"] - data["ENB.TO_Low"]

        data["ENB_Return"] = data["ENB.TO_Adj Close"].pct_change(
            fill_method=None
        )
        data["ENB_Return_Sign"] = np.sign(data["ENB_Return"])
        data[f"ENB_Lagged_Return_{momentum_lag}"] = data[
            "ENB_Return"
        ].shift(momentum_lag)
        data[f"ENB_Price_Change_{momentum_lag}"] = data[
            "ENB.TO_Adj Close"
        ].pct_change(periods=momentum_lag, fill_method=None)

        for name, column in {
            "CADUSD_Return": "CADUSD=X_Adj Close",
            "Crude_Return": "CL=F_Adj Close",
            "XIU_Return": "XIU.TO_Adj Close",
            "XEG_Return": "XEG.TO_Adj Close",
        }.items():
            data[name] = data[column].pct_change(fill_method=None)

        close = data["ENB.TO_Adj Close"]
        for length in (5, 20, 50):
            data[f"ENB_SMA{length}"] = ta.sma(close, length=length)
            data[f"ENB_EMA{length}"] = ta.ema(close, length=length)
            data[f"ENB_RSI{length}"] = ta.rsi(close, length=length)

        data["Crude_SMA10"] = ta.sma(
            data["CL=F_Adj Close"], length=20
        )
        data["Crude_SMA50"] = ta.sma(
            data["CL=F_Adj Close"], length=50
        )
        data["XEG_SMA10"] = ta.sma(
            data["XEG.TO_Adj Close"], length=20
        )
        data["XEG_SMA50"] = ta.sma(
            data["XEG.TO_Adj Close"], length=50
        )
        return data

    def create_target_variable(self, threshold: float = 0.0025) -> pd.DataFrame:
        """Create a next-business-day direction target."""
        data = self._require_data()
        if "ENB_Return" not in data:
            raise RuntimeError(
                "generate_features() must be called before create_target_variable()"
            )

        future_return = data["ENB_Return"].shift(-1)
        target = pd.Series(np.nan, index=data.index, dtype=float)
        valid = future_return.notna()
        target.loc[valid] = (future_return.loc[valid] >= threshold).astype(int)
        data["ENB_Target"] = target
        return data

    def add_days_column(self) -> pd.DataFrame:
        data = self._require_data()
        data["days"] = data.index.weekday + 1
        return data


class DayTransformer(BaseEstimator, TransformerMixin):
    """Convert weekday numbers into cyclic sine/cosine features."""

    def __init__(self):
        self.daysnum = np.array([1, 2, 3, 4, 5, 6, 7])

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if "days" not in X:
            raise KeyError("X must contain a 'days' column")
        Xt = X.copy()
        num = Xt["days"]
        period = float(np.max(self.daysnum))
        Xt["dsin"] = np.sin(2 * np.pi * num / period)
        Xt["dcos"] = np.cos(2 * np.pi * num / period)
        return Xt


class ClassWeightCalculator:
    def __init__(self, y):
        self.y = np.asarray(y)
        if self.y.ndim != 1:
            raise ValueError("y must be one-dimensional")
        if len(self.y) == 0:
            raise ValueError("y must not be empty")
        if not np.isin(self.y, [0, 1]).all():
            raise ValueError("y must contain only binary labels")

    def calculate_class_weights(self):
        counts = np.bincount(self.y.astype(int), minlength=2)
        if np.any(counts == 0):
            raise ValueError("Both binary classes must be present")
        total = len(self.y)
        return {
            0: (1.0 / counts[0]) * total / 2.0,
            1: (1.0 / counts[1]) * total / 2.0,
        }


def apply_winsorization(
    df: pd.DataFrame,
    columns: Sequence[str],
    limits=(0.05, 0.05),
) -> pd.DataFrame:
    """Winsorize selected columns without mutating the input."""
    result = df.copy()
    missing = sorted(set(columns).difference(result.columns))
    if missing:
        raise KeyError(f"Missing columns for winsorization: {missing}")
    for column in columns:
        result[column] = winsorize(result[column], limits=limits)
    return result


class DataProcessor:
    def __init__(self):
        self.standard_scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler()
        self.scalers = {}

    def fit(
        self,
        X_train,
        standard_cols=None,
        minmax_cols=None,
    ):
        standard_cols = standard_cols or []
        minmax_cols = minmax_cols or []
        self._validate_columns(X_train, standard_cols + minmax_cols)

        if standard_cols:
            self.scalers["standard"] = self.standard_scaler.fit(
                X_train[standard_cols]
            )
        if minmax_cols:
            self.scalers["minmax"] = self.minmax_scaler.fit(
                X_train[minmax_cols]
            )
        return self

    def transform(
        self,
        X,
        standard_cols=None,
        minmax_cols=None,
        no_scaling_cols=None,
    ):
        standard_cols = standard_cols or []
        minmax_cols = minmax_cols or []
        no_scaling_cols = no_scaling_cols or []
        all_columns = standard_cols + minmax_cols + no_scaling_cols
        self._validate_columns(X, all_columns)

        transformed = []
        if standard_cols:
            if "standard" not in self.scalers:
                raise RuntimeError("fit() must be called before transform()")
            transformed.append(
                self.scalers["standard"].transform(X[standard_cols])
            )
        if minmax_cols:
            if "minmax" not in self.scalers:
                raise RuntimeError("fit() must be called before transform()")
            transformed.append(
                self.scalers["minmax"].transform(X[minmax_cols])
            )
        if no_scaling_cols:
            transformed.append(X[no_scaling_cols].to_numpy())

        if not transformed:
            raise ValueError("At least one column group must be specified")
        return np.hstack(transformed)

    def fit_transform(
        self,
        X_train,
        standard_cols=None,
        minmax_cols=None,
        no_scaling_cols=None,
    ):
        self.fit(X_train, standard_cols, minmax_cols)
        return self.transform(
            X_train,
            standard_cols,
            minmax_cols,
            no_scaling_cols,
        )

    @staticmethod
    def _validate_columns(X, columns):
        missing = sorted(set(columns).difference(X.columns))
        if missing:
            raise KeyError(f"Missing columns: {missing}")
