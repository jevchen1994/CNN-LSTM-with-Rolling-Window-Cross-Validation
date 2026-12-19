"""Shared imports and configuration for the project notebooks."""

import datetime as dt
import datetime
import itertools
import os
import shutil
import time

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

pd.set_option("display.float_format", "{:,.2f}".format)

try:
    plt.style.use("seaborn-v0_8")
except OSError:
    plt.style.use("ggplot")


def _missing_dependency(package, feature):
    return ImportError(
        f"{package} is required for {feature}. Install the project dependencies "
        "before running the notebook."
    )


class _UnavailableDependency:
    def __init__(self, package, feature, error):
        self.package = package
        self.feature = feature
        self.error = error

    def _raise(self):
        raise _missing_dependency(self.package, self.feature) from self.error

    def __getattr__(self, name):
        self._raise()

    def __call__(self, *args, **kwargs):
        self._raise()


DEPENDENCY_ERRORS = {}


def _optional_import(package, feature, import_statement):
    try:
        return import_statement()
    except ImportError as exc:
        DEPENDENCY_ERRORS[package] = exc
        return _UnavailableDependency(package, feature, exc)


def dependency_status():
    """Return installed/missing status for optional project dependencies."""
    packages = ("optuna", "tensorflow", "pandas-ta", "yfinance", "boruta",
                "keras-tuner")
    return {
        package: package not in DEPENDENCY_ERRORS
        for package in packages
    }


def require_dependency(package):
    """Raise a clear error if an optional project dependency is unavailable."""
    if package in DEPENDENCY_ERRORS:
        raise _missing_dependency(package, "the requested project feature") from (
            DEPENDENCY_ERRORS[package]
        )


optuna = _optional_import(
    "optuna",
    "rolling-window tuning",
    lambda: __import__("optuna"),
)

tf = _optional_import(
    "tensorflow",
    "deep-learning models",
    lambda: __import__("tensorflow"),
)

def _import_pandas_ta():
    try:
        return __import__("pandas_ta")
    except ImportError:
        return __import__("pandas_ta_classic")


ta = _optional_import(
    "pandas-ta",
    "technical indicators",
    _import_pandas_ta,
)

yf = _optional_import(
    "yfinance",
    "market-data downloads",
    lambda: __import__("yfinance"),
)

BorutaPy = _optional_import(
    "boruta",
    "Boruta feature selection",
    lambda: __import__("boruta").BorutaPy,
)

kt = _optional_import(
    "keras-tuner",
    "Keras hyperparameter tuning",
    lambda: __import__("keras_tuner"),
)

if isinstance(kt, _UnavailableDependency):
    BayesianOptimization = kt
    Hyperband = kt
    HyperParameters = kt
    RandomSearch = kt
else:
    BayesianOptimization = kt.BayesianOptimization
    Hyperband = kt.Hyperband
    HyperParameters = kt.HyperParameters
    RandomSearch = kt.RandomSearch
from pandas.tseries.offsets import BDay
from pprint import pprint
from scipy.stats.mstats import winsorize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
if isinstance(tf, _UnavailableDependency):
    K = tf
    EarlyStopping = tf
    ModelCheckpoint = tf
    TensorBoard = tf
    BatchNormalization = tf
    Conv1D = tf
    Conv2D = tf
    Dense = tf
    Dropout = tf
    Flatten = tf
    GlobalMaxPooling1D = tf
    Input = tf
    LSTM = tf
    MaxPooling1D = tf
    MaxPooling2D = tf
    BinaryCrossentropy = tf
    AUC = tf
    BinaryAccuracy = tf
    Precision = tf
    Recall = tf
    Sequential = tf
    load_model = tf
    Adam = tf
    TimeseriesGenerator = tf
    l2 = tf
else:
    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        TensorBoard,
    )
    from tensorflow.keras.layers import (
        BatchNormalization,
        Conv1D,
        Conv2D,
        Dense,
        Dropout,
        Flatten,
        GlobalMaxPooling1D,
        Input,
        LSTM,
        MaxPooling1D,
        MaxPooling2D,
    )
    from tensorflow.keras.losses import BinaryCrossentropy
    from tensorflow.keras.metrics import AUC, BinaryAccuracy, Precision, Recall
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.preprocessing.sequence import TimeseriesGenerator
    from tensorflow.keras.regularizers import l2


__all__ = [
    "AUC",
    "Adam",
    "BDay",
    "BaseEstimator",
    "BatchNormalization",
    "BayesianOptimization",
    "BinaryAccuracy",
    "BinaryCrossentropy",
    "BorutaPy",
    "ConfusionMatrixDisplay",
    "Conv1D",
    "Conv2D",
    "Dense",
    "Dropout",
    "EarlyStopping",
    "Flatten",
    "GlobalMaxPooling1D",
    "HyperParameters",
    "Hyperband",
    "Input",
    "K",
    "LSTM",
    "MaxPooling1D",
    "MaxPooling2D",
    "MinMaxScaler",
    "ModelCheckpoint",
    "Precision",
    "RandomForestClassifier",
    "RandomSearch",
    "Recall",
    "RocCurveDisplay",
    "Sequential",
    "StandardScaler",
    "TensorBoard",
    "TimeseriesGenerator",
    "TransformerMixin",
    "accuracy_score",
    "auc",
    "classification_report",
    "confusion_matrix",
    "dependency_status",
    "datetime",
    "dt",
    "f1_score",
    "itertools",
    "kt",
    "l2",
    "load_model",
    "mtick",
    "np",
    "optuna",
    "os",
    "pd",
    "plt",
    "precision_score",
    "pprint",
    "recall_score",
    "require_dependency",
    "roc_curve",
    "shutil",
    "sns",
    "ta",
    "tf",
    "time",
    "winsorize",
    "yf",
]
