# ENB Directional Research with CNN-LSTM

This project studies whether daily market features can predict the next-day
direction of Enbridge (ENB.TO). It is a research project, not a live trading
system.

## Research design

- Data: ENB.TO, CAD/USD, crude oil, XIU.TO, and XEG.TO.
- Target: one if the next-day close-to-close return is non-negative.
- Features: returns, momentum, moving averages, RSI, volume transforms,
  weekday seasonality, and cross-asset interactions.
- Validation: chronological train-validation splits with explicit embargoes.
- Models: baseline LSTM and tuned CNN-LSTM experiments.
- Evaluation: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC,
  Brier score, and log loss.
- Backtest: long-only, next-period execution, transaction costs, benchmark
  comparison, and drawdown reporting.

## Academic grounding

The project is intentionally grounded in three papers:

1. **A graph-based CNN-LSTM stock price prediction algorithm with leading
   indicators** informs the CNN-LSTM architecture, 30-day sequence candidate,
   leading-indicator ablations, and 1/3/7-day horizon comparison.
2. **Short-term stock market price trend prediction using a comprehensive deep
   learning system** informs binary trend labels, feature expansion, RFE/PCA,
   max-min scaling, and 1-10-day horizon evaluation.
3. **Hidden Technical Debt in Machine Learning Systems** informs
   reproducibility, configuration, data dependency, testing, and maintainability.

The detailed paper-to-project mapping, explicit adaptations, and unresolved
research gaps are recorded in
[Project Context References.md](Project%20Context%20References.md).

The project does **not** currently implement a graph-neural-network model or
direct futures/options features. CAD/USD, crude oil, XIU.TO, and XEG.TO are
cross-asset/sector proxies, not substitutes for the paper's direct
futures/options experiment.

## Rigorous research components

The `research/` package contains reusable, testable code for:

- `validation.py`: expanding or rolling walk-forward splits
- `targets.py`: next-period target construction and feature-target alignment
- `evaluation.py`: exact-date prediction alignment and classification metrics
- `backtest.py`: no-lookahead execution and portfolio summaries

The package deliberately separates signal generation from trade execution.
A signal on date `t` is executed in the period after `t`, preventing the
backtest from using a same-day return that was unavailable at decision time.

## Running checks

From the project directory:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

## Running the main notebook

Open `CNN-LSTM with rolling-window validation.ipynb` and run it with the
project's Python 3 environment. The default `RUN_FULL_EXPERIMENTS = False`
path downloads current Yahoo Finance data, prepares the features, and builds
the models without running the computationally expensive tuning and training
loops. Set it to `True` to run those experiments.

## Important limitations

- Yahoo Finance data may be revised or adjusted after download.
- The notebooks are research artifacts; not every saved result is reproducible
  from a clean environment.
- The current trading simulation is simplified and should not be interpreted
  as a deployable strategy.
- Positive predictive performance must be evaluated across multiple rolling
  periods, transaction-cost regimes, and market regimes.
- The current notebooks do not yet implement the full RFE/PCA experiment or
  a fresh-model-per-fold rolling pipeline described in the paper context.

## Notebook history and reproducibility

The consolidated notebook is the current entry point. Original source
notebooks remain available locally under `.archived/`, but that directory is
excluded from version control to keep the repository focused and avoid
committing large notebook outputs:

- `.archived/Final_Project_DL.ipynb`: broad model comparison and
  hyperparameter tuning
- `.archived/Final_Project_DL_RollingWindow.ipynb`: rolling-window experiment

Notebook data downloads are live rather than point-in-time snapshots, and the
default smoke path does not validate full model training or tuning. The
`research/` package provides correctness-focused primitives for a future
clean, single-command pipeline.
