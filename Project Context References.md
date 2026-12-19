# Project Context References

This file records the persistent, paper-grounded context for the project.
When making project decisions, prefer the project evidence and cite the paper
title plus the relevant section or page.

## Research objective

The project studies whether daily market features can predict the next-day
direction of Enbridge (ENB.TO). The work is a quant-research experiment, not a
claim that a live trading system is ready for deployment.

The project should be evaluated as a sequence of hypotheses:

1. Does a CNN-LSTM architecture add predictive information beyond a baseline
   LSTM?
2. Do leading indicators improve a historical-price-only baseline?
3. Does feature engineering and feature selection improve generalization?
4. Does the apparent predictive edge survive chronological validation,
   transaction costs, and a benchmark?
5. Is the research pipeline reproducible and maintainable enough to support
   additional experiments?

## 1. Graph-based CNN-LSTM stock price prediction with leading indicators

- Source: *A graph-based CNN-LSTM stock price prediction algorithm*
- Main sections: Abstract; Sections 4-5; Section 6; Conclusion.
- Relevant pages: 1751-1767.

### What this paper contributes

The paper proposes SACLSTM, which combines:

- CNN feature extraction
- LSTM temporal modeling
- A 30-day input window
- A two-dimensional matrix representation
- Historical prices plus leading indicators

Its leading-indicator experiment uses futures and options. It compares
historical-price-only, futures-only, options-only, and combined inputs. It also
compares 1-day, 3-day, and 7-day prediction horizons.

### How it informs this project

- Preserve the CNN-LSTM comparison as a central architecture experiment.
- Use a 5-day sequence as a deliberately small baseline, then test 10-day and
  30-day windows to determine whether longer history improves validation.
- Compare a historical-price/technical-feature baseline against a
  leading-indicator model. In this project, CAD/USD, crude oil, XIU.TO, and
  XEG.TO are cross-asset/sector proxies, not direct futures or options.
- Evaluate the model across several horizons rather than assuming that a
  next-day result generalizes to 3-day or 7-day targets.
- Report validation and test metrics separately. Do not use validation selection
  to claim test-set generalization.

### Important differences

- The current project uses Conv1D over a feature sequence, while the paper
  constructs a two-dimensional sequence array and uses Conv2D-style image
  processing.
- The current project does not contain a graph-based model. Do not call it
  graph-based unless a graph construction and graph-neural-network component
  is actually implemented.
- The current project does not have direct options or futures features.
  Therefore, the cross-asset inputs should be described as proxies or leading
  indicators, not as the paper's futures/options experiment.
- The paper reports accuracy, while this project should additionally report
  balanced accuracy, precision, recall, F1, ROC-AUC, Brier score, and log loss.

### Next paper-grounded experiment

Create a controlled ablation:

1. Historical ENB technical features only.
2. Historical features plus CAD/USD and sector proxies.
3. Historical features plus crude oil and sector proxies.
4. Combined feature set.

For each input set, compare 5-day, 10-day, and 30-day windows and 1-day,
3-day, and 7-day targets. Keep the same chronological folds and test period.

## 2. Hidden Technical Debt in Machine Learning Systems

- Source: *Hidden Technical Debt in Machine Learning Systems*
- Main sections: 2. Complex Models Erode Boundaries; 3. Data Dependencies;
  4. Feedback Loops; 5. ML-System Anti-Patterns; 6. Configuration Debt;
  7. Changes in the External World; 8. Other Areas of ML-related Debt.
- Relevant pages: 2-8.

### What this paper contributes

The paper explains that ML system debt arises at the system level:

- CACE: changing a feature, hyperparameter, sampling rule, or configuration
  can change the entire system.
- Data dependencies should be versioned, visible, tested, and monitored.
- Glue code and pipeline jungles make changes expensive and risky.
- Configuration should be explicit, reviewable, and automatically verifiable.
- Fixed thresholds become stale when the external world changes.
- Reproducibility requires recorded configuration, seeds, and environment
  details.
- Unit tests alone are insufficient; data and live behavior require monitoring.

### How it informs this project

- Keep data, feature, split, model, and evaluation logic in reusable modules
  instead of embedding all of it in notebooks.
- Give every experiment an explicit configuration and a deterministic seed.
- Record package versions and environment details for each run.
- Version data snapshots or, at minimum, record source, date range, download
  timestamp, and checksum.
- Fit preprocessing only on training data for each fold.
- Rebuild a fresh model for every walk-forward fold. Reusing a fitted model
  across folds changes the experiment and violates a clean fold comparison.
- Test temporal invariants, target alignment, and next-period execution.
- Separate signal generation from trade execution.
- Add data-quality checks for missing dates, duplicate timestamps, invalid
  prices, and changing feature distributions.
- Treat the original notebooks as experiment records, not the production
  pipeline.

### Project implementation already added

- `research/validation.py` provides chronological expanding/rolling splits,
  embargoes, and overlap checks.
- `research/targets.py` constructs next-period targets and aligns dates.
- `research/evaluation.py` aligns predictions exactly to target dates.
- `research/backtest.py` executes signals in the next period and reports
  benchmark-relative performance.
- `tests/test_research.py` verifies key temporal and execution invariants.

### Remaining technical-debt work

- Add a central experiment configuration and seed management.
- Add a data snapshot manifest and environment lock file.
- Add a single-command pipeline for feature engineering, tuning, evaluation,
  and report generation.
- Add drift checks and input-schema validation.
- Add model-card-style documentation for assumptions, limitations, and
  intended use.

## 3. Short-term stock market price trend prediction using a comprehensive deep learning system

- Source: *Short-term stock market price trend prediction using a comprehensive deep learning system*
- Main sections: Proposed Solution; Detailed Technical Design; Algorithm
  Elaboration; Results; Discussion; Conclusion.
- Relevant pages: 1-31.

### What this paper contributes

The paper converts price prediction into binary trend classification and
evaluates a feature-engineering pipeline:

- Feature expansion
- Recursive feature elimination (RFE)
- Principal component analysis (PCA)
- Max-min scaling before PCA
- 1-day to 10-day prediction horizons
- Separate test data without overlap
- Accuracy and efficiency evaluation

The paper also demonstrates that feature selection and PCA should be assessed
for both predictive impact and training efficiency.

### How it informs this project

- Keep the binary next-day direction task as a clear baseline.
- Evaluate horizons from 1 to 10 trading days, with 1-day, 3-day, and 7-day
  experiments as a minimum.
- Add a controlled feature-selection experiment:
  1. Full feature set
  2. Random-Forest-ranked top features
  3. RFE-selected features
  4. PCA-reduced features
- Fit the scaler, feature selector, PCA, and model only on training rows.
- Compare max-min scaling against standard scaling for the same feature set.
- Report both predictive metrics and training/runtime cost.
- Keep a held-out test period that does not overlap training or validation.

### Important differences

- The current project uses Random Forest feature importance, not RFE.
- The current project uses a custom mix of standard and min-max scaling rather
  than a single max-min scaling step before PCA.
- The current project does not yet use PCA.
- The paper's reported high accuracy should not be copied as a target. It uses
  a different market, feature universe, data period, and evaluation setup.

### Next paper-grounded experiment

Build a feature-engineering ablation with identical chronological folds:

1. Original technical features.
2. Original plus engineered interaction features.
3. Random-Forest-selected features.
4. RFE-selected features.
5. RFE-selected features followed by PCA.

For each variant, record validation metrics, test metrics, training time,
selected feature count, and explained variance.

## Paper-to-project decision matrix

| Decision | Graph/CNN-LSTM paper | Short-term trend paper | Technical-debt paper |
|---|---|---|---|
| Architecture | CNN-LSTM baseline and 30-day input candidate | LSTM and feature-engineering pipeline | Keep components reusable and isolated |
| Target | 1-day direction; compare 3/7-day horizons | 1-10-day trend horizons | Record target definition and horizon explicitly |
| Leading indicators | Historical prices, futures, options | Financial-domain feature extension | Version and test every external dependency |
| Feature selection | Not the main focus | RFE and PCA | Detect underutilized dependencies |
| Scaling | Standardization described | Max-min before PCA | Fit preprocessing only on training data |
| Validation | Train/validation/test | Separate non-overlapping test | Use chronological checks and monitoring |
| Evaluation | Accuracy and trading simulation | Accuracy, precision, recall, F1 | Measure behavior changes and system impact |
| Reproducibility | Architecture and parameter settings | Feature-processing procedure | Seeds, config, versions, and review |

## Project grounding rules

1. Prefer project evidence over general assumptions.
2. Cite the graph/CNN-LSTM paper for CNN-LSTM architecture and leading-
   indicator claims.
3. Cite the hidden-technical-debt paper for maintainability, reproducibility,
   configuration, data-dependency, and monitoring claims.
4. Cite the short-term-trend paper for feature expansion, RFE, PCA, scaling,
   horizon, and trend-label design.
5. Distinguish training loss, validation loss, test-set metrics, and a model's
   internal class-row objective.
6. Do not claim generalization from training accuracy or a single test period.
7. Explain every difference from a paper rather than presenting an adaptation
   as equivalent.
8. Do not claim a graph-based model, direct futures/options inputs, or
   production readiness unless the code supports those claims.

## Current evidence and limitations

The current project has:

- ENB.TO, CAD/USD, crude oil, XIU.TO, and XEG.TO data
- Technical, momentum, volume, weekday, and interaction features
- A 5-day LSTM sequence
- A Conv1D-LSTM experiment
- Random-Forest feature ranking
- Chronological train/validation/test experiments
- Rolling-window experiments
- A simplified trading simulation

The current project does not yet have:

- Direct futures/options features
- A graph-neural-network component
- A clean RFE/PCA feature-selection ablation
- A fresh-model-per-fold rolling pipeline
- A fully reproducible data snapshot and environment manifest
- Formal monitoring or deployment readiness
