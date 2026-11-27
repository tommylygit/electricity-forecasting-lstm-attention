# Electricity Load Forecasting with an LSTM + Attention

Forecasting the next hour of electricity consumption from the previous week, using an LSTM with an attention mechanism, and analyzing the attention weights to understand **which past hours the model relies on**.

Final project for the *Deep Learning* course at UCLA Extension (Fall 2026).

---

## Problem

Given the last **168 hours** (one week) of electricity consumption for a client, predict the consumption of the **next hour**.

Beyond accuracy, the goal is interpretability: the attention weights show which time steps in the past week the model considers most useful when making a prediction.

## Dataset

[Electricity Load Diagrams 2011–2014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) (UCI Machine Learning Repository)

- 370 clients (Portuguese electricity consumers), one column per client
- One measurement every 15 minutes, from 2011-01-01 to 2015-01-01 (140,256 rows)
- Values in kW

The data is **not stored in this repository** (≈680 MB). The notebook downloads it automatically from UCI.

### A data trap: zeros instead of missing values

The file contains **no NaN values**. However, 210 of the 370 clients are recorded as `0` for the whole of 2011 because they were not yet connected. A missing-value check with `isna()` therefore reports nothing, while `(series == 0).sum()` reveals the problem (e.g. client `MT_001`: 8,798 hours at zero).

This project uses client **`MT_250`**, which has complete data from 2011 onward (0 NaN, 0 zeros), so no imputation is needed.

## Pipeline

1. **Resampling** — 15-minute data averaged to **hourly** values (35,065 points). The shape of the curve is preserved, noise is reduced, and a one-week window becomes 168 steps instead of 672.
2. **Chronological split** — 70% train / 15% validation / 15% test, **in time order** (no shuffling across splits), so the model is always evaluated on the future.
3. **Normalization** — z-score using the mean and standard deviation of the **training set only**, applied to all three splits to avoid data leakage.
4. **Sliding windows** — each sample is 168 consecutive hours (input) → the following hour (target).

| Split | Hours | Windows |
|---|---|---|
| Train | 24,545 | 24,377 |
| Validation | 5,259 | 5,091 |
| Test | 5,261 | 5,093 |

## Model

```
input (168 h × 1) → LSTM (hidden = 64) → attention over the 168 hidden states → linear → next-hour prediction
```

- The **LSTM** reads the week and produces a 64-dimensional hidden state for each hour.
- The **attention** layer uses the last hidden state as a *query*, scores every past hour with a scaled dot product, and turns the scores into weights with a softmax (they sum to 1).
- The **context vector** (attention-weighted average of the hidden states) is concatenated with the last hidden state and passed to a linear layer.

The model returns both the prediction and the 168 attention weights, which are used for the analysis.

## Evaluation

Metrics computed on the test set, in kW (after de-normalization):

| Model | RMSE | MAE | MAPE |
|---|---|---|---|
| Naive — same hour yesterday | _TBD_ | _TBD_ | _TBD_ |
| Naive — same hour last week | _TBD_ | _TBD_ | _TBD_ |
| **LSTM + Attention** | _TBD_ | _TBD_ | _TBD_ |

Naive baselines are included to check that the model learns something beyond simply repeating the past.

## Attention analysis

_To be completed: average attention weight per lag, attention heatmaps on example weeks, and interpretation of the temporal patterns (daily / weekly periodicity)._

## How to run

Click the **Open in Colab** badge at the top of the notebook, then *Runtime → Run all*. The data is downloaded automatically. A GPU is optional (training takes a few minutes on CPU).

Main libraries: `pandas`, `numpy`, `torch`, `matplotlib`.

## Repository structure

```
.
├── DL_final_project.ipynb   # full pipeline: data, model, training, evaluation, attention analysis
└── README.md
```

## Author

Tommy Ly — engineering student (CY Tech, France), exchange student at UCLA Extension.
