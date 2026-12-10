# Comparing RNN, LSTM and Transformer models for Predicting Stock Market Prices

Forecasting next-day closing prices of AAPL, MSFT and GOOGL (daily data, 2022–2025) with
recurrent and attention-based networks, benchmarked against a naive persistence forecast.

| File | What it does |
|---|---|
| `rnn_vs_lstm.py` | Vanilla RNN vs LSTM: test metrics, 30-day forecast, input-gradient sensitivity, and a switching-portfolio backtest with transaction costs. Saves 7 PNG plots. |
| `lstm_transformers.py` / `.ipynb` | LSTM vs Transformer encoder: test metrics, 30-day forecast, plots. The notebook holds the same code, executed on real data. |
| `prompt_RNN_LSTM.md` | Specification used to generate `rnn_vs_lstm.py`. |
| `results/` | Plots and terminal log from the `rnn_vs_lstm.py` run reported below. |

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python rnn_vs_lstm.py
python lstm_transformers.py
```

Both scripts run on CUDA if available, otherwise CPU. Apple-Silicon MPS is deliberately not used: with torch 2.8, `nn.LSTM` on MPS returned predictions up to $80 away from CPU for the same trained weights.

## Method

- Features (split/dividend-adjusted, all stationary): Close log-return, log(High/Close), log(Low/Close), Volume log-change. Target: next-day Close log-return, turned back into a USD price as `previous close × exp(predicted return)`, so errors are reported in USD.
- **Walk-forward evaluation:** the last 30% of days are split into 3 consecutive test blocks. Each block is forecast by models trained on every day before it (expanding window), and the blocks are stitched into one out-of-sample series.
- Within each fold, the last 20% of the training days are held out for validation. The scaler (standardisation) is fit on the fold's training period only, and weights are restored from the epoch with the lowest validation loss.
- **Multiple seeds:** each model is trained with 3 seeds; its forecast is the seed average. RMSE is reported as the seed-average RMSE ± the std of single-seed RMSEs (error bars in the RMSE chart).
- Every model is compared with a **naive baseline** (tomorrow = today) and a **Diebold-Mariano test**. A model only adds value if it beats the baseline significantly.
- Backtest signal for day *d*: the forecast for *d+1* (made from data up to *d*'s close) vs the close on *d*; 10 bps per trade.

## Results

Yahoo Finance daily data, 2022-01-03 to 2025-12-31 (1,003 trading days per ticker). Out-of-sample period: the last 301 days, 2024-10-18 to 2025-12-31, in three folds starting 2024-10-18, 2025-03-17 and 2025-08-08. Run on an Apple-Silicon CPU: `rnn_vs_lstm.py` about 22 min, the notebook about 36 min.

**Out-of-sample RMSE (USD)** — model columns are seed-average ± std across 3 seeds:

| Ticker | Naive | RNN | LSTM (`rnn_vs_lstm.py`) | LSTM (notebook) | Transformer |
|---|---|---|---|---|---|
| AAPL | **4.04** | 4.10 ± 0.02 | 4.04 ± 0.00 | 4.21 ± 0.13 | 4.17 ± 0.29 |
| MSFT | **6.40** | 6.42 ± 0.02 | 6.41 ± 0.01 | 6.42 ± 0.00 | 7.35 ± 0.32 |
| GOOGL | 4.12 | 4.14 ± 0.00 | 4.12 ± 0.01 | **4.10** ± 0.00 | 4.13 ± 0.04 |

The two LSTM columns are the same architecture trained in the two scripts (different seeds).

- **No network beats the naive forecast.** The best models tie with "tomorrow = today" (Diebold-Mariano p > 0.5); none is significantly better. Next-day returns are close to unpredictable from past prices and volume, so the models learn to predict returns near zero. Best-validation weights usually come from the first few epochs.
- **Some are significantly worse:** the RNN on AAPL (p = 0.010), the notebook's LSTM on AAPL (p = 0.017) and the Transformer on MSFT (p < 0.001).
- **Among the networks:** LSTM beats RNN on AAPL (p = 0.008) and ties elsewhere; LSTM and Transformer tie except on MSFT, where the Transformer is worse (p < 0.001).
- **Sensitivity:** both RNN and LSTM depend almost entirely on the last 5–10 days of the 60-day window (`results/plot_06_sensitivity_heatmap.png`).
- **30-day forecasts** stay within a few percent of the last close (`results/plot_03_forecast.png`).

**Backtest** (`rnn_vs_lstm.py`, $1,000, 301 days, 10 bps per trade):

| Strategy | Final | Return | # Switches |
|---|---|---|---|
| RNN switching | $887 | −11.3% | 208 |
| LSTM switching | $1,284 | +28.4% | 89 |
| Equal-weight buy-and-hold | $1,417 | +41.7% | 0 |

Both switching strategies trail buy-and-hold; the RNN's 208 switches cost about 19% in fees alone.

## Caveats

- An earlier version predicted min-max-scaled price levels; it could not forecast above the training range (GOOGL saturated near $265, RMSE ≈ 17). Predicting returns removed that problem.
- A full run trains 2 models × 3 folds × 3 seeds per ticker. Lower `N_FOLDS` / `SEEDS` (`n_folds` / `seeds` in `lstm_transformers.py`) for a quick run. `lstm_transformers.py` uses 150 epochs per run (was 500); best-validation weights are restored either way.
