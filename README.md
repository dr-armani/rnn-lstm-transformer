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

- Features: Close, High, Low, Volume (split/dividend-adjusted); target: next-day Close.
- **Walk-forward evaluation:** the last 30% of days are split into 3 consecutive test blocks. Each block is forecast by models trained on every day before it (expanding window), and the blocks are stitched into one out-of-sample series.
- Within each fold, the last 20% of the training days are held out for validation. Scalers are fit on the fold's training period only, and weights are restored from the epoch with the lowest validation loss.
- **Multiple seeds:** each model is trained with 3 seeds; its forecast is the seed average. RMSE is reported as the seed-average RMSE ± the std of single-seed RMSEs (error bars in the RMSE chart).
- Every model is compared with a **naive baseline** (tomorrow = today) and a **Diebold-Mariano test**. A model only adds value if it beats the baseline significantly.
- Backtest signal for day *d*: the forecast for *d+1* (made from data up to *d*'s close) vs the close on *d*; 10 bps per trade.

## Results

Yahoo Finance daily data, 2022-01-03 to 2025-12-31 (1,003 trading days per ticker). Out-of-sample period: the last 301 days, 2024-10-18 to 2025-12-31, in three folds starting 2024-10-18, 2025-03-17 and 2025-08-08. Run on an Apple-Silicon CPU: `rnn_vs_lstm.py` about 22 min, the notebook about 36 min.

**Out-of-sample RMSE (USD)** — model columns are seed-average ± std across 3 seeds:

| Ticker | Naive | RNN | LSTM (`rnn_vs_lstm.py`) | LSTM (notebook) | Transformer |
|---|---|---|---|---|---|
| AAPL | **4.04** | 5.13 ± 0.23 | 6.05 ± 0.44 | 6.60 ± 0.64 | 8.48 ± 1.29 |
| MSFT | **6.40** | 9.47 ± 0.54 | 11.88 ± 0.22 | 11.10 ± 1.31 | 13.57 ± 1.50 |
| GOOGL | **4.12** | 17.50 ± 2.55 | 17.21 ± 1.22 | 17.10 ± 1.22 | 24.01 ± 5.38 |

The two LSTM columns are the same architecture trained in the two scripts (different seeds).

- **No network beats the naive forecast.** Every model is significantly worse than "tomorrow = today" for every ticker (Diebold-Mariano p < 0.001).
- **Among the networks:** RNN beats LSTM on AAPL and MSFT; LSTM edges out RNN on GOOGL (p = 0.003). LSTM beats the Transformer on all three tickers.
- **GOOGL breaks the models.** It rose from about $200 to $320 in late 2025, above anything in the training data. Prices are min-max scaled on the training period, and the models cannot predict above that range, so they flatten out around $265 (`results/plot_02_test_predictions.png`). The 30-day forecasts also fall back toward the training range: −42% for GOOGL from the notebook's LSTM.
- **Sensitivity:** both RNN and LSTM depend almost entirely on the last 2–3 days of the 60-day window. LSTM puts somewhat more weight on the second-to-last day; neither uses the older part of the window (`results/plot_06_sensitivity_heatmap.png`).

**Backtest** (`rnn_vs_lstm.py`, $1,000, 301 days, 10 bps per trade):

| Strategy | Final | Return | # Switches |
|---|---|---|---|
| RNN switching | $1,157 | +15.7% | 99 |
| LSTM switching | $1,205 | +20.5% | 89 |
| Equal-weight buy-and-hold | $1,417 | +41.7% | 0 |

Both switching strategies sat in cash for about 140 of the 301 days and trailed buy-and-hold by more than 20 points.

## Caveats

- The models predict price levels, not returns, which is why they fail once prices leave the training range (see GOOGL). Predicting daily returns would avoid this.
- A full run trains 2 models × 3 folds × 3 seeds per ticker. Lower `N_FOLDS` / `SEEDS` (`n_folds` / `seeds` in `lstm_transformers.py`) for a quick run. `lstm_transformers.py` uses 150 epochs per run (was 500); best-validation weights are restored either way.
