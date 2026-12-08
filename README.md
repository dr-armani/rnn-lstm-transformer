# Comparing RNN, LSTM and Transformer models for Predicting Stock Market Prices

Forecasting next-day closing prices of AAPL, MSFT and GOOGL (daily data, 2022–2025) with
recurrent and attention-based networks, benchmarked against a naive persistence forecast.

| File | What it does |
|---|---|
| `rnn_vs_lstm.py` | Vanilla RNN vs LSTM: test metrics, 30-day forecast, input-gradient sensitivity, and a switching-portfolio backtest with transaction costs. Saves 7 PNG plots. |
| `lstm_transformers.py` / `.ipynb` | LSTM vs Transformer encoder: test metrics, 30-day forecast, plots. |
| `prompt_RNN_LSTM.md` | Specification used to generate `rnn_vs_lstm.py`. |

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python rnn_vs_lstm.py
python lstm_transformers.py
```

## Method

- Features: Close, High, Low, Volume (split/dividend-adjusted); target: next-day Close.
- **Walk-forward evaluation:** the last 30% of days are split into 3 consecutive test blocks. Each block is forecast by models trained on every day before it (expanding window), and the blocks are stitched into one out-of-sample series.
- Within each fold, the last 20% of the training days are held out for validation. Scalers are fit on the fold's training period only, and weights are restored from the epoch with the lowest validation loss.
- **Multiple seeds:** each model is trained with 3 seeds; its forecast is the seed average. RMSE is reported as the seed-average RMSE ± the std of single-seed RMSEs (error bars in the RMSE chart).
- Every model is compared with a **naive baseline** (tomorrow = today) and a **Diebold-Mariano test**. A model only adds value if it beats the baseline significantly.
- Backtest signal for day *d*: the forecast for *d+1* (made from data up to *d*'s close) vs the close on *d*; 10 bps per trade.

## Caveats

- The models predict price levels, not returns. Daily prices are close to a random walk, so expect the naive baseline to be hard to beat.
- A full run trains 2 models × 3 folds × 3 seeds per ticker. Lower `N_FOLDS` / `SEEDS` (`n_folds` / `seeds` in `lstm_transformers.py`) for a quick run. `lstm_transformers.py` uses 150 epochs per run (was 500); best-validation weights are restored either way.
