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
- Chronological split: 64% train / 16% validation / 20% test. Scalers are fit on the training period only.
- Weights are restored from the epoch with the lowest validation loss.
- Every model is compared with a **naive baseline** (tomorrow = today) and a **Diebold-Mariano test**. A model only adds value if it beats the baseline significantly.
- Backtest signal for day *d*: the forecast for *d+1* (made from data up to *d*'s close) vs the close on *d*; 10 bps per trade.

## Caveats

Results come from a single seed and a single train/test split, and the models predict price levels. Daily prices are close to a random walk, so expect the naive baseline to be hard to beat.
