**Role:** Act as a Senior AI Research Engineer and Educator.

**Objective:** Write a complete, self-contained, production-quality Python script named
`rnn_vs_lstm.py` that compares a Vanilla RNN and an LSTM for multi-stock price
forecasting. Every function must be fully implemented — no placeholder comments, no
stubs. The script must be runnable immediately after setup with a single command.

---

## 0. Environment Setup

Include these instructions as a comment block at the top of the script:

```
# SETUP (run once in your terminal before executing this script)
#
# 1. Create and activate a virtual environment:
#      python3 -m venv venv
#      source venv/bin/activate          # macOS / Linux
#      venv\Scripts\activate             # Windows
#
# 2. Install dependencies:
#      pip install -r requirements.txt
#
# 3. Run the script:
#      python rnn_vs_lstm.py
#
# Runtime: trains 2 models x N_FOLDS x len(SEEDS) per ticker (18 by default) — about
#          22 min on an Apple-Silicon CPU. Lower N_FOLDS / SEEDS for a quick run.
# Output:  7 PNG plots saved to the current directory + a summary table in the terminal.
```

---

## 1. Global Configuration

```python
TICKERS         = ['AAPL', 'MSFT', 'GOOGL']
START_DATE      = '2022-01-01'   # fixed window → reproducible runs
END_DATE        = '2026-01-01'
SEQ_LEN         = 60       # lookback window (trading days)
BATCH_SIZE      = 32
EPOCHS          = 150
LR              = 0.001
HIDDEN_SIZE     = 64
NUM_LAYERS      = 2
DROPOUT         = 0.2
INITIAL_CAPITAL = 1000.0
COST            = 0.001    # transaction cost per trade (10 bps)
SEEDS           = [1, 2, 3]  # each model trained once per seed; seed-mean = its forecast
N_FOLDS         = 3          # walk-forward folds (expanding training window)
TEST_FRACTION   = 0.3        # last 30% of days forecast out-of-sample, in N_FOLDS blocks
```

Device detection — CUDA if available, otherwise CPU:
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
Do not use Apple-Silicon MPS: with torch 2.8, `nn.LSTM` on MPS returned predictions up
to $80 away from CPU for the same trained weights (`nn.RNN` matched), which corrupted
the LSTM results.
`set_seed(seed)` seeds `torch`, `numpy`, and `random`; call it before building each
seed's models.

---

## 2. Data Engineering

**`download_data() -> dict[str, pd.DataFrame]`**
- Download OHLCV data from `START_DATE` to `END_DATE` for each ticker via
  `yfinance.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)`
  (`auto_adjust=True` keeps Close, High and Low consistently adjusted); flatten a
  MultiIndex column header to its first level
- Wrap each download in a try/except; skip and warn if a ticker fails rather than
  crashing the whole script
- Return `{ticker: DataFrame}` with a `DatetimeIndex`

**`fold_bounds(n) -> list[(start, end)]`**
- Walk-forward folds: split the last `TEST_FRACTION` of the `n` rows into `N_FOLDS`
  consecutive test blocks `[start, end)`; each fold trains on every row before `start`

**`prepare_data(df, seq_len, start, end) -> (train, test, scaler, close)`**
- One fold: `train = data[:start]`, `test = data[start - seq_len : end]` (the `seq_len`
  rows of context make the first test window valid); no shuffling
- Features (stationary, so they stay in range when prices break out of their history):
  0 = Close log-return (the prediction target), 1 = `log(High/Close)`,
  2 = `log(Low/Close)`, 3 = Volume log-change; first-row changes set to 0
- Do not use price levels: a scaler fit on past prices cannot predict above the
  training range, so the models saturate when a stock hits new highs
- Standardise with one `StandardScaler` fit on the fold's training rows only
  (`fit(features[:start])`) — fitting on all rows leaks the test period into training
- Also return the raw Close series (USD), used to turn predicted returns into prices

**`StockDataset(Dataset)`**
- `__getitem__`: returns `(x, y)` where `x = data[i:i+seq_len]` and
  `y = data[i+seq_len, 0]` (next-day log-return, scaled)
- Train DataLoader: `shuffle=True`; test/val DataLoader: `shuffle=False`

---

## 3. Model Architectures

Two structurally parallel PyTorch classes — only the recurrent cell differs:

**`RNNModel`**
```
nn.RNN(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
nn.Linear(hidden_size, 1)
```
Forward: initialise `h0` only → pass through RNN → apply linear head to `out[:, -1, :]`

**`LSTMModel`**
```
nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
nn.Linear(hidden_size, 1)
```
Forward: initialise both `h0` and `c0` → pass through LSTM → apply linear head to
`out[:, -1, :]`

The cell state `c0` is the long-term memory that separates LSTM from RNN — keep this
difference visually obvious in the code.

---

## 4. Training

**`train_model(rnn, lstm, train_loader, val_loader, epochs, lr) -> (rnn_tl, rnn_vl, lstm_tl, lstm_vl)`**

Train both models in the same loop so they see identical batches:
1. Train step: forward → MSELoss → backward → Adam step (separately for each model)
2. Val step: `model.eval()` + `torch.no_grad()` over val_loader at end of each epoch
3. Record four loss lists: `rnn_train`, `rnn_val`, `lstm_train`, `lstm_val`
4. Print every 50 epochs:
   `Epoch [ X/150]  RNN  — Train: X.XXXX | Val: X.XXXX   LSTM — Train: X.XXXX | Val: X.XXXX`
5. Keep a copy of each model's weights at its lowest validation loss and restore them
   after training (model selection on validation, never on test)
- Validation = last 20% of the training rows (with `seq_len` rows of context)

---

## 5. Evaluation & Forecasting

**`evaluate_model(model, test_loader, scaler, prev_close) -> (preds, actuals, metrics)`**
- Collect scaled predicted and actual returns from the test DataLoader
- Convert to USD with `to_price`: `prev_close * exp(r_scaled * scaler.scale_[0] + scaler.mean_[0])`,
  where `prev_close[i]` is the Close on the day before test target `i`
- Compute and return: RMSE, MAE, MAPE (on USD values)
- Also report a naive persistence baseline (tomorrow = today, i.e. `prev_close`,
  a predicted return of 0) with the same metrics; show it in Plot 2 titles, Plot 4 (grey bar)
  and the terminal — a model is only useful if it beats this baseline
- Run a Diebold-Mariano test (squared-error loss, 1-step) for RNN vs Naive, LSTM vs
  Naive and LSTM vs RNN; print the statistic and two-sided p-value per ticker

**`predict_future(model, last_sequence, scaler, last_close, steps=30) -> list[float]`**
- Closed-loop autoregressive: predict one step → append to window → drop oldest step
- The appended row holds the predicted return; the other features are set to the
  scaled value of 0 (High = Low = Close, Volume unchanged)
- Compound the predicted returns from `last_close` to get USD prices

---

## 6. Input Sensitivity

**`compute_sensitivity(model, last_sequence) -> np.ndarray`** (shape: `seq_len`)
- Set `x.requires_grad_(True)`, run forward pass, call `.backward()` on the scalar
  output — inside `torch.backends.cudnn.flags(enabled=False)`, because cuDNN cannot
  backprop through an RNN in eval mode on CUDA
- Take `x.grad`, average absolute value over the feature dimension → shape `(seq_len,)`
- Normalise to [0, 1] by dividing by max
- This shows which timesteps in the 60-day window each trained model's forecast depends
  on. Report what the data shows; do not assume the outcome (input-gradient saliency of a
  trained model is not the same thing as vanishing gradients during training).

---

## 7. Portfolio Simulation

**`simulate_portfolio(all_preds, all_actuals, n_days) -> (portfolio, holdings, switches)`**

Multi-stock switching strategy — run separately for RNN signals and LSTM signals:
- Starting capital: `$1,000`
- Each day `d`: compute predicted return per ticker =
  `(preds[d+1] - actuals[d]) / actuals[d]`, where `preds[d+1]` is the forecast made from
  the window ending at day `d`'s close (using `preds[d]` would compare yesterday's
  forecast with today's price — an error signal, not a forward return)
- Invest 100% of capital in the ticker with the highest predicted positive return;
  if no ticker is predicted to rise, hold Cash
- Realise the gain/loss at next day's actual close price
- Charge `COST` of capital every time the position changes (incl. Cash ↔ stock)
- Track daily portfolio value, which stock was held (or "Cash"), and switch count

**`compute_bah_portfolio(all_actuals, n_days) -> np.ndarray`**
- Equal-weight buy-and-hold: `$1000 × (1 − COST) / 3` in each ticker on day 1, hold to end
- Align test lengths across tickers by taking the minimum length before running either
  strategy

---

## 8. Plots

Set `matplotlib.use('Agg')` immediately after importing matplotlib so plots render
correctly in all environments (no display required).  

Use `matplotlib.use('Agg')` and save every plot with `plt.savefig(filename, dpi=150)`.
Never call `plt.show()`. Close each figure with `plt.close()` immediately after saving.  

**Plot 1 — Loss curves** (`plot_01_loss_curves_{ticker}.png`, one per ticker)
- 4 lines: RNN train (blue solid), RNN val (blue dashed), LSTM train (orange solid),
  LSTM val (orange dashed)
- Log-scale y-axis — overfitting is visible where val diverges from train
- Title: `"Training vs Validation Loss — {ticker}"` (last fold, first seed)

**Plot 2 — Test predictions** (`plot_02_test_predictions.png`)
- 3-row subplot (one per ticker)
- Each row: actual (black), RNN (blue α=0.7), LSTM (orange α=0.7)
- `fill_between` the min/max of RNN and LSTM predictions with purple α=0.15 to
  highlight disagreement zones
- Subtitle each row with both RMSE values

**Plot 3 — 30-day forecast** (`plot_03_forecast.png`)
- 3-row subplot; each row: last 60 actual days (black) + RNN dashed (blue) +
  LSTM dashed (orange)
- Grey vertical dashed line at forecast start
- Annotate final predicted price for each model at the right edge of the axis

**Plot 4 — Metrics bar chart** (`plot_04_metrics.png`)
- Grouped bars by ticker: RNN RMSE (blue) and LSTM RMSE (orange) on primary y-axis,
  with error bars = std of single-seed RMSE across `SEEDS`
- RNN MAE (blue dashed line + circle markers) and LSTM MAE (orange dashed + square
  markers) on a secondary y-axis
- Four-entry legend

**Plot 5 — Residual histograms** (`plot_05_residuals.png`)
- 2×3 subplot grid (rows = models, columns = tickers)
- Each subplot: histogram of `(actual − predicted)` with KDE overlay (use
  `scipy.stats.gaussian_kde`; wrap in try/except in case the KDE is singular), vertical
  red dashed line at zero, text box with mean and std
- Colour: steelblue for RNN rows, darkorange for LSTM rows

**Plot 6 — Input sensitivity heatmap** (`plot_06_sensitivity_heatmap.png`)
- Rows: one per model/ticker combination (6 rows total)
- Columns: timestep 0 (oldest) → 59 (most recent)
- Colormap: `YlOrRd`; add a colorbar labelled "Normalised |gradient|"
- Title must explain what is shown (normalised |∂forecast/∂input| per timestep) without
  asserting which model looks further back

**Plot 7 — Portfolio growth** (`plot_07_portfolio_growth.png`)
- Single figure with 3 panels (height ratios 6:1:1) sharing the x-axis
- Top panel: RNN strategy (blue), LSTM strategy (orange), equal-weight B&H (black
  dashed), Cash flat line (grey dotted); annotate final USD value for each line;
  light fill under the B&H line for reference
- Middle strip: colour-coded daily holdings for RNN strategy (holding `d` is drawn over
  `[d, d+1]` so it lines up with the portfolio curve)
  (AAPL=royalblue, MSFT=seagreen, GOOGL=tomato, Cash=lightgrey)
- Bottom strip: same for LSTM strategy
- Add a small legend for the colour coding; label each strip on the y-axis

---

## 9. Terminal Output

After all plots are saved, print a formatted summary table:

```
| Strategy          | Start  | Final    | Return  | Best day | Worst day | # Switches |
|-------------------|--------|----------|---------|----------|-----------|------------|
| RNN switching     | $1000  | $X,XXX   | +XX.X%  | +X.X%    | -X.X%     | XX         |
| LSTM switching    | $1000  | $X,XXX   | +XX.X%  | +X.X%    | -X.X%     | XX         |
| Equal-weight B&H  | $1000  | $X,XXX   | +XX.X%  | +X.X%    | -X.X%     | 0          |
```

Also print: top 3 most-held tickers (and days held) for each strategy.

---

## 10. Code Quality

- Single file: `rnn_vs_lstm.py`
- All functions must have Python type hints on every parameter and return value
- Suppress yfinance and sklearn warnings with `warnings.filterwarnings('ignore')`
- Function order: constants → seeds/device → data functions → Dataset → models →
  train → evaluate → forecast → sensitivity → portfolio → plots → summary → `main()`
- `main()` orchestrates the full pipeline: download → for each ticker, fold and seed:
  prepare → train → evaluate → stitch the folds' out-of-sample predictions together and
  average over seeds (the RMSE spread across single seeds is reported as ±) → plot →
  portfolio → summary. The 30-day forecast and sensitivity use the last fold's models,
  averaged over seeds
- Guard with `if __name__ == '__main__': main()`
