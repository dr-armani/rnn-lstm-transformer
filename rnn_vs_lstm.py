"""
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
"""

from __future__ import annotations

import copy
import random
import warnings
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import yfinance as yf
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde, norm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

# =========================
# 1) Global Configuration
# =========================
TICKERS = ["AAPL", "MSFT", "GOOGL"]
START_DATE = "2022-01-01"  # fixed window so runs are reproducible
END_DATE = "2026-01-01"
SEQ_LEN = 60
BATCH_SIZE = 32
EPOCHS = 150
LR = 0.001
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
INITIAL_CAPITAL = 1000.0
COST = 0.001  # transaction cost per trade (10 bps)
SEEDS = [1, 2, 3]  # each model is trained once per seed; the seed-average is its forecast
N_FOLDS = 3  # walk-forward folds (expanding training window)
TEST_FRACTION = 0.3  # last 30% of days are forecast out-of-sample, split into N_FOLDS blocks


# =========================
# Seeds and Device
# =========================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(seed: int) -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.manual_seed_all(seed)
    # Apple-Silicon MPS is deliberately not used: with torch 2.8 its nn.LSTM returned predictions
    # up to $80 away from CPU for the same trained weights (nn.RNN matched), corrupting results
    else:
        device = torch.device("cpu")
    return device


set_seed(SEEDS[0])
DEVICE = get_device(SEEDS[0])


# =========================
# 2) Data Engineering
# =========================
def download_data() -> dict[str, pd.DataFrame]:
    data_dict: dict[str, pd.DataFrame] = {}
    for ticker in TICKERS:
        try:
            # auto_adjust=True: Close, High and Low are all split/dividend-adjusted consistently
            df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)
            if df.empty:
                print(f"[WARN] No data returned for {ticker}. Skipping.")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            data_dict[ticker] = df
        except Exception as exc:
            print(f"[WARN] Failed to download {ticker}: {exc}. Skipping.")
    return data_dict


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["Close", "High", "Low", "Volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[required_cols].dropna()


def fold_bounds(n: int) -> list[tuple[int, int]]:
    """Walk-forward folds: the last TEST_FRACTION of n rows split into N_FOLDS consecutive
    (start, end) test blocks; each fold trains on every row before its start."""
    edges = np.linspace(int(n * (1 - TEST_FRACTION)), n, N_FOLDS + 1).astype(int)
    return list(zip(edges[:-1], edges[1:]))


def make_features(cleaned: pd.DataFrame) -> np.ndarray:
    """Stationary features, one row per day (first row's changes set to 0):
    0 = Close log-return (the target), 1 = log(High/Close), 2 = log(Low/Close), 3 = Volume log-change.
    Unlike price levels, these stay in the same range when prices break out of their history."""
    log = np.log(cleaned)
    return np.column_stack([
        log["Close"].diff().fillna(0),
        log["High"] - log["Close"],
        log["Low"] - log["Close"],
        log["Volume"].diff().fillna(0),
    ])


def prepare_data(
    df: pd.DataFrame, seq_len: int, start: int, end: int
) -> tuple[np.ndarray, np.ndarray, StandardScaler, np.ndarray]:
    """One fold: train = rows [:start], test targets = rows [start:end] (plus seq_len rows of context).
    Also returns the full Close series (USD), used to turn predicted returns back into prices."""
    cleaned = clean_data(df)
    if start <= seq_len or end - start <= 1:
        raise ValueError("Not enough samples after split for the requested sequence length.")

    # Standardise with the training period's mean/std only, so the test period never leaks into training
    features = make_features(cleaned)
    scaler = StandardScaler().fit(features[:start])
    scaled_data = scaler.transform(features).astype(np.float32)

    return scaled_data[:start], scaled_data[start - seq_len : end], scaler, cleaned["Close"].values


class StockDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, data: np.ndarray, seq_len: int) -> None:
        self.data = data
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len, 0]
        return torch.tensor(x, dtype=torch.float32), torch.tensor([y], dtype=torch.float32)


# =========================
# 3) Model Architectures
# =========================
class RNNModel(nn.Module):
    def __init__(
        self, input_size: int, hidden_size: int, num_layers: int, dropout: float
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.rnn(x, h0)
        return self.fc(out[:, -1, :])


class LSTMModel(nn.Module):
    def __init__(
        self, input_size: int, hidden_size: int, num_layers: int, dropout: float
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


# =========================
# 4) Training
# =========================
def train_model(
    rnn: RNNModel,
    lstm: LSTMModel,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    epochs: int,
    lr: float,
    device: torch.device,
) -> tuple[list[float], list[float], list[float], list[float]]:
    criterion = nn.MSELoss()
    rnn_opt = torch.optim.Adam(rnn.parameters(), lr=lr)
    lstm_opt = torch.optim.Adam(lstm.parameters(), lr=lr)

    rnn_train_losses: list[float] = []
    rnn_val_losses: list[float] = []
    lstm_train_losses: list[float] = []
    lstm_val_losses: list[float] = []
    best = {rnn: (np.inf, 0, None), lstm: (np.inf, 0, None)}  # model -> (val loss, epoch, weights)

    for epoch in range(epochs):
        rnn.train()
        lstm.train()
        running_rnn_train = 0.0
        running_lstm_train = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            rnn_opt.zero_grad()
            rnn_pred = rnn(x_batch)
            rnn_loss = criterion(rnn_pred, y_batch)
            rnn_loss.backward()
            rnn_opt.step()
            running_rnn_train += rnn_loss.item() * x_batch.size(0)

            lstm_opt.zero_grad()
            lstm_pred = lstm(x_batch)
            lstm_loss = criterion(lstm_pred, y_batch)
            lstm_loss.backward()
            lstm_opt.step()
            running_lstm_train += lstm_loss.item() * x_batch.size(0)

        rnn_epoch_train = running_rnn_train / max(1, len(train_loader.dataset))
        lstm_epoch_train = running_lstm_train / max(1, len(train_loader.dataset))
        rnn_train_losses.append(rnn_epoch_train)
        lstm_train_losses.append(lstm_epoch_train)

        rnn.eval()
        lstm.eval()
        running_rnn_val = 0.0
        running_lstm_val = 0.0

        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(device)
                y_val = y_val.to(device)

                rnn_val_pred = rnn(x_val)
                lstm_val_pred = lstm(x_val)

                rnn_vloss = criterion(rnn_val_pred, y_val)
                lstm_vloss = criterion(lstm_val_pred, y_val)

                running_rnn_val += rnn_vloss.item() * x_val.size(0)
                running_lstm_val += lstm_vloss.item() * x_val.size(0)

        rnn_epoch_val = running_rnn_val / max(1, len(val_loader.dataset))
        lstm_epoch_val = running_lstm_val / max(1, len(val_loader.dataset))
        rnn_val_losses.append(rnn_epoch_val)
        lstm_val_losses.append(lstm_epoch_val)
        for model, vloss in ((rnn, rnn_epoch_val), (lstm, lstm_epoch_val)):
            if vloss < best[model][0]:
                best[model] = (vloss, epoch + 1, copy.deepcopy(model.state_dict()))

        if (epoch + 1) % 50 == 0:
            print(
                f"Epoch [{epoch + 1:>3}/{epochs}]  "
                f"RNN  — Train: {rnn_epoch_train:.4f} | Val: {rnn_epoch_val:.4f}   "
                f"LSTM — Train: {lstm_epoch_train:.4f} | Val: {lstm_epoch_val:.4f}"
            )

    # Model selection: restore the weights with the lowest validation loss
    for model in (rnn, lstm):
        model.load_state_dict(best[model][2])
    print(f"Restored best-val weights — RNN: epoch {best[rnn][1]}, LSTM: epoch {best[lstm][1]}")
    return rnn_train_losses, rnn_val_losses, lstm_train_losses, lstm_val_losses


# =========================
# 5) Evaluation & Forecasting
# =========================
def to_price(scaled_returns: np.ndarray, prev_close: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Scaled next-day log-returns -> next-day Close in USD: prev_close * exp(return)."""
    return prev_close * np.exp(np.asarray(scaled_returns) * scaler.scale_[0] + scaler.mean_[0])


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    scaler: StandardScaler,
    prev_close: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """prev_close[i] is the Close on the day before test target i."""
    model.eval()
    preds_scaled: list[float] = []
    actuals_scaled: list[float] = []

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            y_hat = model(x_batch).squeeze(-1).detach().cpu().numpy()
            y_true = y_batch.squeeze(-1).detach().cpu().numpy()
            preds_scaled.extend(y_hat.tolist())
            actuals_scaled.extend(y_true.tolist())

    preds_usd = to_price(preds_scaled, prev_close, scaler)
    actuals_usd = to_price(actuals_scaled, prev_close, scaler)

    return preds_usd, actuals_usd, compute_metrics(actuals_usd, preds_usd)


def compute_metrics(actuals: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actuals, preds))),
        "MAE": float(mean_absolute_error(actuals, preds)),
        "MAPE": float(np.mean(np.abs((actuals - preds) / np.clip(actuals, 1e-8, None))) * 100),
    }


def dm_test(actuals: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[float, float]:
    """Diebold-Mariano test, squared-error loss, 1-step horizon. stat < 0: p1 is more accurate."""
    d = (actuals - p1) ** 2 - (actuals - p2) ** 2
    stat = float(d.mean() / np.sqrt(d.var(ddof=1) / len(d)))
    return stat, float(2 * norm.sf(abs(stat)))


def predict_future(
    model: nn.Module,
    last_sequence: np.ndarray,
    scaler: StandardScaler,
    last_close: float,
    steps: int = 30,
    device: torch.device = DEVICE,
) -> list[float]:
    model.eval()
    window = last_sequence.copy().astype(np.float32)
    # Feature row for a future day: High = Low = Close and unchanged Volume (all raw values 0)
    flat_row = scaler.transform(np.zeros((1, window.shape[1])))[0].astype(np.float32)
    forecasts_usd: list[float] = []
    price = last_close

    with torch.no_grad():
        for _ in range(steps):
            x = torch.tensor(window[np.newaxis, :, :], dtype=torch.float32, device=device)
            next_scaled = float(model(x).item())
            price = float(to_price(next_scaled, price, scaler))
            forecasts_usd.append(price)

            next_row = flat_row.copy()
            next_row[0] = next_scaled
            window = np.vstack([window[1:], next_row])

    return forecasts_usd


# =========================
# 6) Input Sensitivity
# =========================
def compute_sensitivity(
    model: nn.Module, last_sequence: np.ndarray, device: torch.device = DEVICE
) -> np.ndarray:
    model.eval()
    x = torch.tensor(last_sequence[np.newaxis, :, :], dtype=torch.float32, device=device)
    x.requires_grad_(True)

    # cuDNN cannot backprop through an RNN in eval mode; use the native kernel instead
    with torch.backends.cudnn.flags(enabled=False):
        output = model(x).squeeze()
        model.zero_grad(set_to_none=True)
        output.backward()

    grad = x.grad.detach().cpu().numpy()[0]
    sens = np.mean(np.abs(grad), axis=1)
    max_val = float(np.max(sens))
    if max_val > 0:
        sens = sens / max_val
    return sens.astype(np.float32)


# =========================
# 7) Portfolio Simulation
# =========================
def simulate_portfolio(
    all_preds: dict[str, np.ndarray],
    all_actuals: dict[str, np.ndarray],
    n_days: int,
    initial_capital: float = INITIAL_CAPITAL,
) -> tuple[np.ndarray, list[str], int]:
    tickers = list(all_preds.keys())
    capital = initial_capital
    portfolio_values = [capital]
    holdings: list[str] = []
    switches = 0
    prev_holding = "Cash"

    for day in range(n_days):
        best_ticker = "Cash"
        best_return = -np.inf

        for ticker in tickers:
            # preds[day + 1] is made from the window ending at today's close: a valid forward signal
            today_actual = float(all_actuals[ticker][day])
            pred_next = float(all_preds[ticker][day + 1])
            pred_return = (pred_next - today_actual) / max(today_actual, 1e-8)
            if pred_return > best_return:
                best_return = pred_return
                best_ticker = ticker

        if best_return <= 0:
            chosen = "Cash"
        else:
            chosen = best_ticker

        if chosen != prev_holding:
            switches += 1
            capital *= 1 - COST  # one trading cost per change of position
        prev_holding = chosen
        holdings.append(chosen)

        if chosen == "Cash":
            portfolio_values.append(capital)
            continue

        price_today = float(all_actuals[chosen][day])
        price_next = float(all_actuals[chosen][day + 1])
        daily_return = (price_next - price_today) / max(price_today, 1e-8)
        capital *= 1 + daily_return
        portfolio_values.append(capital)

    return np.asarray(portfolio_values, dtype=np.float64), holdings, switches


def compute_bah_portfolio(
    all_actuals: dict[str, np.ndarray], n_days: int, initial_capital: float = INITIAL_CAPITAL
) -> np.ndarray:
    tickers = list(all_actuals.keys())
    per_stock = initial_capital * (1 - COST) / len(tickers)  # pay the entry cost once
    first_day_prices = {t: float(all_actuals[t][0]) for t in tickers}
    shares = {t: per_stock / max(first_day_prices[t], 1e-8) for t in tickers}

    values: list[float] = []
    for day in range(n_days + 1):
        total_val = 0.0
        for t in tickers:
            total_val += shares[t] * float(all_actuals[t][day])
        values.append(total_val)
    return np.asarray(values, dtype=np.float64)


# =========================
# 8) Plots
# =========================
def plot_loss_curves(
    ticker: str,
    rnn_train: list[float],
    rnn_val: list[float],
    lstm_train: list[float],
    lstm_val: list[float],
) -> None:
    plt.figure(figsize=(10, 6))
    epochs = np.arange(1, len(rnn_train) + 1)
    plt.plot(epochs, rnn_train, color="tab:blue", linestyle="-", label="RNN Train")
    plt.plot(epochs, rnn_val, color="tab:blue", linestyle="--", label="RNN Val")
    plt.plot(epochs, lstm_train, color="tab:orange", linestyle="-", label="LSTM Train")
    plt.plot(epochs, lstm_val, color="tab:orange", linestyle="--", label="LSTM Val")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (log scale)")
    plt.title(f"Training vs Validation Loss — {ticker}")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"plot_01_loss_curves_{ticker}.png", dpi=150)
    plt.close()


def plot_test_predictions(
    tickers: list[str],
    actuals: dict[str, np.ndarray],
    rnn_preds: dict[str, np.ndarray],
    lstm_preds: dict[str, np.ndarray],
    metrics: dict[str, dict[str, dict[str, float]]],
) -> None:
    fig, axes = plt.subplots(len(tickers), 1, figsize=(14, 12), sharex=False)
    if len(tickers) == 1:
        axes = [axes]

    for i, ticker in enumerate(tickers):
        ax = axes[i]
        y_true = actuals[ticker]
        y_rnn = rnn_preds[ticker]
        y_lstm = lstm_preds[ticker]
        x = np.arange(len(y_true))

        ax.plot(x, y_true, color="black", label="Actual", linewidth=1.8)
        ax.plot(x, y_rnn, color="tab:blue", alpha=0.7, label="RNN")
        ax.plot(x, y_lstm, color="tab:orange", alpha=0.7, label="LSTM")
        ymin = np.minimum(y_rnn, y_lstm)
        ymax = np.maximum(y_rnn, y_lstm)
        ax.fill_between(x, ymin, ymax, color="purple", alpha=0.15, label="Disagreement Zone")

        n_rmse = metrics[ticker]["Naive"]["RMSE"]
        r_rmse = metrics[ticker]["RNN"]["RMSE"]
        l_rmse = metrics[ticker]["LSTM"]["RMSE"]
        ax.set_title(f"{ticker} — RMSE (Naive: {n_rmse:.2f}, RNN: {r_rmse:.2f}, LSTM: {l_rmse:.2f})")
        ax.set_ylabel("USD")
        ax.grid(alpha=0.2)
        if i == 0:
            ax.legend(loc="upper left", ncol=4, fontsize=9)

    axes[-1].set_xlabel("Test timestep")
    plt.tight_layout()
    plt.savefig("plot_02_test_predictions.png", dpi=150)
    plt.close()


def plot_forecast(
    tickers: list[str],
    recent_actuals: dict[str, np.ndarray],
    rnn_forecasts: dict[str, list[float]],
    lstm_forecasts: dict[str, list[float]],
) -> None:
    fig, axes = plt.subplots(len(tickers), 1, figsize=(14, 12), sharex=False)
    if len(tickers) == 1:
        axes = [axes]

    for i, ticker in enumerate(tickers):
        ax = axes[i]
        hist = recent_actuals[ticker]
        f_rnn = np.asarray(rnn_forecasts[ticker], dtype=np.float32)
        f_lstm = np.asarray(lstm_forecasts[ticker], dtype=np.float32)
        n_hist = len(hist)
        x_hist = np.arange(n_hist)
        x_fore = np.arange(n_hist, n_hist + len(f_rnn))

        ax.plot(x_hist, hist, color="black", label="Last 60 Actual")
        ax.plot(x_fore, f_rnn, color="tab:blue", linestyle="--", label="RNN 30-day Forecast")
        ax.plot(x_fore, f_lstm, color="tab:orange", linestyle="--", label="LSTM 30-day Forecast")
        ax.axvline(n_hist - 0.5, color="gray", linestyle="--", linewidth=1)

        ax.annotate(
            f"RNN: {f_rnn[-1]:.2f}",
            xy=(x_fore[-1], f_rnn[-1]),
            xytext=(5, 5),
            textcoords="offset points",
            color="tab:blue",
            fontsize=9,
        )
        ax.annotate(
            f"LSTM: {f_lstm[-1]:.2f}",
            xy=(x_fore[-1], f_lstm[-1]),
            xytext=(5, -12),
            textcoords="offset points",
            color="tab:orange",
            fontsize=9,
        )

        ax.set_title(f"{ticker} — 30-Day Forecast")
        ax.set_ylabel("USD")
        ax.grid(alpha=0.2)
        if i == 0:
            ax.legend(loc="upper left", ncol=3, fontsize=9)

    axes[-1].set_xlabel("Relative day index")
    plt.tight_layout()
    plt.savefig("plot_03_forecast.png", dpi=150)
    plt.close()


def plot_metrics(tickers: list[str], metrics: dict[str, dict[str, dict[str, float]]]) -> None:
    x = np.arange(len(tickers))
    width = 0.27
    naive_rmse = [metrics[t]["Naive"]["RMSE"] for t in tickers]
    rnn_rmse = [metrics[t]["RNN"]["RMSE"] for t in tickers]
    lstm_rmse = [metrics[t]["LSTM"]["RMSE"] for t in tickers]
    rnn_mae = [metrics[t]["RNN"]["MAE"] for t in tickers]
    lstm_mae = [metrics[t]["LSTM"]["MAE"] for t in tickers]

    fig, ax1 = plt.subplots(figsize=(12, 6))
    bars0 = ax1.bar(x - width, naive_rmse, width=width, color="grey", alpha=0.85, label="Naive RMSE")
    # Error bars: std of single-seed RMSE across SEEDS
    rnn_err = [metrics[t]["RNN"]["RMSE_std"] for t in tickers]
    lstm_err = [metrics[t]["LSTM"]["RMSE_std"] for t in tickers]
    bars1 = ax1.bar(x, rnn_rmse, width=width, yerr=rnn_err, capsize=3, color="tab:blue", alpha=0.85, label="RNN RMSE")
    bars2 = ax1.bar(
        x + width, lstm_rmse, width=width, yerr=lstm_err, capsize=3, color="tab:orange", alpha=0.85, label="LSTM RMSE"
    )
    ax1.set_ylabel("RMSE (USD)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tickers)
    ax1.grid(axis="y", alpha=0.2)

    ax2 = ax1.twinx()
    line1, = ax2.plot(x, rnn_mae, "o--", color="tab:blue", label="RNN MAE")
    line2, = ax2.plot(x + width, lstm_mae, "s--", color="tab:orange", label="LSTM MAE")
    ax2.set_ylabel("MAE (USD)")

    handles = [bars0, bars1, bars2, line1, line2]
    labels = ["Naive RMSE", "RNN RMSE", "LSTM RMSE", "RNN MAE", "LSTM MAE"]
    ax1.legend(handles, labels, loc="upper left", ncol=3)
    plt.title("RMSE Bars + MAE Lines by Ticker")
    plt.tight_layout()
    plt.savefig("plot_04_metrics.png", dpi=150)
    plt.close()


def plot_residuals(
    tickers: list[str],
    actuals: dict[str, np.ndarray],
    rnn_preds: dict[str, np.ndarray],
    lstm_preds: dict[str, np.ndarray],
) -> None:
    fig, axes = plt.subplots(2, len(tickers), figsize=(15, 8), sharex=False, sharey=False)
    if len(tickers) == 1:
        axes = np.array([[axes[0]], [axes[1]]], dtype=object)

    model_names = ["RNN", "LSTM"]
    colors = {"RNN": "steelblue", "LSTM": "darkorange"}

    for c, ticker in enumerate(tickers):
        residuals = {
            "RNN": actuals[ticker] - rnn_preds[ticker],
            "LSTM": actuals[ticker] - lstm_preds[ticker],
        }

        for r, model_name in enumerate(model_names):
            ax = axes[r, c]
            vals = residuals[model_name]
            sns.histplot(vals, bins=30, kde=False, color=colors[model_name], alpha=0.75, ax=ax)
            try:
                kde = gaussian_kde(vals)
                x_grid = np.linspace(vals.min(), vals.max(), 200)
                y_grid = kde(x_grid)
                scale = len(vals) * (vals.max() - vals.min()) / 30.0 if vals.max() > vals.min() else 1.0
                ax.plot(x_grid, y_grid * scale, color="black", linewidth=1.2)
            except Exception:
                pass

            ax.axvline(0.0, color="red", linestyle="--", linewidth=1.2)
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals))
            ax.text(
                0.03,
                0.95,
                f"mean={mean_val:.2f}\nstd={std_val:.2f}",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
            )
            ax.set_title(f"{model_name} — {ticker}")
            if c == 0:
                ax.set_ylabel("Count")
            ax.set_xlabel("Residual (actual - predicted)")

    plt.tight_layout()
    plt.savefig("plot_05_residuals.png", dpi=150)
    plt.close()


def plot_sensitivity_heatmap(
    tickers: list[str],
    rnn_sensitivity: dict[str, np.ndarray],
    lstm_sensitivity: dict[str, np.ndarray],
) -> None:
    rows: list[np.ndarray] = []
    labels: list[str] = []
    for ticker in tickers:
        rows.append(rnn_sensitivity[ticker])
        labels.append(f"RNN-{ticker}")
        rows.append(lstm_sensitivity[ticker])
        labels.append(f"LSTM-{ticker}")

    mat = np.vstack(rows)
    plt.figure(figsize=(14, 6))
    im = plt.imshow(mat, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, label="Normalised |gradient|")
    plt.yticks(np.arange(len(labels)), labels)
    plt.xticks(np.arange(0, SEQ_LEN, 5))
    plt.xlabel("Timestep (0=oldest, 59=most recent)")
    plt.ylabel("Model-Ticker")
    plt.title(
        "Input Sensitivity: normalised |∂forecast/∂input| per timestep — "
        "how far back in the window each model looks"
    )
    plt.tight_layout()
    plt.savefig("plot_06_sensitivity_heatmap.png", dpi=150)
    plt.close()


def plot_portfolio_growth(
    rnn_portfolio: np.ndarray,
    lstm_portfolio: np.ndarray,
    bah_portfolio: np.ndarray,
    rnn_holdings: list[str],
    lstm_holdings: list[str],
) -> None:
    fig = plt.figure(figsize=(15, 8))
    gs = GridSpec(3, 1, height_ratios=[6, 1, 1], hspace=0.05)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_mid = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_bot = fig.add_subplot(gs[2, 0], sharex=ax_top)

    x = np.arange(len(rnn_portfolio))
    ax_top.plot(x, rnn_portfolio, color="tab:blue", label="RNN switching", linewidth=2)
    ax_top.plot(x, lstm_portfolio, color="tab:orange", label="LSTM switching", linewidth=2)
    ax_top.plot(x, bah_portfolio, color="black", linestyle="--", label="Equal-weight B&H", linewidth=1.8)
    ax_top.plot(x, np.full_like(x, INITIAL_CAPITAL, dtype=np.float64), color="gray", linestyle=":", label="Cash")
    ax_top.fill_between(x, bah_portfolio, color="black", alpha=0.08)
    ax_top.set_ylabel("Portfolio Value (USD)")
    ax_top.grid(alpha=0.25)
    ax_top.legend(loc="upper left", ncol=4, fontsize=9)

    ax_top.annotate(
        f"{rnn_portfolio[-1]:.2f}",
        xy=(x[-1], rnn_portfolio[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        color="tab:blue",
        fontsize=9,
    )
    ax_top.annotate(
        f"{lstm_portfolio[-1]:.2f}",
        xy=(x[-1], lstm_portfolio[-1]),
        xytext=(6, -12),
        textcoords="offset points",
        color="tab:orange",
        fontsize=9,
    )
    ax_top.annotate(
        f"{bah_portfolio[-1]:.2f}",
        xy=(x[-1], bah_portfolio[-1]),
        xytext=(6, 10),
        textcoords="offset points",
        color="black",
        fontsize=9,
    )

    mapping = {"Cash": 0, "AAPL": 1, "MSFT": 2, "GOOGL": 3}
    cmap_colors = ["lightgrey", "royalblue", "seagreen", "tomato"]
    strip_rnn = np.array([mapping.get(h, 0) for h in rnn_holdings], dtype=np.int32)[np.newaxis, :]
    strip_lstm = np.array([mapping.get(h, 0) for h in lstm_holdings], dtype=np.int32)[np.newaxis, :]

    # holdings[d] is held from day d to d+1, so each cell spans [d, d+1] on the portfolio axis
    for ax, strip in ((ax_mid, strip_rnn), (ax_bot, strip_lstm)):
        ax.imshow(
            strip, aspect="auto", cmap=matplotlib.colors.ListedColormap(cmap_colors),
            vmin=0, vmax=3, extent=(0, strip.shape[1], 0, 1),
        )

    ax_mid.set_yticks([])
    ax_bot.set_yticks([])
    ax_mid.set_ylabel("RNN\nHold", rotation=0, labelpad=25, va="center")
    ax_bot.set_ylabel("LSTM\nHold", rotation=0, labelpad=25, va="center")
    ax_bot.set_xlabel("Trading day index")
    ax_mid.tick_params(axis="x", labelbottom=False)

    legend_elems = [
        Patch(facecolor="royalblue", label="AAPL"),
        Patch(facecolor="seagreen", label="MSFT"),
        Patch(facecolor="tomato", label="GOOGL"),
        Patch(facecolor="lightgrey", label="Cash"),
    ]
    ax_bot.legend(handles=legend_elems, loc="upper left", ncol=4, fontsize=8, framealpha=0.9)

    plt.tight_layout()
    plt.savefig("plot_07_portfolio_growth.png", dpi=150)
    plt.close()


# =========================
# 9) Terminal Output
# =========================
def summarize_strategy(values: np.ndarray) -> dict[str, float]:
    daily_ret = np.diff(values) / np.clip(values[:-1], 1e-8, None)
    if len(daily_ret) == 0:
        best_day = 0.0
        worst_day = 0.0
    else:
        best_day = float(np.max(daily_ret) * 100)
        worst_day = float(np.min(daily_ret) * 100)
    final_val = float(values[-1])
    total_ret = (final_val / INITIAL_CAPITAL - 1.0) * 100
    return {"final": final_val, "return_pct": total_ret, "best_day_pct": best_day, "worst_day_pct": worst_day}


def top_holdings(holdings: list[str], k: int = 3) -> list[tuple[str, int]]:
    counts = Counter(holdings)
    return counts.most_common(k)


def print_summary(
    rnn_portfolio: np.ndarray,
    lstm_portfolio: np.ndarray,
    bah_portfolio: np.ndarray,
    rnn_switches: int,
    lstm_switches: int,
    rnn_holdings: list[str],
    lstm_holdings: list[str],
) -> None:
    print("\n| Strategy          | Start  | Final    | Return  | Best day | Worst day | # Switches |")
    print("|-------------------|--------|----------|---------|----------|-----------|------------|")
    for name, values, n_switches in (
        ("RNN switching", rnn_portfolio, rnn_switches),
        ("LSTM switching", lstm_portfolio, lstm_switches),
        ("Equal-weight B&H", bah_portfolio, 0),
    ):
        s = summarize_strategy(values)
        print(
            f"| {name:<17} | ${INITIAL_CAPITAL:<5.0f} | ${s['final']:>7,.0f} | {s['return_pct']:>+6.1f}% | "
            f"{s['best_day_pct']:>+7.1f}% | {s['worst_day_pct']:>+8.1f}% | {n_switches:>10d} |"
        )

    print("\nTop 3 most-held positions (RNN):")
    for name, days in top_holdings(rnn_holdings):
        print(f"  - {name}: {days} days")

    print("Top 3 most-held positions (LSTM):")
    for name, days in top_holdings(lstm_holdings):
        print(f"  - {name}: {days} days")


# =========================
# 10) Main Orchestration
# =========================
def make_loaders(
    train_arr: np.ndarray, test_arr: np.ndarray, seq_len: int, batch_size: int
) -> tuple[
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
]:
    val_fraction = 0.2
    split = int(len(train_arr) * (1 - val_fraction))
    split = max(seq_len + 1, split)
    train_part = train_arr[:split]
    val_part = train_arr[split - seq_len :]

    train_ds = StockDataset(train_part, seq_len)
    val_ds = StockDataset(val_part, seq_len)
    test_ds = StockDataset(test_arr, seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def main() -> None:
    print(f"Using device: {DEVICE}")
    data = download_data()
    if not data:
        raise RuntimeError("No ticker data was downloaded. Exiting.")

    valid_tickers = [t for t in TICKERS if t in data]
    if len(valid_tickers) == 0:
        raise RuntimeError("No valid tickers available after download.")

    all_actuals: dict[str, np.ndarray] = {}
    all_rnn_preds: dict[str, np.ndarray] = {}
    all_lstm_preds: dict[str, np.ndarray] = {}
    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    all_recent_actuals: dict[str, np.ndarray] = {}
    all_rnn_forecasts: dict[str, list[float]] = {}
    all_lstm_forecasts: dict[str, list[float]] = {}
    all_rnn_sens: dict[str, np.ndarray] = {}
    all_lstm_sens: dict[str, np.ndarray] = {}

    for ticker in valid_tickers:
        print(f"\n=== Processing {ticker} ===")
        actual_parts, naive_parts = [], []
        seed_parts = {(name, s): [] for name in ("RNN", "LSTM") for s in SEEDS}
        forecasts = {"RNN": [], "LSTM": []}
        sens = {"RNN": [], "LSTM": []}

        for k, (start, end) in enumerate(fold_bounds(len(clean_data(data[ticker]))), 1):
            train_arr, test_arr, scaler, close = prepare_data(data[ticker], SEQ_LEN, start, end)
            train_loader, val_loader, test_loader = make_loaders(train_arr, test_arr, SEQ_LEN, BATCH_SIZE)
            prev_close = close[start - 1 : end - 1]
            # Naive persistence baseline: tomorrow's price = today's price (a predicted return of 0)
            naive_parts.append(prev_close)

            for seed in SEEDS:
                print(f"--- Fold {k}/{N_FOLDS} (test rows {start}-{end - 1}), seed {seed} ---")
                set_seed(seed)
                models = {
                    "RNN": RNNModel(train_arr.shape[1], HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE),
                    "LSTM": LSTMModel(train_arr.shape[1], HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE),
                }
                losses = train_model(models["RNN"], models["LSTM"], train_loader, val_loader, EPOCHS, LR, DEVICE)
                if k == N_FOLDS and seed == SEEDS[0]:
                    plot_loss_curves(ticker, *losses)

                for name, model in models.items():
                    p, actuals, _ = evaluate_model(model, test_loader, scaler, prev_close, DEVICE)
                    seed_parts[name, seed].append(p)
                    if k == N_FOLDS:  # forecast and sensitivity from the last fold (most training data)
                        forecasts[name].append(predict_future(model, test_arr[-SEQ_LEN:], scaler, close[end - 1], 30, DEVICE))
                        sens[name].append(compute_sensitivity(model, test_arr[-SEQ_LEN:], DEVICE))
            actual_parts.append(actuals)

        # Stitch the out-of-sample folds together; a model's forecast is the mean over seeds
        actuals = np.concatenate(actual_parts)
        seed_preds = {key: np.concatenate(parts) for key, parts in seed_parts.items()}
        preds = {"Naive": np.concatenate(naive_parts)}
        for name in ("RNN", "LSTM"):
            preds[name] = np.mean([seed_preds[name, s] for s in SEEDS], axis=0)

        all_actuals[ticker] = actuals
        all_rnn_preds[ticker] = preds["RNN"]
        all_lstm_preds[ticker] = preds["LSTM"]
        all_metrics[ticker] = {name: compute_metrics(actuals, p) for name, p in preds.items()}
        for name in ("RNN", "LSTM"):  # spread of single-seed RMSEs: how much luck of the draw matters
            all_metrics[ticker][name]["RMSE_std"] = float(
                np.std([compute_metrics(actuals, seed_preds[name, s])["RMSE"] for s in SEEDS])
            )
        print("RMSE (seed mean; ± = std of single-seed RMSE) — " + " | ".join(
            f"{name}: {m['RMSE']:.2f}" + (f" ± {m['RMSE_std']:.2f}" if "RMSE_std" in m else "")
            for name, m in all_metrics[ticker].items()
        ))
        for a, b in (("RNN", "Naive"), ("LSTM", "Naive"), ("LSTM", "RNN")):
            stat, p = dm_test(actuals, preds[a], preds[b])
            print(f"Diebold-Mariano {a} vs {b}: stat={stat:+.2f}, p={p:.3f}  (stat<0 favours {a})")

        all_rnn_forecasts[ticker] = list(np.mean(forecasts["RNN"], axis=0))
        all_lstm_forecasts[ticker] = list(np.mean(forecasts["LSTM"], axis=0))
        all_recent_actuals[ticker] = close[end - SEQ_LEN : end]
        all_rnn_sens[ticker] = np.mean(sens["RNN"], axis=0)
        all_lstm_sens[ticker] = np.mean(sens["LSTM"], axis=0)

    plot_test_predictions(valid_tickers, all_actuals, all_rnn_preds, all_lstm_preds, all_metrics)
    plot_forecast(valid_tickers, all_recent_actuals, all_rnn_forecasts, all_lstm_forecasts)
    plot_metrics(valid_tickers, all_metrics)
    plot_residuals(valid_tickers, all_actuals, all_rnn_preds, all_lstm_preds)
    plot_sensitivity_heatmap(valid_tickers, all_rnn_sens, all_lstm_sens)

    aligned_len = min(len(all_actuals[t]) for t in valid_tickers)
    aligned_rnn_preds = {t: all_rnn_preds[t][:aligned_len] for t in valid_tickers}
    aligned_lstm_preds = {t: all_lstm_preds[t][:aligned_len] for t in valid_tickers}
    aligned_actuals = {t: all_actuals[t][:aligned_len] for t in valid_tickers}

    n_days = aligned_len - 1
    if n_days < 1:
        raise RuntimeError("Not enough aligned test days to run portfolio simulation.")

    rnn_portfolio, rnn_holdings, rnn_switches = simulate_portfolio(
        aligned_rnn_preds, aligned_actuals, n_days=n_days, initial_capital=INITIAL_CAPITAL
    )
    lstm_portfolio, lstm_holdings, lstm_switches = simulate_portfolio(
        aligned_lstm_preds, aligned_actuals, n_days=n_days, initial_capital=INITIAL_CAPITAL
    )
    bah_portfolio = compute_bah_portfolio(aligned_actuals, n_days=n_days, initial_capital=INITIAL_CAPITAL)

    plot_portfolio_growth(rnn_portfolio, lstm_portfolio, bah_portfolio, rnn_holdings, lstm_holdings)

    print_summary(
        rnn_portfolio,
        lstm_portfolio,
        bah_portfolio,
        rnn_switches,
        lstm_switches,
        rnn_holdings,
        lstm_holdings,
    )
    print("\nSaved plots:")
    print(" - plot_01_loss_curves_{ticker}.png")
    print(" - plot_02_test_predictions.png")
    print(" - plot_03_forecast.png")
    print(" - plot_04_metrics.png")
    print(" - plot_05_residuals.png")
    print(" - plot_06_sensitivity_heatmap.png")
    print(" - plot_07_portfolio_growth.png")


if __name__ == "__main__":
    main()
