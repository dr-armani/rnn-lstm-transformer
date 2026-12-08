
# Daniel Armani, PhD : April, 2025

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt

print(f"Pandas version: {pd.__version__}")
print(f"Seaborn version: {sns.__version__}")
print(f"Matplotlib version: {matplotlib.__version__}")

import copy
import math
import yfinance as yf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import norm

from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print(f"Torch version: {torch.__version__}")

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(device)

import random
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(2025)

# Tickers we want to analyze
tickers = ['AAPL', 'MSFT', 'GOOGL']

# Robustness: each model is trained once per seed (the seed-average is its forecast),
# on walk-forward folds: the last 30% of days split into n_folds test blocks, each
# predicted by models trained on every day before it (expanding window)
seeds = [2025, 2026, 2027]
n_folds = 3
test_fraction = 0.3

# Fixed time range so runs are reproducible (about 4 years of data)
start_date, end_date = '2022-01-01', '2026-01-01'

# Create dictionary to store stock data
# auto_adjust=True: Close, High and Low are all split/dividend-adjusted consistently
stock_data = {}
for ticker in tickers:
    stock_data[ticker] = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False)
    if isinstance(stock_data[ticker].columns, pd.MultiIndex):
        stock_data[ticker].columns = stock_data[ticker].columns.get_level_values(0)
    print(f"Downloaded {len(stock_data[ticker])} rows of data for {ticker}")
    print(f"Available columns: {list(stock_data[ticker].columns)}")

# Dataset class for time series data
class StockDataset(Dataset):
    def __init__(self, data, sequence_length):
        self.data = data
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.data) - self.sequence_length

    def __getitem__(self, index):
        x = self.data[index:index+self.sequence_length]
        y = self.data[index+self.sequence_length, 0]  # Predict only closing price
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout_rate)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Initialize hidden state and cell state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagate the LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Get the output from the last time step
        out = self.fc(out[:, -1, :])
        return out

# Positional Encoding for Transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        # Create positional encoding
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register buffer (not a parameter, but should be saved and restored in state_dict)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

# Transformer Model
class TransformerModel(nn.Module):
    def __init__(self, feature_size, d_model, nhead, num_layers, dropout=0.1):
        super(TransformerModel, self).__init__()

        # Feature embedding
        self.embedding = nn.Linear(feature_size, d_model)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model)

        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model*4,
            dropout=dropout,
            batch_first=True
        )

        # Transformer encoder
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output layer
        self.output_layer = nn.Linear(d_model, 1)

        # Initialize parameters
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src):
        # Linear embedding
        src = self.embedding(src)

        # Add positional encoding
        src = self.positional_encoding(src)

        # Transformer encoder
        output = self.transformer_encoder(src)

        # Get the output from the last time step
        output = self.output_layer(output[:, -1, :])

        return output

# Data preparation function:

def fold_bounds(n):
    # (start, end) of each walk-forward test block within the last test_fraction of n rows
    edges = np.linspace(int(n * (1 - test_fraction)), n, n_folds + 1).astype(int)
    return list(zip(edges[:-1], edges[1:]))

def prepare_data(ticker, sequence_length, start, end, include_features=False):
    # One fold: train = rows [:start], test targets = rows [start:end] (plus sequence_length rows of context)
    try:
        # Close must come first (prediction target), then High and Low (see predict_future)
        features = ['Close', 'High', 'Low', 'Volume'] if include_features else ['Close']
        data = stock_data[ticker][features].dropna().values

        # Scale each column (incl. Volume) with min/max from the training period only (no test leakage)
        scaler = MinMaxScaler(feature_range=(0, 1)).fit(data[:start])
        data_scaled = scaler.transform(data)

        # Split the data into train and test sets
        train_data = data_scaled[:start]
        test_data = data_scaled[start-sequence_length:end]

        print(f"Training data size: {len(train_data)}")
        print(f"Testing data size: {len(test_data) - sequence_length}")

        return train_data, test_data, scaler

    except Exception as e:
        print(f"Error preparing data for {ticker}: {e}")
        print(f"Available columns: {list(stock_data[ticker].columns)}")
        raise

# Training function:

def train_model(model, train_loader, val_loader, epochs=500, learning_rate=0.001):

    model = model.to(device)

    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    train_losses, val_losses = [], []
    best = (np.inf, 0, None)  # (val loss, epoch, weights)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data, target in train_loader:

            # Move data to device
            data, target = data.to(device), target.to(device)

            # Forward pass
            output = model(data)
            loss = criterion(output, target.unsqueeze(1))

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Validation loss (held-out tail of the training period)
        model.eval()
        with torch.no_grad():
            val_loss = np.mean([criterion(model(x.to(device)), y.to(device).unsqueeze(1)).item() for x, y in val_loader])
        val_losses.append(val_loss)
        if val_loss < best[0]:
            best = (val_loss, epoch + 1, copy.deepcopy(model.state_dict()))

        if (epoch+1) % 50 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Train: {avg_loss:.4f} | Val: {val_loss:.4f}')

    # Model selection: restore the weights with the lowest validation loss
    model.load_state_dict(best[2])
    print(f'Restored best-val weights from epoch {best[1]}')
    return train_losses, val_losses

# Evaluation and Prediction Function:

def evaluate_model(model, test_loader, scaler, feature_idx=0):
    model.eval()
    predictions = []
    actual_values = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            predictions.extend(output.cpu().numpy().flatten())
            actual_values.extend(target.cpu().numpy().flatten())

    # If using multi-feature data, we need to format for inverse transform
    if scaler.n_features_in_ > 1:
        # Create a dummy array with zeros
        dummy = np.zeros((len(predictions), scaler.n_features_in_))
        # Put predictions in the right column (usually first column for closing price)
        dummy[:, feature_idx] = predictions
        # Inverse transform
        predictions = scaler.inverse_transform(dummy)[:, feature_idx]

        # Do the same for actual values
        dummy = np.zeros((len(actual_values), scaler.n_features_in_))
        dummy[:, feature_idx] = actual_values
        actual_values = scaler.inverse_transform(dummy)[:, feature_idx]
    else:
        # Scale predictions back to original scale
        predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
        actual_values = scaler.inverse_transform(np.array(actual_values).reshape(-1, 1)).flatten()

    # Calculate metrics
    mse = mean_squared_error(actual_values, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual_values, predictions)

    return predictions, actual_values, {'mse': mse, 'rmse': rmse, 'mae': mae}

def predict_future(model, last_sequence, scaler, steps=30):
    model.eval()
    future_predictions = []
    curr_sequence = last_sequence.copy()
    n_price = min(3, scaler.n_features_in_)  # Close, High, Low are the first columns

    for _ in range(steps):
        with torch.no_grad():
            x = torch.tensor(curr_sequence, dtype=torch.float32).unsqueeze(0).to(device)
            pred = model(x).cpu().item()

        # Back to USD (MinMax: x_scaled = x * scale_ + min_)
        actual_pred = (pred - scaler.min_[0]) / scaler.scale_[0]

        # Next row: Close = High = Low = forecast (keeps High >= Close >= Low); Volume held at last value
        new_row = curr_sequence[-1].copy()
        new_row[:n_price] = actual_pred * scaler.scale_[:n_price] + scaler.min_[:n_price]
        curr_sequence = np.vstack([curr_sequence[1:], new_row])

        future_predictions.append(actual_pred)

    return future_predictions

def dm_test(actuals, p1, p2):
    """Diebold-Mariano test, squared-error loss, 1-step horizon. stat < 0: p1 is more accurate."""
    d = (actuals - p1) ** 2 - (actuals - p2) ** 2
    stat = d.mean() / np.sqrt(d.var(ddof=1) / len(d))
    return stat, 2 * norm.sf(abs(stat))

# Comparison (2 models) X (3 stocks), over walk-forward folds X seeds:

def regression_metrics(actuals, preds):
    mse = mean_squared_error(actuals, preds)
    return {'mse': mse, 'rmse': np.sqrt(mse), 'mae': mean_absolute_error(actuals, preds)}

def compare_models_for_stock(ticker, sequence_length=60, epochs=150, batch_size=32):
    try:
        print(f"\n=== Training models for {ticker} ===")
        names = ('lstm', 'transformer')
        actual_parts, naive_parts = [], []
        seed_parts = {(m, s): [] for m in names for s in seeds}
        futures = {m: [] for m in names}
        losses = {}

        n = len(stock_data[ticker][['Close', 'High', 'Low', 'Volume']].dropna())
        for k, (start, end) in enumerate(fold_bounds(n), 1):
            # Features: Close, High, Low, Volume
            train_data, test_data, scaler = prepare_data(ticker, sequence_length, start, end, include_features=True)
            feature_size = train_data.shape[1]

            # Hold out the last 20% of the training period for validation / model selection
            val_split = int(len(train_data) * 0.8)

            # Create dataloaders
            train_loader = DataLoader(StockDataset(train_data[:val_split], sequence_length), batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(StockDataset(train_data[val_split-sequence_length:], sequence_length), batch_size=batch_size, shuffle=False)
            test_loader = DataLoader(StockDataset(test_data, sequence_length), batch_size=batch_size, shuffle=False)

            # Naive persistence baseline: tomorrow's price = today's price (last row of each window)
            naive_parts.append(scaler.inverse_transform(test_data[sequence_length-1:-1])[:, 0])

            for seed in seeds:
                print(f"\n--- Fold {k}/{n_folds} (test rows {start}-{end-1}), seed {seed} ---")
                set_seed(seed)
                models = {
                    'lstm': LSTMModel(input_size=feature_size, hidden_size=64, num_layers=2, output_size=1),
                    # d_model (dimension of model) must be divisible by nhead (number of attention heads)
                    'transformer': TransformerModel(feature_size=feature_size, d_model=64, nhead=4, num_layers=2),
                }
                for m, model in models.items():
                    print(f"Training {m} model...")
                    train_losses, val_losses = train_model(model, train_loader, val_loader, epochs=epochs)
                    preds, actuals, _ = evaluate_model(model, test_loader, scaler)
                    seed_parts[m, seed].append(preds)
                    if k == n_folds:  # 30-day forecast from the last fold (most training data)
                        futures[m].append(predict_future(model, test_data[-sequence_length:], scaler, steps=30))
                        if seed == seeds[0]:
                            losses[m] = (train_losses, val_losses)
            actual_parts.append(actuals)

        # Stitch the out-of-sample folds together; a model's forecast is the mean over seeds
        actuals = np.concatenate(actual_parts)
        all_preds = {'naive': np.concatenate(naive_parts)}
        rmse_std = {}
        for m in names:
            runs = [np.concatenate(seed_parts[m, s]) for s in seeds]
            all_preds[m] = np.mean(runs, axis=0)
            rmse_std[m] = np.std([regression_metrics(actuals, r)['rmse'] for r in runs])  # luck of the draw
        metrics = {m: regression_metrics(actuals, p) for m, p in all_preds.items()}
        futures = {m: np.mean(f, axis=0) for m, f in futures.items()}

        # Compare metrics
        print(f"\n--- Out-of-sample metrics for {ticker} ({n_folds} folds, mean of {len(seeds)} seeds) ---")
        for m, v in metrics.items():
            spread = f" (± {rmse_std[m]:.4f} across seeds)" if m in rmse_std else ""
            print(f"{m:>12}: MSE {v['mse']:.4f} | RMSE {v['rmse']:.4f}{spread} | MAE {v['mae']:.4f}")

        # Is any difference statistically significant? (Diebold-Mariano)
        for a, b in (('lstm', 'naive'), ('transformer', 'naive'), ('transformer', 'lstm')):
            stat, pval = dm_test(actuals, all_preds[a], all_preds[b])
            print(f"Diebold-Mariano {a} vs {b}: stat={stat:+.2f}, p={pval:.3f}  (stat<0 favours {a})")

        # Plot training and validation losses (last fold, first seed)
        plt.figure(figsize=(12, 5))
        for m, color in (('lstm', 'blue'), ('transformer', 'red')):
            plt.plot(losses[m][0], label=f'{m.capitalize()} Train', color=color)
            plt.plot(losses[m][1], label=f'{m.capitalize()} Val', color=color, linestyle='--')
        plt.yscale('log')
        plt.title(f'{ticker} - Training vs Validation Loss (last fold, seed {seeds[0]})')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE, log scale)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        # Plot predictions
        plt.figure(figsize=(14, 7))

        # Dates for actual values and predictions
        test_dates = stock_data[ticker].index[-len(actuals):]

        # Plot actual values
        plt.plot(test_dates, actuals, label='Actual Prices', color='black')

        # Plot out-of-sample predictions (walk-forward, seed mean)
        plt.plot(test_dates, all_preds['lstm'], label='LSTM Predictions', color='blue', alpha=0.7)
        plt.plot(test_dates, all_preds['transformer'], label='Transformer Predictions', color='red', alpha=0.7)

        # Plot future predictions
        future_dates = pd.date_range(start=stock_data[ticker].index[-1] + pd.Timedelta(days=1), periods=30, freq='B')
        plt.plot(future_dates, futures['lstm'], label='LSTM 30-Day Forecast', linestyle='--', color='blue')
        plt.plot(future_dates, futures['transformer'], label='Transformer 30-Day Forecast', linestyle='--', color='red')

        plt.title(f'{ticker} - Model Comparison')
        plt.xlabel('Date')
        plt.ylabel('Price (USD)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        return {
            'naive': {'metrics': metrics['naive']},
            **{m: {'metrics': metrics[m], 'rmse_std': rmse_std[m], 'future': futures[m]} for m in names},
            'actual_values': actuals,
            'test_dates': test_dates,
            'future_dates': future_dates,
        }
    except Exception as e:
        print(f"Error in model comparison for {ticker}: {e}")
        return None

# Run comparison for each stock
results = {}
for ticker in tickers:
    try:
        results[ticker] = compare_models_for_stock(ticker, epochs=150)
    except Exception as e:
        print(f"Failed to process {ticker}: {e}")

# Process only successful results

valid_tickers = [ticker for ticker in results if results[ticker] is not None]

if valid_tickers:
    # Print summary of predictions
    print("\n=== Summary of 30-Day Stock Price Predictions ===")
    print("-----------------------------------------")

    for ticker in valid_tickers:
        current_price = float(stock_data[ticker]['Close'].iloc[-1])
        lstm_price = results[ticker]['lstm']['future'][-1]
        transformer_price = results[ticker]['transformer']['future'][-1]

        lstm_change = ((lstm_price / current_price) - 1) * 100
        transformer_change = ((transformer_price / current_price) - 1) * 100

        # Lowest test RMSE among the naive baseline and both models
        better_model = min(['naive', 'lstm', 'transformer'], key=lambda m: results[ticker][m]['metrics']['rmse']).capitalize()

        print(f"\n{ticker}:")
        print(f"  Current Price: ${current_price:.2f}")
        print(f"  LSTM Prediction (30 days): ${lstm_price:.2f} ({lstm_change:+.2f}%)")
        print(f"  Transformer Prediction (30 days): ${transformer_price:.2f} ({transformer_change:+.2f}%)")
        print(f"  Better performing model: {better_model} (lower RMSE)")

    # Create a comparative bar chart for model performance
    if len(valid_tickers) > 0:
        plt.figure(figsize=(12, 7))

        x = np.arange(len(valid_tickers))
        width = 0.27

        naive_rmse = [results[ticker]['naive']['metrics']['rmse'] for ticker in valid_tickers]
        lstm_rmse = [results[ticker]['lstm']['metrics']['rmse'] for ticker in valid_tickers]
        transformer_rmse = [results[ticker]['transformer']['metrics']['rmse'] for ticker in valid_tickers]

        plt.bar(x - width, naive_rmse, width, label='Naive', color='grey')
        # Error bars: std of single-seed RMSE across seeds
        plt.bar(x, lstm_rmse, width, yerr=[results[t]['lstm']['rmse_std'] for t in valid_tickers], capsize=3, label='LSTM')
        plt.bar(x + width, transformer_rmse, width, yerr=[results[t]['transformer']['rmse_std'] for t in valid_tickers], capsize=3, label='Transformer')

        plt.xlabel('Stock')
        plt.ylabel('RMSE (Root Mean Squared Error)')
        plt.title('Model Performance Comparison')
        plt.xticks(x, valid_tickers)
        plt.legend()
        plt.grid(True, axis='y')
        plt.tight_layout()
        plt.show()

        # Create final comparison chart for all predictions
        plt.figure(figsize=(15, 10))

        for i, ticker in enumerate(valid_tickers):
            plt.subplot(len(valid_tickers), 1, i+1)

            # Plot actual values
            plt.plot(results[ticker]['test_dates'], results[ticker]['actual_values'],
                    label='Actual', color='black')

            # Plot model forecasts
            plt.plot(results[ticker]['future_dates'], results[ticker]['lstm']['future'],
                    label='LSTM Forecast', linestyle='--', color='blue')
            plt.plot(results[ticker]['future_dates'], results[ticker]['transformer']['future'],
                    label='Transformer Forecast', linestyle='--', color='red')

            plt.title(f'{ticker}')
            plt.xlabel('Date')
            plt.ylabel('Price (USD)')
            plt.legend()
            plt.grid(True)

        plt.tight_layout()
        plt.suptitle('30-Day Stock Price Forecasts: LSTM vs Transformer', fontsize=16)
        plt.subplots_adjust(top=0.92)
        plt.show()
else:
    print("No successful model comparisons to display")

