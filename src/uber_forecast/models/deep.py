"""Sequence model: stacked LSTM over rolling windows of engineered features."""

from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .base import Forecaster


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 32, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def make_windows(values: np.ndarray, window: int) -> np.ndarray:
    """Stack overlapping windows; row i ends at observation i + window - 1."""
    idx = np.arange(window)[None, :] + np.arange(len(values) - window + 1)[:, None]
    return values[idx]


class LSTMForecaster(Forecaster):
    """LSTM on standardised feature windows with early stopping.

    The last ``val_fraction`` of training windows is held out chronologically
    for early stopping. The target is standardised and mapped back after
    prediction. Features before the forecast date are kept so that the first
    forecast of each block has a full look-back window.
    """

    name = "LSTM"

    def __init__(
        self,
        window: int = 30,
        features: list[str] | None = None,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.2,
        epochs: int = 80,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 10,
        val_fraction: float = 0.15,
        refit_every: int | None = 63,
        seed: int = 42,
    ):
        self.window = window
        self.features = features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience
        self.val_fraction = val_fraction
        self.refit_every = refit_every
        self.seed = seed
        self.history_: list[float] = []

    def _scale(self, X: pd.DataFrame) -> np.ndarray:
        return ((X[self.columns_].to_numpy(dtype=np.float32) - self.mu_) / self.sigma_).astype(np.float32)

    def fit(self, X, y, returns):
        set_seed(self.seed)
        torch.set_num_threads(2)
        X = X[self.features] if self.features else X
        self.columns_ = list(X.columns)
        self.mu_ = X.to_numpy(dtype=np.float32).mean(axis=0)
        self.sigma_ = X.to_numpy(dtype=np.float32).std(axis=0) + 1e-8
        self.y_mu_, self.y_sigma_ = float(y.mean()), float(y.std())
        self.train_X_ = X.copy()

        seqs = make_windows(self._scale(X), self.window)
        targets = ((y.to_numpy(dtype=np.float32) - self.y_mu_) / self.y_sigma_)[self.window - 1 :]
        n_val = max(int(len(seqs) * self.val_fraction), 1)
        x_tr, y_tr = torch.from_numpy(seqs[:-n_val]), torch.from_numpy(targets[:-n_val])
        x_va, y_va = torch.from_numpy(seqs[-n_val:]), torch.from_numpy(targets[-n_val:])

        self.net_ = LSTMRegressor(len(self.columns_), self.hidden_size, self.num_layers, self.dropout)
        optimiser = torch.optim.AdamW(self.net_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_fn = nn.HuberLoss(delta=1.0)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=self.batch_size, shuffle=True)

        best_loss, best_state, wait = np.inf, None, 0
        self.history_ = []
        for _ in range(self.epochs):
            self.net_.train()
            for xb, yb in loader:
                optimiser.zero_grad()
                loss = loss_fn(self.net_(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                optimiser.step()
            self.net_.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.net_(x_va), y_va))
            self.history_.append(val_loss)
            if val_loss < best_loss - 1e-5:
                best_loss, best_state, wait = val_loss, copy.deepcopy(self.net_.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.history_)) + 1
        return self

    def predict(self, X, returns):
        context = pd.concat([self.train_X_, X[self.columns_]])
        context = context[~context.index.duplicated(keep="last")].sort_index()
        scaled = self._scale(context)
        positions = context.index.get_indexer(X.index)
        seqs = np.stack([scaled[p - self.window + 1 : p + 1] for p in positions])
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.from_numpy(seqs)).numpy()
        return out * self.y_sigma_ + self.y_mu_
