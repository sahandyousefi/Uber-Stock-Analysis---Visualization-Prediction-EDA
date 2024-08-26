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
    idx = np.arange(window)[None, :] + np.arange(len(values) - window + 1)[:, None]
    return values[idx]


class LSTMForecaster(Forecaster):

    name = "LSTM"

    def __init__(
        self,
        window: int = 30,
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
