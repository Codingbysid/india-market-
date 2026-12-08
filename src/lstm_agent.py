"""Causal sequence agent for the Sahu-style majority vote.

The network is a one-layer LSTM when PyTorch is installed. Otherwise a
deterministic logistic model scores the mean of the same causal window, so
tests do not need PyTorch. Fit uses only the training fold. Bar ``t`` is
scored from bars ``t - seq_len + 1`` through ``t``. The training label is the
next bar's direction, and that last unlabeled row is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LstmAgentConfig:
    seq_len: int = 16
    hidden_size: int = 16
    epochs: int = 10
    lr: float = 0.01
    prob_threshold: float = 0.55
    seed: int = 42
    backend: str = "auto"

    def __post_init__(self) -> None:
        if self.seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        if self.hidden_size < 1 or self.epochs < 1:
            raise ValueError("hidden_size and epochs must be >= 1")
        if not 0.5 <= self.prob_threshold < 1.0:
            raise ValueError("prob_threshold must lie in [0.5, 1)")
        if self.backend not in {"auto", "numpy", "torch"}:
            raise ValueError("backend must be auto, numpy, or torch")


class LstmSignalAgent:
    """Predict LONG (+1), SHORT (-1), or FLAT (0) from a causal feature window."""

    def __init__(self, cfg: LstmAgentConfig | None = None):
        self.cfg = cfg or LstmAgentConfig()
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._model = None
        self._weights: np.ndarray | None = None
        self.backend_used: str = "none"

    @staticmethod
    def _extract_features(df: pd.DataFrame) -> np.ndarray:
        """Normalized technical features. Each row uses only that bar and earlier bars."""

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        ret1 = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)

        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        rsi = (100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))).fillna(50.0) / 100.0

        macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        hist = macd - macd.ewm(span=9, adjust=False).mean()
        macd_hist = (hist / close.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        prev = close.shift(1)
        true_range = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
        atr_pct = (true_range.rolling(14, min_periods=1).mean() / close.replace(0.0, np.nan)).fillna(0.0)

        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
        plus_s = plus_dm.rolling(14, min_periods=1).mean()
        minus_s = minus_dm.rolling(14, min_periods=1).mean()
        adx = ((plus_s - minus_s).abs() / (plus_s + minus_s).replace(0.0, np.nan)).fillna(0.0)

        mid = close.rolling(20, min_periods=1).mean()
        width = close.rolling(20, min_periods=1).std(ddof=0).fillna(0.0)
        upper = mid + 2.0 * width
        lower = mid - 2.0 * width
        percent_b = ((close - lower) / (upper - lower).replace(0.0, np.nan)).fillna(0.5)

        highest = high.rolling(14, min_periods=1).max()
        lowest = low.rolling(14, min_periods=1).min()
        williams = ((highest - close) / (highest - lowest).replace(0.0, np.nan)).fillna(0.5)

        return np.column_stack([ret1, rsi, macd_hist, adx, atr_pct, percent_b, williams]).astype(float)

    def _scale(self, features: np.ndarray, fit: bool) -> np.ndarray:
        if fit:
            self._mean = np.mean(features, axis=0)
            std = np.std(features, axis=0)
            self._std = np.where(std < 1e-8, 1.0, std)
        if self._mean is None or self._std is None:
            raise RuntimeError("call fit before scaling unseen bars")
        return (features - self._mean) / self._std

    @staticmethod
    def _window_means(features: np.ndarray, seq_len: int) -> np.ndarray:
        """Mean of bars [t - seq_len + 1, t]. Earlier rows stay zero and are not scored."""

        out = np.zeros_like(features)
        for end in range(seq_len - 1, len(features)):
            out[end] = features[end - seq_len + 1 : end + 1].mean(axis=0)
        return out

    def fit(self, train_df: pd.DataFrame) -> "LstmSignalAgent":
        raw = self._extract_features(train_df)
        next_up = (train_df["close"].shift(-1) > train_df["close"]).astype(float).fillna(0.0).to_numpy()
        # The final bar has no known next-bar label, so it never enters the loss.
        scaled = self._scale(raw[:-1], fit=True)
        labels = next_up[:-1]
        seq_len = self.cfg.seq_len
        if len(scaled) <= seq_len + 5:
            self.backend_used = "none"
            return self

        ends = np.arange(seq_len - 1, len(scaled))
        windows = np.stack([scaled[end - seq_len + 1 : end + 1] for end in ends])
        targets = labels[ends]
        use_torch = self.cfg.backend in {"auto", "torch"}
        if use_torch:
            try:
                self._fit_torch(windows, targets)
                self.backend_used = "torch"
                return self
            except ImportError:
                if self.cfg.backend == "torch":
                    raise
        self._fit_numpy(windows.mean(axis=1), targets)
        self.backend_used = "numpy"
        return self

    def _fit_torch(self, windows: np.ndarray, targets: np.ndarray) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.cfg.seed)

        class _TinyLSTM(nn.Module):
            def __init__(self, in_dim: int, hid: int):
                super().__init__()
                self.lstm = nn.LSTM(in_dim, hid, batch_first=True)
                self.head = nn.Linear(hid, 1)

            def forward(self, batch):
                out, _ = self.lstm(batch)
                return self.head(out[:, -1, :]).squeeze(-1)

        model = _TinyLSTM(windows.shape[2], self.cfg.hidden_size)
        opt = torch.optim.Adam(model.parameters(), lr=self.cfg.lr)
        loss_fn = nn.BCEWithLogitsLoss()
        x_t = torch.tensor(windows, dtype=torch.float32)
        y_t = torch.tensor(targets, dtype=torch.float32)
        model.train()
        for _ in range(self.cfg.epochs):
            opt.zero_grad()
            loss = loss_fn(model(x_t), y_t)
            loss.backward()
            opt.step()
        model.eval()
        self._model = model
        self._weights = None

    def _fit_numpy(self, window_means: np.ndarray, targets: np.ndarray) -> None:
        rng = np.random.default_rng(self.cfg.seed)
        weights = rng.normal(0.0, 0.01, size=window_means.shape[1])
        for _ in range(max(self.cfg.epochs, 1) * 20):
            scores = window_means @ weights
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))
            grad = window_means.T @ (probs - targets) / len(targets)
            weights -= self.cfg.lr * (grad + 0.01 * weights)
        self._weights = weights
        self._model = None

    def predict_votes(self, df: pd.DataFrame) -> pd.Series:
        """Score each bar from its own trailing window. Future bars are not read."""

        votes = np.zeros(len(df), dtype=int)
        if self._mean is None or self.backend_used == "none":
            return pd.Series(votes, index=df.index, name="vote_lstm")

        scaled = self._scale(self._extract_features(df), fit=False)
        seq_len = self.cfg.seq_len
        threshold = self.cfg.prob_threshold
        if self._model is not None:
            import torch

            self._model.eval()
            with torch.no_grad():
                for end in range(seq_len - 1, len(scaled)):
                    window = torch.tensor(scaled[end - seq_len + 1 : end + 1][None, :, :], dtype=torch.float32)
                    prob = float(torch.sigmoid(self._model(window)).item())
                    votes[end] = _ternary(prob, threshold)
        elif self._weights is not None:
            means = self._window_means(scaled, seq_len)
            scores = means @ self._weights
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))
            for end in range(seq_len - 1, len(scaled)):
                votes[end] = _ternary(float(probs[end]), threshold)
        return pd.Series(votes, index=df.index, name="vote_lstm")


def _ternary(prob: float, threshold: float) -> int:
    if prob >= threshold:
        return 1
    if prob <= 1.0 - threshold:
        return -1
    return 0
