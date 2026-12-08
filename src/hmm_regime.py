"""Gaussian HMM regime filter fit only on the bars it is given.

Prediction uses the forward filter, so the label at bar ``t`` depends only on
observations through ``t``. States are renamed after the fit by in-sample
volatility, then return, so a raw index of 0 is not assumed to be low vol.
``hmmlearn`` is used when requested and installed. Otherwise a diagonal,
variance-floored EM with several restarts is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REGIME_NAMES = ("LOW_VOL_RANGE", "TREND_DRIFT", "HIGH_VOL_CHOP")


@dataclass(frozen=True)
class HmmConfig:
    n_states: int = 3
    vol_window: int = 20
    n_iter: int = 40
    n_restarts: int = 4
    random_state: int = 42
    var_floor: float = 1e-2
    allowed_regimes: tuple[str, ...] = ("TREND_DRIFT", "LOW_VOL_RANGE")
    backend: str = "auto"

    def __post_init__(self) -> None:
        if self.n_states < 2:
            raise ValueError("n_states must be >= 2")
        if self.vol_window < 2 or self.n_iter < 1 or self.n_restarts < 1:
            raise ValueError("vol_window, n_iter, and n_restarts must be positive")
        if self.var_floor <= 0:
            raise ValueError("var_floor must be positive")
        if self.backend not in {"auto", "numpy", "hmmlearn"}:
            raise ValueError("backend must be auto, numpy, or hmmlearn")


def order_states(vols: list[float], returns: list[float]) -> dict[int, str]:
    """Map raw state ids to stable names. Lowest in-sample vol is LOW_VOL_RANGE."""

    order = sorted(range(len(vols)), key=lambda state: (vols[state], returns[state], state))
    labels: dict[int, str] = {}
    last = len(order) - 1
    for rank, state in enumerate(order):
        if rank == 0:
            name = REGIME_NAMES[0]
        elif rank == last:
            name = REGIME_NAMES[2]
        elif len(order) == 3:
            name = REGIME_NAMES[1]
        else:
            name = f"REGIME_{rank}"
        labels[int(state)] = name
    return labels


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(values, axis=axis)
    span = np.exp(values - np.expand_dims(peak, axis=axis))
    total = np.sum(span, axis=axis)
    return peak + np.log(np.maximum(total, 1e-300))


class MarketRegimeHMM:
    """Three-feature diagonal Gaussian HMM: return, bar range, rolling volatility."""

    def __init__(self, cfg: HmmConfig | None = None):
        self.cfg = cfg or HmmConfig()
        self.means_: np.ndarray | None = None
        self.covars_: np.ndarray | None = None
        self.transmat_: np.ndarray | None = None
        self.startprob_: np.ndarray | None = None
        self.state_to_label: dict[int, str] = {}
        self.backend_used: str = "none"
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None

    @staticmethod
    def build_features(df: pd.DataFrame, vol_window: int = 20) -> pd.DataFrame:
        close = df["close"].astype(float)
        returns = close.pct_change().fillna(0.0)
        bar_range = ((df["high"].astype(float) - df["low"].astype(float)) / close.replace(0, np.nan)).fillna(0.0)
        rolling_vol = returns.rolling(vol_window, min_periods=1).std().fillna(0.0)
        return pd.DataFrame({"ret": returns, "hl_range": bar_range, "roll_vol": rolling_vol}, index=df.index)

    def _standardize(self, features: np.ndarray, fit: bool) -> np.ndarray:
        if fit or self._feat_mean is None or self._feat_std is None:
            self._feat_mean = features.mean(axis=0)
            scale = features.std(axis=0)
            self._feat_std = np.where(scale < 1e-8, 1.0, scale)
        return (features - self._feat_mean) / self._feat_std

    def fit(self, train_df: pd.DataFrame) -> MarketRegimeHMM:
        features = self.build_features(train_df, self.cfg.vol_window)
        raw = features.to_numpy(dtype=float)
        if len(raw) < max(30, self.cfg.n_states * 10):
            self.state_to_label = {0: "TREND_DRIFT"}
            self.backend_used = "fallback"
            self.means_ = None
            return self

        scaled = self._standardize(raw, fit=True)
        fitted = None
        if self.cfg.backend in {"auto", "hmmlearn"}:
            fitted = _fit_hmmlearn(scaled, self.cfg)
        if fitted is None:
            fitted = _fit_numpy_hmm(scaled, self.cfg)
            self.backend_used = "numpy"
        else:
            self.backend_used = "hmmlearn"

        self.means_, self.covars_, self.transmat_, self.startprob_, responsibilities = fitted
        hard = responsibilities.argmax(axis=1)
        vols: list[float] = []
        rets: list[float] = []
        roll_vol = features["roll_vol"].to_numpy(dtype=float)
        returns = features["ret"].to_numpy(dtype=float)
        for state in range(self.cfg.n_states):
            mask = hard == state
            if mask.any():
                vols.append(float(roll_vol[mask].mean()))
                rets.append(float(returns[mask].mean()))
            else:
                vols.append(float(self.means_[state, 2] * self._feat_std[2] + self._feat_mean[2]))
                rets.append(float(self.means_[state, 0] * self._feat_std[0] + self._feat_mean[0]))
        self.state_to_label = order_states(vols, rets)
        return self

    def predict_regimes(self, df: pd.DataFrame) -> pd.Series:
        """Causal regime labels. Bar ``t`` does not use bars after ``t``."""

        if self.means_ is None or not self.state_to_label or self._feat_mean is None:
            return pd.Series(["TREND_DRIFT"] * len(df), index=df.index, name="hmm_regime")
        features = self.build_features(df, self.cfg.vol_window)
        scaled = self._standardize(features.to_numpy(dtype=float), fit=False)
        raw_states, _probs = causal_forward_filter(
            scaled,
            self.startprob_,
            self.transmat_,
            self.means_,
            self.covars_,
        )
        labels = [self.state_to_label.get(int(state), "TREND_DRIFT") for state in raw_states]
        return pd.Series(labels, index=df.index, name="hmm_regime")


def _scalar_logsumexp(values: np.ndarray) -> float:
    peak = float(np.max(values))
    return peak + float(np.log(np.sum(np.exp(values - peak))))


def _diag_gaussian_log_likelihood(observation: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    """Log P(x_t | z_t = k) for each state. ``covars`` is diagonal, shape (states, features)."""

    variance = np.maximum(covars, 1e-6)
    diff = observation[None, :] - means
    log_det = np.sum(np.log(2.0 * np.pi * variance), axis=1)
    quad = np.sum((diff * diff) / variance, axis=1)
    return -0.5 * (log_det + quad)


def causal_forward_filter(
    features: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Filtered state at bar t, P(z_t | x_1:t). Later bars are not read.

    This is the decoder used for out-of-sample regime labels. It is not Viterbi.
    """

    n_samples = int(features.shape[0])
    n_states = int(means.shape[0])
    log_start = np.log(np.maximum(startprob, 1e-12))
    log_trans = np.log(np.maximum(transmat, 1e-12))
    filtered_probs = np.zeros((n_samples, n_states), dtype=float)
    filtered_states = np.zeros(n_samples, dtype=int)
    log_alpha_prev = np.zeros(n_states, dtype=float)
    for time in range(n_samples):
        log_emit = _diag_gaussian_log_likelihood(features[time], means, covars)
        if time == 0:
            log_alpha = log_start + log_emit
        else:
            log_pred = np.array(
                [_scalar_logsumexp(log_alpha_prev + log_trans[:, state]) for state in range(n_states)]
            )
            log_alpha = log_pred + log_emit
        log_alpha_norm = log_alpha - _scalar_logsumexp(log_alpha)
        probs = np.exp(log_alpha_norm)
        filtered_probs[time] = probs
        filtered_states[time] = int(np.argmax(probs))
        log_alpha_prev = log_alpha_norm
    return filtered_states, filtered_probs


def _log_emit(features: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    variances = np.maximum(variances, 1e-8)
    diff = features[:, None, :] - means[None, :, :]
    quad = np.sum(diff * diff / variances[None, :, :], axis=2)
    log_det = np.sum(np.log(2.0 * np.pi * variances), axis=1)
    return -0.5 * (quad + log_det[None, :])


def _filtered_posteriors(
    features: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    log_emit = _log_emit(features, means, variances)
    log_start = np.log(np.maximum(startprob, 1e-300))
    log_trans = np.log(np.maximum(transmat, 1e-300))
    count, states = log_emit.shape
    log_alpha = np.empty((count, states))
    log_alpha[0] = log_start + log_emit[0]
    for time in range(1, count):
        mixed = log_alpha[time - 1][:, None] + log_trans
        log_alpha[time] = log_emit[time] + _logsumexp(mixed, axis=0)
    normalizer = _logsumexp(log_alpha, axis=1)
    return np.exp(log_alpha - normalizer[:, None])


def _forward_backward(
    features: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    log_emit = _log_emit(features, means, variances)
    log_start = np.log(np.maximum(startprob, 1e-300))
    log_trans = np.log(np.maximum(transmat, 1e-300))
    count, states = log_emit.shape
    log_alpha = np.empty((count, states))
    log_beta = np.zeros((count, states))
    log_alpha[0] = log_start + log_emit[0]
    for time in range(1, count):
        mixed = log_alpha[time - 1][:, None] + log_trans
        log_alpha[time] = log_emit[time] + _logsumexp(mixed, axis=0)
    for time in range(count - 2, -1, -1):
        mixed = log_trans + (log_emit[time + 1] + log_beta[time + 1])[None, :]
        log_beta[time] = _logsumexp(mixed, axis=1)
    log_gamma = log_alpha + log_beta
    log_gamma -= _logsumexp(log_gamma, axis=1)[:, None]
    gamma = np.exp(log_gamma)

    xi = np.zeros((count - 1, states, states))
    for time in range(count - 1):
        log_xi = (
            log_alpha[time][:, None]
            + log_trans
            + log_emit[time + 1][None, :]
            + log_beta[time + 1][None, :]
        )
        log_xi -= _logsumexp(log_xi.reshape(-1), axis=0)
        xi[time] = np.exp(log_xi)
    log_likelihood = float(_logsumexp(log_alpha[-1], axis=0))
    return gamma, xi, log_likelihood


def _fit_numpy_hmm(
    features: np.ndarray,
    cfg: HmmConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    for restart in range(cfg.n_restarts):
        try:
            means, variances, transmat, startprob = _initialize(features, cfg, cfg.random_state + restart)
            last_ll = -np.inf
            gamma = np.full((len(features), cfg.n_states), 1.0 / cfg.n_states)
            log_likelihood = -np.inf
            for step in range(cfg.n_iter):
                gamma, xi, log_likelihood = _forward_backward(features, startprob, transmat, means, variances)
                if not np.isfinite(log_likelihood):
                    break
                weights = gamma.sum(axis=0) + 1e-6
                means = (gamma.T @ features) / weights[:, None]
                deviation = features[:, None, :] - means[None, :, :]
                variances = (gamma[:, :, None] * deviation * deviation).sum(axis=0) / weights[:, None]
                variances = np.maximum(variances, cfg.var_floor)
                startprob = np.maximum(gamma[0], 1e-6)
                startprob = startprob / startprob.sum()
                if len(features) > 1:
                    transitions = xi.sum(axis=0)
                    transmat = transitions / np.maximum(transitions.sum(axis=1, keepdims=True), 1e-8)
                if step > 2 and log_likelihood < last_ll - 1e-6:
                    break
                last_ll = log_likelihood
            if not np.isfinite(log_likelihood):
                continue
            if best is None or log_likelihood > best[0]:
                best = (log_likelihood, means.copy(), variances.copy(), transmat.copy(), startprob.copy(), gamma.copy())
        except (FloatingPointError, ValueError, ZeroDivisionError):
            continue
    if best is None:
        means, variances, transmat, startprob = _initialize(features, cfg, cfg.random_state)
        gamma = np.full((len(features), cfg.n_states), 1.0 / cfg.n_states)
        best = (-np.inf, means, variances, transmat, startprob, gamma)
    assert best is not None
    _, means, variances, transmat, startprob, gamma = best
    return means, variances, transmat, startprob, gamma


def _initialize(
    features: np.ndarray,
    cfg: HmmConfig,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    count, width = features.shape
    states = cfg.n_states
    score = features[:, min(2, width - 1)] + rng.normal(0.0, 0.05, size=count)
    edges = np.quantile(score, np.linspace(0.0, 1.0, states + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    owners = np.clip(np.digitize(score, edges[1:-1]), 0, states - 1)
    means = np.zeros((states, width))
    variances = np.ones((states, width))
    global_var = np.maximum(features.var(axis=0), cfg.var_floor)
    for state in range(states):
        chosen = features[owners == state]
        if len(chosen) < 2:
            chosen = features[rng.choice(count, size=min(count, max(2, count // states)), replace=False)]
        means[state] = chosen.mean(axis=0)
        variances[state] = np.maximum(chosen.var(axis=0), cfg.var_floor)
        if not np.isfinite(variances[state]).all():
            variances[state] = global_var
    transmat = np.full((states, states), 0.05 / max(states - 1, 1))
    np.fill_diagonal(transmat, 0.95)
    transmat = transmat / transmat.sum(axis=1, keepdims=True)
    startprob = np.full(states, 1.0 / states)
    return means, variances, transmat, startprob


def _fit_hmmlearn(
    features: np.ndarray,
    cfg: HmmConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        if cfg.backend == "hmmlearn":
            raise ImportError("hmmlearn is not installed. Use backend='numpy' or 'auto'.") from None
        return None

    best = None
    best_score = -np.inf
    for restart in range(cfg.n_restarts):
        model = GaussianHMM(
            n_components=cfg.n_states,
            covariance_type="diag",
            n_iter=cfg.n_iter,
            random_state=cfg.random_state + restart,
            min_covar=cfg.var_floor,
        )
        try:
            model.fit(features)
            if not np.isfinite(model.transmat_).all() or not np.allclose(model.transmat_.sum(axis=1), 1.0):
                continue
            score = float(model.score(features))
        except ValueError:
            continue
        if not np.isfinite(score):
            continue
        if score > best_score:
            best_score = score
            best = model
    if best is None:
        return None
    variances = np.array(best.covars_, dtype=float)
    if variances.ndim == 3:
        variances = np.diagonal(variances, axis1=1, axis2=2)
    variances = np.maximum(variances, cfg.var_floor)
    responsibilities = best.predict_proba(features)
    return (
        np.array(best.means_, dtype=float),
        variances,
        np.array(best.transmat_, dtype=float),
        np.array(best.startprob_, dtype=float),
        np.array(responsibilities, dtype=float),
    )
