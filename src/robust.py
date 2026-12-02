"""Huber robust regression helper shared by factor construction and the risk model.

Daily equity returns are fat-tailed (earnings gaps, trial read-outs, M&A). OLS lets a
handful of jump days dominate the estimated loadings; the Huber loss is quadratic for
small residuals and linear for large ones, bounding the influence of outliers while
retaining ~95% efficiency under Gaussian errors (epsilon = 1.35).
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor

from src.config import HUBER_ALPHA, HUBER_EPSILON, HUBER_MAX_ITER

logger = logging.getLogger(__name__)

_MIN_STD = 1e-12


@dataclass(frozen=True)
class HuberFit:
    """Coefficients on the original (unstandardized) scale plus in-sample residuals."""

    intercept: float
    coef: np.ndarray
    residuals: np.ndarray
    converged: bool

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + np.asarray(X, dtype=float) @ self.coef


def _validate(X: np.ndarray, y: np.ndarray) -> None:
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(f"Expected X of shape (T, K) and y of shape (T,), got {X.shape} and {y.shape}")
    if X.shape[0] <= X.shape[1] + 1:
        raise ValueError(f"Need more observations ({X.shape[0]}) than regressors + 1 ({X.shape[1] + 1})")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite; drop or impute missing values first")


def fit_huber(
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float = HUBER_EPSILON,
    alpha: float = HUBER_ALPHA,
    max_iter: int = HUBER_MAX_ITER,
) -> HuberFit:
    """Fit ``y = a + X b + e`` with a Huber loss.

    Inputs are standardized before fitting (daily returns are ~1e-2, which makes the
    L-BFGS tolerances and the L2 penalty scale-dependent) and the coefficients are mapped
    back to the original scale. Zero-variance regressors receive a zero coefficient.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    _validate(X, y)

    y_mean, y_std = float(y.mean()), float(y.std())
    coef = np.zeros(X.shape[1])
    if y_std < _MIN_STD:
        return HuberFit(intercept=y_mean, coef=coef, residuals=y - y_mean, converged=True)

    x_mean, x_std = X.mean(axis=0), X.std(axis=0)
    active = x_std > _MIN_STD
    Z = (X[:, active] - x_mean[active]) / x_std[active]
    zy = (y - y_mean) / y_std

    model = HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(Z, zy)

    converged = True
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            converged = False
        else:  # never swallow unrelated warnings
            warnings.warn(warning.message, warning.category, stacklevel=2)
    if not converged:
        logger.debug("HuberRegressor hit max_iter=%d (T=%d, K=%d)", max_iter, *Z.shape)

    coef[active] = model.coef_ * y_std / x_std[active]
    intercept = y_mean + y_std * float(model.intercept_) - float(coef @ x_mean)
    residuals = y - intercept - X @ coef
    return HuberFit(intercept=intercept, coef=coef, residuals=residuals, converged=converged)
