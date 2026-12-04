"""Step-A fixed-density bounded weighted Ridge QP pre-screening solver (M1-2, #7).

Given pre-evaluated linear basis-term energy contributions ``M_E`` and optional
fixed-density nuclear-force contributions ``M_F`` at converged baseline RSH
densities, solves the physically bounded, Tikhonov-regularized least-squares
problem in milliseconds and rationalizes the fitted parameters into exact
``Fraction`` values for deterministic ``MethodIR.identity`` replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True, slots=True)
class RidgeScreenResult:
    """Output of one Step-A bounded ridge linear pre-screening solve."""

    theta_float: tuple[float, ...]
    theta_exact: tuple[Fraction, ...]
    train_mae: float
    train_rmse: float
    val_mae: float | None
    val_rmse: float | None
    regularization_lambda: float


def rationalize_vector(values: np.ndarray, *, max_denominator: int = 1000) -> tuple[Fraction, ...]:
    """Convert fitted float parameters to exact bounded-denominator ``Fraction`` values."""
    return tuple(
        Fraction(float(v)).limit_denominator(max_denominator)
        for v in np.asarray(values, dtype=float)
    )


def solve_bounded_ridge(
    design_train: np.ndarray,
    target_train: np.ndarray,
    *,
    weights_train: np.ndarray | None = None,
    theta_prior: np.ndarray | None = None,
    lower_bounds: np.ndarray | None = None,
    upper_bounds: np.ndarray | None = None,
    reg_lambda: float = 1.0e-2,
    design_val: np.ndarray | None = None,
    target_val: np.ndarray | None = None,
    max_denominator: int = 1000,
) -> RidgeScreenResult:
    """Solve weighted bounded Ridge ``||W^{1/2}(X theta - y)||_2^2 + lambda ||theta - prior||_2^2``.

    Uses ``scipy.optimize.lsq_linear`` (exact trust-region reflective bounded linear
    least squares) when ``scipy`` is available, falling back to closed-form Ridge +
    projection when unbounded or when ``scipy`` is absent.
    """
    x_tr = np.asarray(design_train, dtype=np.float64)
    y_tr = np.asarray(target_train, dtype=np.float64)
    if x_tr.ndim != 2 or y_tr.ndim != 1 or x_tr.shape[0] != y_tr.shape[0]:
        raise ValueError(f"Incompatible shapes: X={x_tr.shape}, y={y_tr.shape}")
    if reg_lambda < 0.0:
        raise ValueError(f"reg_lambda must be >= 0, got {reg_lambda}")

    n_samples, n_params = x_tr.shape
    w = (
        np.ones(n_samples, dtype=np.float64)
        if weights_train is None
        else np.asarray(weights_train, dtype=np.float64)
    )
    if w.shape != (n_samples,) or np.any(w < 0.0):
        raise ValueError("weights_train must be nonnegative and match sample count")
    sqrt_w = np.sqrt(w)

    prior = (
        np.zeros(n_params, dtype=np.float64)
        if theta_prior is None
        else np.asarray(theta_prior, dtype=np.float64)
    )
    lb = (
        np.full(n_params, -np.inf, dtype=np.float64)
        if lower_bounds is None
        else np.asarray(lower_bounds, dtype=np.float64)
    )
    ub = (
        np.full(n_params, np.inf, dtype=np.float64)
        if upper_bounds is None
        else np.asarray(upper_bounds, dtype=np.float64)
    )
    if np.any(lb > ub):
        raise ValueError("lower_bounds must not exceed upper_bounds")

    # Augment system with sqrt(lambda) * I * (theta - prior) for exact Ridge objective.
    x_aug = x_tr * sqrt_w[:, None]
    y_aug = y_tr * sqrt_w
    if reg_lambda > 0.0:
        sqrt_lam = float(np.sqrt(reg_lambda))
        x_aug = np.vstack([x_aug, sqrt_lam * np.eye(n_params, dtype=np.float64)])
        y_aug = np.concatenate([y_aug, sqrt_lam * prior])

    has_bounds = bool(np.any(np.isfinite(lb)) or np.any(np.isfinite(ub)))
    if has_bounds:
        try:
            from scipy.optimize import lsq_linear

            sol = lsq_linear(x_aug, y_aug, bounds=(lb, ub), lsmr_tol="auto")
            theta = np.asarray(sol.x, dtype=np.float64)
        except ImportError:
            # Projected normal-equation fallback if scipy is not installed.
            theta, *_ = np.linalg.lstsq(x_aug, y_aug, rcond=None)
            theta = np.clip(theta, lb, ub)
    else:
        theta, *_ = np.linalg.lstsq(x_aug, y_aug, rcond=None)

    theta_exact = rationalize_vector(theta, max_denominator=max_denominator)
    theta_q = np.array([float(f) for f in theta_exact], dtype=np.float64)
    # Re-clip quantized values inside bounds in case limit_denominator rounded slightly across.
    theta_q = np.clip(theta_q, lb, ub)

    tr_err = x_tr @ theta_q - y_tr
    tr_mae = float(np.mean(np.abs(tr_err)))
    tr_rmse = float(np.sqrt(np.mean(tr_err * tr_err)))

    val_mae: float | None = None
    val_rmse: float | None = None
    if design_val is not None and target_val is not None:
        x_val = np.asarray(design_val, dtype=np.float64)
        y_val = np.asarray(target_val, dtype=np.float64)
        v_err = x_val @ theta_q - y_val
        val_mae = float(np.mean(np.abs(v_err)))
        val_rmse = float(np.sqrt(np.mean(v_err * v_err)))

    return RidgeScreenResult(
        theta_float=tuple(float(v) for v in theta),
        theta_exact=theta_exact,
        train_mae=tr_mae,
        train_rmse=tr_rmse,
        val_mae=val_mae,
        val_rmse=val_rmse,
        regularization_lambda=reg_lambda,
    )
