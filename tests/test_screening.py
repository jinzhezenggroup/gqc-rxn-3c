"""Tests for Step-A bounded weighted Ridge QP pre-screening and rationalization."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from gqc_rxn.screening import rationalize_vector, solve_bounded_ridge


def test_bounded_ridge_recovers_exact_coefficients_and_respects_bounds() -> None:
    rng = np.random.default_rng(7)
    x_tr = rng.normal(size=(80, 4))
    true_theta = np.array([0.82, 0.95, 0.15, 0.0])
    y_tr = x_tr @ true_theta

    x_val = rng.normal(size=(30, 4))
    y_val = x_val @ true_theta

    res = solve_bounded_ridge(
        x_tr,
        y_tr,
        lower_bounds=np.array([0.0, 0.0, 0.0, 0.0]),
        upper_bounds=np.array([1.5, 1.5, 1.5, 1.5]),
        reg_lambda=1.0e-8,
        design_val=x_val,
        target_val=y_val,
        max_denominator=100,
    )
    assert res.train_mae < 1e-4
    assert res.val_mae is not None and res.val_mae < 1e-4
    assert res.theta_exact[0] == Fraction(41, 50)
    assert res.theta_exact[1] == Fraction(19, 20)
    assert res.theta_exact[2] == Fraction(3, 20)
    assert res.theta_exact[3] == Fraction(0)


def test_bounded_ridge_enforces_active_box_constraints() -> None:
    x = np.eye(3)
    y = np.array([-2.0, 0.5, 5.0])
    res = solve_bounded_ridge(
        x,
        y,
        lower_bounds=np.array([0.0, 0.0, 0.0]),
        upper_bounds=np.array([1.0, 1.0, 1.0]),
        reg_lambda=0.0,
    )
    assert res.theta_float[0] == pytest.approx(0.0, abs=1e-9)
    assert res.theta_float[1] == pytest.approx(0.5, abs=1e-9)
    assert res.theta_float[2] == pytest.approx(1.0, abs=1e-9)
    assert all(isinstance(v, Fraction) for v in rationalize_vector(np.array(res.theta_float)))
