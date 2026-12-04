"""Tests for exact rational normalization and Stage-2 physical boundary constraints."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from gqc_rxn.constants import LIEB_OXFORD_BOUND, MU_GE
from gqc_rxn.constraints import (
    RationalPadeParams,
    canonicalize_fraction,
    evaluate_pade_enhancement,
    same_spin_correlation_factor,
    validate_phase1_elements,
)


def _valid_pade_params() -> RationalPadeParams:
    kappa0 = 0.65
    # Choose beta2 = 1.0, beta1 = 2.0 so g_iso(1) = 3 / 3 = 1 and g_iso(a) <= 1.09 on [0, inf).
    # Enforce exact GE2 slope kappa0 * c1 * g_iso(1) = MU_GE.
    return RationalPadeParams(
        kappa0=kappa0,
        c1=MU_GE / kappa0,
        c2=0.25,
        d1=0.30,
        beta1=2.0,
        beta2=1.0,
        alpha_reg=1.0e-5,
    )


def test_canonicalize_fraction_accepts_exact_and_rejects_float() -> None:
    assert canonicalize_fraction(1) == Fraction(1)
    assert canonicalize_fraction("0.18") == Fraction(9, 50)
    assert canonicalize_fraction(Fraction(3, 10)) == Fraction(3, 10)
    with pytest.raises(TypeError):
        canonicalize_fraction(0.18)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        canonicalize_fraction(True)  # type: ignore[arg-type]


def test_phase1_element_scope_validation() -> None:
    assert validate_phase1_elements(["C", "H", "O", "N", "H"]) == ("C", "H", "N", "O")
    with pytest.raises(ValueError, match="outside Phase-1 scope"):
        validate_phase1_elements(["C", "H", "Fe"])


def test_pade_enhancement_physical_limits() -> None:
    params = _valid_pade_params()
    params.validate()

    # Uniform electron gas limit: s = 0, alpha = 1 -> F_x = 1 identically.
    fx_ueg = float(evaluate_pade_enhancement(0.0, 1.0, params))
    assert fx_ueg == pytest.approx(1.0, abs=1e-12)

    # Non-negativity and Lieb-Oxford upper bound across wide (s, alpha) grid.
    s_grid = np.logspace(-6, 3, 200)
    a_grid = np.concatenate(([0.0], np.logspace(-6, 3, 80)))
    ss, aa = np.meshgrid(s_grid, a_grid)
    fx = evaluate_pade_enhancement(ss, aa, params)
    assert np.all(fx >= 1.0 - 1e-12)
    assert np.all(fx <= LIEB_OXFORD_BOUND + 1e-12)


def test_pade_enhancement_analytic_derivatives_match_finite_difference() -> None:
    params = _valid_pade_params()
    s_pts = np.array([0.05, 0.4, 1.5, 5.0])
    a_pts = np.array([0.0, 0.01, 1.0, 4.0])
    _, df_ds, df_da = evaluate_pade_enhancement(s_pts, a_pts, params, return_derivatives=True)

    eps = 1.0e-7
    fd_ds = (
        evaluate_pade_enhancement(s_pts + eps, a_pts, params)
        - evaluate_pade_enhancement(s_pts - eps, a_pts, params)
    ) / (2.0 * eps)
    fd_da = (
        evaluate_pade_enhancement(s_pts, a_pts + eps, params)
        - evaluate_pade_enhancement(s_pts, a_pts - eps, params)
    ) / (2.0 * eps)

    np.testing.assert_allclose(df_ds, fd_ds, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(df_da, fd_da, rtol=1e-6, atol=1e-8)


def test_pade_validation_rejects_lieb_oxford_and_ueg_violations() -> None:
    bad_lo = RationalPadeParams(
        kappa0=0.95,
        c1=MU_GE / 0.95,
        c2=0.2,
        d1=0.2,
        beta1=2.0,
        beta2=1.0,
    )
    with pytest.raises(ValueError, match="Lieb-Oxford"):
        bad_lo.validate()

    bad_ueg = RationalPadeParams(
        kappa0=0.60,
        c1=MU_GE / 0.60,
        c2=0.2,
        d1=0.3,
        beta1=1.5,
        beta2=1.0,
    )
    with pytest.raises(ValueError, match="UEG normalization"):
        bad_ueg.validate()


def test_same_spin_correlation_factor_vanishes_at_alpha_zero() -> None:
    vals = same_spin_correlation_factor(np.array([0.0, 1.0, 100.0]))
    assert vals[0] == 0.0
    assert vals[1] == pytest.approx(0.5)
    assert vals[2] == pytest.approx(10000.0 / 10001.0)
