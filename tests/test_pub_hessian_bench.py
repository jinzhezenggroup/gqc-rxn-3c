"""Unit tests for Hessian Eckart projection, frequency conversion, and summary metrics."""

from __future__ import annotations

import numpy as np
import pytest

from gqc_rxn.pub_hessian_bench import (
    FREQ_AU_TO_CM1,
    hessian_to_frequencies_cm1,
    summarize_frequency_fidelity,
    summarize_grid_smoothness,
)


def test_diatomic_spring_eckart_projection_exact() -> None:
    """An analytic H2 harmonic spring must yield 5 zero TR modes and 1 exact stretch mode."""
    k = 0.35  # Eh / bohr^2
    coords = np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=np.float64)
    masses = np.array([1.008, 1.008], dtype=np.float64)
    # 1D harmonic potential V = 0.5 * k * (z2 - z1 - r0)^2
    h = np.zeros((6, 6), dtype=np.float64)
    h[2, 2] = k
    h[5, 5] = k
    h[2, 5] = -k
    h[5, 2] = -k

    out = hessian_to_frequencies_cm1(h, coords, masses)
    assert out["n_tr"] == 5
    assert out["max_abs_tr_cm1"] == pytest.approx(0.0, abs=1.0e-4)
    mu = 0.5 * masses[0]
    expected_cm1 = np.sqrt(k / mu) * FREQ_AU_TO_CM1
    assert len(out["internal_freqs_cm1"]) == 1
    assert out["internal_freqs_cm1"][0] == pytest.approx(expected_cm1, rel=1.0e-5)


def test_saddle_point_negative_mode_and_summaries() -> None:
    """Negative Hessian eigenvalue maps to negative (imaginary) cm^-1 and clean summaries."""
    coords = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    masses = np.array([12.0, 14.0, 1.0], dtype=np.float64)
    # Construct a translation/rotation-invariant rank-2 internal Hessian: 1 negative, 2 positive.
    h = np.zeros((9, 9), dtype=np.float64)
    # Pairwise bond stretch on (0,1) positive and (0,2) negative
    h[0, 0] += 0.4
    h[3, 3] += 0.4
    h[0, 3] -= 0.4
    h[3, 0] -= 0.4
    h[1, 1] -= 0.08
    h[7, 7] -= 0.08
    h[1, 7] += 0.08
    h[7, 1] += 0.08

    out = hessian_to_frequencies_cm1(h, coords, masses)
    assert out["n_tr"] == 6
    assert out["n_imag"] == 1
    assert out["imag_freq_cm1"] < -500.0
    assert out["max_abs_tr_cm1"] == pytest.approx(0.0, abs=1.0e-3)

    ref = {
        "TS1": {"imag_freq_cm1": -500.0, "n_imag": 1, "internal_freqs_cm1": [-500.0, 800.0, 1200.0]}
    }
    pred = {
        "TS1": {"imag_freq_cm1": -510.0, "n_imag": 1, "internal_freqs_cm1": [-510.0, 810.0, 1180.0]}
    }
    fid = summarize_frequency_fidelity(ref, pred, sids=("TS1",))
    assert fid["n_ts"] == 1
    assert fid["n_saddle_index_exact"] == 1
    assert fid["imag_mae_cm1"] == pytest.approx(10.0)
    assert fid["real_mae_cm1"] == pytest.approx(15.0)

    g2 = {
        "TS1": {
            "imag_freq_cm1": -512.0,
            "max_abs_trans_cm1": 1.2,
            "max_abs_tr_cm1": 1.2,
            "internal_freqs_cm1": [-512.0, 811.0, 1180.5],
        }
    }
    g4 = {
        "TS1": {
            "imag_freq_cm1": -510.0,
            "max_abs_trans_cm1": 0.1,
            "max_abs_tr_cm1": 0.1,
            "internal_freqs_cm1": [-510.0, 810.0, 1180.0],
        }
    }
    gs = summarize_grid_smoothness(g2, g4, sids=("TS1",))
    assert gs["imag_grid_max_cm1"] == pytest.approx(2.0)
    assert gs["all_modes_grid_max_cm1"] == pytest.approx(2.0)
    assert gs["trans_g2_worst_cm1"] == pytest.approx(1.2)
