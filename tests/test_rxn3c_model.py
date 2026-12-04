"""Tests for B97M-RSH basis integrals (Libxc parity) and analytical SRB forces."""

from __future__ import annotations

import numpy as np
import pytest

from gqc_rxn.rxn3c_model import (
    WB97MV_OS_POWERS,
    WB97MV_REF_COS,
    WB97MV_REF_CSS,
    WB97MV_REF_CX,
    WB97MV_SS_POWERS,
    WB97MV_X_POWERS,
    SRBParams,
    erf_attenuation,
    evaluate_b97m_rsh_basis_integrals,
    srb_energy_and_forces,
)


def test_erf_attenuation_limits_and_continuity() -> None:
    # a -> 0 gives 1 (full LDA exchange); a -> inf goes to 0 smoothly.
    assert float(erf_attenuation(np.array([0.0]))[0]) == pytest.approx(1.0, abs=1e-14)
    # Continuity across small/mid threshold a = 1e-4 and mid/large threshold a = 50.
    f_lo = float(erf_attenuation(np.array([0.9999e-4]))[0])
    f_hi = float(erf_attenuation(np.array([1.0001e-4]))[0])
    assert abs(f_lo - f_hi) < 1e-7
    g_lo = float(erf_attenuation(np.array([49.99]))[0])
    g_hi = float(erf_attenuation(np.array([50.01]))[0])
    assert abs(g_lo - g_hi) < 1e-7


def test_srb_analytic_forces_match_central_finite_difference() -> None:
    z = np.array([6, 8, 1, 7], dtype=np.int64)
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.25, 0.15, -0.10],
            [-1.10, 1.75, 0.40],
            [1.30, -2.10, 0.85],
        ],
        dtype=np.float64,
    )
    params = SRBParams(s_srb=1.25e-4, eta=4.2, gamma=1.5)
    e0, forces = srb_energy_and_forces(z, coords, params)
    assert e0 < 0.0

    # Translational invariance: sum of forces == 0.
    np.testing.assert_allclose(forces.sum(axis=0), np.zeros(3), atol=1e-14)

    eps = 1.0e-6
    fd_forces = np.zeros_like(forces)
    for i in range(len(z)):
        for d in range(3):
            p_plus = coords.copy()
            p_minus = coords.copy()
            p_plus[i, d] += eps
            p_minus[i, d] -= eps
            ep, _ = srb_energy_and_forces(z, p_plus, params)
            em, _ = srb_energy_and_forces(z, p_minus, params)
            fd_forces[i, d] = -(ep - em) / (2.0 * eps)

    np.testing.assert_allclose(forces, fd_forces, rtol=1e-8, atol=1e-10)


def test_b97m_rsh_basis_integrals_finite_and_spin_symmetric() -> None:
    # Unpolarized (rho_a == rho_b) vs slightly polarized grid test.
    ra = np.array([0.05, 0.25, 1.2, 1e-14])
    rb = np.array([0.05, 0.15, 0.8, 0.0])
    saa = np.array([0.01, 0.12, 2.5, 0.0])
    sbb = np.array([0.01, 0.05, 1.1, 0.0])
    ta = np.array([0.08, 0.45, 3.8, 1e-18])
    tb = np.array([0.08, 0.25, 2.2, 1e-20])
    w = np.array([0.5, 1.2, 0.3, 1.0])

    ints1 = evaluate_b97m_rsh_basis_integrals(
        ra,
        rb,
        saa,
        sbb,
        ta,
        tb,
        w,
        omega=0.30,
        x_powers=WB97MV_X_POWERS,
        ss_powers=WB97MV_SS_POWERS,
        os_powers=WB97MV_OS_POWERS,
    )
    ints2 = evaluate_b97m_rsh_basis_integrals(
        rb,
        ra,
        sbb,
        saa,
        tb,
        ta,
        w,
        omega=0.30,
        x_powers=WB97MV_X_POWERS,
        ss_powers=WB97MV_SS_POWERS,
        os_powers=WB97MV_OS_POWERS,
    )
    for k in ("x", "ss", "os"):
        assert np.all(np.isfinite(ints1[k]))
        np.testing.assert_allclose(ints1[k], ints2[k], rtol=1e-13, atol=1e-15)

    e_xc = (
        float(np.dot(WB97MV_REF_CX, ints1["x"]))
        + float(np.dot(WB97MV_REF_CSS, ints1["ss"]))
        + float(np.dot(WB97MV_REF_COS, ints1["os"]))
    )
    assert np.isfinite(e_xc) and e_xc < 0.0


def test_b97m_rsh_xc_analytic_vxc_matches_finite_difference() -> None:
    from gqc_rxn.rxn3c_model import evaluate_b97m_rsh_xc_vxc

    ra = np.array([0.08, 0.35, 1.40])
    rb = np.array([0.05, 0.20, 1.40])
    saa = np.array([0.02, 0.18, 1.90])
    sbb = np.array([0.01, 0.09, 1.90])
    ta = np.array([0.15, 0.65, 4.20])
    tb = np.array([0.09, 0.38, 4.20])

    cx = np.array(WB97MV_REF_CX)
    css = np.array(WB97MV_REF_CSS)
    cos = np.array(WB97MV_REF_COS)
    kw = dict(
        omega=0.30,
        c_x=cx,
        c_ss=css,
        c_os=cos,
        x_powers=WB97MV_X_POWERS,
        ss_powers=WB97MV_SS_POWERS,
        os_powers=WB97MV_OS_POWERS,
    )
    out = evaluate_b97m_rsh_xc_vxc(ra, rb, saa, sbb, ta, tb, **kw)
    eps = 1.0e-7
    for idx, (_arr, key) in enumerate(
        [
            (ra, "vrho_a"),
            (rb, "vrho_b"),
            (saa, "vsigma_aa"),
            (sbb, "vsigma_bb"),
            (ta, "vtau_a"),
            (tb, "vtau_b"),
        ]
    ):
        args_p = [ra.copy(), rb.copy(), saa.copy(), sbb.copy(), ta.copy(), tb.copy()]
        args_m = [ra.copy(), rb.copy(), saa.copy(), sbb.copy(), ta.copy(), tb.copy()]
        args_p[idx] += eps
        args_m[idx] -= eps
        ep = evaluate_b97m_rsh_xc_vxc(*args_p, **kw)["e_xc"]
        em = evaluate_b97m_rsh_xc_vxc(*args_m, **kw)["e_xc"]
        fd = (ep - em) / (2.0 * eps)
        np.testing.assert_allclose(out[key], fd, rtol=1e-6, atol=1e-8)


def test_erf_attenuation_and_deriv_all_branches() -> None:
    from gqc_rxn.rxn3c_model import erf_attenuation_and_deriv

    a_pts = np.array([2.0e-5, 5.0e-4, 0.25, 0.85, 1.34, 1.36, 2.5, 6.0])
    val, der = erf_attenuation_and_deriv(a_pts)
    eps = 1.0e-7
    vp, _ = erf_attenuation_and_deriv(a_pts + eps)
    vm, _ = erf_attenuation_and_deriv(a_pts - eps)
    fd = (vp - vm) / (2.0 * eps)
    np.testing.assert_allclose(der, fd, rtol=1e-7, atol=1e-9)
    # Continuity across the a = 1.0 switch point
    v_lo, d_lo = erf_attenuation_and_deriv(np.array([1.0 - 1e-9]))
    v_hi, d_hi = erf_attenuation_and_deriv(np.array([1.0 + 1e-9]))
    assert abs(float(v_lo[0] - v_hi[0])) < 1e-9
    assert abs(float(d_lo[0] - d_hi[0])) < 1e-7
    assert np.all(np.isfinite(val))
