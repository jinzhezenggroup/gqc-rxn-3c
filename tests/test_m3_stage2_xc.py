"""Tests for M3-2 Stage-2 GQC-Rxn-XC physical limits, exact vxc derivatives, and gate (#11)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from gqc_rxn.m3_stage2_xc import (
    MU_GE,
    Stage2RxnXCParams,
    eval_stage2_fx,
    eval_stage2_xc_spin,
    evaluate_stage2_keep_decision,
    export_generativeqc_pade_formula,
)


def test_stage2_physical_limits_ueg_ge2_lieb_oxford_and_one_electron() -> None:
    p = Stage2RxnXCParams()

    # 1. Exact UEG limit: F_x(0, 1) == 1
    fx_ueg, dfx_dx_ueg, _ = eval_stage2_fx(np.array([0.0]), np.array([1.0]), p)
    assert abs(float(fx_ueg[0]) - 1.0) < 1.0e-15

    # 2. Exact 2nd-order gradient expansion: dF_x/d(s^2) at (0, 1) == mu_GE = 10/81
    assert abs(float(dfx_dx_ueg[0]) - float(MU_GE)) < 1.0e-14

    # 3. Strict non-negativity & Lieb-Oxford bound (1 <= F_x <= 1.804) over wide domain
    s2_grid = np.logspace(-12, 8, 50)
    alpha_grid = np.concatenate([[0.0], np.logspace(-8, 6, 49)])
    ss, aa = np.meshgrid(s2_grid, alpha_grid)
    fx_all, _, _ = eval_stage2_fx(ss.ravel(), aa.ravel(), p)
    assert np.all(fx_all >= 1.0 - 1.0e-15)
    assert np.all(fx_all <= 1.804 + 1.0e-15)

    # 4. One-electron same-spin zero correlation (tau = tau_W = sigma/(8*rho), rho_b = 0)
    ra = np.array([0.2, 0.8])
    rb = np.array([0.0, 0.0])
    saa = np.array([0.15, 1.2])
    sbb = np.array([0.0, 0.0])
    ta_1e = saa / (8.0 * ra)
    tb = np.array([0.0, 0.0])

    # Compare c_ss0=1 vs c_ss0=0 on 1-electron spin-polarized density -> must match to ~1e-12
    p0 = Stage2RxnXCParams(c_ss0=Fraction(0), c_ss1=Fraction(0))
    p1 = Stage2RxnXCParams(c_ss0=Fraction(1), c_ss1=Fraction(2))
    r0 = eval_stage2_xc_spin(ra, rb, saa, sbb, ta_1e, tb, p0)
    r1 = eval_stage2_xc_spin(ra, rb, saa, sbb, ta_1e, tb, p1)
    assert np.max(np.abs(r1["e_vol"] - r0["e_vol"])) < 1.0e-11


def test_stage2_rejects_unphysical_parameters() -> None:
    with pytest.raises(ValueError, match="Lieb-Oxford"):
        Stage2RxnXCParams(kappa0=Fraction(9, 10))
    with pytest.raises(ValueError, match="beta2"):
        Stage2RxnXCParams(beta1=Fraction(2), beta2=Fraction(1))
    with pytest.raises(ValueError, match="d1"):
        Stage2RxnXCParams(d1=Fraction(1, 100))


def test_stage2_exact_vxc_matches_central_fd() -> None:
    p = Stage2RxnXCParams(
        c_ss0=Fraction(4, 5),
        c_ss1=Fraction(-1, 3),
        c_os0=Fraction(11, 10),
        c_os1=Fraction(1, 4),
        c_os2=Fraction(-1, 5),
    )
    ra = np.array([0.15, 0.42, 1.30])
    rb = np.array([0.05, 0.42, 0.20])
    saa = np.array([0.08, 0.35, 2.10])
    sbb = np.array([0.02, 0.35, 0.04])
    ta = np.array([0.25, 0.65, 3.10])
    tb = np.array([0.09, 0.65, 0.30])

    res = eval_stage2_xc_spin(ra, rb, saa, sbb, ta, tb, p)
    eps = 1.0e-7
    inputs = [ra, rb, saa, sbb, ta, tb]
    keys = ["vrho_a", "vrho_b", "vsigma_aa", "vsigma_bb", "vtau_a", "vtau_b"]

    for idx, key in enumerate(keys):
        inp_p = [arr.copy() for arr in inputs]
        inp_m = [arr.copy() for arr in inputs]
        inp_p[idx] += eps
        inp_m[idx] -= eps
        ep = eval_stage2_xc_spin(*inp_p, p)["e_vol"]
        em = eval_stage2_xc_spin(*inp_m, p)["e_vol"]
        fd = (ep - em) / (2.0 * eps)
        assert np.max(np.abs(res[key] - fd)) < 1.0e-8, f"Mismatch in {key}"


def test_stage2_formula_export_and_keep_gate() -> None:
    p = Stage2RxnXCParams()
    formula = export_generativeqc_pade_formula(p)
    assert "rho_a" in formula and "sigma_aa" in formula and "tau_a" in formula
    assert "xp.pow" in formula

    keep = evaluate_stage2_keep_decision(2.40, 1.95)
    assert keep["keep_stage2"] is True
    assert keep["decision"] == "PROMOTE_STAGE2_GQC_RXN_XC"

    reject = evaluate_stage2_keep_decision(2.40, 2.20)
    assert reject["keep_stage2"] is False
    assert reject["decision"] == "RETAIN_STAGE1_GQC_RXN_3C_M2"


def test_stage2_pyscf_rks_and_uks_scf_and_corr_basis() -> None:
    pyscf = pytest.importorskip("pyscf")
    from gqc_rxn.m3_stage2_xc import (
        _integrate_stage2_corr_basis,
        build_pyscf_stage2_calculator,
    )

    p = Stage2RxnXCParams()
    # Closed-shell RKS (H2)
    mol_r = pyscf.gto.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp", spin=0, verbose=0)
    mf_r = build_pyscf_stage2_calculator(mol_r, p, grid_level=1, use_gpu=False)
    e_r = mf_r.kernel()
    assert mf_r.converged and np.isfinite(e_r)
    feats_r = _integrate_stage2_corr_basis(mf_r, mf_r.make_rdm1())
    assert feats_r.shape == (5,) and np.all(np.isfinite(feats_r))

    # Open-shell UKS (H2+)
    mol_u = pyscf.gto.M(atom="H 0 0 0; H 0 0 1.06", basis="def2-svp", charge=1, spin=1, verbose=0)
    mf_u = build_pyscf_stage2_calculator(mol_u, p, grid_level=1, use_gpu=False)
    e_u = mf_u.kernel()
    assert mf_u.converged and np.isfinite(e_u)
    feats_u = _integrate_stage2_corr_basis(mf_u, mf_u.make_rdm1())
    assert feats_u.shape == (5,) and np.all(np.isfinite(feats_u))
    # H2+ is 1-electron -> opposite-spin correlation basis must be ~0
    assert abs(float(feats_u[2])) < 1.0e-8
