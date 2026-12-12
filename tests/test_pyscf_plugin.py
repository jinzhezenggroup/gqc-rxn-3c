"""Unit tests for the standalone PySCF / implicit-solvent GQC-Rxn-3c plugin."""

from __future__ import annotations

import numpy as np
import pytest

from gqc_rxn.pyscf_plugin import GQC_RXN_3C_FROZEN_SPEC, evaluate_gqc_rxn3c


def test_pyscf_plugin_spec_exact_rationals() -> None:
    """Verify frozen GQC-Rxn-3c v1.3 specification counts (16 continuous + exact UEG limits)."""
    from fractions import Fraction

    assert GQC_RXN_3C_FROZEN_SPEC["basis"] == "ma-def2-svp-pol"
    assert Fraction(GQC_RXN_3C_FROZEN_SPEC["c_x"][0]) == Fraction(9, 10)
    assert Fraction(GQC_RXN_3C_FROZEN_SPEC["c_os"][0]) == Fraction(1, 1)
    assert len(GQC_RXN_3C_FROZEN_SPEC["c_x"]) == 6
    assert len(GQC_RXN_3C_FROZEN_SPEC["c_ss"]) == 5
    assert len(GQC_RXN_3C_FROZEN_SPEC["c_os"]) == 5
    assert len(GQC_RXN_3C_FROZEN_SPEC["srb_weights"]) == 1


def test_pyscf_plugin_gas_and_implicit_solvent_water() -> None:
    """Verify GQC-Rxn-3c gas-phase and ddCOSMO water energies and analytic-vs-FD forces."""
    pytest.importorskip("pyscf")
    try:
        import pyscf.dispersion  # noqa: F401
    except ModuleNotFoundError:
        pytest.importorskip("dftd4")
    symbols = ["O", "H", "H"]
    coords = np.array(
        [
            [0.0000, 0.0000, 0.1173],
            [0.0000, 0.7572, -0.4692],
            [0.0000, -0.7572, -0.4692],
        ],
        dtype=np.float64,
    )
    assert len(GQC_RXN_3C_FROZEN_SPEC["c_x"]) == 6
    res_gas = evaluate_gqc_rxn3c(symbols, coords, grid_level=2, compute_forces=True)
    assert res_gas.converged
    assert res_gas.forces_eh_bohr is not None
    assert res_gas.forces_eh_bohr.shape == (3, 3)

    # Implicit ddCOSMO water (eps = 78.355) must stabilize polar H2O by ~5-10 kcal/mol
    res_solv = evaluate_gqc_rxn3c(
        symbols,
        coords,
        grid_level=2,
        compute_forces=True,
        solvent_eps=78.355,
        solvent_model="ddcosmo",
    )
    assert res_solv.converged
    assert res_solv.forces_eh_bohr is not None
    dg_solv_kcal = (res_solv.energy_eh - res_gas.energy_eh) * 627.5094740631
    assert -12.0 < dg_solv_kcal < -3.0, (
        f"Unexpected H2O ddCOSMO solvation energy: {dg_solv_kcal:.2f} kcal/mol"
    )

    # Central finite-difference check on one O-z coordinate in implicit solvent
    h_ang = 5.0e-4
    c_p = coords.copy()
    c_m = coords.copy()
    c_p[0, 2] += h_ang
    c_m[0, 2] -= h_ang
    e_p = evaluate_gqc_rxn3c(symbols, c_p, grid_level=2, solvent_eps=78.355).energy_eh
    e_m = evaluate_gqc_rxn3c(symbols, c_m, grid_level=2, solvent_eps=78.355).energy_eh
    fd_fz = -(e_p - e_m) / (2.0 * h_ang * 1.8897261246257702)
    assert abs(res_solv.forces_eh_bohr[0, 2] - fd_fz) < 1.0e-4
