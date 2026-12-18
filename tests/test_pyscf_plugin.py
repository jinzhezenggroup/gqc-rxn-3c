"""Unit tests for the standalone PySCF / implicit-solvent GQC-Rxn-3c plugin."""

from __future__ import annotations

import numpy as np
import pytest

from gqc_rxn.datasets import SYMBOL_TO_Z
from gqc_rxn.pyscf_plugin import GQC_RXN_3C_FROZEN_SPEC, build_gqc_rxn3c_mol, evaluate_gqc_rxn3c
from gqc_rxn.rxn3c_model import (
    SUPPORTED_DEF2_ELEMENT_Z,
    def2_ecp_core_electrons,
    resolve_pyscf_basis,
    resolve_pyscf_ecp,
)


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


def test_pyscf_plugin_gpu_forces_guard() -> None:
    """Reject use_gpu=True with compute_forces=True to prevent silent wB97M-V gradient fallback."""
    with pytest.raises(NotImplementedError, match="GPU4PySCF analytic nuclear gradients"):
        evaluate_gqc_rxn3c(
            ["H", "H"],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
            use_gpu=True,
            compute_forces=True,
        )


def test_pyscf_plugin_single_atom_hydrogen() -> None:
    """Verify single-atom evaluation works cleanly with zero D4/SRB terms."""
    pytest.importorskip("pyscf")
    res = evaluate_gqc_rxn3c(["H"], [[0.0, 0.0, 0.0]], charge=0, spin=1, grid_level=3)
    assert res.converged
    assert res.e_d4_eh == 0.0
    assert res.e_srb_eh == 0.0
    assert abs(res.energy_eh - (-0.4995717)) < 1.0e-5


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


def test_lanthanide_ce_lu_rejected_pure_python() -> None:
    """Reject 4f lanthanides Ce-Lu (Z=58-71) in pure Python while accepting all 72 def2 elements."""
    z_to_sym = {z: sym for sym, z in SYMBOL_TO_Z.items()}
    assert len(SUPPORTED_DEF2_ELEMENT_Z) == 72

    # All 14 4f lanthanides (Ce..Lu) must raise ValueError cleanly.
    for z in range(58, 72):
        sym = z_to_sym[z]
        with pytest.raises(ValueError, match="4f lanthanide"):
            resolve_pyscf_ecp("ma-def2-svp-pol", [sym])
        with pytest.raises(ValueError, match="4f lanthanide"):
            resolve_pyscf_basis("ma-def2-svp-pol", ["O", sym])
        with pytest.raises(ValueError, match="4f lanthanide"):
            def2_ecp_core_electrons(z)
        with pytest.raises(ValueError, match="4f lanthanide"):
            build_gqc_rxn3c_mol([sym], [[0.0, 0.0, 0.0]], spin=z % 2)

    # Boundary elements La (Z=57, 46e ECP) and Hf (Z=72, 60e ECP) must be accepted.
    assert def2_ecp_core_electrons(36) == 0
    assert def2_ecp_core_electrons(37) == 28
    assert def2_ecp_core_electrons(54) == 28
    assert def2_ecp_core_electrons(55) == 46
    assert def2_ecp_core_electrons(57) == 46
    assert def2_ecp_core_electrons(72) == 60
    assert def2_ecp_core_electrons(86) == 60
    assert resolve_pyscf_ecp("ma-def2-svp-pol", ["La", "Hf"]) == {
        "Hf": "def2-svp",
        "La": "def2-svp",
    }


def test_pyscf_all_72_supported_elements_basis_and_ecp() -> None:
    """Verify exact basis load, nelec, and ncore_ecp across all 72 H-La / Hf-Rn elements."""
    pytest.importorskip("pyscf")
    z_to_sym = {z: sym for sym, z in SYMBOL_TO_Z.items()}

    for z in sorted(SUPPORTED_DEF2_ELEMENT_Z):
        sym = z_to_sym[z]
        mol = build_gqc_rxn3c_mol([sym], [[0.0, 0.0, 0.0]], charge=0, spin=z % 2)
        expected_ncore = def2_ecp_core_electrons(z)
        ncore_actual = z - int(mol.nelectron)
        assert mol.nao > 0, f"Zero AOs loaded for {sym} (Z={z})"
        assert ncore_actual == expected_ncore, (
            f"ECP core mismatch for {sym} (Z={z}): got {ncore_actual}, expected {expected_ncore}"
        )
        assert int(mol.nelectron) == z - expected_ncore

    # Confirm Ce-Lu still raise ValueError even when PySCF is installed.
    for z in range(58, 72):
        sym = z_to_sym[z]
        with pytest.raises(ValueError, match="4f lanthanide"):
            build_gqc_rxn3c_mol([sym], [[0.0, 0.0, 0.0]], charge=0, spin=z % 2)
