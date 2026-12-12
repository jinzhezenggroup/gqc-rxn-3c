"""Unit tests for v1.1 exploration primitives (ma-def2-svp-pol, srb_z_exp, W4-17-train anchors)."""

from __future__ import annotations

import numpy as np

from gqc_rxn.m2_adjoint import load_w417_train_eq_force_frames
from gqc_rxn.rxn3c_model import SRBParams, resolve_pyscf_basis, srb_energy_and_forces


def test_resolve_pyscf_basis_ma_def2_svp_pol() -> None:
    """ma-def2-svp-pol preserves H p-polarization (def2-svp) and augments heavy atoms."""
    assert resolve_pyscf_basis("def2-svp", ["H", "C", "O"]) == "def2-svp"
    resolved = resolve_pyscf_basis("ma-def2-svp-pol", ["H", "C", "Cl", "H"])
    assert resolved == {"C": "ma-def2-svp", "Cl": "ma-def2-svp", "H": "def2-svp"}


def test_srb_z_exp_softening_reduces_third_row_prefactor() -> None:
    """Lowering z_exp from 1.5 to 0.5 sharply reduces Cl-Cl / C-C force amplification."""
    z_cc = np.array([6, 6], dtype=np.int64)
    z_clcl = np.array([17, 17], dtype=np.int64)
    r_cc = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.9]], dtype=np.float64)
    r_clcl = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.75]], dtype=np.float64)

    _, f_cc_15 = srb_energy_and_forces(z_cc, r_cc, SRBParams(s_srb=1e-3, eta=4.5, z_exp=1.5))
    _, f_cl_15 = srb_energy_and_forces(z_clcl, r_clcl, SRBParams(s_srb=1e-3, eta=4.5, z_exp=1.5))
    _, f_cc_05 = srb_energy_and_forces(z_cc, r_cc, SRBParams(s_srb=1e-3, eta=4.5, z_exp=0.5))
    _, f_cl_05 = srb_energy_and_forces(z_clcl, r_clcl, SRBParams(s_srb=1e-3, eta=4.5, z_exp=0.5))

    ratio_15 = np.max(np.abs(f_cl_15)) / np.max(np.abs(f_cc_15))
    ratio_05 = np.max(np.abs(f_cl_05)) / np.max(np.abs(f_cc_05))
    assert ratio_15 > 15.0
    assert ratio_05 < 3.0


def test_load_w417_train_eq_force_frames_zero_leakage() -> None:
    """Only polyatomic W4-17 train species are loaded; val/blind/atoms are strictly excluded."""
    bundle = {
        "species": {
            "W4-17::atom_cl": {
                "symbols": ["Cl"],
                "atomic_numbers": [17],
                "coords_angstrom": [[0.0, 0.0, 0.0]],
                "charge": 0,
                "multiplicity": 2,
            },
            "W4-17::train_cl2": {
                "symbols": ["Cl", "Cl"],
                "atomic_numbers": [17, 17],
                "coords_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.99]],
                "charge": 0,
                "multiplicity": 1,
            },
            "W4-17::val_sf6": {
                "symbols": ["S", "F"],
                "atomic_numbers": [16, 9],
                "coords_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.56]],
                "charge": 0,
                "multiplicity": 2,
            },
        },
        "reactions": [
            {
                "dataset": "W4-17",
                "split": "train",
                "stoichiometry": [["W4-17::train_cl2", -1], ["W4-17::atom_cl", 2]],
            },
            {
                "dataset": "W4-17",
                "split": "val",
                "stoichiometry": [["W4-17::val_sf6", -1]],
            },
        ],
    }
    frames = load_w417_train_eq_force_frames(bundle)
    assert len(frames) == 1
    assert frames[0]["path_id"] == "W4-17::train_cl2"
    assert frames[0]["role"] == "w417_eq"
    assert np.allclose(frames[0]["ref_forces_eh_bohr"], 0.0)
