"""Unit tests for unified CC300 force aggregation and 83-path clustered bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from gqc_rxn.cc300_unified_audit import (
    ROLES_ORDERED,
    build_unified_audit_report,
)


def _make_synthetic_dataset() -> tuple[list[dict], dict[str, tuple[dict, bool]]]:
    """Build a 4-path synthetic CC300 dataset with heterogeneous molecule sizes."""
    # Path 0 & 1 have 2 atoms (6 components); Path 2 & 3 have 6 atoms (18 components).
    # This deliberately separates atom-pooled vs frame-averaged error metrics.
    atom_counts = [2, 2, 6, 6]
    frames: list[dict] = []
    gqc_sp: dict[str, dict] = {}
    base_sp: dict[str, dict] = {}

    for pi, nat in enumerate(atom_counts):
        pid = f"path_{pi}"
        for role in ROLES_ORDERED:
            fid = f"{pid}::{role}"
            ref_f = np.zeros((nat, 3), dtype=np.float64)
            frames.append(
                {
                    "frame_id": fid,
                    "path_id": pid,
                    "role": role,
                    "symbols": ["H"] * nat,
                    "atomic_numbers": [1] * nat,
                    "coords_angstrom": [[float(i), 0.0, 0.0] for i in range(nat)],
                    "charge": 0,
                    "multiplicity": 1,
                    "ref_energy_eh": 0.0 if role != "TS" else 0.05,
                    "ref_forces_eh_bohr": ref_f.tolist(),
                }
            )
            # Small molecules have larger error for gqc, large molecules have tiny error.
            err_gqc = 0.010 if nat == 2 else 0.001
            err_base = 0.006 if nat == 2 else 0.006
            gqc_sp[fid] = {
                "converged": True,
                "energy_eh": 0.0 if role != "TS" else 0.051,
                "forces_eh_bohr": np.full((nat, 3), err_gqc).tolist(),
            }
            base_sp[fid] = {
                "converged": True,
                "energy_eh": 0.0 if role != "TS" else 0.055,
                "forces_eh_bohr": np.full((nat, 3), err_base).tolist(),
            }

    return frames, {
        "gqc-rxn-3c_v13": (gqc_sp, False),
        "baseline_a": (base_sp, False),
    }


def test_pooled_vs_frame_averaged_exact_values() -> None:
    """Verify atom-pooled and frame-averaged formulas match exact hand-calculated values."""
    frames, method_maps = _make_synthetic_dataset()
    report = build_unified_audit_report(
        frames,
        method_maps,
        n_resamples=2000,
        seed=20261218,
    )
    gqc = report["methods"]["gqc-rxn-3c_v13"]

    # Hand-calculated GQC:
    # Frame-averaged MAE = (2*0.010 + 2*0.001) / 4 = 0.0055 Eh/bohr = 5.5 mEh/bohr.
    # Frame-averaged RMSE = sqrt((2*0.010^2 + 2*0.001^2) / 4) = sqrt(5.05e-5) = 7.1063 mEh/bohr.
    assert gqc["frame_averaged"]["force_mae_mEh_bohr"] == pytest.approx(5.5, abs=1e-4)
    assert gqc["frame_averaged"]["force_rmse_mEh_bohr"] == pytest.approx(
        np.sqrt(5.05e-5) * 1e3, abs=1e-3
    )

    # Atom-pooled: 2 paths * 6 comp (err=0.010) + 2 paths * 18 comp (err=0.001) per role.
    # Total weight = 12*0.010 + 36*0.001 = 0.156 over 48 components -> 0.00325 = 3.25 mEh/bohr.
    expected_pooled_mae = (12 * 0.010 + 36 * 0.001) / 48 * 1e3
    expected_pooled_rmse = np.sqrt((12 * 0.010**2 + 36 * 0.001**2) / 48) * 1e3
    assert gqc["atom_pooled"]["force_mae_mEh_bohr"] == pytest.approx(expected_pooled_mae, abs=1e-4)
    assert gqc["atom_pooled"]["force_rmse_mEh_bohr"] == pytest.approx(
        expected_pooled_rmse, abs=1e-3
    )

    # Baseline constant error = 6.0 mEh/bohr under both aggregations.
    base = report["methods"]["baseline_a"]
    assert base["atom_pooled"]["force_mae_mEh_bohr"] == pytest.approx(6.0, abs=1e-4)
    assert base["frame_averaged"]["force_rmse_mEh_bohr"] == pytest.approx(6.0, abs=1e-4)

    # Bootstrap delta signs and CI ordering.
    comp = report["paired_bootstrap_vs_gqc_v13"]["baseline_a"]
    pooled_mae_cmp = comp["atom_pooled"]["overall_force_mae_mEh_bohr"]
    assert pooled_mae_cmp["delta"] == pytest.approx(expected_pooled_mae - 6.0, abs=1e-3)
    lo, hi = pooled_mae_cmp["delta_ci95"]
    assert lo <= pooled_mae_cmp["delta"] <= hi

    # Barriers: GQC error = +0.001 Eh = +0.6275 kcal/mol; base = +0.005 Eh = +3.1375 kcal/mol.
    assert gqc["path_barriers_kcal_mol"]["count"] == 8
    assert gqc["path_barriers_kcal_mol"]["mae"] < base["path_barriers_kcal_mol"]["mae"]
