"""Tests for M2-2 Baker P-RFO saddle optimizer, Eckart frequencies, and Kabsch RMSD (#9)."""

from __future__ import annotations

import numpy as np

from gqc_rxn.m2_ts_bench import (
    kabsch_rmsd_angstrom,
    optimize_ts_prfo,
)


def test_kabsch_rmsd_rotation_translation_invariant() -> None:
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.3, -0.2], [-0.4, 1.1, 0.7], [0.5, -0.9, 1.3]],
        dtype=np.float64,
    )
    z = np.array([6, 6, 8, 1], dtype=np.int64)
    # Proper 3D rotation + translation
    theta = 0.73
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    transformed = coords @ rot.T + np.array([3.5, -1.2, 2.1])
    assert kabsch_rmsd_angstrom(coords, transformed, atomic_numbers=z) < 1.0e-12


def test_prfo_converges_analytic_triatomic_saddle() -> None:
    """Analytic 3-atom saddle point: symmetric H-C-H stretch barrier with positive bends."""
    z = np.array([1, 6, 1], dtype=np.int64)

    # Potential in internal distances r1 = |r_H1 - r_C|, r2 = |r_H2 - r_C|, r12 = |r_H1 - r_H2|
    # Saddle at r1 = r2 = 2.0 Bohr, r12 = 4.0 Bohr (collinear), antisymmetric mode (r1 - r2) is
    # concave (barrier!), symmetric stretch (r1 + r2 - 4) and bend (r1 + r2 - r12) are convex!
    def _energy(x: np.ndarray) -> float:
        r1 = float(np.linalg.norm(x[0] - x[1]))
        r2 = float(np.linalg.norm(x[2] - x[1]))
        r12 = float(np.linalg.norm(x[0] - x[2]))
        s_sym = (r1 + r2) - 4.0
        s_asym = r1 - r2
        # Soft quartic double-well in s_asym so saddle is at s_asym = 0:
        # V_asym = -0.04 * s_asym^2 + 0.02 * s_asym^4
        v_asym = -0.04 * s_asym * s_asym + 0.02 * (s_asym**4)
        v_sym = 0.15 * s_sym * s_sym
        # Bending stiffness keeping angle near 120 deg (r12 = 3.464 Bohr)
        v_bend = 0.08 * (r12 - 3.4641) ** 2
        return v_sym + v_asym + v_bend

    def _eval_ef(x: np.ndarray) -> tuple[float, np.ndarray, bool]:
        e0 = _energy(x)
        h = 1.0e-6
        f = np.zeros_like(x)
        for i in range(3):
            for ax in range(3):
                xp = x.copy()
                xp[i, ax] += h
                xm = x.copy()
                xm[i, ax] -= h
                f[i, ax] = -(_energy(xp) - _energy(xm)) / (2.0 * h)
        return e0, f, True

    # Perturbed starting geometry slightly off the saddle (in Angstrom)
    init_bohr = np.array(
        [[-1.85, 0.95, 0.0], [0.0, 0.0, 0.0], [1.65, 1.05, 0.0]],
        dtype=np.float64,
    )
    init_ang = init_bohr / 1.8897261246257702

    res = optimize_ts_prfo(
        ts_id="analytic_hch_ts",
        dataset="unit",
        spin_policy="rks",
        atomic_numbers=z,
        init_coords_angstrom=init_ang,
        eval_ef=_eval_ef,
        max_steps=30,
        max_force_tol=1.0e-5,
        rms_force_tol=1.0e-5,
    )
    assert res.converged is True
    assert res.unique_imag_passed is True
    assert res.n_imag_gt_50cm1 == 1
    assert res.lowest_freqs_cm1[0] < -100.0
    assert res.lowest_freqs_cm1[1] > 100.0


def test_select_validation_ts_excludes_pre_and_post_ts() -> None:
    from gqc_rxn.m2_ts_bench import select_validation_ts_set

    bundle = {
        "species": {
            "A": {
                "symbols": ["H"],
                "atomic_numbers": [1],
                "coords_angstrom": [[0, 0, 0]],
                "charge": 0,
                "multiplicity": 1,
            }
        },
        "reactions": [
            {"dataset": "W4-17", "split": "train", "stoichiometry": [["A", 1.0]]},
            {"dataset": "W4-17", "split": "val", "stoichiometry": [["A", 1.0]]},
        ],
    }
    cc300 = {
        "paths": [
            {
                "path_id": "p1",
                "split": "val",
                "symbols": ["H", "H"],
                "atomic_numbers": [1, 1],
                "frames": [
                    {"frame_id": "p1::R", "role": "R", "coords_angstrom": [[0, 0, 0], [0, 0, 1]]},
                    {
                        "frame_id": "p1::pre_TS",
                        "role": "pre_TS",
                        "coords_angstrom": [[0, 0, 0], [0, 0, 1.2]],
                    },
                    {
                        "frame_id": "p1::TS",
                        "role": "TS",
                        "coords_angstrom": [[0, 0, 0], [0, 0, 1.4]],
                    },
                    {
                        "frame_id": "p1::post_TS",
                        "role": "post_TS",
                        "coords_angstrom": [[0, 0, 0], [0, 0, 1.6]],
                    },
                ],
            }
        ]
    }
    sel = select_validation_ts_set(bundle, cc300, target_count=10)
    assert [x["ts_id"] for x in sel] == ["p1::TS"]
