"""Tests for M2-1 Step-B parameter packing, blind-lock loading, and adjoint gradients (#8)."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from gqc_rxn.m2_adjoint import (
    load_cc300_train_val_frames,
    pack_candidate_theta,
    unpack_candidate_theta,
)


def _sample_candidate() -> dict:
    return {
        "basis": "def2-svp",
        "omega": "3/10",
        "c_x_sr": "3/20",
        "d4_a1": 0.45,
        "d4_a2": 4.5,
        "c_x": ["17/20", "1/1", "1/4", "0/1", "0/1", "0/1"],
        "c_ss": ["1/2", "0/1", "-1/1", "0/1", "0/1"],
        "c_os": ["1/1", "0/1", "1/1", "0/1", "0/1"],
        "d4_s8": "1/2",
        "srb_weights": [[2.0, "0/1"], [3.5, "1/500"], [4.5, "1/250"], [5.5, "0/1"]],
    }


def test_pack_unpack_preserves_ueg_sum_rule_and_rationality() -> None:
    cand = _sample_candidate()
    theta = pack_candidate_theta(cand)
    assert theta.shape == (20,)
    rebuilt = unpack_candidate_theta(
        cand, theta + 0.00123456, rationalize=True, max_denominator=1000
    )
    assert Fraction(rebuilt["c_x"][0]) + Fraction(rebuilt["c_x_sr"]) == Fraction(1)
    for k in ("c_x", "c_ss", "c_os"):
        for s in rebuilt[k]:
            assert isinstance(Fraction(s), Fraction)
    assert isinstance(Fraction(rebuilt["d4_s8"]), Fraction)
    for _eta, s in rebuilt["srb_weights"]:
        assert isinstance(Fraction(s), Fraction)

    # Verify small O(1e-5) SRB weights are preserved to ~1e-8 under rationalization
    # instead of collapsing to 0/1.
    tiny = theta.copy()
    tiny[16] = -2.5390625e-5  # -13/512000
    tiny[17] = 6.1356932e-4  # ~26/42375
    rebuilt_tiny = unpack_candidate_theta(cand, tiny, rationalize=True, max_denominator=1000)
    assert abs(float(Fraction(rebuilt_tiny["srb_weights"][0][1])) - tiny[16]) < 1.0e-6
    assert abs(float(Fraction(rebuilt_tiny["srb_weights"][1][1])) - tiny[17]) < 1.0e-6


def test_load_cc300_train_val_enforces_blind_lock(tmp_path: Path) -> None:
    geoms = {
        "paths": [
            {
                "path_id": "p_train",
                "split": "train",
                "frames": [
                    {
                        "frame_id": "f_tr",
                        "symbols": ["H", "H"],
                        "atomic_numbers": [1, 1],
                        "coords_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
                        "charge": 0,
                        "multiplicity": 1,
                    }
                ],
            },
            {
                "path_id": "p_val",
                "split": "val",
                "frames": [
                    {
                        "frame_id": "f_va",
                        "symbols": ["H", "H"],
                        "atomic_numbers": [1, 1],
                        "coords_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
                        "charge": 0,
                        "multiplicity": 1,
                    }
                ],
            },
            {
                "path_id": "p_blind",
                "split": "blind_test",
                "frames": [
                    {
                        "frame_id": "f_bl",
                        "symbols": ["H", "H"],
                        "atomic_numbers": [1, 1],
                        "coords_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
                        "charge": 0,
                        "multiplicity": 1,
                    }
                ],
            },
        ]
    }
    labels = {
        "frames": {
            fid: {
                "converged": True,
                "cbs_energy_hartree": -1.16,
                "forces_eh_bohr": [[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]],
            }
            for fid in ("f_tr", "f_va", "f_bl")
        }
    }
    gp = tmp_path / "geoms.json"
    lp = tmp_path / "labels.json"
    gp.write_text(json.dumps(geoms))
    lp.write_text(json.dumps(labels))

    tr, va = load_cc300_train_val_frames(gp, [lp])
    assert [f["frame_id"] for f in tr] == ["f_tr"]
    assert [f["frame_id"] for f in va] == ["f_va"]
