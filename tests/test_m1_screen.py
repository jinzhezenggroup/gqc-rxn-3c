"""Tests for M1-2 Step-A zero-leakage selection and bounded Ridge screening (#7)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.m1_screen import (
    DEFAULT_D4_DAMPINGS,
    DEFAULT_SRB_ETAS,
    run_step_a_screening,
    select_train_val_data,
)


def _make_synthetic_bundle() -> tuple[dict, dict]:
    rng = np.random.default_rng(42)
    species = {}
    features = {}
    # 12 train/val species + 2 blind-only species
    for idx in range(14):
        sid = f"SP::{idx}"
        species[sid] = {
            "symbols": ["H", "H"],
            "atomic_numbers": [1, 1],
            "coords_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
            "charge": 0,
            "multiplicity": 1 if idx % 2 == 0 else 2,
        }
        if idx < 12:
            features[sid] = {
                "species_id": sid,
                "spin_policy": "rks" if idx % 2 == 0 else "uks",
                "converged": True,
                "e_base": float(rng.normal(-10.0, 1.0)),
                "e_k_full": float(rng.normal(-2.0, 0.2)),
                "e_k_lr": [float(rng.normal(-0.8, 0.1)), float(rng.normal(-1.0, 0.1))],
                "xc_basis": [
                    rng.normal(0.0, 0.05, size=16).tolist(),
                    rng.normal(0.0, 0.05, size=16).tolist(),
                ],
                "d4_basis": [
                    [float(rng.normal(-0.01, 0.002)), float(rng.normal(-0.005, 0.001)), 0.0005]
                    for _ in DEFAULT_D4_DAMPINGS
                ],
                "srb_basis": [float(-rng.uniform(0.01, 0.05)) for _ in DEFAULT_SRB_ETAS],
            }

    # True parameter vector at omega_idx=1 ("3/10"), c_x_sr="3/20", d4_idx=0
    c_x_true = np.array([0.85, 0.9, 0.2, -0.1, 0.05, -0.05])
    c_ss_true = np.array([0.4, 0.0, -1.2, -0.5, 0.1])
    c_os_true = np.array([1.0, 0.1, 0.8, -0.2, 0.0])
    s8_true = 0.6
    srb_true = np.array([0.0, 0.002, 0.004, 0.0])

    def _true_e(sid: str) -> float:
        f = features[sid]
        xc = np.array(f["xc_basis"][1])
        d4 = f["d4_basis"][0]
        srb = np.array(f["srb_basis"])
        e_hf = 0.15 * f["e_k_full"] + 0.85 * f["e_k_lr"][1]
        return float(
            f["e_base"]
            + e_hf
            + np.dot(c_x_true, xc[0:6])
            + np.dot(c_ss_true, xc[6:11])
            + np.dot(c_os_true, xc[11:16])
            + d4[0]
            + s8_true * d4[1]
            + d4[2]
            + np.dot(srb_true, srb)
        )

    reactions = []
    # Build 24 train + 10 val reactions + 2 blind_test reactions
    for ridx in range(34):
        i = ridx % 10
        j = (ridx + 1) % 10
        k = (ridx + 2) % 12
        split = "train" if ridx < 24 else "val"
        ds = "BH9" if ridx % 3 != 0 else ("S66x8" if ridx % 2 == 0 else "W4-17")
        obs = "barrier_fwd" if ds == "BH9" else "interaction"
        ref = (
            _true_e(f"SP::{k}") - _true_e(f"SP::{i}") - 0.5 * _true_e(f"SP::{j}")
        ) * HARTREE_TO_KCAL_MOL
        reactions.append(
            {
                "reaction_id": f"{ds}::{ridx}",
                "dataset": ds,
                "split": split,
                "spin_policy": "rks" if ridx % 2 == 0 else "uks",
                "observable": obs,
                "reference_kcal_mol": ref,
                "stoichiometry": [
                    {"species_id": f"SP::{i}", "coeff": -1.0},
                    {"species_id": f"SP::{j}", "coeff": -0.5},
                    {"species_id": f"SP::{k}", "coeff": 1.0},
                ],
            }
        )

    # Sealed blind_test reactions using blind-only species SP::12 and SP::13
    reactions.append(
        {
            "reaction_id": "BH76::blind_0",
            "dataset": "BH76",
            "split": "blind_test",
            "spin_policy": "rks",
            "observable": "barrier_fwd",
            "reference_kcal_mol": 10.0,
            "stoichiometry": [
                {"species_id": "SP::12", "coeff": -1.0},
                {"species_id": "SP::13", "coeff": 1.0},
            ],
        }
    )

    bundle = {"version": "test-v1", "species": species, "reactions": reactions}
    feat_payload = {
        "basis": "def2-svp",
        "omegas": ["1/5", "3/10"],
        "d4_dampings": [list(p) for p in DEFAULT_D4_DAMPINGS],
        "features": features,
    }
    return bundle, feat_payload


def test_select_train_val_enforces_blind_lock() -> None:
    bundle, _ = _make_synthetic_bundle()
    tr, va, sp_ids = select_train_val_data(bundle)
    assert len(tr) == 24
    assert len(va) == 10
    assert "SP::12" not in sp_ids
    assert "SP::13" not in sp_ids
    assert all(r["split"] != "blind_test" for r in tr + va)

    # Corrupting a sealed dataset into val must raise immediately
    bad_bundle = {
        "version": "bad",
        "species": bundle["species"],
        "reactions": [
            {
                "reaction_id": "BH76::leak",
                "dataset": "BH76",
                "split": "val",
                "spin_policy": "rks",
                "observable": "barrier_fwd",
                "reference_kcal_mol": 5.0,
                "stoichiometry": [{"species_id": "SP::0", "coeff": 1.0}],
            }
        ],
    }
    with pytest.raises(RuntimeError, match="Blind-test lock violation"):
        select_train_val_data(bad_bundle)


def test_step_a_screening_ueg_sum_rule_and_recovery() -> None:
    bundle, feat_payload = _make_synthetic_bundle()
    out = run_step_a_screening(
        bundle,
        feat_payload,
        c_x_srs=("3/20", "1/5"),
        lambdas=(1.0e-5, 1.0e-3),
        top_k=3,
    )
    assert len(out["top_candidates"]) >= 1
    best = out["top_candidates"][0]
    # Exact UEG sum rule: c_x[0] + c_x_sr == 1
    assert Fraction(best["c_x"][0]) + Fraction(best["c_x_sr"]) == Fraction(1)
    # Exact rational strings throughout
    for arr_key in ("c_x", "c_ss", "c_os"):
        for s in best[arr_key]:
            assert isinstance(Fraction(s), Fraction)
    # Should recover the noiseless synthetic model to < 0.05 kcal/mol on Val BH9 barriers!
    assert best["val_metrics"]["BH9_barrier"]["mae"] < 0.05
