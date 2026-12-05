"""Tests for M3 residual diagnostics (#10) and M4 blind-test lock enforcement (#13)."""

from __future__ import annotations

import pytest

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.m3_diagnostics import diagnose_validation_residuals
from gqc_rxn.m4_blind_eval import (
    merge_blind_eval_shards,
    run_single_shot_blind_eval,
    verify_blind_lock,
)


def _mock_bundle() -> dict:
    return {
        "version": "mock-v1",
        "species": {
            "A": {
                "symbols": ["H"],
                "atomic_numbers": [1],
                "coords_angstrom": [[0, 0, 0]],
                "charge": 0,
                "multiplicity": 1,
            },
            "B": {
                "symbols": ["H"],
                "atomic_numbers": [1],
                "coords_angstrom": [[0, 0, 0]],
                "charge": 0,
                "multiplicity": 1,
            },
        },
        "reactions": [
            {
                "reaction_id": "BH9::tr0",
                "dataset": "BH9",
                "split": "train",
                "spin_policy": "rks",
                "observable": "barrier_fwd",
                "family_key": "fam0",
                "reference_kcal_mol": 10.0,
                "stoichiometry": [["A", -1.0], ["B", 1.0]],
            },
            {
                "reaction_id": "BH9::va0",
                "dataset": "BH9",
                "split": "val",
                "spin_policy": "rks",
                "observable": "barrier_fwd",
                "family_key": "fam1",
                "reference_kcal_mol": 10.0,
                "stoichiometry": [["A", -1.0], ["B", 1.0]],
            },
            {
                "reaction_id": "RSE43::va0",
                "dataset": "RSE43",
                "split": "val",
                "spin_policy": "uks",
                "observable": "rse",
                "reference_kcal_mol": 5.0,
                "stoichiometry": [["A", -1.0], ["B", 1.0]],
            },
            {
                "reaction_id": "BH76::bl0",
                "dataset": "BH76",
                "split": "blind_test",
                "spin_policy": "rks",
                "observable": "barrier_fwd",
                "reference_kcal_mol": 12.0,
                "stoichiometry": [["A", -1.0], ["B", 1.0]],
            },
        ],
    }


def test_m3_diagnostics_go_nogo_and_blind_rejection() -> None:
    bundle = _mock_bundle()
    # Exact match on BH9 val (10.0), small error on RSE43 (1.0 -> below 2.0 trigger!)
    e_val = {"A": 0.0, "B": 10.0 / HARTREE_TO_KCAL_MOL}
    # Here RSE43 error = |10 - 5| = 5.0 > 2.0 -> Stage 2 triggered!
    rep = diagnose_validation_residuals(bundle, e_val)
    assert rep["stage2_gate"]["stage2_triggered"] is True
    assert rep["stage2_gate"]["decision"] == "TRIGGER_STAGE2_GQC_RXN_XC"

    # Passing a blind_test CC300 record into M3 diagnostics must raise immediately!
    with pytest.raises(RuntimeError, match="Blind-test lock violation"):
        diagnose_validation_residuals(
            bundle,
            e_val,
            cc300_val_force_records=[{"split": "blind_test", "role": "TS", "force_mse": 1e-6}],
        )


def test_m4_blind_eval_refuses_without_unseal_and_checks_sha() -> None:
    bundle = _mock_bundle()
    sha = verify_blind_lock(bundle)
    assert len(sha) == 64
    assert verify_blind_lock(bundle, expected_sha256=sha) == sha
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_blind_lock(bundle, expected_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="unseal_blind_test=True"):
        run_single_shot_blind_eval(bundle, {}, unseal_blind_test=False)


def test_m4_blind_eval_merge_shards_and_cc300() -> None:
    bundle = _mock_bundle()
    sha = verify_blind_lock(bundle)
    s0 = {
        "schema": "gqc-rxn.m4-blind-shard.v1",
        "bundle_version": "mock-v1",
        "blind_lock_sha256": sha,
        "shard_index": 0,
        "shard_count": 2,
        "blind_species_total": 2,
        "shard_species_count": 1,
        "energies": {"A": 0.0},
        "conv_counts": {"rks": [1, 1], "uks": [0, 0]},
        "total_species_cpu_seconds": 1.2,
    }
    s1 = {
        "schema": "gqc-rxn.m4-blind-shard.v1",
        "bundle_version": "mock-v1",
        "blind_lock_sha256": sha,
        "shard_index": 1,
        "shard_count": 2,
        "blind_species_total": 2,
        "shard_species_count": 1,
        "energies": {"B": 13.0 / HARTREE_TO_KCAL_MOL},
        "conv_counts": {"rks": [1, 1], "uks": [0, 0]},
        "total_species_cpu_seconds": 1.5,
    }
    merged = merge_blind_eval_shards(
        bundle,
        {"name": "frozen"},
        [s0, s1],
        unseal_blind_test=True,
        expected_blind_sha256=sha,
        cc300_summary={"evaluated": True, "frames_total": 10, "frames_converged": 10},
    )
    assert merged["blind_species_total"] == 2
    assert merged["scf_convergence"]["rks"]["converged"] == 2
    assert merged["by_dataset"]["BH76"]["mae"] == 1.0
    assert merged["cc300_blind"]["frames_converged"] == 10

    with pytest.raises(ValueError, match="Missing blind eval shard"):
        merge_blind_eval_shards(bundle, {}, [s0], unseal_blind_test=True, expected_blind_sha256=sha)
