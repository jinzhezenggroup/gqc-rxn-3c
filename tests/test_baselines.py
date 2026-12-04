"""Tests for M0-2 baseline checkpointing and blind-safe metric aggregation."""

from __future__ import annotations

from pathlib import Path

import pytest

from gqc_rxn.baselines import (
    load_checkpoint,
    save_checkpoint,
    summarize_baseline_results,
)
from gqc_rxn.constants import HARTREE_TO_KCAL_MOL


def test_checkpoint_roundtrip_and_blind_safe_summary(tmp_path: Path) -> None:
    bundle = {
        "version": "test-v1",
        "species": {
            "BH9::R1": {"multiplicity": 1},
            "BH9::TS1": {"multiplicity": 1},
            "BH9::R2": {"multiplicity": 2},
            "BH9::TS2": {"multiplicity": 2},
            "BH76::A": {"multiplicity": 1},
            "BH76::B": {"multiplicity": 1},
        },
        "reactions": [
            {
                "reaction_id": "BH9::1_fwd",
                "dataset": "BH9",
                "observable": "barrier_fwd",
                "stoichiometry": [["BH9::TS1", 1.0], ["BH9::R1", -1.0]],
                "reference_kcal_mol": 10.0,
                "spin_policy": "rks",
                "split": "val",
            },
            {
                "reaction_id": "BH9::2_fwd",
                "dataset": "BH9",
                "observable": "barrier_fwd",
                "stoichiometry": [["BH9::TS2", 1.0], ["BH9::R2", -1.0]],
                "reference_kcal_mol": 20.0,
                "spin_policy": "uks",
                "split": "val",
            },
            {
                "reaction_id": "BH76::1",
                "dataset": "BH76",
                "observable": "barrier",
                "stoichiometry": [["BH76::B", 1.0], ["BH76::A", -1.0]],
                "reference_kcal_mol": 15.0,
                "spin_policy": "rks",
                "split": "blind_test",
            },
        ],
    }

    # Construct energies giving exact errors: +2.0 kcal/mol (RKS val), -4.0 (UKS val), +1.0 (BH76)
    species_results = {
        "BH9::R1": {"energy_hartree": 0.0, "converged": True, "wall_seconds": 0.1},
        "BH9::TS1": {
            "energy_hartree": 12.0 / HARTREE_TO_KCAL_MOL,
            "converged": True,
            "wall_seconds": 0.2,
        },
        "BH9::R2": {"energy_hartree": 0.0, "converged": True, "wall_seconds": 0.1},
        "BH9::TS2": {
            "energy_hartree": 16.0 / HARTREE_TO_KCAL_MOL,
            "converged": True,
            "wall_seconds": 0.2,
        },
        "BH76::A": {"energy_hartree": 0.0, "converged": True, "wall_seconds": 0.1},
        "BH76::B": {
            "energy_hartree": 16.0 / HARTREE_TO_KCAL_MOL,
            "converged": True,
            "wall_seconds": 0.1,
        },
    }

    ckpt = tmp_path / "ckpt.json"
    save_checkpoint(ckpt, method="dummy", bundle_version="test-v1", species_results=species_results)
    reloaded = load_checkpoint(ckpt)
    assert reloaded == species_results

    summary = summarize_baseline_results(bundle, reloaded, method_name="dummy")
    assert summary["species_scf_convergence"]["rks"]["rate"] == 1.0
    assert summary["species_scf_convergence"]["uks"]["rate"] == 1.0
    bh9_val = summary["bh9_observable_breakdown"]["barrier"]["val"]
    assert bh9_val["rks"]["mae_kcal_mol"] == pytest.approx(2.0, abs=1e-9)
    assert bh9_val["uks"]["mae_kcal_mol"] == pytest.approx(4.0, abs=1e-9)
    assert bh9_val["all"]["mae_kcal_mol"] == pytest.approx(3.0, abs=1e-9)
    assert summary["metrics_by_dataset"]["BH76"]["blind_test"]["rks"]["mae_kcal_mol"] == (
        pytest.approx(1.0, abs=1e-9)
    )
    # Blind-safe guarantee: no per-reaction error entries exposed anywhere in summary.
    assert "BH76::1" not in str(summary)
