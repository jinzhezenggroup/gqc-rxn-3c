"""Unit tests for pub_benchmarks refdata scoring."""

from __future__ import annotations

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.pub_benchmarks import score_refdata_bundle


def test_score_refdata_bundle_exact() -> None:
    bundle = {
        "dataset": "CYCLO70_BH",
        "max_atoms": 20,
        "species": {"R": {"multiplicity": 1}, "TS": {"multiplicity": 1}},
        "reactions": [
            {
                "reaction_id": "CYCLO70_BH::rxn1",
                "dataset": "CYCLO70_BH",
                "spin_policy": "rks",
                "stoichiometry": [["R", -1.0], ["TS", 1.0]],
                "reference_kcal_mol": 15.0,
            }
        ],
    }
    energies = {"R": 0.0, "TS": 16.5 / HARTREE_TO_KCAL_MOL}
    rep = score_refdata_bundle(bundle, energies, method="gqc-rxn-3c")
    assert rep["overall"]["mae"] == 1.5
    assert rep["overall"]["md"] == 1.5
    assert rep["scf_convergence"]["rks"]["converged"] == 2
