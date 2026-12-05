"""Unit tests for expanded GMTKN55 WTMAD-2 publication benchmark module."""

from __future__ import annotations

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.pub_gmtkn55 import WTMAD2_AVG_KCAL_MOL, compute_gmtkn55_wtmad2


def test_compute_gmtkn55_wtmad2_exact_weights() -> None:
    bundle = {
        "schema": "gqc-rxn.pub-gmtkn55-bundle.v1",
        "full_subsets_only": True,
        "subset_meta": {
            "DARC": {
                "category": "large_isom",
                "n_reactions_phase1": 1,
                "n_reactions_total": 1,
                "complete_phase1": True,
                "official_avg_abs_kcal_mol": 28.90835,  # weight = 2.0
            },
            "S22": {
                "category": "nci_inter",
                "n_reactions_phase1": 1,
                "n_reactions_total": 1,
                "complete_phase1": True,
                "official_avg_abs_kcal_mol": WTMAD2_AVG_KCAL_MOL / 10.0,  # weight = 10.0
            },
        },
        "species": {
            "A": {"multiplicity": 1},
            "B": {"multiplicity": 1},
        },
        "reactions": [
            {
                "reaction_id": "DARC::1",
                "subset": "DARC",
                "category": "large_isom",
                "spin_policy": "rks",
                "stoichiometry": [["A", -1.0], ["B", 1.0]],
                "reference_kcal_mol": 10.0,
            },
            {
                "reaction_id": "S22::1",
                "subset": "S22",
                "category": "nci_inter",
                "spin_policy": "rks",
                "stoichiometry": [["A", -1.0], ["B", 1.0]],
                "reference_kcal_mol": 10.0,
            },
        ],
    }
    # Predicted reaction energy = 11.0 kcal/mol -> |err| = 1.0 kcal/mol on both.
    energies = {"A": 0.0, "B": 11.0 / HARTREE_TO_KCAL_MOL}
    rep = compute_gmtkn55_wtmad2(bundle, energies, method_name="GQC-Rxn-3c")
    assert rep["by_subset"]["DARC"]["mae_kcal_mol"] == 1.0
    assert rep["wtmad2_by_category"]["large_isom"] == 2.0
    assert rep["wtmad2_by_category"]["nci_inter"] == 10.0
    assert rep["wtmad2_by_category"]["nci_all"] == 10.0
    # Overall WTMAD-2 = (1*2.0*1.0 + 1*10.0*1.0) / 2 = 6.0
    assert rep["wtmad2_overall"] == 6.0
    assert rep["scf_convergence"]["rks"]["converged"] == 2
