"""Tests for Stage-1 candidate specs and milestone exit-gate evaluators."""

from __future__ import annotations

from fractions import Fraction

import pytest

from gqc_rxn.gates import (
    M1Metrics,
    M2Metrics,
    Stage2TriggerMetrics,
    evaluate_m1_gate,
    evaluate_m2_gate,
    should_trigger_stage2,
)
from gqc_rxn.spec import Rxn3cCandidate


def test_rxn3c_candidate_deterministic_identity() -> None:
    c1 = Rxn3cCandidate.from_exact(
        "gqc-rxn-3c-v1",
        basis="def2-mSVP",
        spin_policy="rks",
        range_omega="0.25",
        exact_exchange_sr=Fraction(18, 100),
        semilocal_components={
            "MGGA_C_R2SCAN": "0.95",
            "MGGA_X_R2SCAN_SR": Fraction(82, 100),
        },
    )
    c2 = Rxn3cCandidate.from_exact(
        "gqc-rxn-3c-v1",
        basis="def2-mSVP",
        spin_policy="rks",
        range_omega=Fraction(1, 4),
        exact_exchange_sr="0.18",
        semilocal_components={
            "MGGA_X_R2SCAN_SR": "0.82",
            "MGGA_C_R2SCAN": Fraction(19, 20),
        },
    )
    assert c1.identity == c2.identity
    assert c1.exact_exchange_lr == Fraction(1)


def test_rxn3c_candidate_rejects_out_of_grid_omega_or_float() -> None:
    with pytest.raises(ValueError, match="range_omega"):
        Rxn3cCandidate.from_exact(
            "bad-omega",
            basis="def2-mSVP",
            spin_policy="rks",
            range_omega="0.50",
            exact_exchange_sr="0.20",
            semilocal_components={"MGGA_X_R2SCAN_SR": "0.80"},
        )
    with pytest.raises(TypeError):
        Rxn3cCandidate.from_exact(
            "bad-float",
            basis="def2-mSVP",
            spin_policy="rks",
            range_omega=0.25,  # type: ignore[arg-type]
            exact_exchange_sr="0.20",
            semilocal_components={"MGGA_X_R2SCAN_SR": "0.80"},
        )


def test_m1_and_m2_gate_evaluations() -> None:
    m1_ok = evaluate_m1_gate(
        M1Metrics(
            val_barrier_mae_kcal_mol=2.2,
            r2scan3c_barrier_mae_kcal_mol=4.0,
            s66x8_regression_kcal_mol=0.2,
            w4_17_regression_kcal_mol=0.4,
            max_force_fd_diff_eh_bohr=2.0e-6,
        )
    )
    assert m1_ok.passed

    m1_fail_anchor = evaluate_m1_gate(
        M1Metrics(
            val_barrier_mae_kcal_mol=2.2,
            r2scan3c_barrier_mae_kcal_mol=4.0,
            s66x8_regression_kcal_mol=0.6,
            w4_17_regression_kcal_mol=0.1,
            max_force_fd_diff_eh_bohr=1.0e-6,
        )
    )
    assert not m1_fail_anchor.passed

    m2_ok = evaluate_m2_gate(
        M2Metrics(
            val_bh9_mae_kcal_mol=1.65,
            path_force_rmse_eh_bohr=0.0021,
            ts_unique_imag_rate=0.96,
            speedup_vs_wb97mv_tz=22.0,
            rks_scf_convergence_rate=0.998,
            uks_scf_convergence_rate=0.995,
        )
    )
    assert m2_ok.passed

    m2_fail_uks = evaluate_m2_gate(
        M2Metrics(
            val_bh9_mae_kcal_mol=1.65,
            path_force_rmse_eh_bohr=0.0021,
            ts_unique_imag_rate=0.96,
            speedup_vs_wb97mv_tz=22.0,
            rks_scf_convergence_rate=0.998,
            uks_scf_convergence_rate=0.980,
        )
    )
    assert not m2_fail_uks.passed


def test_stage2_conditional_trigger_gate() -> None:
    # Passes BH9 <= 1.8 and all SIE/radical/barrier subsets <= 2.0 -> stay with Stage 1.
    assert not should_trigger_stage2(
        Stage2TriggerMetrics(
            bh9_mae_kcal_mol=1.7,
            rse43_mae_kcal_mol=1.4,
            sie4x4_mae_kcal_mol=1.9,
            bh76_mae_kcal_mol=1.8,
        )
    )
    # SIE4x4 exceeds 2.0 kcal/mol -> trigger Stage 2 (GQC-Rxn-XC).
    assert should_trigger_stage2(
        Stage2TriggerMetrics(
            bh9_mae_kcal_mol=1.7,
            rse43_mae_kcal_mol=1.4,
            sie4x4_mae_kcal_mol=2.4,
            bh76_mae_kcal_mol=1.8,
        )
    )
