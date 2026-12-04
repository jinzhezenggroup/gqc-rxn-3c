"""Machine-checkable milestone exit gates and Stage-2 conditional trigger logic."""

from __future__ import annotations

from dataclasses import dataclass

from gqc_rxn.constants import (
    M1_MAX_FORCE_FD_DIFF_EH_BOHR,
    M1_MIN_BARRIER_MAE_REDUCTION,
    M2_MAX_BH9_MAE_KCAL_MOL,
    M2_MAX_PATH_FORCE_RMSE_EH_BOHR,
    M2_MIN_SPEEDUP_VS_WB97MV_TZ,
    M2_MIN_TS_UNIQUE_IMAG_RATE,
    MAX_ANCHOR_REGRESSION_KCAL_MOL,
    MIN_SCF_CONVERGENCE_RATE,
    STAGE2_RESIDUAL_TRIGGER_KCAL_MOL,
)


@dataclass(frozen=True, slots=True)
class GateCheck:
    """Outcome of a single quantitative exit-gate criterion."""

    name: str
    passed: bool
    observed: float
    threshold: float
    comparator: str


@dataclass(frozen=True, slots=True)
class GateReport:
    """Aggregated pass/fail verdict for a milestone exit gate."""

    milestone: str
    checks: tuple[GateCheck, ...]

    @property
    def passed(self) -> bool:
        """True if and only if every criterion in this milestone gate passes."""
        return all(check.passed for check in self.checks)


@dataclass(frozen=True, slots=True)
class M1Metrics:
    """Validation metrics required to evaluate the M1 linear pre-screening gate."""

    val_barrier_mae_kcal_mol: float
    r2scan3c_barrier_mae_kcal_mol: float
    s66x8_regression_kcal_mol: float
    w4_17_regression_kcal_mol: float
    max_force_fd_diff_eh_bohr: float


@dataclass(frozen=True, slots=True)
class M2Metrics:
    """Validation metrics required to evaluate the M2 adjoint fine-tuning & TS gate."""

    val_bh9_mae_kcal_mol: float
    path_force_rmse_eh_bohr: float
    ts_unique_imag_rate: float
    speedup_vs_wb97mv_tz: float
    rks_scf_convergence_rate: float
    uks_scf_convergence_rate: float


@dataclass(frozen=True, slots=True)
class Stage2TriggerMetrics:
    """Residual diagnostics used to decide whether to enter Stage 2 (GQC-Rxn-XC)."""

    bh9_mae_kcal_mol: float
    rse43_mae_kcal_mol: float
    sie4x4_mae_kcal_mol: float
    bh76_mae_kcal_mol: float


def evaluate_m1_gate(metrics: M1Metrics) -> GateReport:
    """Evaluate M1 exit gate (Design RFC Section 7)."""
    if metrics.r2scan3c_barrier_mae_kcal_mol <= 0.0:
        raise ValueError("r2scan3c_barrier_mae_kcal_mol must be > 0")
    reduction = (
        metrics.r2scan3c_barrier_mae_kcal_mol - metrics.val_barrier_mae_kcal_mol
    ) / metrics.r2scan3c_barrier_mae_kcal_mol
    checks = (
        GateCheck(
            name="val_barrier_mae_reduction_vs_r2scan3c",
            passed=reduction >= M1_MIN_BARRIER_MAE_REDUCTION,
            observed=reduction,
            threshold=M1_MIN_BARRIER_MAE_REDUCTION,
            comparator=">=",
        ),
        GateCheck(
            name="s66x8_anchor_regression",
            passed=metrics.s66x8_regression_kcal_mol <= MAX_ANCHOR_REGRESSION_KCAL_MOL,
            observed=metrics.s66x8_regression_kcal_mol,
            threshold=MAX_ANCHOR_REGRESSION_KCAL_MOL,
            comparator="<=",
        ),
        GateCheck(
            name="w4_17_anchor_regression",
            passed=metrics.w4_17_regression_kcal_mol <= MAX_ANCHOR_REGRESSION_KCAL_MOL,
            observed=metrics.w4_17_regression_kcal_mol,
            threshold=MAX_ANCHOR_REGRESSION_KCAL_MOL,
            comparator="<=",
        ),
        GateCheck(
            name="analytic_vs_fd_force_agreement",
            passed=metrics.max_force_fd_diff_eh_bohr <= M1_MAX_FORCE_FD_DIFF_EH_BOHR,
            observed=metrics.max_force_fd_diff_eh_bohr,
            threshold=M1_MAX_FORCE_FD_DIFF_EH_BOHR,
            comparator="<=",
        ),
    )
    return GateReport(milestone="M1", checks=checks)


def evaluate_m2_gate(metrics: M2Metrics) -> GateReport:
    """Evaluate M2 core milestone gate (Design RFC Section 7)."""
    checks = (
        GateCheck(
            name="val_bh9_mae_kcal_mol",
            passed=metrics.val_bh9_mae_kcal_mol <= M2_MAX_BH9_MAE_KCAL_MOL,
            observed=metrics.val_bh9_mae_kcal_mol,
            threshold=M2_MAX_BH9_MAE_KCAL_MOL,
            comparator="<=",
        ),
        GateCheck(
            name="path_force_rmse_eh_bohr",
            passed=metrics.path_force_rmse_eh_bohr <= M2_MAX_PATH_FORCE_RMSE_EH_BOHR,
            observed=metrics.path_force_rmse_eh_bohr,
            threshold=M2_MAX_PATH_FORCE_RMSE_EH_BOHR,
            comparator="<=",
        ),
        GateCheck(
            name="ts_unique_imag_rate",
            passed=metrics.ts_unique_imag_rate >= M2_MIN_TS_UNIQUE_IMAG_RATE,
            observed=metrics.ts_unique_imag_rate,
            threshold=M2_MIN_TS_UNIQUE_IMAG_RATE,
            comparator=">=",
        ),
        GateCheck(
            name="speedup_vs_wb97mv_tz",
            passed=metrics.speedup_vs_wb97mv_tz >= M2_MIN_SPEEDUP_VS_WB97MV_TZ,
            observed=metrics.speedup_vs_wb97mv_tz,
            threshold=M2_MIN_SPEEDUP_VS_WB97MV_TZ,
            comparator=">=",
        ),
        GateCheck(
            name="rks_scf_convergence_rate",
            passed=metrics.rks_scf_convergence_rate >= MIN_SCF_CONVERGENCE_RATE,
            observed=metrics.rks_scf_convergence_rate,
            threshold=MIN_SCF_CONVERGENCE_RATE,
            comparator=">=",
        ),
        GateCheck(
            name="uks_scf_convergence_rate",
            passed=metrics.uks_scf_convergence_rate >= MIN_SCF_CONVERGENCE_RATE,
            observed=metrics.uks_scf_convergence_rate,
            threshold=MIN_SCF_CONVERGENCE_RATE,
            comparator=">=",
        ),
    )
    return GateReport(milestone="M2", checks=checks)


def should_trigger_stage2(metrics: Stage2TriggerMetrics) -> bool:
    """Return True iff Stage-1 residuals breach the RFC Section 4.2.1 conditional gate.

    Stage 2 (``GQC-Rxn-XC``) is triggered if BH9 exceeds ``1.8 kcal/mol`` or any of
    the open-shell / SIE / stretched-bond diagnostic subsets (``RSE43``, ``SIE4x4``,
    ``BH76``) exceeds ``2.0 kcal/mol``.
    """
    if metrics.bh9_mae_kcal_mol > M2_MAX_BH9_MAE_KCAL_MOL:
        return True
    worst_sie_subset = max(
        metrics.rse43_mae_kcal_mol,
        metrics.sie4x4_mae_kcal_mol,
        metrics.bh76_mae_kcal_mol,
    )
    return worst_sie_subset > STAGE2_RESIDUAL_TRIGGER_KCAL_MOL
