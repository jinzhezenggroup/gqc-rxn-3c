"""Canonical physical constants, Phase-1 element scope, and RFC exit-gate thresholds."""

from __future__ import annotations

from fractions import Fraction

# CODATA 2018 conversion factor (Eh -> kcal/mol).
HARTREE_TO_KCAL_MOL: float = 627.5094740631

# Phase-1 core main-group elements covering BH9, Transition1x, RGD1, and GMTKN55 barriers.
PHASE1_ELEMENTS: frozenset[str] = frozenset(
    {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br"}
)

# Tight Lieb-Oxford local upper bound used in meta-GGA exchange enhancement factors.
LIEB_OXFORD_BOUND: float = 1.804

# Second-order gradient expansion coefficient for exchange (mu_GE = 10 / 81).
MU_GE: float = 10.0 / 81.0

# Allowed discrete candidate grid for Stage 1 range-separation parameter omega (bohr^-1).
STAGE1_OMEGA_GRID: tuple[Fraction, ...] = (
    Fraction(20, 100),
    Fraction(25, 100),
    Fraction(30, 100),
    Fraction(35, 100),
)

# Allowed range for Stage 1 short-range exact exchange fraction c_{x,SR}.
STAGE1_SR_EXACT_EXCHANGE_BOUNDS: tuple[Fraction, Fraction] = (
    Fraction(10, 100),
    Fraction(30, 100),
)

# Quantitative exit-gate thresholds from Design RFC Sections 2.1, 4.2.1, and 7.
M1_MIN_BARRIER_MAE_REDUCTION: float = 0.35
MAX_ANCHOR_REGRESSION_KCAL_MOL: float = 0.5
M1_MAX_FORCE_FD_DIFF_EH_BOHR: float = 5.0e-6

M2_MAX_BH9_MAE_KCAL_MOL: float = 1.8
M2_MAX_PATH_FORCE_RMSE_EH_BOHR: float = 0.0025
M2_MIN_TS_UNIQUE_IMAG_RATE: float = 0.95
M2_MIN_SPEEDUP_VS_WB97MV_TZ: float = 15.0
MIN_SCF_CONVERGENCE_RATE: float = 0.995

# Conditional gate: Stage 2 (GQC-Rxn-XC) starts only if RSE43/SIE4x4/BH76 residual exceeds this.
STAGE2_RESIDUAL_TRIGGER_KCAL_MOL: float = 2.0
M3_MIN_ADDITIONAL_ERROR_REDUCTION: float = 0.15

# Zero-shot blind-test datasets that must never appear in train or val splits.
ZERO_SHOT_BLIND_DATASETS: frozenset[str] = frozenset(
    {"BH76", "BHPERI", "BHDIV10", "INV24", "PX13", "WCPT18"}
)
