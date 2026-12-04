"""gqc-rxn: Reaction-specialized compiled functionals and fast composite DFT on GenerativeQC."""

from gqc_rxn.constants import (
    HARTREE_TO_KCAL_MOL,
    LIEB_OXFORD_BOUND,
    PHASE1_ELEMENTS,
    STAGE2_RESIDUAL_TRIGGER_KCAL_MOL,
)
from gqc_rxn.constraints import (
    RationalPadeParams,
    canonicalize_fraction,
    evaluate_pade_enhancement,
    same_spin_correlation_factor,
    validate_phase1_elements,
)
from gqc_rxn.gates import (
    GateCheck,
    GateReport,
    M1Metrics,
    M2Metrics,
    Stage2TriggerMetrics,
    evaluate_m1_gate,
    evaluate_m2_gate,
    should_trigger_stage2,
)
from gqc_rxn.spec import Rxn3cCandidate
from gqc_rxn.splits import (
    LeakageViolation,
    ReactionRecord,
    SplitManifest,
    SplitName,
    validate_no_leakage,
)

__all__ = [
    "HARTREE_TO_KCAL_MOL",
    "LIEB_OXFORD_BOUND",
    "PHASE1_ELEMENTS",
    "STAGE2_RESIDUAL_TRIGGER_KCAL_MOL",
    "GateCheck",
    "GateReport",
    "LeakageViolation",
    "M1Metrics",
    "M2Metrics",
    "RationalPadeParams",
    "ReactionRecord",
    "Rxn3cCandidate",
    "SplitManifest",
    "SplitName",
    "Stage2TriggerMetrics",
    "canonicalize_fraction",
    "evaluate_m1_gate",
    "evaluate_m2_gate",
    "evaluate_pade_enhancement",
    "same_spin_correlation_factor",
    "should_trigger_stage2",
    "validate_no_leakage",
    "validate_phase1_elements",
]
