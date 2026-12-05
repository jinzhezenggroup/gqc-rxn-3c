"""M3-1 Residual diagnostics and Stage-2 (GQC-Rxn-XC) Go/No-Go gate evaluation (#10).

Analyzes frozen M2 ``GQC-Rxn-3c`` validation errors strictly on ``val`` splits
(never touching ``blind_test``) across:
- BH9 validation barriers & reaction energies (split by RKS vs UKS and reaction family),
- Radical stabilization (``RSE43`` val) and self-interaction / stretched-bond
  errors (``SIE4x4`` val),
- ``GQC-Rxn-CC300`` validation path force RMSE grouped by IRC role
  (``R, pre_TS, TS, post_TS, P``).

Evaluates ``should_trigger_stage2`` from ``gqc_rxn.gates`` to decide whether to
enter conditional Stage-2 symbolic XC evolution (``#11``) or freeze Stage-1 for M4.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.gates import Stage2TriggerMetrics, should_trigger_stage2
from gqc_rxn.m1_screen import select_train_val_data


def diagnose_validation_residuals(
    bundle: dict[str, Any],
    val_species_energies_eh: dict[str, float],
    *,
    cc300_val_force_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute M3-1 validation residual diagnostics and Stage-2 Go/No-Go verdict."""
    _, val_rxns, _ = select_train_val_data(bundle)

    by_dataset: dict[str, list[float]] = defaultdict(list)
    by_dataset_spin: dict[str, list[float]] = defaultdict(list)
    by_bh9_family: dict[str, list[float]] = defaultdict(list)
    bh9_barriers: list[float] = []
    bh9_re: list[float] = []

    for rxn in val_rxns:
        if any(str(sid) not in val_species_energies_eh for sid, _c in rxn["stoichiometry"]):
            continue
        pred = (
            sum(float(c) * val_species_energies_eh[str(sid)] for sid, c in rxn["stoichiometry"])
            * HARTREE_TO_KCAL_MOL
        )
        err = pred - float(rxn["reference_kcal_mol"])
        ds = rxn["dataset"]
        pol = rxn["spin_policy"]
        by_dataset[ds].append(err)
        by_dataset_spin[f"{ds}::{pol}"].append(err)
        if ds == "BH9":
            if rxn["observable"] in ("barrier_fwd", "barrier_rev"):
                bh9_barriers.append(err)
                fam = str(rxn.get("reaction_family_id") or rxn.get("family_key") or "unknown")
                by_bh9_family[fam].append(err)
            else:
                bh9_re.append(err)

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mae": None, "rmse": None, "md": None, "max_abs": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(a)),
            "mae": round(float(np.mean(np.abs(a))), 4),
            "rmse": round(float(np.sqrt(np.mean(a * a))), 4),
            "md": round(float(np.mean(a)), 4),
            "max_abs": round(float(np.max(np.abs(a))), 4),
        }

    # Worst BH9 validation families by barrier MAE (diagnostics only, strictly on val!).
    fam_rows = [{"family_key": fam, **_stats(errs)} for fam, errs in by_bh9_family.items() if errs]
    fam_rows.sort(key=lambda r: -(r["mae"] or 0.0))

    # CC300 validation force RMSE broken down by IRC role (R, pre_TS, TS, post_TS, P).
    role_sq_errs: dict[str, list[float]] = defaultdict(list)
    if cc300_val_force_records:
        for rec in cc300_val_force_records:
            if rec.get("split") == "blind_test":
                raise RuntimeError("Blind-test lock violation: CC300 blind frame in M3 diagnostics")
            role = str(rec.get("role", "unknown"))
            role_sq_errs[role].append(float(rec["force_mse"]))
    cc300_by_role = {
        role: {
            "count": len(mses),
            "force_rmse_eh_bohr": round(float(np.sqrt(np.mean(mses))), 6),
        }
        for role, mses in sorted(role_sq_errs.items())
    }

    bh9_mae = float(np.mean(np.abs(bh9_barriers))) if bh9_barriers else 0.0
    rse43_mae = float(np.mean(np.abs(by_dataset["RSE43"]))) if by_dataset["RSE43"] else 0.0
    sie4x4_mae = float(np.mean(np.abs(by_dataset["SIE4x4"]))) if by_dataset["SIE4x4"] else 0.0

    # Note: BH76 is 100% sealed blind_test until M4, so M3 Go/No-Go evaluates strictly on
    # unsealed validation metrics (bh76_mae_kcal_mol set to 0.0 to avoid blind leakage!).
    trigger_metrics = Stage2TriggerMetrics(
        bh9_mae_kcal_mol=bh9_mae,
        rse43_mae_kcal_mol=rse43_mae,
        sie4x4_mae_kcal_mol=sie4x4_mae,
        bh76_mae_kcal_mol=0.0,
    )
    triggered = should_trigger_stage2(trigger_metrics)

    return {
        "schema": "gqc-rxn.m3-residual-diagnostics.v1",
        "bundle_version": bundle["version"],
        "bh9_val_barriers": _stats(bh9_barriers),
        "bh9_val_reaction_energies": _stats(bh9_re),
        "by_dataset": {k: _stats(v) for k, v in sorted(by_dataset.items())},
        "by_dataset_and_spin": {k: _stats(v) for k, v in sorted(by_dataset_spin.items())},
        "worst_bh9_val_families": fam_rows[:10],
        "cc300_val_forces_by_role": cc300_by_role,
        "stage2_gate": {
            "bh9_val_barrier_mae": round(bh9_mae, 4),
            "rse43_val_mae": round(rse43_mae, 4),
            "sie4x4_val_mae": round(sie4x4_mae, 4),
            "stage2_triggered": triggered,
            "decision": (
                "TRIGGER_STAGE2_GQC_RXN_XC" if triggered else "FREEZE_STAGE1_GQC_RXN_3C_FOR_M4"
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M3-1 validation residual diagnostics and Stage-2 gate")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--val-energies", type=Path, required=True)
    p.add_argument("--cc300-val-forces", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    val_payload = json.loads(args.val_energies.read_text(encoding="utf-8"))
    if isinstance(val_payload, dict) and "val_species_energies" in val_payload:
        val_e = val_payload["val_species_energies"]
        cc300_recs = val_payload.get("val_cc300_frames")
    elif isinstance(val_payload, dict) and "replays" in val_payload and val_payload["replays"]:
        val_e = val_payload["replays"][0]["val_species_energies"]
        cc300_recs = None
    else:
        val_e = val_payload
        cc300_recs = None
    if args.cc300_val_forces is not None:
        cc300_payload = json.loads(args.cc300_val_forces.read_text(encoding="utf-8"))
        if isinstance(cc300_payload, dict) and "val_cc300_frames" in cc300_payload:
            cc300_recs = cc300_payload["val_cc300_frames"]
        elif isinstance(cc300_payload, dict) and "records" in cc300_payload:
            cc300_recs = cc300_payload["records"]
        else:
            cc300_recs = cc300_payload
    out = diagnose_validation_residuals(bundle, val_e, cc300_val_force_records=cc300_recs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out["stage2_gate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
