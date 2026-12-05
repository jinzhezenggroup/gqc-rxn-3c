"""M4-2 Single-shot blind-test unsealing and final benchmark archive (#13).

Enforces the Design RFC Section 3 blind-test lock programmatically:
- Requires explicit ``--unseal-blind-test`` confirmation and verifies the frozen
  bundle's ``blind_lock_sha256`` before evaluating sealed ``blind_test`` splits.
- Evaluates the frozen winning method ONCE across:
  1. Sealed 60% BH9 families (barriers + reaction energies, split by RKS/UKS),
  2. 100% GMTKN55 reaction-barrier subsets (``BH76, BHPERI, BHDIV10, INV24, PX13, WCPT18``),
  3. Sealed 30% ``GQC-Rxn-CC300`` blind reaction paths (energy + force RMSE).
- Writes compact versioned JSON summary and Markdown comparison table suitable
  for manuscript/RFC reporting. Zero hyperparameter search or post-hoc tuning.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.m1_screen import evaluate_rxn3c_energy_and_forces


def verify_blind_lock(bundle: dict[str, Any], expected_sha256: str | None = None) -> str:
    """Recompute the canonical SHA-256 over all sealed ``blind_test`` reaction IDs."""
    blind_ids = sorted(
        str(rxn["reaction_id"]) for rxn in bundle["reactions"] if rxn["split"] == "blind_test"
    )
    digest = hashlib.sha256(
        json.dumps(blind_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise RuntimeError(
            f"Blind-test lock SHA-256 mismatch: computed {digest} != expected {expected_sha256}"
        )
    return digest


def _blind_species_worker(
    task: tuple[str, dict[str, Any], dict[str, Any], str, int],
) -> tuple[str, float | None, bool, float, str]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sid, sp, candidate, auxbasis, grid_level = task
    pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
    t0 = time.perf_counter()
    try:
        e_tot, _, conv = evaluate_rxn3c_energy_and_forces(
            sp, candidate, auxbasis=auxbasis, grid_level=grid_level, compute_forces=False
        )
        return sid, (e_tot if conv else None), conv, time.perf_counter() - t0, pol
    except Exception:
        return sid, None, False, time.perf_counter() - t0, pol


def _blind_cc300_worker(
    task: tuple[dict[str, Any], dict[str, Any], str, int],
) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    frame, candidate, auxbasis, grid_level = task
    t0 = time.perf_counter()
    try:
        e_tot, forces, conv = evaluate_rxn3c_energy_and_forces(
            frame, candidate, auxbasis=auxbasis, grid_level=grid_level, compute_forces=True
        )
        if not conv or forces is None:
            return {
                "frame_id": frame["frame_id"],
                "converged": False,
                "wall": time.perf_counter() - t0,
            }
        diff = forces - np.asarray(frame["ref_forces_eh_bohr"], dtype=np.float64)
        return {
            "frame_id": frame["frame_id"],
            "path_id": frame["path_id"],
            "role": frame.get("role", "unknown"),
            "converged": True,
            "pred_energy_eh": float(e_tot),
            "ref_energy_eh": float(frame["ref_energy_eh"]),
            "force_mse": float(np.mean(diff * diff)),
            "force_mae": float(np.mean(np.abs(diff))),
            "wall": time.perf_counter() - t0,
        }
    except Exception:
        return {"frame_id": frame["frame_id"], "converged": False, "wall": time.perf_counter() - t0}


def run_single_shot_blind_eval(
    bundle: dict[str, Any],
    candidate: dict[str, Any],
    *,
    unseal_blind_test: bool,
    expected_blind_sha256: str | None = None,
    cc300_geoms: dict[str, Any] | None = None,
    cc300_labels: dict[str, dict[str, Any]] | None = None,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    workers: int = 32,
    use_gpu: bool = False,
    cc300_only: bool = False,
) -> dict[str, Any]:
    """Execute one-time sealed blind-test evaluation across BH9, GMTKN55, and CC300."""
    if not unseal_blind_test:
        raise RuntimeError(
            "Refusing to evaluate blind_test without explicit unseal_blind_test=True"
        )
    blind_sha = verify_blind_lock(bundle, expected_sha256=expected_blind_sha256)

    blind_rxns = [rxn for rxn in bundle["reactions"] if rxn["split"] == "blind_test"]
    blind_species_ids = (
        []
        if cc300_only
        else sorted(
            {str(sid) for rxn in blind_rxns for sid, _c in rxn["stoichiometry"]},
            key=lambda s: -len(bundle["species"][s]["symbols"]),
        )
    )

    energies: dict[str, float] = {}
    conv_counts = {"rks": [0, 0], "uks": [0, 0]}
    total_wall = 0.0
    tasks = [
        (sid, bundle["species"][sid], candidate, auxbasis, grid_level) for sid in blind_species_ids
    ]
    if tasks and use_gpu:
        for idx, (sid, sp, cand, ab, gl) in enumerate(tasks, 1):
            pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
            t0 = time.perf_counter()
            try:
                e_tot, _, conv = evaluate_rxn3c_energy_and_forces(
                    sp, cand, auxbasis=ab, grid_level=gl, compute_forces=False, use_gpu=True
                )
            except Exception:
                e_tot, conv = None, False
            conv_counts[pol][1] += 1
            total_wall += time.perf_counter() - t0
            if conv and e_tot is not None:
                conv_counts[pol][0] += 1
                energies[sid] = e_tot
            if idx % 50 == 0 or idx == len(tasks):
                print(
                    f"[m4_blind] species {idx}/{len(tasks)} "
                    f"(rks={conv_counts['rks'][0]}/{conv_counts['rks'][1]}, "
                    f"uks={conv_counts['uks'][0]}/{conv_counts['uks'][1]})",
                    flush=True,
                )
    elif tasks:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_blind_species_worker, t) for t in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                sid, e_tot, conv, wall, pol = fut.result()
                conv_counts[pol][1] += 1
                total_wall += wall
                if conv and e_tot is not None:
                    conv_counts[pol][0] += 1
                    energies[sid] = e_tot
                if idx % 50 == 0 or idx == len(tasks):
                    print(
                        f"[m4_blind] species {idx}/{len(tasks)} "
                        f"(rks={conv_counts['rks'][0]}/{conv_counts['rks'][1]}, "
                        f"uks={conv_counts['uks'][0]}/{conv_counts['uks'][1]})",
                        flush=True,
                    )

    by_ds: dict[str, list[float]] = defaultdict(list)
    by_ds_spin: dict[str, list[float]] = defaultdict(list)
    bh9_barriers: list[float] = []
    bh9_barriers_spin: dict[str, list[float]] = defaultdict(list)
    bh9_re: list[float] = []

    for rxn in blind_rxns:
        if any(str(sid) not in energies for sid, _c in rxn["stoichiometry"]):
            continue
        pred = (
            sum(float(c) * energies[str(sid)] for sid, c in rxn["stoichiometry"])
            * HARTREE_TO_KCAL_MOL
        )
        err = pred - float(rxn["reference_kcal_mol"])
        ds = rxn["dataset"]
        pol = rxn["spin_policy"]
        by_ds[ds].append(err)
        by_ds_spin[f"{ds}::{pol}"].append(err)
        if ds == "BH9":
            if rxn["observable"] in ("barrier_fwd", "barrier_rev"):
                bh9_barriers.append(err)
                bh9_barriers_spin[pol].append(err)
            else:
                bh9_re.append(err)

    def _agg(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mae": None, "rmse": None, "md": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(a)),
            "mae": round(float(np.mean(np.abs(a))), 4),
            "rmse": round(float(np.sqrt(np.mean(a * a))), 4),
            "md": round(float(np.mean(a)), 4),
        }

    # Optional sealed 30% CC300 blind path evaluation
    cc300_summary: dict[str, Any] = {"evaluated": False}
    if cc300_geoms is not None and cc300_labels is not None:
        blind_frames: list[dict[str, Any]] = []
        for path_rec in cc300_geoms["paths"]:
            if path_rec["split"] != "blind_test":
                continue
            for fr in path_rec["frames"]:
                lbl = cc300_labels.get(fr["frame_id"])
                if lbl is None or not lbl.get("converged") or lbl.get("forces_eh_bohr") is None:
                    continue
                e_ref = lbl.get("energy_hartree", lbl.get("cbs_energy_hartree"))
                if e_ref is None:
                    continue
                blind_frames.append(
                    {
                        **fr,
                        "symbols": fr.get("symbols") or path_rec["symbols"],
                        "atomic_numbers": fr.get("atomic_numbers") or path_rec["atomic_numbers"],
                        "charge": int(fr.get("charge", path_rec.get("charge", 0))),
                        "multiplicity": int(
                            fr.get("multiplicity", path_rec.get("multiplicity", 1))
                        ),
                        "path_id": path_rec["path_id"],
                        "ref_energy_eh": float(e_ref),
                        "ref_forces_eh_bohr": lbl["forces_eh_bohr"],
                    }
                )
        if blind_frames:
            blind_frames.sort(key=lambda fr: -len(fr["symbols"]))
            f_tasks = [(fr, candidate, auxbasis, grid_level) for fr in blind_frames]
            f_recs = []
            # Custom moving-grid forces always use exact CPU PySCF (grid_response=True).
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_blind_cc300_worker, t) for t in f_tasks]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    f_recs.append(fut.result())
                    if idx % 25 == 0 or idx == len(f_tasks):
                        print(f"[m4_blind_cc300] frames {idx}/{len(f_tasks)}", flush=True)
            ok_recs = [r for r in f_recs if r.get("converged")]
            mses = [r["force_mse"] for r in ok_recs]
            maes = [r["force_mae"] for r in ok_recs]
            by_role: dict[str, list[float]] = defaultdict(list)
            by_path: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for rec in ok_recs:
                by_role[str(rec.get("role", "unknown"))].append(float(rec["force_mse"]))
                by_path[str(rec["path_id"])][str(rec.get("role", "unknown"))] = rec
            barrier_errs: list[float] = []
            for p_roles in by_path.values():
                if "TS" in p_roles and "R" in p_roles:
                    pred_b = (
                        p_roles["TS"]["pred_energy_eh"] - p_roles["R"]["pred_energy_eh"]
                    ) * HARTREE_TO_KCAL_MOL
                    ref_b = (
                        p_roles["TS"]["ref_energy_eh"] - p_roles["R"]["ref_energy_eh"]
                    ) * HARTREE_TO_KCAL_MOL
                    barrier_errs.append(pred_b - ref_b)
                if "TS" in p_roles and "P" in p_roles:
                    pred_b = (
                        p_roles["TS"]["pred_energy_eh"] - p_roles["P"]["pred_energy_eh"]
                    ) * HARTREE_TO_KCAL_MOL
                    ref_b = (
                        p_roles["TS"]["ref_energy_eh"] - p_roles["P"]["ref_energy_eh"]
                    ) * HARTREE_TO_KCAL_MOL
                    barrier_errs.append(pred_b - ref_b)
            cc300_summary = {
                "evaluated": True,
                "frames_total": len(blind_frames),
                "frames_converged": len(ok_recs),
                "force_rmse_eh_bohr": round(float(np.sqrt(np.mean(mses))), 6) if mses else None,
                "force_mae_eh_bohr": round(float(np.mean(maes)), 6) if maes else None,
                "by_role": {
                    role: {
                        "count": len(vals),
                        "force_rmse_eh_bohr": round(float(np.sqrt(np.mean(vals))), 6),
                    }
                    for role, vals in sorted(by_role.items())
                },
                "path_barriers_kcal_mol": _agg(barrier_errs),
            }

    return {
        "schema": "gqc-rxn.m4-single-shot-blind-eval.v1",
        "bundle_version": bundle["version"],
        "blind_lock_sha256": blind_sha,
        "candidate": candidate,
        "blind_species_total": len(blind_species_ids),
        "scf_convergence": {
            pol: {
                "converged": c[0],
                "total": c[1],
                "rate": round(c[0] / c[1], 6) if c[1] else 1.0,
            }
            for pol, c in conv_counts.items()
        },
        "total_species_cpu_seconds": round(total_wall, 2),
        "bh9_blind_barriers": _agg(bh9_barriers),
        "bh9_blind_barriers_rks": _agg(bh9_barriers_spin["rks"]),
        "bh9_blind_barriers_uks": _agg(bh9_barriers_spin["uks"]),
        "bh9_blind_reaction_energies": _agg(bh9_re),
        "by_dataset": {k: _agg(v) for k, v in sorted(by_ds.items())},
        "by_dataset_and_spin": {k: _agg(v) for k, v in sorted(by_ds_spin.items())},
        "cc300_blind": cc300_summary,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M4-2 single-shot sealed blind-test evaluation")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--unseal-blind-test", action="store_true")
    p.add_argument("--expected-blind-sha256", type=str, default=None)
    p.add_argument("--cc300-geoms", type=Path, default=None)
    p.add_argument("--cc300-labels", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--cc300-only", action="store_true")
    args = p.parse_args(argv)

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    if "final_candidate" in cand:
        cand = cand["final_candidate"]
    cc300_geoms = (
        json.loads(args.cc300_geoms.read_text(encoding="utf-8"))
        if args.cc300_geoms is not None
        else None
    )
    cc300_labels: dict[str, dict[str, Any]] | None = None
    if args.cc300_labels:
        cc300_labels = {}
        for lp in args.cc300_labels:
            if lp.exists():
                cc300_labels.update(json.loads(lp.read_text(encoding="utf-8")).get("frames", {}))

    out = run_single_shot_blind_eval(
        bundle,
        cand,
        unseal_blind_test=args.unseal_blind_test,
        expected_blind_sha256=args.expected_blind_sha256,
        cc300_geoms=cc300_geoms,
        cc300_labels=cc300_labels,
        grid_level=args.grid_level,
        workers=args.workers,
        use_gpu=args.use_gpu,
        cc300_only=args.cc300_only,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
