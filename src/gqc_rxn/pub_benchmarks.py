"""Publication-grade zero-shot reaction & large-system benchmarks (P1-1 #16 & P1-2 #17).

Supports two cleanly separated modes (zero retuning of frozen v1.0 GQC-Rxn-3c):
1. ``refdata``: Evaluates Phase-1-compatible reactions from ``refdata`` ``.din`` +
   ``.xyz`` benchmarks such as **CYCLO70** (Alfonso-Ramos et al., JCTC 2025,
   DLPNO-CCSD(T)/CBS(TZ,QZ) cycloaddition barriers & reaction energies), **L7**
   (large dispersion complexes up to 112 atoms), and **S30L** (giant host-guest
   supramolecular complexes up to ~200 atoms), with multi-GPU sharding & merging.
2. ``cc300-baseline``: Evaluates matched reference baselines (``wb97x-3c`` and
   ``wb97m-v``) on the exact same 415 sealed ``GQC-Rxn-CC300`` blind frames
   (83 paths, DF-CCSD(T)/CBS forces + path barriers) for apples-to-apples IRC
   force/barrier comparison against ``GQC-Rxn-3c``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL, PHASE1_ELEMENTS
from gqc_rxn.datasets import ANGSTROM_TO_BOHR, parse_din_entries, parse_xyz_file
from gqc_rxn.pub_geom_bench import _eval_method_ef_cpu
from gqc_rxn.pub_gmtkn55 import _evaluate_species_energy


def load_refdata_din_bundle(
    din_path: Path,
    xyz_dir: Path,
    *,
    dataset_name: str,
    max_atoms: int | None = None,
    all_elements: bool = False,
) -> dict[str, Any]:
    """Load Phase-1 (or full H-Rn) reactions from an Otero-de-la-Roza ``refdata`` ``.din`` set."""
    from gqc_rxn.datasets import SYMBOL_TO_Z

    allowed_elements = set(SYMBOL_TO_Z.keys()) if all_elements else set(PHASE1_ELEMENTS)
    entries = parse_din_entries(din_path)
    species: dict[str, dict[str, Any]] = {}
    reactions: list[dict[str, Any]] = []

    for label, stoich, ref_kcal in entries:
        sp_objs: list[tuple[str, float, dict[str, Any]]] = []
        all_ok = True
        for mol_name, coeff in stoich:
            xyz_path = xyz_dir / f"{mol_name}.xyz"
            if not xyz_path.exists():
                all_ok = False
                break
            sid = f"{dataset_name}::{mol_name}"
            if sid not in species:
                try:
                    geom = parse_xyz_file(xyz_path, species_id=sid, dataset=dataset_name)
                except ValueError:
                    all_ok = False
                    break
                if not all(sym in allowed_elements for sym in geom.symbols):
                    all_ok = False
                    break
                if max_atoms is not None and len(geom.symbols) > max_atoms:
                    all_ok = False
                    break
                species[sid] = {
                    "species_id": sid,
                    "dataset": dataset_name,
                    "symbols": list(geom.symbols),
                    "atomic_numbers": list(geom.atomic_numbers),
                    "coords_angstrom": [list(c) for c in geom.coords_angstrom],
                    "charge": int(geom.charge),
                    "multiplicity": int(geom.multiplicity),
                }
            sp_objs.append((sid, float(coeff), species[sid]))
        if not all_ok:
            continue
        pol = "uks" if any(int(sp["multiplicity"]) != 1 for _, _, sp in sp_objs) else "rks"
        reactions.append(
            {
                "reaction_id": f"{dataset_name}::{label}",
                "dataset": dataset_name,
                "spin_policy": pol,
                "stoichiometry": [[sid, coeff] for sid, coeff, _ in sp_objs],
                "reference_kcal_mol": float(ref_kcal),
            }
        )

    # Prune any species parsed before a skipped reaction
    used_sids = {sid for rxn in reactions for sid, _c in rxn["stoichiometry"]}
    species = {sid: sp for sid, sp in species.items() if sid in used_sids}

    return {
        "schema": "gqc-rxn.pub-refdata-bundle.v1",
        "dataset": dataset_name,
        "n_reactions_total": len(entries),
        "n_reactions_phase1": len(reactions),
        "n_species": len(species),
        "max_atoms": max((len(sp["symbols"]) for sp in species.values()), default=0),
        "species": species,
        "reactions": reactions,
    }


def score_refdata_bundle(
    bundle: dict[str, Any],
    energies_eh: dict[str, float],
    *,
    method: str,
    total_wall_seconds: float = 0.0,
) -> dict[str, Any]:
    """Compute MAE, RMSE, MD, and per-reaction details for a refdata benchmark."""
    errs: list[float] = []
    by_spin: dict[str, list[float]] = defaultdict(list)
    per_rxn: list[dict[str, Any]] = []

    for rxn in bundle["reactions"]:
        if any(str(sid) not in energies_eh for sid, _c in rxn["stoichiometry"]):
            continue
        pred = (
            sum(float(c) * energies_eh[str(sid)] for sid, c in rxn["stoichiometry"])
            * HARTREE_TO_KCAL_MOL
        )
        ref = float(rxn["reference_kcal_mol"])
        err = pred - ref
        errs.append(err)
        by_spin[str(rxn["spin_policy"])].append(err)
        per_rxn.append(
            {
                "reaction_id": rxn["reaction_id"],
                "spin_policy": rxn["spin_policy"],
                "ref_kcal_mol": round(ref, 4),
                "pred_kcal_mol": round(pred, 4),
                "err_kcal_mol": round(err, 4),
            }
        )

    def _agg(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mae": None, "rmse": None, "md": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(a)),
            "mae": round(float(np.mean(np.abs(a))), 4),
            "rmse": round(float(np.sqrt(np.mean(a * a))), 4),
            "md": round(float(np.mean(a)), 4),
            "max_abs": round(float(np.max(np.abs(a))), 4),
        }

    conv = {"rks": [0, 0], "uks": [0, 0]}
    for sid, sp in bundle["species"].items():
        pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
        conv[pol][1] += 1
        if sid in energies_eh:
            conv[pol][0] += 1

    return {
        "schema": "gqc-rxn.pub-refdata-eval.v1",
        "dataset": bundle["dataset"],
        "method": method,
        "n_species_total": len(bundle["species"]),
        "max_atoms": bundle["max_atoms"],
        "scf_convergence": {
            pol: {
                "converged": c[0],
                "total": c[1],
                "rate": round(c[0] / c[1], 6) if c[1] else 1.0,
            }
            for pol, c in conv.items()
        },
        "overall": _agg(errs),
        "by_spin": {k: _agg(v) for k, v in sorted(by_spin.items())},
        "total_species_wall_seconds": round(total_wall_seconds, 2),
        "reactions": per_rxn,
    }


def _cc300_baseline_worker(
    task: tuple[dict[str, Any], str, dict[str, Any] | None, Path | None, int],
) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    frame, method, candidate, vdzp_nwchem, grid_level = task
    coords_bohr = np.asarray(frame["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    t0 = time.perf_counter()
    try:
        e_tot, forces, ok = _eval_method_ef_cpu(
            frame,
            coords_bohr,
            method=method,
            candidate=candidate,
            vdzp_nwchem=vdzp_nwchem,
            grid_level=grid_level,
        )
        if not ok:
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


def run_cc300_blind_baseline(
    cc300_geoms: dict[str, Any],
    cc300_labels: dict[str, dict[str, Any]],
    *,
    method: str,
    candidate: dict[str, Any] | None = None,
    vdzp_nwchem: Path | None = None,
    grid_level: int = 3,
    workers: int = 64,
) -> dict[str, Any]:
    """Evaluate matched baseline energies + moving-grid forces on all 415 CC300 blind frames."""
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
                    "multiplicity": int(fr.get("multiplicity", path_rec.get("multiplicity", 1))),
                    "path_id": path_rec["path_id"],
                    "ref_energy_eh": float(e_ref),
                    "ref_forces_eh_bohr": lbl["forces_eh_bohr"],
                }
            )
    blind_frames.sort(key=lambda fr: (-len(fr["symbols"]), fr["frame_id"]))
    tasks = [(fr, method, candidate, vdzp_nwchem, grid_level) for fr in blind_frames]
    recs: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_cc300_baseline_worker, t) for t in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            recs.append(fut.result())
            if idx % 50 == 0 or idx == len(tasks):
                n_ok = sum(1 for r in recs if r.get("converged"))
                print(f"[pub_cc300 {method}] {idx}/{len(tasks)} (conv={n_ok}/{idx})", flush=True)

    ok_recs = [r for r in recs if r.get("converged")]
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

    arr_b = np.asarray(barrier_errs, dtype=np.float64)
    return {
        "schema": "gqc-rxn.pub-cc300-blind-baseline.v1",
        "method": method,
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
        "path_barriers_kcal_mol": {
            "count": int(len(arr_b)),
            "mae": round(float(np.mean(np.abs(arr_b))), 4) if len(arr_b) else None,
            "rmse": round(float(np.sqrt(np.mean(arr_b * arr_b))), 4) if len(arr_b) else None,
            "md": round(float(np.mean(arr_b)), 4) if len(arr_b) else None,
        },
        "total_cpu_seconds": round(sum(float(r.get("wall", 0.0)) for r in recs), 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Publication zero-shot refdata & CC300 baseline benchmarks"
    )
    p.add_argument("--mode", choices=("refdata", "cc300-baseline"), required=True)
    p.add_argument(
        "--method",
        choices=("gqc-rxn-3c", "wb97x-3c", "wb97m-v", "r2scan-3c", "m062x-d3"),
        required=True,
    )
    p.add_argument("--candidate", type=Path, default=None)
    p.add_argument("--vdzp-nwchem", type=Path, default=None)
    p.add_argument("--din", type=Path, default=None)
    p.add_argument("--xyz-dir", type=Path, default=None)
    p.add_argument("--dataset-name", type=str, default="REFDATA")
    p.add_argument("--max-atoms", type=int, default=None)
    p.add_argument("--all-elements", action="store_true")
    p.add_argument("--cc300-geoms", type=Path, default=None)
    p.add_argument("--cc300-labels", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--merge-shards", type=Path, nargs="*", default=[])
    args = p.parse_args(argv)

    cand = None
    if args.candidate is not None:
        raw_c = json.loads(args.candidate.read_text(encoding="utf-8"))
        cand = raw_c.get("final_candidate", raw_c)

    if args.mode == "cc300-baseline":
        assert args.cc300_geoms is not None and args.cc300_labels is not None
        geoms = json.loads(args.cc300_geoms.read_text(encoding="utf-8"))
        labels = json.loads(args.cc300_labels.read_text(encoding="utf-8")).get("frames", {})
        out = run_cc300_blind_baseline(
            geoms,
            labels,
            method=args.method,
            candidate=cand,
            vdzp_nwchem=args.vdzp_nwchem,
            grid_level=args.grid_level,
            workers=args.workers,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(
            f"[pub_cc300 {args.method}] DONE: conv={out['frames_converged']}/{out['frames_total']} "
            f"force_mae={out['force_mae_eh_bohr']} rmse={out['force_rmse_eh_bohr']} "
            f"barriers={out['path_barriers_kcal_mol']}",
            flush=True,
        )
        return 0

    assert args.din is not None and args.xyz_dir is not None
    bundle = load_refdata_din_bundle(
        args.din,
        args.xyz_dir,
        dataset_name=args.dataset_name,
        max_atoms=args.max_atoms,
        all_elements=args.all_elements,
    )
    if args.merge_shards:
        energies: dict[str, float] = {}
        tot_wall = 0.0
        for sp_path in args.merge_shards:
            sh = json.loads(sp_path.read_text(encoding="utf-8"))
            energies.update({k: float(v) for k, v in sh["energies"].items()})
            tot_wall += float(sh.get("wall_seconds", 0.0))
        out = score_refdata_bundle(
            bundle, energies, method=args.method, total_wall_seconds=tot_wall
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(
            f"[pub_refdata {args.dataset_name} {args.method}] overall={out['overall']} "
            f"conv={out['scf_convergence']}",
            flush=True,
        )
        return 0

    vdzp_cache = None
    if args.method == "wb97x-3c":
        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        assert args.vdzp_nwchem is not None
        b_d, e_d = load_vdzp_basis_and_ecp(args.vdzp_nwchem)
        vdzp_cache = {"basis": b_d, "ecp": e_d}

    all_sids = sorted(
        bundle["species"].keys(), key=lambda s: (-len(bundle["species"][s]["symbols"]), s)
    )
    target_sids = (
        all_sids[args.shard_index :: args.shard_count] if args.shard_count > 1 else all_sids
    )
    energies = {}
    conv_counts = {"rks": [0, 0], "uks": [0, 0]}
    t0 = time.perf_counter()
    for idx, sid in enumerate(target_sids, 1):
        sp = bundle["species"][sid]
        pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
        conv_counts[pol][1] += 1
        try:
            e_val, ok = _evaluate_species_energy(
                sp,
                method=args.method,
                candidate=cand,
                grid_level=args.grid_level,
                use_gpu=args.use_gpu,
                vdzp_cache=vdzp_cache,
            )
        except Exception:
            e_val, ok = None, False
        if ok and e_val is not None:
            energies[sid] = e_val
            conv_counts[pol][0] += 1
        if idx % 20 == 0 or idx == len(target_sids):
            print(
                f"[pub_refdata {args.dataset_name} {args.method} "
                f"s{args.shard_index}/{args.shard_count}] "
                f"{idx}/{len(target_sids)} (rks={conv_counts['rks'][0]}/{conv_counts['rks'][1]}, "
                f"uks={conv_counts['uks'][0]}/{conv_counts['uks'][1]})",
                flush=True,
            )
    wall = time.perf_counter() - t0
    if args.shard_count > 1:
        payload: dict[str, Any] = {
            "schema": "gqc-rxn.pub-refdata-shard.v1",
            "dataset": args.dataset_name,
            "method": args.method,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "energies": energies,
            "conv_counts": conv_counts,
            "wall_seconds": round(wall, 2),
        }
    else:
        payload = score_refdata_bundle(
            bundle, energies, method=args.method, total_wall_seconds=wall
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
