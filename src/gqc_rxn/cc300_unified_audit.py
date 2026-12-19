"""Unified CC300 blind-test force evaluation, aggregation, and clustered bootstrap audit.

Resolves three peer-review findings on the sealed 415-frame (83-path) GQC-Rxn-CC300
blind benchmark:
1. Eliminates the aggregation mismatch between ``pub_benchmarks.py`` (frame-averaged
   MAE and ``sqrt(mean(frame_mse))``) and ``pub_ai_tb_baselines.py`` (atom-component
   pooled MAE and RMSE across all 14,280 Cartesian force components) by evaluating
   every method from stored per-frame energies and forces under BOTH strictly uniform
   formulas.
2. Evaluates ``r2SCAN-3c`` both without gCP (reproducing the original archived baseline)
   and with official analytical ``pyscf.dispersion.gcp(..., method="r2scan3c")``
   counterpoise energies and forces.
3. Computes 83-path clustered paired bootstrap 95% confidence intervals (100,000
   resamples, ``seed=20261218``) for overall forces, all five IRC reaction stages
   (``R``, ``pre_TS``, ``TS``, ``post_TS``, ``P``), and the 166 path barriers.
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
from scipy.stats import wilcoxon

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import ANGSTROM_TO_BOHR
from gqc_rxn.pub_ai_tb_baselines import (
    _build_mace_omol_evaluator,
    apply_m062x_d3_zero_to_sp_results,
    eval_gxtb_species,
)
from gqc_rxn.pub_geom_bench import _eval_method_ef_cpu

ROLES_ORDERED: tuple[str, ...] = ("R", "pre_TS", "TS", "post_TS", "P")


def load_cc300_blind_frames(
    cc300_geoms: dict[str, Any],
    cc300_labels: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return all converged sealed blind-test CC300 frames with CBS reference E & F."""
    lbl_map = cc300_labels.get("frames", cc300_labels)
    frames: list[dict[str, Any]] = []
    for path_rec in cc300_geoms["paths"]:
        if path_rec.get("split") != "blind_test":
            continue
        for fr in path_rec["frames"]:
            fid = str(fr["frame_id"])
            lbl = lbl_map.get(fid)
            if lbl is None or not lbl.get("converged") or lbl.get("forces_eh_bohr") is None:
                continue
            e_ref = lbl.get("energy_hartree", lbl.get("cbs_energy_hartree"))
            if e_ref is None:
                continue
            frames.append(
                {
                    "frame_id": fid,
                    "path_id": str(path_rec["path_id"]),
                    "role": str(fr["role"]),
                    "symbols": list(fr.get("symbols") or path_rec["symbols"]),
                    "atomic_numbers": list(fr.get("atomic_numbers") or path_rec["atomic_numbers"]),
                    "coords_angstrom": fr["coords_angstrom"],
                    "charge": int(fr.get("charge", path_rec.get("charge", 0))),
                    "multiplicity": int(fr.get("multiplicity", path_rec.get("multiplicity", 1))),
                    "ref_energy_eh": float(e_ref),
                    "ref_forces_eh_bohr": lbl["forces_eh_bohr"],
                }
            )
    frames.sort(key=lambda x: (x["path_id"], x["role"], x["frame_id"]))
    return frames


def compute_r2scan3c_gcp_ef(frame: dict[str, Any]) -> tuple[float, np.ndarray]:
    """Compute official analytical gCP energy (Eh) and force (Eh/bohr) for r2SCAN-3c."""
    from pyscf import gto
    from pyscf.dispersion import gcp

    atoms = [
        (sym, (float(c[0]), float(c[1]), float(c[2])))
        for sym, c in zip(frame["symbols"], frame["coords_angstrom"], strict=True)
    ]
    mol = gto.M(
        atom=atoms,
        basis="def2-svp",
        charge=int(frame["charge"]),
        spin=int(frame["multiplicity"]) - 1,
        unit="Angstrom",
        verbose=0,
        parse_arg=False,
    )
    res = gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=True)
    e_gcp = float(res["energy"])
    # Forces are negative nuclear gradient.
    f_gcp = -np.asarray(res["gradient"], dtype=np.float64)
    return e_gcp, f_gcp


def _eval_one_cpu_worker(
    task: tuple[dict[str, Any], str, dict[str, Any] | None, str | None, int, str | None],
) -> tuple[str, dict[str, Any]]:
    """Evaluate one CC300 blind frame in a single-threaded CPU worker."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        from pyscf import lib as pyscf_lib

        pyscf_lib.num_threads(1)
    except Exception:
        pass
    frame, method, candidate, vdzp_nwchem_str, grid_level, gxtb_bin_str = task
    fid = frame["frame_id"]
    t0 = time.perf_counter()
    try:
        if method == "gxtb":
            assert gxtb_bin_str is not None
            e_tot, forces, ok, err = eval_gxtb_species(
                frame, gxtb_bin=Path(gxtb_bin_str), compute_forces=True
            )
            wall = time.perf_counter() - t0
            if not ok or e_tot is None or forces is None:
                return fid, {"converged": False, "error": err, "wall_seconds": round(wall, 4)}
            return fid, {
                "converged": True,
                "energy_eh": float(e_tot),
                "forces_eh_bohr": np.asarray(forces, dtype=np.float64).tolist(),
                "wall_seconds": round(wall, 4),
            }

        coords_bohr = np.asarray(frame["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
        vdzp_path = Path(vdzp_nwchem_str) if vdzp_nwchem_str else None
        # Keep include_gcp=False here so cc300_unified_audit records both no-gCP
        # (archived baseline) and official with-gCP energies/forces cleanly.
        e_tot, forces, ok = _eval_method_ef_cpu(
            frame,
            coords_bohr,
            method=method,
            candidate=candidate,
            vdzp_nwchem=vdzp_path,
            grid_level=grid_level,
            include_gcp=False,
        )
        wall = time.perf_counter() - t0
        if not ok:
            return fid, {"converged": False, "wall_seconds": round(wall, 4)}
        rec: dict[str, Any] = {
            "converged": True,
            "energy_eh": float(e_tot),
            "forces_eh_bohr": np.asarray(forces, dtype=np.float64).tolist(),
            "wall_seconds": round(wall, 4),
        }
        # For r2scan-3c, also attach exact analytical gCP energy & force in the same pass.
        if method == "r2scan-3c":
            e_gcp, f_gcp = compute_r2scan3c_gcp_ef(frame)
            rec["e_gcp_eh"] = e_gcp
            rec["f_gcp_eh_bohr"] = f_gcp.tolist()
            rec["energy_with_gcp_eh"] = float(e_tot) + e_gcp
            rec["forces_with_gcp_eh_bohr"] = (np.asarray(forces, dtype=np.float64) + f_gcp).tolist()
        return fid, rec
    except Exception as exc:
        return fid, {
            "converged": False,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_seconds": round(time.perf_counter() - t0, 4),
        }


def run_eval_cc300_per_frame(
    frames: list[dict[str, Any]],
    *,
    method: str,
    out_path: Path,
    candidate: dict[str, Any] | None = None,
    vdzp_nwchem: Path | None = None,
    grid_level: int = 3,
    workers: int = 32,
    shard_index: int = 0,
    shard_count: int = 1,
    mace_model: str | None = None,
    mace_device: str = "cpu",
    gxtb_bin: Path = Path("/data/jzzeng/gqc-rxn/tools/gxtb/xtb-6.7.1/bin/xtb"),
    m062x_base_sp: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate and persist per-frame CC300 blind energies and forces (resumable)."""
    # Sort descending by atom count before strided sharding so shards are load-balanced.
    ordered = sorted(frames, key=lambda fr: (-len(fr["symbols"]), fr["frame_id"]))
    shard_frames = [fr for i, fr in enumerate(ordered) if i % shard_count == shard_index]

    results: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))

    if method == "m062x-d3":
        assert m062x_base_sp is not None, "--m062x-base-sp required for method=m062x-d3"
        base_sp = json.loads(m062x_base_sp.read_text(encoding="utf-8"))
        sp_map = {fr["frame_id"]: fr for fr in shard_frames}
        sub_base = {fid: base_sp[fid] for fid in sp_map if fid in base_sp}
        results = apply_m062x_d3_zero_to_sp_results(sp_map, sub_base, include_forces=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results) + "\n", encoding="utf-8")
        print(f"[cc300_audit m062x-d3] applied D3(0) to {len(results)} frames", flush=True)
        return results

    todo = [fr for fr in shard_frames if not results.get(fr["frame_id"], {}).get("converged")]
    print(
        f"[cc300_audit {method}] shard {shard_index}/{shard_count}: "
        f"{len(shard_frames)} total, {len(todo)} todo",
        flush=True,
    )
    if not todo:
        return results

    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _flush() -> None:
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(results) + "\n", encoding="utf-8")
        tmp.replace(out_path)

    t_start = time.perf_counter()
    if method == "mace-omol":
        fn = _build_mace_omol_evaluator(mace_model, mace_device)
        for idx, fr in enumerate(todo, 1):
            t0 = time.perf_counter()
            e, f, ok, err = fn(fr, True)
            results[fr["frame_id"]] = {
                "converged": bool(ok),
                "energy_eh": float(e) if e is not None else None,
                "forces_eh_bohr": (f.tolist() if f is not None else None),
                "error": err,
                "wall_seconds": round(time.perf_counter() - t0, 4),
            }
            if idx % 25 == 0 or idx == len(todo):
                _flush()
                print(
                    f"[cc300_audit mace-omol] {idx}/{len(todo)} "
                    f"({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )
        return results

    vdzp_str = str(vdzp_nwchem) if vdzp_nwchem is not None else None
    gxtb_str = str(gxtb_bin) if method == "gxtb" else None
    tasks = [(fr, method, candidate, vdzp_str, grid_level, gxtb_str) for fr in todo]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_eval_one_cpu_worker, t) for t in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fid, rec = fut.result()
            results[fid] = rec
            if idx % 25 == 0 or idx == len(tasks):
                _flush()
                n_ok = sum(1 for v in results.values() if v.get("converged"))
                print(
                    f"[cc300_audit {method} s{shard_index}] {idx}/{len(tasks)} "
                    f"(conv={n_ok}/{len(results)}, {time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )
    return results


def _path_arrays_for_method(
    frames_by_path: dict[str, list[dict[str, Any]]],
    path_ids: list[str],
    sp_map: dict[str, dict[str, Any]],
    *,
    use_gcp_fields: bool = False,
) -> dict[str, Any]:
    """Precompute per-path force and barrier error sufficient statistics for fast bootstrap.

    All force quantities are stored in Eh/bohr (converted to mEh/bohr at reporting time).
    """
    n_paths = len(path_ids)
    e_key = "energy_with_gcp_eh" if use_gcp_fields else "energy_eh"
    f_key = "forces_with_gcp_eh_bohr" if use_gcp_fields else "forces_eh_bohr"

    # Per-path pooled sufficient stats (sum of |err|, sum of err^2, number of components).
    p_abs_sum = np.zeros(n_paths, dtype=np.float64)
    p_sq_sum = np.zeros(n_paths, dtype=np.float64)
    p_n_comp = np.zeros(n_paths, dtype=np.float64)

    # Per-path frame-averaged stats (sum of per-frame MAE, sum of per-frame MSE,
    # sum of per-frame RMSE, number of frames).
    p_frame_mae_sum = np.zeros(n_paths, dtype=np.float64)
    p_frame_mse_sum = np.zeros(n_paths, dtype=np.float64)
    p_frame_rmse_sum = np.zeros(n_paths, dtype=np.float64)
    p_n_frames = np.zeros(n_paths, dtype=np.float64)

    # Per-role arrays indexed by [path_idx] (each path has exactly 1 frame per role).
    role_abs_sum = {r: np.zeros(n_paths, dtype=np.float64) for r in ROLES_ORDERED}
    role_sq_sum = {r: np.zeros(n_paths, dtype=np.float64) for r in ROLES_ORDERED}
    role_n_comp = {r: np.zeros(n_paths, dtype=np.float64) for r in ROLES_ORDERED}
    role_frame_mae = {r: np.zeros(n_paths, dtype=np.float64) for r in ROLES_ORDERED}
    role_frame_mse = {r: np.zeros(n_paths, dtype=np.float64) for r in ROLES_ORDERED}
    role_frame_rmse = {r: np.zeros(n_paths, dtype=np.float64) for r in ROLES_ORDERED}
    role_present = {r: np.zeros(n_paths, dtype=np.float64) for r in ROLES_ORDERED}

    # Path barriers (2 barriers per path: TS - R and TS - P).
    p_barrier_abs_sum = np.zeros(n_paths, dtype=np.float64)
    p_barrier_sq_sum = np.zeros(n_paths, dtype=np.float64)
    p_barrier_signed_sum = np.zeros(n_paths, dtype=np.float64)
    p_n_barriers = np.zeros(n_paths, dtype=np.float64)

    ts_frame_details: list[dict[str, Any]] = []
    n_conv = 0
    n_tot = 0

    for pi, pid in enumerate(path_ids):
        role_e: dict[str, tuple[float, float]] = {}
        for fr in frames_by_path[pid]:
            n_tot += 1
            fid = fr["frame_id"]
            role = fr["role"]
            rec = sp_map.get(fid)
            if rec is None or not rec.get("converged") or rec.get(f_key) is None:
                continue
            n_conv += 1
            f_pred = np.asarray(rec[f_key], dtype=np.float64)
            f_ref = np.asarray(fr["ref_forces_eh_bohr"], dtype=np.float64)
            diff = (f_pred - f_ref).ravel()
            abs_d = np.abs(diff)
            sq_d = diff * diff
            nc = float(diff.size)

            f_mae = float(np.mean(abs_d))
            f_mse = float(np.mean(sq_d))
            f_rmse = float(np.sqrt(f_mse))

            p_abs_sum[pi] += float(np.sum(abs_d))
            p_sq_sum[pi] += float(np.sum(sq_d))
            p_n_comp[pi] += nc
            p_frame_mae_sum[pi] += f_mae
            p_frame_mse_sum[pi] += f_mse
            p_frame_rmse_sum[pi] += f_rmse
            p_n_frames[pi] += 1.0

            if role in role_abs_sum:
                role_abs_sum[role][pi] += float(np.sum(abs_d))
                role_sq_sum[role][pi] += float(np.sum(sq_d))
                role_n_comp[role][pi] += nc
                role_frame_mae[role][pi] = f_mae
                role_frame_mse[role][pi] = f_mse
                role_frame_rmse[role][pi] = f_rmse
                role_present[role][pi] = 1.0

            if role == "TS":
                ts_frame_details.append(
                    {
                        "frame_id": fid,
                        "path_id": pid,
                        "n_atoms": len(fr["symbols"]),
                        "n_components": int(diff.size),
                        "force_mae_mEh_bohr": round(f_mae * 1e3, 4),
                        "force_rmse_mEh_bohr": round(f_rmse * 1e3, 4),
                        "force_max_abs_mEh_bohr": round(float(np.max(abs_d)) * 1e3, 4),
                    }
                )

            if rec.get(e_key) is not None:
                role_e[role] = (float(rec[e_key]), float(fr["ref_energy_eh"]))

        if "TS" in role_e:
            ts_p, ts_r = role_e["TS"]
            for end in ("R", "P"):
                if end in role_e:
                    ep, er = role_e[end]
                    err_kcal = ((ts_p - ep) - (ts_r - er)) * HARTREE_TO_KCAL_MOL
                    p_barrier_abs_sum[pi] += abs(err_kcal)
                    p_barrier_sq_sum[pi] += err_kcal * err_kcal
                    p_barrier_signed_sum[pi] += err_kcal
                    p_n_barriers[pi] += 1.0

    return {
        "n_frames_total": n_tot,
        "n_frames_converged": n_conv,
        "n_paths": n_paths,
        "p_abs_sum": p_abs_sum,
        "p_sq_sum": p_sq_sum,
        "p_n_comp": p_n_comp,
        "p_frame_mae_sum": p_frame_mae_sum,
        "p_frame_mse_sum": p_frame_mse_sum,
        "p_frame_rmse_sum": p_frame_rmse_sum,
        "p_n_frames": p_n_frames,
        "role_abs_sum": role_abs_sum,
        "role_sq_sum": role_sq_sum,
        "role_n_comp": role_n_comp,
        "role_frame_mae": role_frame_mae,
        "role_frame_mse": role_frame_mse,
        "role_frame_rmse": role_frame_rmse,
        "role_present": role_present,
        "p_barrier_abs_sum": p_barrier_abs_sum,
        "p_barrier_sq_sum": p_barrier_sq_sum,
        "p_barrier_signed_sum": p_barrier_signed_sum,
        "p_n_barriers": p_n_barriers,
        "ts_frame_details": ts_frame_details,
    }


def summarize_method_stats(stats: dict[str, Any]) -> dict[str, Any]:
    """Compute point-estimate pooled, frame-averaged, per-role, and barrier metrics."""
    n_comp = int(np.sum(stats["p_n_comp"]))
    n_fr = int(np.sum(stats["p_n_frames"]))
    pooled_mae = float(np.sum(stats["p_abs_sum"]) / n_comp)
    pooled_rmse = float(np.sqrt(np.sum(stats["p_sq_sum"]) / n_comp))

    # Matches pub_benchmarks.py exact formulas: mean(frame_mae) & sqrt(mean(frame_mse)).
    fa_mae = float(np.sum(stats["p_frame_mae_sum"]) / n_fr)
    fa_rmse = float(np.sqrt(np.sum(stats["p_frame_mse_sum"]) / n_fr))
    fa_mean_rmse = float(np.sum(stats["p_frame_rmse_sum"]) / n_fr)

    pooled_by_role: dict[str, dict[str, Any]] = {}
    fa_by_role: dict[str, dict[str, Any]] = {}
    for r in ROLES_ORDERED:
        rc = int(np.sum(stats["role_n_comp"][r]))
        rf = int(np.sum(stats["role_present"][r]))
        r_p_mae = float(np.sum(stats["role_abs_sum"][r]) / rc)
        r_p_rmse = float(np.sqrt(np.sum(stats["role_sq_sum"][r]) / rc))
        r_fa_mae = float(np.sum(stats["role_frame_mae"][r]) / rf)
        r_fa_rmse = float(np.sqrt(np.sum(stats["role_frame_mse"][r]) / rf))
        r_fa_mean_rmse = float(np.sum(stats["role_frame_rmse"][r]) / rf)
        pooled_by_role[r] = {
            "n_frames": rf,
            "n_components": rc,
            "force_mae_eh_bohr": round(r_p_mae, 6),
            "force_rmse_eh_bohr": round(r_p_rmse, 6),
            "force_mae_mEh_bohr": round(r_p_mae * 1e3, 4),
            "force_rmse_mEh_bohr": round(r_p_rmse * 1e3, 4),
        }
        fa_by_role[r] = {
            "n_frames": rf,
            "force_mae_eh_bohr": round(r_fa_mae, 6),
            "force_rmse_eh_bohr": round(r_fa_rmse, 6),
            "force_mean_frame_rmse_eh_bohr": round(r_fa_mean_rmse, 6),
            "force_mae_mEh_bohr": round(r_fa_mae * 1e3, 4),
            "force_rmse_mEh_bohr": round(r_fa_rmse * 1e3, 4),
            "force_mean_frame_rmse_mEh_bohr": round(r_fa_mean_rmse * 1e3, 4),
        }

    n_bar = int(np.sum(stats["p_n_barriers"]))
    bar_mae = float(np.sum(stats["p_barrier_abs_sum"]) / n_bar) if n_bar else None
    bar_rmse = float(np.sqrt(np.sum(stats["p_barrier_sq_sum"]) / n_bar)) if n_bar else None
    bar_md = float(np.sum(stats["p_barrier_signed_sum"]) / n_bar) if n_bar else None

    return {
        "frames_converged": stats["n_frames_converged"],
        "frames_total": stats["n_frames_total"],
        "n_paths": stats["n_paths"],
        "n_components": n_comp,
        "atom_pooled": {
            "force_mae_eh_bohr": round(pooled_mae, 6),
            "force_rmse_eh_bohr": round(pooled_rmse, 6),
            "force_mae_mEh_bohr": round(pooled_mae * 1e3, 4),
            "force_rmse_mEh_bohr": round(pooled_rmse * 1e3, 4),
            "by_role": pooled_by_role,
        },
        "frame_averaged": {
            "force_mae_eh_bohr": round(fa_mae, 6),
            "force_rmse_eh_bohr": round(fa_rmse, 6),
            "force_mean_frame_rmse_eh_bohr": round(fa_mean_rmse, 6),
            "force_mae_mEh_bohr": round(fa_mae * 1e3, 4),
            "force_rmse_mEh_bohr": round(fa_rmse * 1e3, 4),
            "force_mean_frame_rmse_mEh_bohr": round(fa_mean_rmse * 1e3, 4),
            "by_role": fa_by_role,
        },
        "path_barriers_kcal_mol": {
            "count": n_bar,
            "mae": round(bar_mae, 4) if bar_mae is not None else None,
            "rmse": round(bar_rmse, 4) if bar_rmse is not None else None,
            "md": round(bar_md, 4) if bar_md is not None else None,
        },
    }


def _bootstrap_metric_pair(
    weights: np.ndarray,
    gqc_num: np.ndarray,
    gqc_den: np.ndarray,
    base_num: np.ndarray,
    base_den: np.ndarray,
    *,
    take_sqrt: bool,
    scale: float,
    path_level_gqc: np.ndarray | None = None,
    path_level_base: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact clustered paired bootstrap CIs and two-sided p-value using path counts.

    ``weights`` has shape ``(n_resamples, n_paths)`` containing multinomial path counts
    summing to ``n_paths`` per row.
    """
    g_n = weights @ gqc_num
    g_d = weights @ gqc_den
    b_n = weights @ base_num
    b_d = weights @ base_den

    g_boot = (np.sqrt(g_n / g_d) if take_sqrt else (g_n / g_d)) * scale
    b_boot = (np.sqrt(b_n / b_d) if take_sqrt else (b_n / b_d)) * scale
    d_boot = g_boot - b_boot

    g_pt = float(
        (
            np.sqrt(np.sum(gqc_num) / np.sum(gqc_den))
            if take_sqrt
            else (np.sum(gqc_num) / np.sum(gqc_den))
        )
        * scale
    )
    b_pt = float(
        (
            np.sqrt(np.sum(base_num) / np.sum(base_den))
            if take_sqrt
            else (np.sum(base_num) / np.sum(base_den))
        )
        * scale
    )
    d_pt = g_pt - b_pt

    g_lo, g_hi = np.percentile(g_boot, [2.5, 97.5])
    b_lo, b_hi = np.percentile(b_boot, [2.5, 97.5])
    d_lo, d_hi = np.percentile(d_boot, [2.5, 97.5])

    p_le = float(np.mean(d_boot <= 0.0))
    p_ge = float(np.mean(d_boot >= 0.0))
    p_boot = min(1.0, 2.0 * min(p_le, p_ge))

    excludes_zero = bool(d_hi < 0.0 or d_lo > 0.0)
    if d_hi < 0.0:
        verdict = "gqc_significantly_better"
    elif d_lo > 0.0:
        verdict = "baseline_significantly_better"
    else:
        verdict = "not_significant_ci_includes_zero"

    out: dict[str, Any] = {
        "gqc": round(g_pt, 4),
        "gqc_ci95": [round(float(g_lo), 4), round(float(g_hi), 4)],
        "baseline": round(b_pt, 4),
        "baseline_ci95": [round(float(b_lo), 4), round(float(b_hi), 4)],
        "delta": round(d_pt, 4),
        "delta_ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
        "ci95_excludes_zero": excludes_zero,
        "verdict": verdict,
        "p_bootstrap_two_sided": round(p_boot, 6),
    }
    if path_level_gqc is not None and path_level_base is not None:
        pdiff = path_level_gqc - path_level_base
        out["gqc_path_wins"] = int(np.sum(pdiff < 0.0))
        out["path_ties"] = int(np.sum(pdiff == 0.0))
        nz = pdiff[pdiff != 0.0]
        if nz.size > 0:
            res = wilcoxon(nz)
            out["p_wilcoxon_two_sided"] = round(float(res.pvalue), 6)
        else:
            out["p_wilcoxon_two_sided"] = 1.0
    return out


def build_unified_audit_report(
    frames: list[dict[str, Any]],
    method_sp_maps: dict[str, tuple[dict[str, dict[str, Any]], bool]],
    *,
    gqc_key: str = "gqc-rxn-3c_v13",
    n_resamples: int = 100_000,
    seed: int = 20261218,
    archived_manifests: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the complete unified CC300 aggregation + 83-path clustered bootstrap report."""
    frames_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fr in frames:
        frames_by_path[fr["path_id"]].append(fr)
    path_ids = sorted(frames_by_path.keys())
    n_paths = len(path_ids)

    stats_by_method: dict[str, dict[str, Any]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for mname, (sp_map, use_gcp) in method_sp_maps.items():
        st = _path_arrays_for_method(frames_by_path, path_ids, sp_map, use_gcp_fields=use_gcp)
        stats_by_method[mname] = st
        summaries[mname] = summarize_method_stats(st)

    # Generate exact path-clustered bootstrap count matrix W of shape (n_resamples, n_paths).
    # Chunking keeps peak RAM low while remaining mathematically identical to sampling
    # n_paths path indices with replacement per resample.
    rng = np.random.default_rng(seed)
    weights = np.empty((n_resamples, n_paths), dtype=np.float64)
    chunk = 10_000
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        idx = rng.integers(0, n_paths, size=(end - start, n_paths))
        # Vectorized bincount per row via one-hot accumulation.
        w_chunk = np.zeros((end - start, n_paths), dtype=np.float64)
        np.add.at(w_chunk, (np.arange(end - start)[:, None], idx), 1.0)
        weights[start:end] = w_chunk

    gqc_st = stats_by_method[gqc_key]
    comparisons: dict[str, dict[str, Any]] = {}

    for mname, b_st in stats_by_method.items():
        if mname == gqc_key:
            continue
        comp: dict[str, Any] = {
            "atom_pooled": {
                "overall_force_mae_mEh_bohr": _bootstrap_metric_pair(
                    weights,
                    gqc_st["p_abs_sum"],
                    gqc_st["p_n_comp"],
                    b_st["p_abs_sum"],
                    b_st["p_n_comp"],
                    take_sqrt=False,
                    scale=1e3,
                    path_level_gqc=gqc_st["p_abs_sum"] / gqc_st["p_n_comp"],
                    path_level_base=b_st["p_abs_sum"] / b_st["p_n_comp"],
                ),
                "overall_force_rmse_mEh_bohr": _bootstrap_metric_pair(
                    weights,
                    gqc_st["p_sq_sum"],
                    gqc_st["p_n_comp"],
                    b_st["p_sq_sum"],
                    b_st["p_n_comp"],
                    take_sqrt=True,
                    scale=1e3,
                    path_level_gqc=np.sqrt(gqc_st["p_sq_sum"] / gqc_st["p_n_comp"]),
                    path_level_base=np.sqrt(b_st["p_sq_sum"] / b_st["p_n_comp"]),
                ),
                "by_role_force_mae_mEh_bohr": {},
                "by_role_force_rmse_mEh_bohr": {},
            },
            "frame_averaged": {
                "overall_force_mae_mEh_bohr": _bootstrap_metric_pair(
                    weights,
                    gqc_st["p_frame_mae_sum"],
                    gqc_st["p_n_frames"],
                    b_st["p_frame_mae_sum"],
                    b_st["p_n_frames"],
                    take_sqrt=False,
                    scale=1e3,
                    path_level_gqc=gqc_st["p_frame_mae_sum"] / gqc_st["p_n_frames"],
                    path_level_base=b_st["p_frame_mae_sum"] / b_st["p_n_frames"],
                ),
                "overall_force_rmse_mEh_bohr": _bootstrap_metric_pair(
                    weights,
                    gqc_st["p_frame_mse_sum"],
                    gqc_st["p_n_frames"],
                    b_st["p_frame_mse_sum"],
                    b_st["p_n_frames"],
                    take_sqrt=True,
                    scale=1e3,
                    path_level_gqc=np.sqrt(gqc_st["p_frame_mse_sum"] / gqc_st["p_n_frames"]),
                    path_level_base=np.sqrt(b_st["p_frame_mse_sum"] / b_st["p_n_frames"]),
                ),
                "by_role_force_mae_mEh_bohr": {},
                "by_role_force_rmse_mEh_bohr": {},
            },
            "path_barriers_mae_kcal_mol": _bootstrap_metric_pair(
                weights,
                gqc_st["p_barrier_abs_sum"],
                gqc_st["p_n_barriers"],
                b_st["p_barrier_abs_sum"],
                b_st["p_n_barriers"],
                take_sqrt=False,
                scale=1.0,
                path_level_gqc=gqc_st["p_barrier_abs_sum"] / gqc_st["p_n_barriers"],
                path_level_base=b_st["p_barrier_abs_sum"] / b_st["p_n_barriers"],
            ),
            "path_barriers_rmse_kcal_mol": _bootstrap_metric_pair(
                weights,
                gqc_st["p_barrier_sq_sum"],
                gqc_st["p_n_barriers"],
                b_st["p_barrier_sq_sum"],
                b_st["p_n_barriers"],
                take_sqrt=True,
                scale=1.0,
                path_level_gqc=np.sqrt(gqc_st["p_barrier_sq_sum"] / gqc_st["p_n_barriers"]),
                path_level_base=np.sqrt(b_st["p_barrier_sq_sum"] / b_st["p_n_barriers"]),
            ),
        }
        for r in ROLES_ORDERED:
            comp["atom_pooled"]["by_role_force_mae_mEh_bohr"][r] = _bootstrap_metric_pair(
                weights,
                gqc_st["role_abs_sum"][r],
                gqc_st["role_n_comp"][r],
                b_st["role_abs_sum"][r],
                b_st["role_n_comp"][r],
                take_sqrt=False,
                scale=1e3,
                path_level_gqc=gqc_st["role_abs_sum"][r] / gqc_st["role_n_comp"][r],
                path_level_base=b_st["role_abs_sum"][r] / b_st["role_n_comp"][r],
            )
            comp["atom_pooled"]["by_role_force_rmse_mEh_bohr"][r] = _bootstrap_metric_pair(
                weights,
                gqc_st["role_sq_sum"][r],
                gqc_st["role_n_comp"][r],
                b_st["role_sq_sum"][r],
                b_st["role_n_comp"][r],
                take_sqrt=True,
                scale=1e3,
                path_level_gqc=np.sqrt(gqc_st["role_sq_sum"][r] / gqc_st["role_n_comp"][r]),
                path_level_base=np.sqrt(b_st["role_sq_sum"][r] / b_st["role_n_comp"][r]),
            )
            comp["frame_averaged"]["by_role_force_mae_mEh_bohr"][r] = _bootstrap_metric_pair(
                weights,
                gqc_st["role_frame_mae"][r],
                gqc_st["role_present"][r],
                b_st["role_frame_mae"][r],
                b_st["role_present"][r],
                take_sqrt=False,
                scale=1e3,
                path_level_gqc=gqc_st["role_frame_mae"][r],
                path_level_base=b_st["role_frame_mae"][r],
            )
            comp["frame_averaged"]["by_role_force_rmse_mEh_bohr"][r] = _bootstrap_metric_pair(
                weights,
                gqc_st["role_frame_mse"][r],
                gqc_st["role_present"][r],
                b_st["role_frame_mse"][r],
                b_st["role_present"][r],
                take_sqrt=True,
                scale=1e3,
                path_level_gqc=gqc_st["role_frame_rmse"][r],
                path_level_base=b_st["role_frame_rmse"][r],
            )
        comparisons[mname] = comp

    # TS outlier breakdown for GQC-Rxn-3c v1.3 vs MACE-OMOL-0 and Skala-1.1/TZVP.
    gqc_ts_sorted = sorted(
        gqc_st["ts_frame_details"], key=lambda x: -float(x["force_rmse_mEh_bohr"])
    )
    peer_ts_lookup: dict[str, dict[str, dict[str, Any]]] = {}
    for peer in ("mace-omol-0", "skala-1.1_tzvp", "r2scan-3c_with_gcp", "wb97x-3c"):
        if peer in stats_by_method:
            peer_ts_lookup[peer] = {
                row["frame_id"]: row for row in stats_by_method[peer]["ts_frame_details"]
            }
    ts_top15_outliers: list[dict[str, Any]] = []
    for row in gqc_ts_sorted[:15]:
        entry = dict(row)
        for peer, lkp in peer_ts_lookup.items():
            if row["frame_id"] in lkp:
                entry[f"{peer}_rmse_mEh_bohr"] = lkp[row["frame_id"]]["force_rmse_mEh_bohr"]
                entry[f"{peer}_mae_mEh_bohr"] = lkp[row["frame_id"]]["force_mae_mEh_bohr"]
        ts_top15_outliers.append(entry)

    # Sensitivity check excluding the top-2 extreme multireference TS outliers
    # (T1x::CH4N2O::sid4428::TS and T1x::C5H8O2::sid9531::TS) to diagnose TS RMSE.
    top2_outlier_pids = {row["path_id"] for row in gqc_ts_sorted[:2]}
    keep_mask = np.array([pid not in top2_outlier_pids for pid in path_ids], dtype=bool)
    ts_sensitivity_81: dict[str, Any] = {
        "excluded_path_ids": sorted(top2_outlier_pids),
        "n_paths_remaining": int(np.sum(keep_mask)),
        "methods": {},
    }
    for mname, st in stats_by_method.items():
        rc = float(np.sum(st["role_n_comp"]["TS"][keep_mask]))
        rf = float(np.sum(st["role_present"]["TS"][keep_mask]))
        ts_sensitivity_81["methods"][mname] = {
            "atom_pooled_ts_mae_mEh_bohr": round(
                float(np.sum(st["role_abs_sum"]["TS"][keep_mask]) / rc) * 1e3, 4
            ),
            "atom_pooled_ts_rmse_mEh_bohr": round(
                float(np.sqrt(np.sum(st["role_sq_sum"]["TS"][keep_mask]) / rc)) * 1e3, 4
            ),
            "frame_averaged_ts_mae_mEh_bohr": round(
                float(np.sum(st["role_frame_mae"]["TS"][keep_mask]) / rf) * 1e3, 4
            ),
            "frame_averaged_ts_rmse_mEh_bohr": round(
                float(np.sqrt(np.sum(st["role_frame_mse"]["TS"][keep_mask]) / rf)) * 1e3, 4
            ),
        }

    # Size-distribution summary explaining why pooled vs frame-averaged differs.
    atom_counts = [len(frames_by_path[pid][0]["symbols"]) for pid in path_ids]

    report: dict[str, Any] = {
        "schema": "gqc-rxn.cc300-unified-aggregation-audit.v1",
        "version": "v1.3_frozen",
        "dataset": {
            "n_paths": n_paths,
            "n_frames": len(frames),
            "roles": list(ROLES_ORDERED),
            "n_cartesian_components": int(sum(len(fr["symbols"]) * 3 for fr in frames)),
            "n_barriers": int(np.sum(gqc_st["p_n_barriers"])),
            "atoms_per_path_min": int(min(atom_counts)),
            "atoms_per_path_median": float(np.median(atom_counts)),
            "atoms_per_path_mean": round(float(np.mean(atom_counts)), 3),
            "atoms_per_path_max": int(max(atom_counts)),
        },
        "aggregation_definitions": {
            "atom_pooled": (
                "Concatenate all Cartesian force error components across frames "
                "(14,280 components overall; 2,856 per role): MAE = mean(|dF|), "
                "RMSE = sqrt(mean(dF^2)). Matches pub_ai_tb_baselines.py."
            ),
            "frame_averaged": (
                "Compute per-frame MAE_i and MSE_i over each frame's 3*N_i components, "
                "then average equally across frames: MAE = mean_i(MAE_i), "
                "RMSE = sqrt(mean_i(MSE_i)). Matches pub_benchmarks.py."
            ),
        },
        "bootstrap_config": {
            "cluster_unit": "reaction_path",
            "n_clusters": n_paths,
            "n_resamples": n_resamples,
            "seed": seed,
            "ci_method": "percentile_95",
            "sign_convention": (
                "delta = metric(GQC-Rxn-3c_v13) - metric(baseline); negative favors GQC-Rxn-3c"
            ),
        },
        "methods": summaries,
        "paired_bootstrap_vs_gqc_v13": comparisons,
        "ts_outlier_diagnostic_top15": ts_top15_outliers,
        "ts_outlier_sensitivity_excl_top2": ts_sensitivity_81,
    }
    if archived_manifests:
        report["archived_manifest_reference"] = archived_manifests
    return report


def _load_merged_shards(paths: list[Path]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for p in paths:
        merged.update(json.loads(p.read_text(encoding="utf-8")))
    return merged


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Unified CC300 force evaluation and audit")
    p.add_argument("--mode", choices=("eval", "aggregate"), required=True)
    p.add_argument(
        "--cc300-geoms",
        type=Path,
        default=Path(
            "/data/jzzeng/gqc-rxn/datasets/frozen/cc300_irc_geometries_2026-12-04-v1.json"
        ),
    )
    p.add_argument(
        "--cc300-labels",
        type=Path,
        default=Path("/data/jzzeng/gqc-rxn/datasets/frozen/cc300_cbs_labels_2026-12-05-v1.json"),
    )
    # eval args
    p.add_argument(
        "--method",
        choices=("gqc-rxn-3c", "r2scan-3c", "wb97x-3c", "wb97m-v", "mace-omol", "gxtb", "m062x-d3"),
        default=None,
    )
    p.add_argument(
        "--candidate",
        type=Path,
        default=Path("/home/jzzeng/codes/gqc-rxn/manifests/v13/gqc_rxn_3c_v13_frozen.json"),
    )
    p.add_argument(
        "--vdzp-nwchem",
        type=Path,
        default=Path("/data/jzzeng/gqc-rxn/datasets/raw/vdzp_hrn.nwchem"),
    )
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument(
        "--mace-model",
        type=str,
        default="/data/jzzeng/gqc-rxn/tools/xdg_cache/mace/MACE-omol-0-extra-large-1024.model",
    )
    p.add_argument("--mace-device", type=str, default="cpu")
    p.add_argument(
        "--gxtb-bin",
        type=Path,
        default=Path("/data/jzzeng/gqc-rxn/tools/gxtb/xtb-6.7.1/bin/xtb"),
    )
    p.add_argument("--m062x-base-sp", type=Path, default=None)
    # aggregate args: repeated --method-spec NAME=path1,path2[:gcp]
    p.add_argument(
        "--method-spec",
        action="append",
        default=[],
        help="Method prediction spec: NAME=path1[,path2...][::gcp]",
    )
    p.add_argument("--n-resamples", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument(
        "--manifests-root",
        type=Path,
        default=Path("/home/jzzeng/codes/gqc-rxn/manifests"),
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    geoms = json.loads(args.cc300_geoms.read_text(encoding="utf-8"))
    labels = json.loads(args.cc300_labels.read_text(encoding="utf-8"))
    frames = load_cc300_blind_frames(geoms, labels)

    if args.mode == "eval":
        assert args.method is not None
        cand = None
        if args.method == "gqc-rxn-3c":
            raw_c = json.loads(args.candidate.read_text(encoding="utf-8"))
            cand = raw_c.get("final_candidate", raw_c)
        run_eval_cc300_per_frame(
            frames,
            method=args.method,
            out_path=args.out,
            candidate=cand,
            vdzp_nwchem=args.vdzp_nwchem if args.method == "wb97x-3c" else None,
            grid_level=args.grid_level,
            workers=args.workers,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            mace_model=args.mace_model,
            mace_device=args.mace_device,
            gxtb_bin=args.gxtb_bin,
            m062x_base_sp=args.m062x_base_sp,
        )
        return 0

    method_maps: dict[str, tuple[dict[str, dict[str, Any]], bool]] = {}
    for spec in args.method_spec:
        name, rhs = spec.split("=", 1)
        use_gcp = False
        if rhs.endswith("::gcp"):
            use_gcp = True
            rhs = rhs[: -len("::gcp")]
        shard_paths = [Path(tok) for tok in rhs.split(",") if tok]
        method_maps[name] = (_load_merged_shards(shard_paths), use_gcp)

    archived_map = {
        "gqc-rxn-3c_v13": args.manifests_root / "v13/cc300_blind_2c5.json",
        "r2scan-3c_no_gcp": args.manifests_root / "pub/backfill/cc300_blind_r2scan3c.json",
        "wb97x-3c": args.manifests_root / "pub/cc300/cc300_blind_wb97x3c.json",
        "wb97m-v_tzvpd": args.manifests_root / "pub/cc300/cc300_blind_wb97mv.json",
        "m062x-d3_tzvp": args.manifests_root / "pub/m062x/m062x_d3_tzvp_cc300.json",
        "mace-omol-0": args.manifests_root / "pub/ai_tb/mace_omol_cc300.json",
        "skala-1.1_tzvp": args.manifests_root / "pub/ai_tb/skala_tzvp_cc300.json",
        "gxtb": args.manifests_root / "pub/ai_tb/gxtb_cc300.json",
    }
    archived_loaded: dict[str, dict[str, Any]] = {}
    for k, mp in archived_map.items():
        if mp.exists():
            raw = json.loads(mp.read_text(encoding="utf-8"))
            schema = str(raw.get("schema", ""))
            archived_loaded[k] = {
                "path": str(mp.relative_to(args.manifests_root)),
                "schema": schema,
                "original_aggregation": (
                    "frame_averaged" if "blind-baseline" in schema else "atom_pooled"
                ),
                "force_mae_mEh_bohr": round(float(raw["force_mae_eh_bohr"]) * 1e3, 3),
                "force_rmse_mEh_bohr": round(float(raw["force_rmse_eh_bohr"]) * 1e3, 3),
                "ts_force_rmse_mEh_bohr": round(
                    float(raw["by_role"]["TS"]["force_rmse_eh_bohr"]) * 1e3, 3
                ),
                "path_barrier_mae_kcal_mol": raw["path_barriers_kcal_mol"]["mae"],
                "per_frame_recomputed_here": k in method_maps,
            }

    report = build_unified_audit_report(
        frames,
        method_maps,
        n_resamples=args.n_resamples,
        seed=args.seed,
        archived_manifests=archived_loaded,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[cc300_audit] wrote unified audit report to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
