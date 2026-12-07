"""M2-2 Transition-State saddle-point optimization & unique-imaginary-frequency audit (#9).

Implements:
1. Blind-safe selection of 50 representative closed-shell (RKS) and open-shell
   (UKS) validation transition states from ``BH9`` (``val``) and ``GQC-Rxn-CC300``
   (``val``). Never touches ``blind_test`` geometries.
2. Self-contained Baker Partitioned-RFO (P-RFO) saddle-point optimizer with
   Eckart translational/rotational projection, Bofill Hessian updates, and
   trust-radius step control.
3. Mass-weighted vibrational Hessian eigenspectrum analysis verifying exact
   first-order saddle points (exactly 1 imaginary mode < -50 cm^-1, no spurious
   second imaginary mode < -30 cm^-1) and Kabsch-aligned heavy-atom RMSD.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.datasets import ANGSTROM_TO_BOHR
from gqc_rxn.m1_screen import evaluate_rxn3c_energy_and_forces, select_train_val_data

# Standard atomic masses (amu) for Phase-1 11 elements.
ATOMIC_MASS_AMU: dict[int, float] = {
    1: 1.007825,
    5: 10.811,
    6: 12.0,
    7: 14.003074,
    8: 15.994915,
    9: 18.998403,
    14: 27.976927,
    15: 30.973762,
    16: 31.972071,
    17: 34.968853,
    35: 78.918337,
}

# Conversion factor from sqrt(Eh / (bohr^2 * amu)) to cm^-1.
_HESS_EIG_TO_CM1: float = 5140.487143


def eckart_projection_basis(atomic_numbers: np.ndarray, coords_bohr: np.ndarray) -> np.ndarray:
    """Build orthonormal basis ``Q`` (shape ``(3N, 3N - n_tr)``) for internal vibrations."""
    n = len(atomic_numbers)
    masses = np.array([ATOMIC_MASS_AMU[int(z)] for z in atomic_numbers], dtype=np.float64)
    sqrt_m = np.sqrt(masses)
    com = np.sum(masses[:, None] * coords_bohr, axis=0) / np.sum(masses)
    rel = coords_bohr - com[None, :]

    tr_vecs: list[np.ndarray] = []
    # 3 translational vectors in mass-weighted coordinates
    for axis in range(3):
        v = np.zeros((n, 3), dtype=np.float64)
        v[:, axis] = sqrt_m
        tr_vecs.append(v.ravel())
    # 3 rotational vectors in mass-weighted coordinates
    for axis in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[axis] = 1.0
        v = np.cross(rel, e[None, :]) * sqrt_m[:, None]
        tr_vecs.append(v.ravel())

    tr_mat = np.column_stack(tr_vecs)
    # Orthonormalize translations + rotations via SVD (handles linear molecules cleanly).
    u_tr, s_tr, _ = np.linalg.svd(tr_mat, full_matrices=True)
    rank_tr = int(np.sum(s_tr > 1.0e-8))
    return u_tr[:, rank_tr:]


def vibrational_frequencies_cm1(
    hessian_eh_bohr2: np.ndarray,
    atomic_numbers: np.ndarray,
    coords_bohr: np.ndarray,
) -> np.ndarray:
    """Compute sorted vibrational frequencies in cm^-1 (negative denotes imaginary)."""
    h_sym = 0.5 * (hessian_eh_bohr2 + hessian_eh_bohr2.T)
    masses = np.array([ATOMIC_MASS_AMU[int(z)] for z in atomic_numbers], dtype=np.float64)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    h_mw = (inv_sqrt_m[:, None] * h_sym) * inv_sqrt_m[None, :]

    q_int = eckart_projection_basis(atomic_numbers, coords_bohr)
    h_int = q_int.T @ h_mw @ q_int
    h_int = 0.5 * (h_int + h_int.T)
    evals = np.linalg.eigvalsh(h_int)
    freqs = np.sign(evals) * np.sqrt(np.abs(evals)) * _HESS_EIG_TO_CM1
    return np.sort(freqs)


def kabsch_rmsd_angstrom(
    coords_a_ang: np.ndarray,
    coords_b_ang: np.ndarray,
    *,
    atomic_numbers: np.ndarray | None = None,
    heavy_only: bool = True,
) -> float:
    """Compute Kabsch-aligned RMSD (Angstrom), optionally restricted to heavy atoms."""
    a = np.asarray(coords_a_ang, dtype=np.float64)
    b = np.asarray(coords_b_ang, dtype=np.float64)
    if heavy_only and atomic_numbers is not None:
        mask = np.asarray(atomic_numbers) > 1
        if int(np.sum(mask)) >= 3:
            a = a[mask]
            b = b[mask]
    a_c = a - np.mean(a, axis=0, keepdims=True)
    b_c = b - np.mean(b, axis=0, keepdims=True)
    cov = a_c.T @ b_c
    u, _s, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0]) @ u.T
    diff = a_c @ rot.T - b_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _prfo_step(
    grad: np.ndarray,
    hess: np.ndarray,
    q_int: np.ndarray,
    *,
    trust_radius: float = 0.15,
) -> np.ndarray:
    """Compute one Baker Partitioned-RFO saddle-point step in Cartesian coordinates (Bohr)."""
    g_int = q_int.T @ grad
    h_int = 0.5 * (q_int.T @ hess @ q_int + (q_int.T @ hess @ q_int).T)
    evals, evecs = np.linalg.eigh(h_int)
    g_eig = evecs.T @ g_int

    # Mode 0 (lowest eigenvalue) maximized via 1D RFO; modes 1..end minimized via (d-1)D RFO.
    b0 = float(evals[0])
    g0 = float(g_eig[0])
    # Maximize: lambda_max = 0.5 * (b0 + sqrt(b0^2 + 4*g0^2))
    lam_max = 0.5 * (b0 + math.sqrt(b0 * b0 + 4.0 * g0 * g0))

    if len(evals) > 1:
        b_rest = evals[1:]
        g_rest = g_eig[1:]
        m_aug = np.zeros((len(evals), len(evals)), dtype=np.float64)
        np.fill_diagonal(m_aug[:-1, :-1], b_rest)
        m_aug[:-1, -1] = g_rest
        m_aug[-1, :-1] = g_rest
        lam_min = float(np.linalg.eigvalsh(m_aug)[0])
        if lam_min > 0.0:
            lam_min = 0.0
    else:
        lam_min = 0.0

    step_eig = np.zeros_like(g_eig)
    denom0 = b0 - lam_max
    step_eig[0] = -g0 / denom0 if abs(denom0) > 1.0e-10 else 0.0
    for i in range(1, len(evals)):
        denom = float(evals[i]) - lam_min
        step_eig[i] = -float(g_eig[i]) / denom if abs(denom) > 1.0e-10 else 0.0

    step_cart = q_int @ (evecs @ step_eig)
    norm = float(np.linalg.norm(step_cart))
    if norm > trust_radius and norm > 0.0:
        step_cart *= trust_radius / norm
    return step_cart


def _bofill_update(hess: np.ndarray, dx: np.ndarray, dg: np.ndarray) -> np.ndarray:
    """Bofill symmetric Hessian update (blends Powell-symmetric-Broyden and SR1 for TS)."""
    dx_norm2 = float(np.dot(dx, dx))
    if dx_norm2 < 1.0e-16:
        return hess
    y = dg - hess @ dx
    ydx = float(np.dot(y, dx))
    y_norm2 = float(np.dot(y, y))
    if y_norm2 < 1.0e-20:
        return hess

    phi = min(1.0, (ydx * ydx) / (dx_norm2 * y_norm2))
    dh_psb = (np.outer(y, dx) + np.outer(dx, y)) / dx_norm2 - (
        ydx / (dx_norm2 * dx_norm2)
    ) * np.outer(dx, dx)
    if abs(ydx) > 1.0e-12:
        dh_sr1 = np.outer(y, y) / ydx
        dh = phi * dh_sr1 + (1.0 - phi) * dh_psb
    else:
        dh = dh_psb
    h_new = hess + dh
    return 0.5 * (h_new + h_new.T)


def numerical_hessian_from_forces(
    atomic_numbers: np.ndarray,
    coords_bohr: np.ndarray,
    eval_ef: Callable[[np.ndarray], tuple[float, np.ndarray, bool]],
    *,
    step_bohr: float = 5.0e-3,
    one_sided: bool = False,
    f0: np.ndarray | None = None,
    batch_eval_ef: Callable[[list[np.ndarray]], list[tuple[float, np.ndarray, bool]]] | None = None,
) -> np.ndarray:
    """Compute Cartesian Hessian (Eh/bohr^2) from analytic forces via central or forward FD."""
    n = len(atomic_numbers)
    dim = 3 * n
    hess = np.zeros((dim, dim), dtype=np.float64)
    x0 = coords_bohr.reshape(-1)
    f0_flat = f0.reshape(-1) if f0 is not None else None
    if one_sided and f0_flat is None:
        _, f_ref, ok_ref = eval_ef(coords_bohr)
        if not ok_ref:
            raise RuntimeError("SCF failed at Hessian reference geometry")
        f0_flat = f_ref.reshape(-1)

    if batch_eval_ef is not None:
        disps: list[np.ndarray] = []
        for k in range(dim):
            xp = x0.copy()
            xp[k] += step_bohr
            disps.append(xp.reshape(n, 3))
            if not one_sided:
                xm = x0.copy()
                xm[k] -= step_bohr
                disps.append(xm.reshape(n, 3))
        outs = batch_eval_ef(disps)
        if one_sided:
            assert f0_flat is not None
            for k in range(dim):
                _, fp, ok_p = outs[k]
                if not ok_p:
                    raise RuntimeError(f"SCF failed during Hessian +displacement {k}")
                hess[:, k] = -(fp.reshape(-1) - f0_flat) / step_bohr
        else:
            for k in range(dim):
                _, fp, ok_p = outs[2 * k]
                _, fm, ok_m = outs[2 * k + 1]
                if not ok_p or not ok_m:
                    raise RuntimeError(f"SCF failed during Hessian +/-displacement {k}")
                hess[:, k] = -(fp.reshape(-1) - fm.reshape(-1)) / (2.0 * step_bohr)
        return 0.5 * (hess + hess.T)

    for k in range(dim):
        xp = x0.copy()
        xp[k] += step_bohr
        _, fp, ok_p = eval_ef(xp.reshape(n, 3))
        if one_sided:
            assert f0_flat is not None
            if ok_p:
                hess[:, k] = -(fp.reshape(-1) - f0_flat) / step_bohr
            else:
                xm = x0.copy()
                xm[k] -= step_bohr
                _, fm, ok_m = eval_ef(xm.reshape(n, 3))
                if not ok_m:
                    raise RuntimeError(f"SCF failed during Hessian +/-displacement {k}")
                hess[:, k] = -(f0_flat - fm.reshape(-1)) / step_bohr
        else:
            if not ok_p:
                raise RuntimeError(f"SCF failed during Hessian +displacement {k}")
            xm = x0.copy()
            xm[k] -= step_bohr
            _, fm, ok_m = eval_ef(xm.reshape(n, 3))
            if not ok_m:
                raise RuntimeError(f"SCF failed during Hessian -displacement {k}")
            # H_{:, k} = d(grad)/dx_k = -(F(x+h) - F(x-h)) / (2h)
            hess[:, k] = -(fp.reshape(-1) - fm.reshape(-1)) / (2.0 * step_bohr)
    return 0.5 * (hess + hess.T)


@dataclass(frozen=True, slots=True)
class TSOptResult:
    """Summary of one transition-state P-RFO optimization and Hessian check."""

    ts_id: str
    dataset: str
    spin_policy: str
    n_atoms: int
    converged: bool
    n_steps: int
    final_energy_eh: float
    max_force_eh_bohr: float
    rms_force_eh_bohr: float
    heavy_rmsd_angstrom: float
    n_imag_gt_50cm1: int
    n_imag_gt_30cm1: int
    lowest_freqs_cm1: tuple[float, ...]
    unique_imag_passed: bool
    wall_seconds: float
    error: str | None = None


def _analytic_pbe_sto3g_initial_hessian(
    symbols: list[str],
    coords_bohr: np.ndarray,
    charge: int,
    multiplicity: int,
) -> np.ndarray:
    """Fast analytic DF-PBE/STO-3G initial Hessian guess for Baker P-RFO (exact final Hessian still uses GQC-Rxn-3c)."""
    from pyscf import dft, gto

    coords_ang = coords_bohr / ANGSTROM_TO_BOHR
    mol = gto.M(
        atom=list(zip(symbols, coords_ang.tolist(), strict=True)),
        basis="sto-3g",
        charge=int(charge),
        spin=int(multiplicity) - 1,
        verbose=0,
    )
    mf = (dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)).density_fit()
    mf.xc = "pbe"
    mf.grids.level = 1
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    h4 = mf.Hessian().kernel()
    n = mol.natm
    h2 = h4.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    return 0.5 * (h2 + h2.T)


def optimize_ts_prfo(
    ts_id: str,
    dataset: str,
    spin_policy: str,
    atomic_numbers: np.ndarray,
    init_coords_angstrom: np.ndarray,
    eval_ef: Callable[[np.ndarray], tuple[float, np.ndarray, bool]],
    *,
    max_steps: int = 35,
    max_force_tol: float = 1.5e-3,
    rms_force_tol: float = 1.0e-3,
    trust_radius: float = 0.15,
    hess_step_bohr: float = 5.0e-3,
    recompute_final_hessian: bool = True,
    final_hessian_one_sided: bool = False,
    init_hessian_override: np.ndarray | None = None,
    batch_eval_ef: Callable[[list[np.ndarray]], list[tuple[float, np.ndarray, bool]]] | None = None,
    opt_state_out: Path | None = None,
) -> TSOptResult:
    """Optimize a transition state via Baker P-RFO and verify unique imaginary frequency."""
    t0 = time.perf_counter()
    z = np.asarray(atomic_numbers, dtype=np.int64)
    x_init_ang = np.asarray(init_coords_angstrom, dtype=np.float64)
    x = x_init_ang * ANGSTROM_TO_BOHR

    try:
        e_cur, f_cur, ok = eval_ef(x)
        if not ok:
            raise RuntimeError("Initial TS SCF failed")
        g_cur = -f_cur.reshape(-1)
        if init_hessian_override is not None:
            hess = 0.5 * (init_hessian_override + init_hessian_override.T)
        else:
            # Use 1-sided forward-FD for the initial P-RFO Hessian guess (2x faster; Bofill
            # updates refine it during optimization) and exact central-FD for final verification.
            hess = numerical_hessian_from_forces(
                z,
                x,
                eval_ef,
                step_bohr=hess_step_bohr,
                one_sided=True,
                f0=f_cur,
                batch_eval_ef=batch_eval_ef,
            )

        converged = False
        steps = 0
        for step_idx in range(max_steps):
            max_f = float(np.max(np.abs(g_cur)))
            rms_f = float(np.sqrt(np.mean(g_cur * g_cur)))
            if max_f <= max_force_tol and rms_f <= rms_force_tol:
                converged = True
                break
            # Build unweighted internal basis (pure Cartesian projection of translations/rotations)
            q_cart = eckart_projection_basis(np.ones_like(z), x)
            dx = _prfo_step(g_cur, hess, q_cart, trust_radius=trust_radius)
            x_new = x + dx.reshape(-1, 3)
            e_new, f_new, ok_new = eval_ef(x_new)
            if not ok_new:
                # Halve trust step on SCF hiccup
                dx *= 0.5
                x_new = x + dx.reshape(-1, 3)
                e_new, f_new, ok_new = eval_ef(x_new)
                if not ok_new:
                    raise RuntimeError(f"SCF failed at P-RFO step {step_idx}")
            g_new = -f_new.reshape(-1)
            hess = _bofill_update(hess, dx, g_new - g_cur)
            x = x_new
            e_cur = e_new
            g_cur = g_new
            steps = step_idx + 1

        max_f = float(np.max(np.abs(g_cur)))
        rms_f = float(np.sqrt(np.mean(g_cur * g_cur)))
        if max_f <= max_force_tol and rms_f <= rms_force_tol:
            converged = True

        if opt_state_out is not None:
            rmsd_opt = kabsch_rmsd_angstrom(x / ANGSTROM_TO_BOHR, x_init_ang, atomic_numbers=z)
            opt_state_out.parent.mkdir(parents=True, exist_ok=True)
            opt_state_out.write_text(
                json.dumps(
                    {
                        "ts_id": ts_id,
                        "dataset": dataset,
                        "spin_policy": spin_policy,
                        "atomic_numbers": [int(v) for v in z],
                        "x_opt_bohr": x.tolist(),
                        "f_opt_eh_bohr": (-g_cur.reshape(-1, 3)).tolist(),
                        "converged": converged,
                        "n_steps": steps,
                        "final_energy_eh": float(e_cur),
                        "max_force_eh_bohr": round(max_f, 6),
                        "rms_force_eh_bohr": round(rms_f, 6),
                        "heavy_rmsd_angstrom": round(rmsd_opt, 5),
                        "opt_wall_seconds": round(time.perf_counter() - t0, 2),
                    },
                    indent=2,
                )
                + "\n"
            )
            return TSOptResult(
                ts_id=ts_id,
                dataset=dataset,
                spin_policy=spin_policy,
                n_atoms=len(z),
                converged=converged,
                n_steps=steps,
                final_energy_eh=float(e_cur),
                max_force_eh_bohr=round(max_f, 6),
                rms_force_eh_bohr=round(rms_f, 6),
                heavy_rmsd_angstrom=round(rmsd_opt, 5),
                n_imag_gt_50cm1=0,
                n_imag_gt_30cm1=0,
                lowest_freqs_cm1=(),
                unique_imag_passed=False,
                wall_seconds=round(time.perf_counter() - t0, 2),
            )

        # Always compute exact GQC-Rxn-3c final Hessian when init_hessian_override was used
        # or whenever optimization took at least one step.
        need_final_hess = recompute_final_hessian and (
            steps > 0 or init_hessian_override is not None
        )
        h_final = (
            numerical_hessian_from_forces(
                z,
                x,
                eval_ef,
                step_bohr=2.0e-3 if final_hessian_one_sided else hess_step_bohr,
                one_sided=final_hessian_one_sided,
                f0=-g_cur.reshape(-1, 3) if final_hessian_one_sided else None,
                batch_eval_ef=batch_eval_ef,
            )
            if need_final_hess
            else hess
        )
        freqs = vibrational_frequencies_cm1(h_final, z, x)
        n_imag_50 = int(np.sum(freqs < -50.0))
        n_imag_30 = int(np.sum(freqs < -30.0))
        unique_ok = bool(converged and n_imag_50 == 1 and n_imag_30 == 1)
        rmsd = kabsch_rmsd_angstrom(x / ANGSTROM_TO_BOHR, x_init_ang, atomic_numbers=z)

        return TSOptResult(
            ts_id=ts_id,
            dataset=dataset,
            spin_policy=spin_policy,
            n_atoms=len(z),
            converged=converged,
            n_steps=steps,
            final_energy_eh=float(e_cur),
            max_force_eh_bohr=round(max_f, 6),
            rms_force_eh_bohr=round(rms_f, 6),
            heavy_rmsd_angstrom=round(rmsd, 5),
            n_imag_gt_50cm1=n_imag_50,
            n_imag_gt_30cm1=n_imag_30,
            lowest_freqs_cm1=tuple(round(float(v), 2) for v in freqs[:5]),
            unique_imag_passed=unique_ok,
            wall_seconds=round(time.perf_counter() - t0, 2),
        )
    except Exception as exc:
        return TSOptResult(
            ts_id=ts_id,
            dataset=dataset,
            spin_policy=spin_policy,
            n_atoms=len(z),
            converged=False,
            n_steps=0,
            final_energy_eh=0.0,
            max_force_eh_bohr=999.0,
            rms_force_eh_bohr=999.0,
            heavy_rmsd_angstrom=999.0,
            n_imag_gt_50cm1=0,
            n_imag_gt_30cm1=0,
            lowest_freqs_cm1=(),
            unique_imag_passed=False,
            wall_seconds=round(time.perf_counter() - t0, 2),
            error=f"{type(exc).__name__}: {exc}",
        )


def select_validation_ts_set(
    bundle: dict[str, Any],
    cc300_geoms: dict[str, Any] | None = None,
    *,
    target_count: int = 50,
) -> list[dict[str, Any]]:
    """Select up to ``target_count`` validation TS geometries (strictly zero blind leakage)."""
    _, val_rxns, _ = select_train_val_data(bundle)
    bh9_ts_ids: set[str] = set()
    for rxn in val_rxns:
        if rxn["dataset"] != "BH9" or rxn["observable"] != "barrier_fwd":
            continue
        for sid, coef in rxn["stoichiometry"]:
            if float(coef) > 0 and "TS" in str(sid):
                bh9_ts_ids.add(str(sid))

    bh9_rks: list[dict[str, Any]] = []
    bh9_uks: list[dict[str, Any]] = []
    for sid in sorted(bh9_ts_ids):
        sp = bundle["species"][sid]
        pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
        item = {
            "ts_id": sid,
            "dataset": "BH9-val",
            "spin_policy": pol,
            "symbols": sp["symbols"],
            "atomic_numbers": sp["atomic_numbers"],
            "coords_angstrom": sp["coords_angstrom"],
            "charge": int(sp["charge"]),
            "multiplicity": int(sp["multiplicity"]),
        }
        (bh9_rks if pol == "rks" else bh9_uks).append(item)

    # Sort smallest-first within each spin policy for fast Hessian verification.
    bh9_rks.sort(key=lambda d: (len(d["symbols"]), d["ts_id"]))
    bh9_uks.sort(key=lambda d: (len(d["symbols"]), d["ts_id"]))

    selected: list[dict[str, Any]] = []
    if cc300_geoms is not None:
        # When CC300-val is available, balance across all three Val TS populations:
        # BH9-val UKS (radicals), BH9-val RKS (polar/concerted), and CC300-val TSs.
        n_uks = min(len(bh9_uks), max(1, target_count // 5))
        n_rks_bh9 = min(len(bh9_rks), max(1, target_count // 5))
        selected.extend(bh9_uks[:n_uks])
        selected.extend(bh9_rks[:n_rks_bh9])
    else:
        n_uks = min(len(bh9_uks), target_count // 2)
        selected.extend(bh9_uks[:n_uks])
        n_rks = min(len(bh9_rks), target_count - len(selected))
        selected.extend(bh9_rks[:n_rks])

    # Top up from CC300 val TS frames (and remaining BH9 val TSs if needed).
    if cc300_geoms is not None and len(selected) < target_count:
        cc_ts: list[dict[str, Any]] = []
        for path_rec in cc300_geoms["paths"]:
            if path_rec["split"] != "val":
                continue
            for fr in path_rec["frames"]:
                role = str(fr.get("role", ""))
                fid = str(fr["frame_id"])
                is_true_ts = (role == "TS") or (
                    role == ""
                    and fid.endswith(("::TS", "_TS"))
                    and not fid.endswith(("pre_TS", "post_TS"))
                )
                if is_true_ts:
                    cc_ts.append(
                        {
                            "ts_id": fr["frame_id"],
                            "dataset": "CC300-val",
                            "spin_policy": "rks"
                            if int(fr.get("multiplicity", path_rec.get("multiplicity", 1))) == 1
                            else "uks",
                            "symbols": fr.get("symbols") or path_rec["symbols"],
                            "atomic_numbers": fr.get("atomic_numbers")
                            or path_rec["atomic_numbers"],
                            "coords_angstrom": fr["coords_angstrom"],
                            "charge": int(fr.get("charge", path_rec.get("charge", 0))),
                            "multiplicity": int(
                                fr.get("multiplicity", path_rec.get("multiplicity", 1))
                            ),
                        }
                    )
        cc_ts.sort(key=lambda d: (len(d["symbols"]), d["ts_id"]))
        selected.extend(cc_ts[: max(0, target_count - len(selected))])
        if len(selected) < target_count:
            seen = {d["ts_id"] for d in selected}
            for item in bh9_uks + bh9_rks:
                if item["ts_id"] not in seen and len(selected) < target_count:
                    selected.append(item)
                    seen.add(item["ts_id"])

    return selected[:target_count]


def _ts_worker(
    task: tuple[dict[str, Any], dict[str, Any], str, int, int, int, bool],
) -> TSOptResult:
    ts_item, candidate, auxbasis, grid_level, max_steps, omp_threads, final_one_sided = task
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(omp_threads)

    def _eval_ef(coords_bohr: np.ndarray) -> tuple[float, np.ndarray, bool]:
        sp_mod = dict(ts_item)
        sp_mod["coords_angstrom"] = (coords_bohr / ANGSTROM_TO_BOHR).tolist()
        e_tot, forces, conv = evaluate_rxn3c_energy_and_forces(
            sp_mod,
            candidate,
            auxbasis=auxbasis,
            grid_level=grid_level,
            compute_forces=True,
            use_gpu=False,
        )
        assert forces is not None
        return e_tot, forces, conv

    return optimize_ts_prfo(
        ts_id=ts_item["ts_id"],
        dataset=ts_item["dataset"],
        spin_policy=ts_item["spin_policy"],
        atomic_numbers=np.asarray(ts_item["atomic_numbers"], dtype=np.int64),
        init_coords_angstrom=np.asarray(ts_item["coords_angstrom"], dtype=np.float64),
        eval_ef=_eval_ef,
        max_steps=max_steps,
        final_hessian_one_sided=final_one_sided,
    )


def _build_gqc_cuda_evaluator(
    ts_item: dict[str, Any],
    calc_cache: dict[str, Any],
    *,
    fallback_candidate: dict[str, Any] | None = None,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
) -> Callable[[np.ndarray], tuple[float, np.ndarray, bool]]:
    """Create a native AOT CUDA GenerativeQC ``GQC-Rxn-3c`` E+F evaluator with safe CPU SOSCF fallback."""
    from generativeqc import Calculator

    from gqc_rxn.m4_promotion import _def2_universal_jkfit_basis, _load_basis_arg

    pol = str(ts_item["spin_policy"])
    method = "gqc-rxn-3c-rks" if pol == "rks" else "gqc-rxn-3c-uks"
    if method not in calc_cache:
        if "_aux_jkfit" not in calc_cache:
            calc_cache["_aux_jkfit"] = _def2_universal_jkfit_basis()
        if "_orb_basis" not in calc_cache:
            bse_env = os.environ.get("GQC_RXN_BASIS_BSE")
            bse_path = Path(bse_env) if bse_env else None
            calc_cache["_orb_basis"] = _load_basis_arg(bse_path)
        calc_cache[method] = Calculator(
            method=method,
            basis=calc_cache["_orb_basis"],
            device="cuda",
            density_fitting="cuda",
            auxiliary_basis=calc_cache["_aux_jkfit"],
        )
    calc = calc_cache[method]
    z_list = [int(z) for z in ts_item["atomic_numbers"]]
    charge = int(ts_item["charge"])
    mult = int(ts_item["multiplicity"])

    def _eval_ef(coords_bohr: np.ndarray) -> tuple[float, np.ndarray, bool]:
        atoms = [
            (z, (float(p[0]), float(p[1]), float(p[2])))
            for z, p in zip(z_list, coords_bohr, strict=True)
        ]
        try:
            res = calc.singlepoint(
                atoms,
                charge=charge,
                multiplicity=mult,
                properties=("energy", "forces"),
            )
            e_tot = float(res.energy)
            forces = np.asarray(res.forces, dtype=np.float64)
            if np.isfinite(e_tot) and np.all(np.isfinite(forces)):
                return e_tot, forces, True
        except Exception:
            pass
        # Safe single-displacement fallback to PySCF SOSCF+level-shift if native C++ DIIS stalls
        if fallback_candidate is not None:
            try:
                sp_mod = dict(ts_item)
                sp_mod["coords_angstrom"] = (coords_bohr / ANGSTROM_TO_BOHR).tolist()
                e_fb, f_fb, ok_fb = evaluate_rxn3c_energy_and_forces(
                    sp_mod,
                    fallback_candidate,
                    auxbasis=auxbasis,
                    grid_level=grid_level,
                    compute_forces=True,
                    use_gpu=False,
                )
                if ok_fb and f_fb is not None:
                    return e_fb, f_fb, True
            except Exception:
                pass
        return 0.0, np.zeros_like(coords_bohr), False

    return _eval_ef


def aggregate_ts_results(
    results: list[TSOptResult],
    *,
    bundle_version: str,
    candidate_basis: str,
    backend: str = "pyscf-cpu",
) -> dict[str, Any]:
    """Aggregate individual TS optimization results into the M2-2 benchmark schema."""

    def _agg(sub: list[TSOptResult]) -> dict[str, Any]:
        if not sub:
            return {"total": 0, "converged": 0, "unique_imag": 0, "unique_imag_rate": 1.0}
        rmsds = [r.heavy_rmsd_angstrom for r in sub if r.converged]
        return {
            "total": len(sub),
            "converged": sum(1 for r in sub if r.converged),
            "converged_rate": round(sum(1 for r in sub if r.converged) / len(sub), 4),
            "unique_imag": sum(1 for r in sub if r.unique_imag_passed),
            "unique_imag_rate": round(sum(1 for r in sub if r.unique_imag_passed) / len(sub), 4),
            "median_heavy_rmsd_angstrom": round(float(np.median(rmsds)), 4) if rmsds else None,
        }

    return {
        "schema": "gqc-rxn.m2-ts-benchmark.v1",
        "bundle_version": bundle_version,
        "candidate_basis": candidate_basis,
        "backend": backend,
        "overall": _agg(results),
        "rks": _agg([r for r in results if r.spin_policy == "rks"]),
        "uks": _agg([r for r in results if r.spin_policy == "uks"]),
        "by_dataset": {
            ds: _agg([r for r in results if r.dataset == ds])
            for ds in sorted({r.dataset for r in results})
        },
        "results": [asdict(r) for r in sorted(results, key=lambda r: (r.dataset, r.ts_id))],
    }


def _single_ef_cpu_worker(
    task: tuple[dict[str, Any], np.ndarray, dict[str, Any], str, int, int],
) -> tuple[float, np.ndarray, bool]:
    ts_item, coords_bohr, candidate, auxbasis, grid_level, omp_threads = task
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(omp_threads)
    sp_mod = dict(ts_item)
    sp_mod["coords_angstrom"] = (coords_bohr / ANGSTROM_TO_BOHR).tolist()
    e_tot, forces, conv = evaluate_rxn3c_energy_and_forces(
        sp_mod,
        candidate,
        auxbasis=auxbasis,
        grid_level=grid_level,
        compute_forces=True,
        use_gpu=False,
    )
    if forces is None:
        return 0.0, np.zeros_like(coords_bohr), False
    return e_tot, forces, conv


def run_ts_benchmark(
    bundle: dict[str, Any],
    candidate: dict[str, Any],
    *,
    cc300_geoms: dict[str, Any] | None = None,
    target_count: int = 50,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    max_steps: int = 35,
    workers: int = 32,
    omp_threads: int = 1,
    backend: str = "pyscf-cpu",
    dataset_filter: str = "all",
    ts_ids_filter: list[str] | None = None,
    final_hessian_one_sided: bool = False,
    init_hessian_mode: str = "same",
    shard_index: int = 0,
    shard_count: int = 1,
    checkpoint_out: Path | None = None,
    skip_ids: set[str] | None = None,
    opt_state_out: Path | None = None,
) -> dict[str, Any]:
    """Run the 50-TS P-RFO + unique-imaginary-frequency benchmark strictly on Val TSs."""
    ts_items = select_validation_ts_set(bundle, cc300_geoms, target_count=target_count)
    if dataset_filter != "all":
        ts_items = [item for item in ts_items if item["dataset"] == dataset_filter]
    if ts_ids_filter:
        wanted = set(ts_ids_filter)
        ts_items = [item for item in ts_items if item["ts_id"] in wanted]
    if skip_ids:
        ts_items = [item for item in ts_items if item["ts_id"] not in skip_ids]
    # Schedule largest TS geometries first so heavy numerical Hessians balance across shards.
    ts_items_sched = sorted(ts_items, key=lambda d: (-len(d["symbols"]), d["ts_id"]))
    if shard_count > 1:
        ts_items_sched = ts_items_sched[shard_index::shard_count]

    results: list[TSOptResult] = []

    def _flush_checkpoint() -> None:
        if checkpoint_out is not None:
            checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
            snap = aggregate_ts_results(
                results,
                bundle_version=bundle["version"],
                candidate_basis=str(candidate["basis"]),
                backend=backend,
            )
            checkpoint_out.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n")

    if backend == "gqc-cuda":
        calc_cache: dict[str, Any] = {}
        for idx, item in enumerate(ts_items_sched, 1):
            eval_ef = _build_gqc_cuda_evaluator(
                item,
                calc_cache,
                fallback_candidate=candidate,
                auxbasis=auxbasis,
                grid_level=grid_level,
            )
            h_init = (
                _analytic_pbe_sto3g_initial_hessian(
                    item["symbols"],
                    np.asarray(item["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR,
                    int(item["charge"]),
                    int(item["multiplicity"]),
                )
                if init_hessian_mode == "pbe-sto3g"
                else None
            )
            res = optimize_ts_prfo(
                ts_id=item["ts_id"],
                dataset=item["dataset"],
                spin_policy=item["spin_policy"],
                atomic_numbers=np.asarray(item["atomic_numbers"], dtype=np.int64),
                init_coords_angstrom=np.asarray(item["coords_angstrom"], dtype=np.float64),
                eval_ef=eval_ef,
                max_steps=max_steps,
                final_hessian_one_sided=final_hessian_one_sided,
                init_hessian_override=h_init,
                opt_state_out=opt_state_out,
            )
            results.append(res)
            _flush_checkpoint()
            print(
                f"[m2_ts gqc-cuda s{shard_index}/{shard_count} {idx}/{len(ts_items_sched)}] "
                f"{res.ts_id} ({res.spin_policy}, N={res.n_atoms}): "
                f"conv={res.converged} uniq_imag={res.unique_imag_passed} "
                f"freqs={res.lowest_freqs_cm1[:2]} rmsd={res.heavy_rmsd_angstrom}A "
                f"steps={res.n_steps} wall={res.wall_seconds}s",
                flush=True,
            )
    elif backend == "pyscf-cpu-parhess":
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for idx, item in enumerate(ts_items_sched, 1):

                def _eval_one(
                    coords_bohr: np.ndarray, _it: dict[str, Any] = item
                ) -> tuple[float, np.ndarray, bool]:
                    return _single_ef_cpu_worker(
                        (_it, coords_bohr, candidate, auxbasis, grid_level, max(8, omp_threads))
                    )

                def _eval_batch(
                    coords_list: list[np.ndarray], _it: dict[str, Any] = item
                ) -> list[tuple[float, np.ndarray, bool]]:
                    tlist = [
                        (_it, c, candidate, auxbasis, grid_level, omp_threads)
                        for c in coords_list
                    ]
                    return list(pool.map(_single_ef_cpu_worker, tlist))

                h_init = (
                    _analytic_pbe_sto3g_initial_hessian(
                        item["symbols"],
                        np.asarray(item["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR,
                        int(item["charge"]),
                        int(item["multiplicity"]),
                    )
                    if init_hessian_mode == "pbe-sto3g"
                    else None
                )
                res = optimize_ts_prfo(
                    ts_id=item["ts_id"],
                    dataset=item["dataset"],
                    spin_policy=item["spin_policy"],
                    atomic_numbers=np.asarray(item["atomic_numbers"], dtype=np.int64),
                    init_coords_angstrom=np.asarray(item["coords_angstrom"], dtype=np.float64),
                    eval_ef=_eval_one,
                    max_steps=max_steps,
                    final_hessian_one_sided=final_hessian_one_sided,
                    init_hessian_override=h_init,
                    batch_eval_ef=_eval_batch,
                )
                results.append(res)
                _flush_checkpoint()
                print(
                    f"[m2_ts parhess {idx}/{len(ts_items_sched)}] "
                    f"{res.ts_id} ({res.spin_policy}, N={res.n_atoms}): "
                    f"conv={res.converged} uniq_imag={res.unique_imag_passed} "
                    f"freqs={res.lowest_freqs_cm1[:2]} rmsd={res.heavy_rmsd_angstrom}A "
                    f"steps={res.n_steps} wall={res.wall_seconds}s",
                    flush=True,
                )
    else:
        tasks = [
            (
                item,
                candidate,
                auxbasis,
                grid_level,
                max_steps,
                omp_threads,
                final_hessian_one_sided,
            )
            for item in ts_items_sched
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_ts_worker, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                results.append(res)
                _flush_checkpoint()
                print(
                    f"[m2_ts] {res.ts_id} ({res.spin_policy}, N={res.n_atoms}): "
                    f"conv={res.converged} uniq_imag={res.unique_imag_passed} "
                    f"freqs={res.lowest_freqs_cm1[:2]} rmsd={res.heavy_rmsd_angstrom}A "
                    f"steps={res.n_steps} wall={res.wall_seconds}s",
                    flush=True,
                )

    return aggregate_ts_results(
        results,
        bundle_version=bundle["version"],
        candidate_basis=str(candidate["basis"]),
        backend=backend,
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M2-2 50-TS P-RFO + unique-imaginary-frequency audit")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--cc300-geoms", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=35)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--omp-threads", type=int, default=1)
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--backend", choices=("pyscf-cpu", "pyscf-cpu-parhess", "gqc-cuda"), default="pyscf-cpu")
    p.add_argument("--dataset-filter", choices=("all", "BH9-val", "CC300-val"), default="all")
    p.add_argument("--ts-ids", type=str, nargs="*", default=[])
    p.add_argument("--final-hessian-mode", choices=("central", "forward"), default="central")
    p.add_argument("--init-hessian-mode", choices=("same", "pbe-sto3g"), default="same")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--skip-from", type=Path, nargs="*", default=[])
    p.add_argument("--merge-shards", type=Path, nargs="*", default=[])
    p.add_argument("--opt-only-out", type=Path, default=None)
    p.add_argument("--hess-from-opt", type=Path, default=None)
    p.add_argument("--merge-hess", type=Path, nargs="*", default=[])
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    if "final_candidate" in cand:
        cand = cand["final_candidate"]
    elif "replayed_candidates" in cand and cand["replayed_candidates"]:
        cand = cand["replayed_candidates"][0]["candidate"]
    elif "overall_best_all_grid" in cand and cand["overall_best_all_grid"]:
        cand = cand["overall_best_all_grid"][0]
    elif "top_candidates" in cand and cand["top_candidates"]:
        cand = cand["top_candidates"][0]

    if args.hess_from_opt is not None and not args.merge_hess:
        opt = json.loads(args.hess_from_opt.read_text(encoding="utf-8"))
        cc300_geoms = (
            json.loads(args.cc300_geoms.read_text(encoding="utf-8"))
            if args.cc300_geoms is not None
            else None
        )
        ts_items = select_validation_ts_set(bundle, cc300_geoms, target_count=args.count)
        ts_item = next(it for it in ts_items if it["ts_id"] == opt["ts_id"])
        calc_cache: dict[str, Any] = {}
        eval_ef = _build_gqc_cuda_evaluator(
            ts_item, calc_cache, fallback_candidate=cand, grid_level=args.grid_level
        )
        x_opt = np.asarray(opt["x_opt_bohr"], dtype=np.float64)
        f0_flat = np.asarray(opt["f_opt_eh_bohr"], dtype=np.float64).reshape(-1)
        n = len(opt["atomic_numbers"])
        dim = 3 * n
        step_bohr = 2.0e-3
        x0 = x_opt.reshape(-1)
        cols: dict[str, list[float]] = {}
        t0 = time.perf_counter()
        my_ks = list(range(args.shard_index, dim, args.shard_count))
        for j, k in enumerate(my_ks, 1):
            xp = x0.copy()
            xp[k] += step_bohr
            _, fp, ok_p = eval_ef(xp.reshape(n, 3))
            if ok_p:
                cols[str(k)] = (-(fp.reshape(-1) - f0_flat) / step_bohr).tolist()
            else:
                xm = x0.copy()
                xm[k] -= step_bohr
                _, fm, ok_m = eval_ef(xm.reshape(n, 3))
                if not ok_m:
                    raise RuntimeError(f"SCF failed on +/-displacement {k} for {opt['ts_id']}")
                cols[str(k)] = (-(f0_flat - fm.reshape(-1)) / step_bohr).tolist()
            if j % 5 == 0 or j == len(my_ks):
                print(
                    f"[m2_ts hess {opt['ts_id']} s{args.shard_index}/{args.shard_count}] "
                    f"{j}/{len(my_ks)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "ts_id": opt["ts_id"],
                    "dim": dim,
                    "cols": cols,
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                },
                indent=2,
            )
            + "\n"
        )
        return 0

    if args.hess_from_opt is not None and args.merge_hess:
        opt = json.loads(args.hess_from_opt.read_text(encoding="utf-8"))
        z = np.asarray(opt["atomic_numbers"], dtype=np.int64)
        x_opt = np.asarray(opt["x_opt_bohr"], dtype=np.float64)
        dim = 3 * len(z)
        hess = np.zeros((dim, dim), dtype=np.float64)
        tot_wall = float(opt.get("opt_wall_seconds", 0.0))
        seen = 0
        for hp in args.merge_hess:
            hd = json.loads(hp.read_text(encoding="utf-8"))
            tot_wall += float(hd.get("wall_seconds", 0.0))
            for k_str, col in hd["cols"].items():
                hess[:, int(k_str)] = np.asarray(col, dtype=np.float64)
                seen += 1
        if seen < dim:
            raise RuntimeError(f"Incomplete Hessian shards for {opt['ts_id']}: {seen}/{dim}")
        hess = 0.5 * (hess + hess.T)
        freqs = vibrational_frequencies_cm1(hess, z, x_opt)
        n_imag_50 = int(np.sum(freqs < -50.0))
        n_imag_30 = int(np.sum(freqs < -30.0))
        unique_ok = bool(opt["converged"] and n_imag_50 == 1 and n_imag_30 == 1)
        res = TSOptResult(
            ts_id=opt["ts_id"],
            dataset=opt["dataset"],
            spin_policy=opt["spin_policy"],
            n_atoms=len(z),
            converged=bool(opt["converged"]),
            n_steps=int(opt["n_steps"]),
            final_energy_eh=float(opt["final_energy_eh"]),
            max_force_eh_bohr=float(opt["max_force_eh_bohr"]),
            rms_force_eh_bohr=float(opt["rms_force_eh_bohr"]),
            heavy_rmsd_angstrom=float(opt["heavy_rmsd_angstrom"]),
            n_imag_gt_50cm1=n_imag_50,
            n_imag_gt_30cm1=n_imag_30,
            lowest_freqs_cm1=tuple(round(float(v), 2) for v in freqs[:5]),
            unique_imag_passed=unique_ok,
            wall_seconds=round(tot_wall, 2),
        )
        print(
            f"[m2_ts merged-hess] {res.ts_id} ({res.spin_policy}, N={res.n_atoms}): "
            f"conv={res.converged} uniq_imag={res.unique_imag_passed} "
            f"freqs={res.lowest_freqs_cm1[:2]} rmsd={res.heavy_rmsd_angstrom}A steps={res.n_steps}",
            flush=True,
        )
        out = aggregate_ts_results(
            [res],
            bundle_version=bundle["version"],
            candidate_basis=str(cand["basis"]),
            backend="gqc-cuda",
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        return 0

    if args.merge_shards:
        merged_by_id: dict[str, TSOptResult] = {}
        backends: set[str] = set()
        for sp in args.merge_shards:
            raw = json.loads(sp.read_text(encoding="utf-8"))
            if "backend" in raw:
                backends.add(str(raw["backend"]))
            for r in raw.get("results", []):
                rec = dict(r)
                rec["lowest_freqs_cm1"] = tuple(rec.get("lowest_freqs_cm1", ()))
                merged_by_id[str(rec["ts_id"])] = TSOptResult(**rec)
        out = aggregate_ts_results(
            list(merged_by_id.values()),
            bundle_version=bundle["version"],
            candidate_basis=str(cand["basis"]),
            backend="+".join(sorted(backends)) if backends else args.backend,
        )
    else:
        cc300_geoms = (
            json.loads(args.cc300_geoms.read_text(encoding="utf-8"))
            if args.cc300_geoms is not None
            else None
        )
        skip_ids: set[str] = set()
        for sp in args.skip_from:
            if sp.exists():
                raw = json.loads(sp.read_text(encoding="utf-8"))
                for r in raw.get("results", []):
                    if r.get("converged"):
                        skip_ids.add(str(r["ts_id"]))
        out = run_ts_benchmark(
            bundle,
            cand,
            cc300_geoms=cc300_geoms,
            target_count=args.count,
            grid_level=args.grid_level,
            max_steps=args.max_steps,
            workers=args.workers,
            omp_threads=args.omp_threads,
            backend=args.backend,
            dataset_filter=args.dataset_filter,
            ts_ids_filter=args.ts_ids or None,
            final_hessian_one_sided=(args.final_hessian_mode == "forward"),
            init_hessian_mode=args.init_hessian_mode,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            checkpoint_out=args.out,
            skip_ids=skip_ids or None,
            opt_state_out=args.opt_only_out,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
