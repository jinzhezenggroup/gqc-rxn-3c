"""Quantitative Hessian, transition-state imaginary frequency, and grid-smoothness benchmark.

Evaluates two complementary second-derivative diagnostics on iconic organic and
main-group transition states from the frozen benchmark bundle:

1. **Transition-state imaginary frequency & harmonic mode fidelity** relative to
   ``CCSD(T)/def2-TZVP`` across 10 compact transition states spanning isomerization,
   anionic SN2, concerted proton transfer, and 1st/2nd-row umbrella inversion.
2. **Quadrature-grid smoothness audit** comparing production ``grid_level = 2``
   against fine ``grid_level = 4`` Cartesian Hessians (both Eckart-projected
   internal frequencies ``|nu(grid 2) - nu(grid 4)|`` and unprojected spurious
   translational/rotational residual frequencies ``|nu_TR(grid 2)|``) across 12
   transition states (including pericyclic cycloaddition and electrocyclization).

All DFT Hessians are computed via central finite differences of exact analytic
forces (including ``grid_response=True``, D4/D3 dispersion, analytical gCP for
``r2scan-3c``, and 1-SRB forces)
with step ``h = 5e-3 bohr``. ``CCSD(T)/def2-TZVP`` reference Hessians use the
strictly O(h^2) symmetric central energy stencil with step ``h = 5e-3 bohr``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ANGSTROM_TO_BOHR = 1.8897261246257702
# Exact CODATA/PySCF conversion: sqrt(Eh / (amu * bohr^2)) -> cm^-1
_HARTREE_TO_J = 4.3597447222071e-18
_BOHR_TO_M = 5.29177210903e-11
_AMU_TO_KG = 1.66053906660e-27
_C_CM_S = 2.99792458e10
FREQ_AU_TO_CM1 = math.sqrt(_HARTREE_TO_J / (_AMU_TO_KG * _BOHR_TO_M**2)) / (2.0 * math.pi * _C_CM_S)

# 10 compact RKS TSs for exact CCSD(T)/def2-TZVP + DFT frequency fidelity
CCSDT_TS_PANEL: tuple[str, ...] = (
    "BH76::hcnts",
    "INV24::H2O_TS",
    "INV24::H2S_TS",
    "INV24::SO2_TS",
    "PX13::hf_2_ts",
    "PX13::h2o_2_ts",
    "PX13::nh3_2_ts",
    "BH76::fch3fts",
    "BH76::hoch3fts",
    "BHDIV10::ts10",
)

# Extended 12-TS panel adding two pericyclic organic TSs for DFT grid-smoothness audit
GRID_AUDIT_TS_PANEL: tuple[str, ...] = CCSDT_TS_PANEL + (
    "BHPERI::13ts_1a",
    "BHPERI::TS1",
)


def atomic_masses_amu(symbols: list[str]) -> np.ndarray:
    """Return standard atomic weights (amu) for element symbols via PySCF data."""
    from pyscf.data.elements import MASSES
    from pyscf.data.elements import charge as elem_charge

    return np.asarray([float(MASSES[elem_charge(s)]) for s in symbols], dtype=np.float64)


def _eckart_tr_basis(coords_bohr: np.ndarray, masses_amu: np.ndarray) -> np.ndarray:
    """Build orthonormal mass-weighted translational + rotational basis vectors (3N, n_tr)."""
    n_atoms = len(masses_amu)
    sqrt_m = np.sqrt(masses_amu)
    com = np.sum(masses_amu[:, None] * coords_bohr, axis=0) / np.sum(masses_amu)
    rel = coords_bohr - com[None, :]

    # Inertia tensor to align principal axes cleanly (handles linear molecules robustly).
    inertia = np.zeros((3, 3), dtype=np.float64)
    for m, r in zip(masses_amu, rel, strict=True):
        inertia += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    eigvals, eigvecs = np.linalg.eigh(inertia)
    i_max = float(np.max(eigvals)) if eigvals.size else 0.0
    # Relative principal-moment threshold (I_min <= 1e-6 * I_max) identifies linear
    # molecules even when benchmark geometries carry ~1e-5 A numerical noise along
    # the transverse axes (e.g. INV24::SO2_TS), projecting 5 TR modes (3N-5 internal)
    # instead of falsely normalizing numerical noise into a 6th rotational vector.
    linear_inertia_tol = 1.0e-6 * max(i_max, 1.0e-12)
    rot_norm_tol = 1.0e-6 * max(math.sqrt(max(i_max, 0.0)), 1.0e-12)

    vecs: list[np.ndarray] = []
    # 3 translational modes
    for axis in range(3):
        v = np.zeros((n_atoms, 3), dtype=np.float64)
        v[:, axis] = sqrt_m
        vecs.append(v.reshape(-1))
    # Up to 3 rotational modes along principal axes with non-vanishing moment of inertia
    for col in range(3):
        if float(eigvals[col]) <= linear_inertia_tol:
            continue
        u = eigvecs[:, col]
        v = np.zeros((n_atoms, 3), dtype=np.float64)
        for i in range(n_atoms):
            v[i] = sqrt_m[i] * np.cross(u, rel[i])
        flat = v.reshape(-1)
        if np.linalg.norm(flat) > rot_norm_tol:
            vecs.append(flat)

    mat = np.column_stack(vecs)
    q, r = np.linalg.qr(mat)
    keep = np.abs(np.diag(r)) > 1.0e-8
    return q[:, keep]


def hessian_to_frequencies_cm1(
    hessian_au: np.ndarray,
    coords_bohr: np.ndarray,
    masses_amu: np.ndarray,
) -> dict[str, Any]:
    """Diagonalize raw and Eckart-projected mass-weighted Hessians into signed cm^-1 frequencies.

    Negative frequencies denote imaginary modes (``-sqrt(|lambda|)``); positive values
    denote real bound modes. Unprojected TR residual modes are identified by maximal
    overlap with the exact translational/rotational subspace.
    """
    h_sym = 0.5 * (hessian_au + hessian_au.T)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses_amu), 3)
    h_mw = (inv_sqrt_m[:, None] * h_sym) * inv_sqrt_m[None, :]

    tr_basis = _eckart_tr_basis(coords_bohr, masses_amu)
    n_tr = int(tr_basis.shape[1])

    # Unprojected eigenvalues: isolate the 3 pure translational modes (strictly 0.0 cm^-1
    # at ANY geometry for grid-free methods; non-zero values directly measure quadrature grid noise)
    # as well as the full n_tr (translational + rotational) subspace.
    raw_vals, raw_vecs = np.linalg.eigh(h_mw)
    raw_freqs = np.sign(raw_vals) * np.sqrt(np.abs(raw_vals)) * FREQ_AU_TO_CM1

    trans_basis = tr_basis[:, :3]
    trans_overlaps = np.sum((trans_basis.T @ raw_vecs) ** 2, axis=0)
    trans_idx = np.argsort(trans_overlaps)[::-1][:3]
    trans_residual_freqs = sorted(float(raw_freqs[i]) for i in trans_idx)

    tr_overlaps = np.sum((tr_basis.T @ raw_vecs) ** 2, axis=0)
    tr_idx = np.argsort(tr_overlaps)[::-1][:n_tr]
    tr_residual_freqs = sorted(float(raw_freqs[i]) for i in tr_idx)

    # Eckart-projected internal vibrational frequencies.
    proj = np.eye(h_mw.shape[0], dtype=np.float64) - tr_basis @ tr_basis.T
    h_int = proj @ h_mw @ proj
    h_int = 0.5 * (h_int + h_int.T)
    int_vals, int_vecs = np.linalg.eigh(h_int)
    # Remove the n_tr null-space eigenvalues belonging to the projected TR subspace.
    int_tr_ov = np.sum((tr_basis.T @ int_vecs) ** 2, axis=0)
    drop_idx = set(np.argsort(int_tr_ov)[::-1][:n_tr].tolist())
    vib_vals = [float(int_vals[i]) for i in range(len(int_vals)) if i not in drop_idx]
    vib_freqs = sorted(math.copysign(math.sqrt(abs(v)) * FREQ_AU_TO_CM1, v) for v in vib_vals)

    imag_modes = [f for f in vib_freqs if f < -10.0]
    real_modes = [f for f in vib_freqs if f >= -10.0]
    return {
        "n_tr": n_tr,
        "is_linear": bool(n_tr == 5),
        "n_internal": len(vib_freqs),
        "trans_residual_cm1": [round(x, 4) for x in trans_residual_freqs],
        "max_abs_trans_cm1": round(max(abs(x) for x in trans_residual_freqs), 4),
        "tr_residual_cm1": [round(x, 4) for x in tr_residual_freqs],
        "max_abs_tr_cm1": round(max(abs(x) for x in tr_residual_freqs), 4),
        "internal_freqs_cm1": [round(x, 4) for x in vib_freqs],
        "n_imag": len(imag_modes),
        "imag_freq_cm1": round(vib_freqs[0], 4) if vib_freqs else None,
        "imag_freqs_cm1": [round(x, 4) for x in imag_modes],
        "real_freqs_cm1": [round(x, 4) for x in real_modes],
    }


def _eval_dft_forces(
    sp: dict[str, Any],
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_nwchem: Path | None,
    grid_level: int,
) -> np.ndarray:
    """Evaluate exact analytic nuclear forces (Eh/bohr, with grid_response=True) on CPU PySCF."""
    if method == "gqc-rxn-3c":
        from gqc_rxn.m1_screen import evaluate_rxn3c_energy_and_forces

        assert candidate is not None
        _, forces, ok = evaluate_rxn3c_energy_and_forces(
            sp,
            candidate,
            auxbasis="def2-universal-jkfit",
            grid_level=grid_level,
            compute_forces=True,
            use_gpu=False,
        )
        if not ok or forces is None:
            raise RuntimeError("GQC-Rxn-3c SCF failed during Hessian force evaluation")
        return np.asarray(forces, dtype=np.float64)

    from pyscf import dft, gto
    from pyscf.dispersion import dftd3, dftd4

    from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    charge = int(sp["charge"])
    spin = int(sp["multiplicity"]) - 1
    ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}

    if method == "wb97x-3c":
        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        assert vdzp_nwchem is not None
        b_dict, e_dict = load_vdzp_basis_and_ecp(vdzp_nwchem)
        present = sorted(set(sp["symbols"]))
        mol = gto.M(
            atom=atoms,
            basis={el: b_dict[el] for el in present},
            ecp={el: e_dict[el] for el in present if el in e_dict},
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        xc = "HYB_GGA_XC_WB97X_V"
    elif method == "r2scan-3c":
        mol = gto.M(
            atom=atoms,
            basis="def2-mtzvpp",
            ecp=ecp,
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        xc = "r2scan"
    elif method == "m062x-d3":
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvp",
            ecp=ecp,
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        xc = "m062x"
    elif method == "wb97m-v":
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvpd",
            ecp=ecp,
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        xc = "wb97m_v"
    else:
        raise ValueError(f"Unsupported DFT method {method!r}")

    mf = (dft.RKS(mol, xc=xc) if spin == 0 else dft.UKS(mol, xc=xc)).density_fit(
        auxbasis="def2-universal-jkfit"
    )
    if method == "wb97x-3c":
        mf.do_nlc = lambda: False
    elif method == "wb97m-v":
        mf.nlcgrids.level = 1
    mf.grids.level = grid_level
    mf.conv_tol = 1.0e-10
    mf.diis_space = 12
    mf.max_cycle = 150
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{method} SCF did not converge during Hessian evaluation")

    grad_obj = mf.nuc_grad_method()
    grad_obj.grid_response = True
    g_tot = np.asarray(grad_obj.kernel(), dtype=np.float64)

    if method == "wb97x-3c":
        d4 = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True)
        g_tot = g_tot + np.asarray(d4.get_dispersion(grad=True)["gradient"], dtype=np.float64)
    elif method == "r2scan-3c":
        from pyscf.dispersion import gcp as pyscf_gcp

        d4 = dftd4.DFTD4Dispersion(mol, xc="r2scan-3c", atm=True)
        g_tot = g_tot + np.asarray(d4.get_dispersion(grad=True)["gradient"], dtype=np.float64)
        # Official r2SCAN-3c includes analytical gCP counterpoise gradient alongside D4.
        g_tot = g_tot + np.asarray(
            pyscf_gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=True)["gradient"],
            dtype=np.float64,
        )
    elif method == "m062x-d3":
        d3 = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False)
        g_tot = g_tot + np.asarray(d3.get_dispersion(grad=True)["gradient"], dtype=np.float64)

    return -g_tot


def _dft_disp_force_worker(
    args: tuple[dict[str, Any], str, dict[str, Any] | None, str | None, int, int, float],
) -> tuple[int, np.ndarray]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        from pyscf import lib as pyscf_lib

        pyscf_lib.num_threads(1)
    except Exception:
        pass
    sp, method, candidate, vdzp_str, grid_level, dof_idx, delta_bohr = args
    coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    vdzp = Path(vdzp_str) if vdzp_str else None

    def _f_at(sign: float) -> np.ndarray:
        c = coords_bohr.copy().reshape(-1)
        c[dof_idx] += sign * delta_bohr
        sp_d = dict(sp)
        sp_d["coords_angstrom"] = (c.reshape(-1, 3) / ANGSTROM_TO_BOHR).tolist()
        return _eval_dft_forces(
            sp_d,
            method=method,
            candidate=candidate,
            vdzp_nwchem=vdzp,
            grid_level=grid_level,
        ).reshape(-1)

    fp = _f_at(+1.0)
    fm = _f_at(-1.0)
    # H[i, j] = -dF_j / dR_i
    return dof_idx, -(fp - fm) / (2.0 * delta_bohr)


def compute_dft_hessian_fd_forces(
    sp: dict[str, Any],
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_nwchem: Path | None,
    grid_level: int,
    step_bohr: float = 5.0e-3,
    workers: int = 16,
) -> np.ndarray:
    """Compute exact Cartesian Hessian (Eh/bohr^2) via central FD of analytic DFT forces."""
    n_dof = 3 * len(sp["symbols"])
    tasks = [
        (sp, method, candidate, str(vdzp_nwchem) if vdzp_nwchem else None, grid_level, i, step_bohr)
        for i in range(n_dof)
    ]
    hess = np.zeros((n_dof, n_dof), dtype=np.float64)
    if workers <= 1:
        for t in tasks:
            idx, row = _dft_disp_force_worker(t)
            hess[idx] = row
    else:
        with ProcessPoolExecutor(max_workers=min(workers, n_dof)) as ex:
            for idx, row in ex.map(_dft_disp_force_worker, tasks):
                hess[idx] = row
    return 0.5 * (hess + hess.T)


def _ccsdt_energy_worker(
    args: tuple[dict[str, Any], str, tuple[tuple[int, float], ...]],
) -> tuple[tuple[tuple[int, float], ...], float]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from pyscf import cc, gto, scf

    sp, basis, disps = args
    coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    flat = coords_bohr.reshape(-1)
    for idx, delta in disps:
        flat[idx] += delta
    coords_ang = flat.reshape(-1, 3) / ANGSTROM_TO_BOHR
    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp["symbols"], coords_ang, strict=True)
    ]
    mol = gto.M(
        atom=atoms,
        basis=basis,
        charge=int(sp["charge"]),
        spin=int(sp["multiplicity"]) - 1,
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1.0e-11
    mf.max_cycle = 150
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge during CCSD(T) Hessian evaluation")
    mycc = cc.CCSD(mf).set(frozen=0)
    mycc.frozen = (
        None  # Use standard frozen-core (PySCF default when frozen=None? No, compute explicitly)
    )
    # Standard chemical frozen-core: 1s for Z=3-10, 1s2s2p for Z=11-18
    n_core = 0
    for z in sp["atomic_numbers"]:
        if 3 <= z <= 10:
            n_core += 1
        elif 11 <= z <= 18:
            n_core += 5
    mycc.frozen = n_core if n_core > 0 else 0
    mycc.conv_tol = 1.0e-9
    mycc.conv_tol_normt = 1.0e-7
    mycc.kernel()
    if not mycc.converged:
        raise RuntimeError("CCSD did not converge during CCSD(T) Hessian evaluation")
    et = float(mycc.ccsd_t())
    return disps, float(mycc.e_tot) + et


def compute_ccsdt_hessian_fd_energy(
    sp: dict[str, Any],
    *,
    basis: str = "def2-tzvp",
    step_bohr: float = 5.0e-3,
    workers: int = 16,
) -> np.ndarray:
    """Compute strictly O(h^2) central-difference Cartesian Hessian at frozen-core CCSD(T)/basis."""
    n_dof = 3 * len(sp["symbols"])
    keys: list[tuple[tuple[int, float], ...]] = [()]
    for i in range(n_dof):
        keys.append(((i, +step_bohr),))
        keys.append(((i, -step_bohr),))
    for i in range(n_dof):
        for j in range(i + 1, n_dof):
            keys.append(((i, +step_bohr), (j, +step_bohr)))
            keys.append(((i, -step_bohr), (j, -step_bohr)))

    tasks = [(sp, basis, k) for k in keys]
    energies: dict[tuple[tuple[int, float], ...], float] = {}
    if workers <= 1:
        for t in tasks:
            k, val = _ccsdt_energy_worker(t)
            energies[k] = val
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for k, val in ex.map(_ccsdt_energy_worker, tasks):
                energies[k] = val

    e0 = energies[()]
    h2 = step_bohr * step_bohr
    hess = np.zeros((n_dof, n_dof), dtype=np.float64)
    for i in range(n_dof):
        ep = energies[((i, +step_bohr),)]
        em = energies[((i, -step_bohr),)]
        hess[i, i] = (ep - 2.0 * e0 + em) / h2
    for i in range(n_dof):
        ep_i = energies[((i, +step_bohr),)]
        em_i = energies[((i, -step_bohr),)]
        for j in range(i + 1, n_dof):
            ep_j = energies[((j, +step_bohr),)]
            em_j = energies[((j, -step_bohr),)]
            epp = energies[((i, +step_bohr), (j, +step_bohr))]
            emm = energies[((i, -step_bohr), (j, -step_bohr))]
            hij = (epp + emm - ep_i - em_i - ep_j - em_j + 2.0 * e0) / (2.0 * h2)
            hess[i, j] = hij
            hess[j, i] = hij
    return hess


def summarize_frequency_fidelity(
    ref_results: dict[str, dict[str, Any]],
    pred_results: dict[str, dict[str, Any]],
    sids: tuple[str, ...] = CCSDT_TS_PANEL,
) -> dict[str, Any]:
    """Summarize TS imaginary-mode and real harmonic-mode errors vs CCSD(T) reference.

    Saddle-index fidelity checks exact equality ``pred["n_imag"] == ref["n_imag"]``
    (correctly handling both degenerate linear ``D_inf_h`` bending saddles and
    second-order fixed-geometry saddles such as ``BH76::hoch3fts``). Real-mode
    statistics strictly exclude all imaginary modes (``freq < -10 cm^-1``) from both
    reference and prediction, matching positive real modes by frequency ordering
    (aligning the top ``min(n_ref_real, n_pred_real)`` bound modes if a method flips
    a soft secondary saddle mode to positive).
    """
    imag_errs: list[float] = []
    imag_rel_errs: list[float] = []
    real_errs: list[float] = []
    n_saddle_ok = 0
    per_ts: dict[str, dict[str, Any]] = {}

    for sid in sids:
        if sid not in ref_results or sid not in pred_results:
            continue
        r = ref_results[sid]
        p = pred_results[sid]
        r_imag = float(r["imag_freq_cm1"])
        p_imag = float(p["imag_freq_cm1"])
        err_imag = p_imag - r_imag
        imag_errs.append(err_imag)
        imag_rel_errs.append(abs(err_imag) / max(abs(r_imag), 1.0) * 100.0)
        r_n_imag = int(r["n_imag"])
        p_n_imag = int(p["n_imag"])
        saddle_match = p_n_imag == r_n_imag
        if saddle_match:
            n_saddle_ok += 1

        # Strictly exclude ALL imaginary modes (< -10 cm^-1) from real-mode error stats.
        r_real = np.sort(
            np.asarray(
                r.get("real_freqs_cm1") or [f for f in r["internal_freqs_cm1"] if f >= -10.0],
                dtype=np.float64,
            )
        )
        p_real = np.sort(
            np.asarray(
                p.get("real_freqs_cm1") or [f for f in p["internal_freqs_cm1"] if f >= -10.0],
                dtype=np.float64,
            )
        )
        n_match = min(int(r_real.size), int(p_real.size))
        if n_match > 0:
            # Align the top n_match highest-frequency real modes so a sign-flipped
            # low-frequency saddle mode does not shift all genuine bound modes by 1.
            r_matched = r_real[-n_match:]
            p_matched = p_real[-n_match:]
            diffs = p_matched - r_matched
            real_errs.extend(diffs.tolist())
            ts_real_mae = round(float(np.mean(np.abs(diffs))), 2)
        else:
            ts_real_mae = 0.0

        per_ts[sid] = {
            "ref_imag_cm1": r_imag,
            "pred_imag_cm1": p_imag,
            "err_imag_cm1": round(err_imag, 2),
            "ref_n_imag": r_n_imag,
            "pred_n_imag": p_n_imag,
            "saddle_index_exact": saddle_match,
            "n_real_matched": n_match,
            "real_mae_cm1": ts_real_mae,
        }

    ie = np.asarray(imag_errs, dtype=np.float64)
    re = np.asarray(real_errs, dtype=np.float64)
    return {
        "n_ts": int(ie.size),
        "n_saddle_index_exact": n_saddle_ok,
        "imag_mae_cm1": round(float(np.mean(np.abs(ie))), 2) if ie.size else None,
        "imag_rmse_cm1": round(float(np.sqrt(np.mean(ie * ie))), 2) if ie.size else None,
        "imag_max_abs_cm1": round(float(np.max(np.abs(ie))), 2) if ie.size else None,
        "imag_mare_pct": round(float(np.mean(imag_rel_errs)), 2) if imag_rel_errs else None,
        "real_n_modes": int(re.size),
        "real_mae_cm1": round(float(np.mean(np.abs(re))), 2) if re.size else None,
        "real_rmse_cm1": round(float(np.sqrt(np.mean(re * re))), 2) if re.size else None,
        "per_ts": per_ts,
    }


def summarize_grid_smoothness(
    grid2_results: dict[str, dict[str, Any]],
    grid4_results: dict[str, dict[str, Any]],
    sids: tuple[str, ...] = GRID_AUDIT_TS_PANEL,
) -> dict[str, Any]:
    """Quantify quadrature-grid frequency noise |nu(grid 2) - nu(grid 4)| and TR violation."""
    all_diffs: list[float] = []
    imag_diffs: list[float] = []
    trans_g2: list[float] = []
    trans_g4: list[float] = []
    per_ts: dict[str, dict[str, Any]] = {}

    for sid in sids:
        if sid not in grid2_results or sid not in grid4_results:
            continue
        g2 = grid2_results[sid]
        g4 = grid4_results[sid]
        f2 = np.asarray(g2["internal_freqs_cm1"], dtype=np.float64)
        f4 = np.asarray(g4["internal_freqs_cm1"], dtype=np.float64)
        diff = np.abs(f2 - f4)
        all_diffs.extend(diff.tolist())
        idiff = abs(float(g2["imag_freq_cm1"]) - float(g4["imag_freq_cm1"]))
        imag_diffs.append(idiff)
        t2 = float(g2.get("max_abs_trans_cm1", g2["max_abs_tr_cm1"]))
        t4 = float(g4.get("max_abs_trans_cm1", g4["max_abs_tr_cm1"]))
        trans_g2.append(t2)
        trans_g4.append(t4)
        per_ts[sid] = {
            "imag_g2_cm1": float(g2["imag_freq_cm1"]),
            "imag_g4_cm1": float(g4["imag_freq_cm1"]),
            "imag_grid_diff_cm1": round(idiff, 3),
            "all_modes_max_diff_cm1": round(float(np.max(diff)), 3),
            "max_abs_trans_g2_cm1": t2,
            "max_abs_trans_g4_cm1": t4,
        }

    ad = np.asarray(all_diffs, dtype=np.float64)
    id_arr = np.asarray(imag_diffs, dtype=np.float64)
    return {
        "n_ts": int(id_arr.size),
        "n_modes_total": int(ad.size),
        "all_modes_grid_mae_cm1": round(float(np.mean(ad)), 3) if ad.size else None,
        "all_modes_grid_max_cm1": round(float(np.max(ad)), 3) if ad.size else None,
        "imag_grid_mae_cm1": round(float(np.mean(id_arr)), 3) if id_arr.size else None,
        "imag_grid_max_cm1": round(float(np.max(id_arr)), 3) if id_arr.size else None,
        "trans_g2_mean_max_cm1": round(float(np.mean(trans_g2)), 3) if trans_g2 else None,
        "trans_g2_worst_cm1": round(float(np.max(trans_g2)), 3) if trans_g2 else None,
        "trans_g4_worst_cm1": round(float(np.max(trans_g4)), 3) if trans_g4 else None,
        "per_ts": per_ts,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Hessian frequency fidelity and grid-smoothness benchmark"
    )
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--candidate", type=Path, default=None)
    p.add_argument("--vdzp-nwchem", type=Path, default=None)
    p.add_argument(
        "--methods",
        nargs="+",
        default=["ccsdt", "gqc-rxn-3c", "r2scan-3c", "wb97x-3c", "m062x-d3", "wb97m-v"],
    )
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--step-bohr", type=float, default=5.0e-3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    sp_map = bundle["species"]
    cand = json.loads(args.candidate.read_text(encoding="utf-8")) if args.candidate else None
    if cand and "candidate" in cand:
        cand = cand["candidate"]

    # Resume existing checkpoint if present.
    data: dict[str, Any] = {}
    if args.out.exists():
        try:
            data = json.loads(args.out.read_text(encoding="utf-8"))
            print(f"[hessian] Resumed existing output from {args.out}", flush=True)
        except Exception:
            data = {}
    raw: dict[str, dict[str, Any]] = data.setdefault("raw", {})

    def _save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(args.out)

    for method in args.methods:
        if method == "ccsdt":
            bucket = raw.setdefault("ccsdt_tzvp", {})
            for sid in CCSDT_TS_PANEL:
                if sid in bucket:
                    continue
                sp = sp_map[sid]
                t0 = time.perf_counter()
                h = compute_ccsdt_hessian_fd_energy(
                    sp, basis="def2-tzvp", step_bohr=args.step_bohr, workers=args.workers
                )
                coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
                res = hessian_to_frequencies_cm1(h, coords_bohr, atomic_masses_amu(sp["symbols"]))
                res["wall_seconds"] = round(time.perf_counter() - t0, 2)
                bucket[sid] = res
                print(
                    f"[ccsdt/def2-tzvp] {sid:18s}: imag={res['imag_freq_cm1']:8.2f} cm^-1 "
                    f"(n_imag={res['n_imag']}, trans={res['max_abs_trans_cm1']:.3f}, "
                    f"{res['wall_seconds']}s)",
                    flush=True,
                )
                _save()
            continue

        for gl in (2, 4):
            key = f"{method}__grid{gl}"
            bucket = raw.setdefault(key, {})
            for sid in GRID_AUDIT_TS_PANEL:
                if sid in bucket:
                    continue
                sp = sp_map[sid]
                t0 = time.perf_counter()
                h = compute_dft_hessian_fd_forces(
                    sp,
                    method=method,
                    candidate=cand,
                    vdzp_nwchem=args.vdzp_nwchem,
                    grid_level=gl,
                    step_bohr=args.step_bohr,
                    workers=args.workers,
                )
                coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
                res = hessian_to_frequencies_cm1(h, coords_bohr, atomic_masses_amu(sp["symbols"]))
                res["wall_seconds"] = round(time.perf_counter() - t0, 2)
                bucket[sid] = res
                print(
                    f"[{method} g{gl}] {sid:18s}: imag={res['imag_freq_cm1']:8.2f} cm^-1 "
                    f"(n_imag={res['n_imag']}, trans={res['max_abs_trans_cm1']:.3f}, "
                    f"{res['wall_seconds']}s)",
                    flush=True,
                )
                _save()

    # Build clean publication summary tables.
    summary_fidelity: dict[str, Any] = {}
    summary_grid: dict[str, Any] = {}
    ccsdt_ref = raw.get("ccsdt_tzvp", {})
    for method in args.methods:
        if method == "ccsdt":
            continue
        g2 = raw.get(f"{method}__grid2", {})
        g4 = raw.get(f"{method}__grid4", {})
        if ccsdt_ref and g4:
            summary_fidelity[f"{method}_grid4"] = summarize_frequency_fidelity(ccsdt_ref, g4)
        if ccsdt_ref and g2:
            summary_fidelity[f"{method}_grid2"] = summarize_frequency_fidelity(ccsdt_ref, g2)
        if g2 and g4:
            summary_grid[method] = summarize_grid_smoothness(g2, g4)

    data["schema"] = "gqc-rxn.pub-hessian-bench.v1"
    data["step_bohr"] = args.step_bohr
    data["ccsdt_panel"] = list(CCSDT_TS_PANEL)
    data["grid_audit_panel"] = list(GRID_AUDIT_TS_PANEL)
    data["fidelity_vs_ccsdt_tzvp"] = summary_fidelity
    data["grid_smoothness_g2_vs_g4"] = summary_grid
    _save()

    print("\n=== SUMMARY: FIDELITY vs CCSD(T)/def2-TZVP (grid 4) ===", flush=True)
    for k, v in summary_fidelity.items():
        if k.endswith("_grid4"):
            print(
                f"  {k:22s}: imag_MAE={v['imag_mae_cm1']:6.2f} ({v['imag_mare_pct']:4.1f}%) "
                f"max={v['imag_max_abs_cm1']:6.2f} | real_MAE={v['real_mae_cm1']:5.2f} "
                f"| saddle={v['n_saddle_index_exact']}/{v['n_ts']}",
                flush=True,
            )
    print("\n=== SUMMARY: GRID SMOOTHNESS (grid 2 vs grid 4) ===", flush=True)
    for k, v in summary_grid.items():
        print(
            f"  {k:16s}: all_MAE={v['all_modes_grid_mae_cm1']:6.3f} "
            f"all_Max={v['all_modes_grid_max_cm1']:6.3f} "
            f"| imag_Max={v['imag_grid_max_cm1']:6.3f} "
            f"| worst_trans_g2={v['trans_g2_worst_cm1']:6.3f} cm^-1",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
