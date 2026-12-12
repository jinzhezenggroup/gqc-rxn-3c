"""Killer Mechanistic Case B: Spinosyn A (SpnF) Ambimodal [6+4]/[4+2] Post-TS Bifurcation QCT.

Starts from Patel, Chen, Liu, Singleton, & Houk's (*JACS* 2016) ambimodal Spinosyn A
transition state (34 atoms, C14H20; forming bonds 4-5 shared, 2-13 [4+2], 3-11 [6+4]):
  1. Optimizes the exact ambimodal TS via P-RFO and computes its exact Hessian & normal modes.
  2. Samples 298 K quasiclassical initial conditions (harmonic ZPE + Boltzmann thermal
     excitation in orthogonal modes + forward/backward reaction-coordinate momentum).
  3. Integrates Velocity-Verlet ab initio trajectories (dt = 1.0 fs, up to 250 fs per wing)
     with native ``GenerativeQC`` CUDA AOT ``GQC-Rxn-3c`` v1.1 (or ``MACE-OMOL-0`` / ``aTB``),
     classifying productive ``[4+2]``, ``[6+4]``, and recrossing events plus bond-formation
     time-gaps (``dt_gap``) directly against Singleton/Houk's 200 reference Progdyn trajectories.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.datasets import ANGSTROM_TO_BOHR, SYMBOL_TO_Z

# Atomic masses (amu) for C, H, N, O
ATOMIC_MASS_AMU: dict[str, float] = {
    "H": 1.007825032,
    "C": 12.0,
    "N": 14.003074004,
    "O": 15.994914619,
}
AMU_TO_ME: float = 1822.888486209
AU_TIME_TO_FS: float = 0.024188843265857
KB_EH_PER_K: float = 3.166811563e-6
EV_TO_HARTREE: float = 1.0 / 27.211386245988
EV_ANG_TO_EH_BOHR: float = EV_TO_HARTREE / ANGSTROM_TO_BOHR

# 0-based atom indices matching React_Traj_Analysis/traj.conf ("4 5 2 13 3 11")
BOND_SHARED = (3, 4)
BOND_42 = (1, 12)
BOND_64 = (2, 10)


def read_first_xyz_frame(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    syms: list[str] = []
    pos: list[list[float]] = []
    for ln in lines[2 : 2 + n]:
        toks = ln.split()
        syms.append(toks[0].capitalize())
        pos.append([float(toks[1]), float(toks[2]), float(toks[3])])
    return syms, np.asarray(pos, dtype=np.float64)


def _bond_dist_ang(pos_bohr: np.ndarray, pair: tuple[int, int]) -> float:
    return float(np.linalg.norm(pos_bohr[pair[0]] - pos_bohr[pair[1]]) / ANGSTROM_TO_BOHR)


def _build_force_engine(
    *,
    engine: str,
    basis_bse: Path | None,
    candidate_path: Path | None = None,
    mace_model: str | None = None,
    amesp_bin_dir: Path | None = None,
) -> Any:
    """Return callable ``fn(syms, pos_bohr) -> (energy_eh, forces_eh_bohr)``."""
    if engine == "gqc-gpu4pyscf":
        from fractions import Fraction

        from gpu4pyscf.dft import numint as gnumint
        from pyscf.dispersion import dftd4

        from gqc_rxn.m1_screen import _species_to_pyscf_mol, build_pyscf_rxn3c_calculator
        from gqc_rxn.rxn3c_model import SRBParams, srb_energy_and_forces

        assert candidate_path is not None
        cand = json.loads(candidate_path.read_text(encoding="utf-8"))
        orig_eval = gnumint.NumInt.eval_xc_eff
        dm_state: dict[str, Any] = {"dm0": None}

        def _eval_gqc_gpu4pyscf(syms: list[str], pos_bohr: np.ndarray) -> tuple[float, np.ndarray]:
            pos_ang = pos_bohr / ANGSTROM_TO_BOHR
            z_arr = np.asarray([SYMBOL_TO_Z[s] for s in syms], dtype=np.int64)
            sp = {
                "symbols": list(syms),
                "atomic_numbers": z_arr.tolist(),
                "coords_angstrom": pos_ang.tolist(),
                "charge": 0,
                "multiplicity": 1,
            }
            mol = _species_to_pyscf_mol(sp, basis=str(cand["basis"]))
            mf = build_pyscf_rxn3c_calculator(mol, cand, grid_level=2, use_gpu=True)
            mf.conv_tol = 1.0e-8
            hook = mf._numint.eval_xc_eff
            gnumint.NumInt.eval_xc_eff = (
                lambda self, xc_code, rho, deriv=1, omega=None, xctype=None, verbose=None, spin=0: (
                    hook(
                        xc_code,
                        rho,
                        deriv=deriv,
                        omega=omega,
                        xctype=xctype,
                        verbose=verbose,
                        spin=spin,
                    )
                )
            )
            try:
                e_elec = float(mf.kernel(dm0=dm_state["dm0"]))
                if not mf.converged:
                    e_elec = float(mf.kernel())
                dm_state["dm0"] = mf.make_rdm1()
                g_obj = mf.nuc_grad_method()
                g_obj.grid_response = True
                g_elec = g_obj.kernel()
                if hasattr(g_elec, "get"):
                    g_elec = g_elec.get()
            finally:
                gnumint.NumInt.eval_xc_eff = orig_eval
            d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
            d4.set_param(
                s6=1.0,
                s8=float(Fraction(cand["d4_s8"])),
                s9=1.0,
                a1=float(cand["d4_a1"]),
                a2=float(cand["d4_a2"]),
            )
            d4_res = d4.get_dispersion(grad=True)
            e_srb = 0.0
            f_srb = np.zeros((len(syms), 3), dtype=np.float64)
            z_exp = float(cand.get("srb_z_exp", 1.5))
            for eta, s_str in cand["srb_weights"]:
                s_val = float(Fraction(s_str))
                if s_val == 0.0:
                    continue
                es, fs = srb_energy_and_forces(
                    z_arr, pos_bohr, SRBParams(s_srb=s_val, eta=float(eta), z_exp=z_exp)
                )
                e_srb += es
                f_srb += fs
            e_tot = e_elec + float(d4_res["energy"]) + e_srb
            f_tot = (
                -np.asarray(g_elec, dtype=np.float64)
                - np.asarray(d4_res["gradient"], dtype=np.float64)
                + f_srb
            )
            return e_tot, f_tot

        return _eval_gqc_gpu4pyscf

    if engine == "m062x":
        from gpu4pyscf import dft as gdft
        from pyscf import gto

        dm_state_m: dict[str, Any] = {"dm0": None}

        def _eval_m062x(syms: list[str], pos_bohr: np.ndarray) -> tuple[float, np.ndarray]:
            pos_ang = pos_bohr / ANGSTROM_TO_BOHR
            atoms = [
                (s, (float(p[0]), float(p[1]), float(p[2])))
                for s, p in zip(syms, pos_ang, strict=True)
            ]
            mol = gto.M(atom=atoms, basis="def2-tzvp", charge=0, spin=0, unit="Angstrom", verbose=0)
            mf = gdft.RKS(mol, xc="m062x").density_fit(auxbasis="def2-universal-jkfit")
            mf.grids.level = 3
            mf.conv_tol = 1.0e-8
            e_elec = float(mf.kernel(dm0=dm_state_m["dm0"]))
            if not mf.converged:
                e_elec = float(mf.kernel())
            dm_state_m["dm0"] = mf.make_rdm1()
            g_obj = mf.nuc_grad_method()
            g_obj.grid_response = True
            g_elec = g_obj.kernel()
            if hasattr(g_elec, "get"):
                g_elec = g_elec.get()
            return e_elec, -np.asarray(g_elec, dtype=np.float64)

        return _eval_m062x

    if engine == "gqc-cuda":
        from generativeqc import Calculator

        from gqc_rxn.m4_promotion import _def2_universal_jkfit_basis, _load_basis_arg

        basis_obj = _load_basis_arg(basis_bse)
        aux = _def2_universal_jkfit_basis()
        calc = Calculator(
            method="gqc-rxn-3c-rks",
            basis=basis_obj,
            device="cuda",
            density_fitting="cuda",
            auxiliary_basis=aux,
        )

        def _eval_gqc(syms: list[str], pos_bohr: np.ndarray) -> tuple[float, np.ndarray]:
            atoms = [
                (int(SYMBOL_TO_Z[s]), (float(p[0]), float(p[1]), float(p[2])))
                for s, p in zip(syms, pos_bohr, strict=True)
            ]
            res = calc.singlepoint(atoms, charge=0, multiplicity=1, properties=("energy", "forces"))
            return float(res.energy), np.asarray(res.forces, dtype=np.float64)

        return _eval_gqc

    if engine == "mace-omol":
        from ase import Atoms
        from mace.calculators import MACECalculator

        assert mace_model is not None
        calc = MACECalculator(model_paths=mace_model, device="cuda", default_dtype="float64")

        def _eval_mace(syms: list[str], pos_bohr: np.ndarray) -> tuple[float, np.ndarray]:
            atoms = Atoms(symbols=syms, positions=pos_bohr / ANGSTROM_TO_BOHR)
            atoms.info["charge"] = 0
            atoms.info["spin"] = 1
            atoms.calc = calc
            e = float(atoms.get_potential_energy()) * EV_TO_HARTREE
            f = np.asarray(atoms.get_forces(), dtype=np.float64) * EV_ANG_TO_EH_BOHR
            return e, f

        return _eval_mace

    if engine == "atb":
        from gqc_rxn.pub_ai_tb_baselines import eval_atb_species

        assert amesp_bin_dir is not None

        def _eval_atb(syms: list[str], pos_bohr: np.ndarray) -> tuple[float, np.ndarray]:
            sp = {
                "symbols": syms,
                "coords_angstrom": (pos_bohr / ANGSTROM_TO_BOHR).tolist(),
                "charge": 0,
                "multiplicity": 1,
            }
            e, f, ok, err = eval_atb_species(sp, amesp_bin_dir=amesp_bin_dir, compute_forces=True)
            if not ok or e is None or f is None:
                raise RuntimeError(f"aTB failed: {err}")
            return float(e), f

        return _eval_atb

    raise ValueError(f"Unsupported engine {engine!r}")


def compute_central_hessian(
    syms: list[str], pos_bohr: np.ndarray, eval_fn: Any, step_bohr: float = 5.0e-3
) -> np.ndarray:
    """Compute exact 3N x 3N Cartesian Hessian via central finite differences of analytic forces."""
    n = len(syms)
    ndof = 3 * n
    hess = np.zeros((ndof, ndof), dtype=np.float64)
    for k in range(ndof):
        a, c = divmod(k, 3)
        pp = pos_bohr.copy()
        pm = pos_bohr.copy()
        pp[a, c] += step_bohr
        pm[a, c] -= step_bohr
        _, fp = eval_fn(syms, pp)
        _, fm = eval_fn(syms, pm)
        hess[:, k] = -(fp.ravel() - fm.ravel()) / (2.0 * step_bohr)
    return 0.5 * (hess + hess.T)


def normal_modes_and_sample_qct(
    syms: list[str],
    ts_pos_bohr: np.ndarray,
    hess_au: np.ndarray,
    rng: np.random.Generator,
    temperature_k: float = 298.15,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample 298 K quasiclassical (ZPE + Boltzmann) coordinates & velocities at the TS."""
    n = len(syms)
    masses_me = np.array([ATOMIC_MASS_AMU[s] * AMU_TO_ME for s in syms], dtype=np.float64)
    m_sqrt = np.repeat(np.sqrt(masses_me), 3)
    mw_hess = hess_au / np.outer(m_sqrt, m_sqrt)
    evals, evecs = np.linalg.eigh(mw_hess)

    # Convert eigenvalues (Eh / (bohr^2 * m_e)) -> angular freq omega (a.u.) and cm^-1
    au_to_cm1 = 219474.6313632
    freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * au_to_cm1

    # Identify unique imaginary reaction mode (most negative) and 6 trans/rot modes (min |eval|)
    imag_idx = int(np.argmin(evals))
    non_imag = [i for i in range(len(evals)) if i != imag_idx]
    tr_rot = set(sorted(non_imag, key=lambda i: abs(evals[i]))[:6])

    kbt = KB_EH_PER_K * temperature_k
    dq_mw = np.zeros(3 * n, dtype=np.float64)
    dv_mw = np.zeros(3 * n, dtype=np.float64)

    # Reaction coordinate: thermal kinetic energy (1/2 kT * -ln(U)) in positive direction
    u_rxn = max(float(rng.uniform(0.0, 1.0)), 1.0e-6)
    e_rxn = -kbt * math.log(u_rxn)
    dv_mw += math.sqrt(2.0 * e_rxn) * evecs[:, imag_idx]

    # Orthogonal real vibrational modes: quasiclassical ZPE + thermal quantum number n
    for i in non_imag:
        if i in tr_rot or evals[i] <= 1.0e-10:
            continue
        omega = math.sqrt(float(evals[i]))
        # Sample Bose-Einstein quantum level n >= 0
        p_exc = math.exp(-omega / kbt) if omega / kbt < 50.0 else 0.0
        n_q = 0
        if p_exc > 1.0e-9:
            u = float(rng.uniform(0.0, 1.0))
            n_q = int(math.floor(math.log(max(u, 1.0e-12)) / math.log(p_exc))) if u > 0 else 0
            n_q = min(n_q, 20)
        e_mode = (n_q + 0.5) * omega
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        amp_q = math.sqrt(2.0 * e_mode) / omega
        amp_v = math.sqrt(2.0 * e_mode)
        dq_mw += amp_q * math.cos(phi) * evecs[:, i]
        dv_mw += amp_v * math.sin(phi) * evecs[:, i]

    pos0 = ts_pos_bohr + (dq_mw / m_sqrt).reshape(n, 3)
    vel0 = (dv_mw / m_sqrt).reshape(n, 3)
    # Remove any residual center-of-mass velocity
    tot_m = float(np.sum(masses_me))
    v_cm = np.sum(masses_me[:, None] * vel0, axis=0) / tot_m
    vel0 -= v_cm[None, :]
    meta = {
        "imag_freq_cm1": round(float(freqs_cm1[imag_idx]), 2),
        "n_imag_below_neg30": int(np.sum(freqs_cm1 < -30.0)),
    }
    return pos0, vel0, meta


def propagate_wing(
    syms: list[str],
    pos0_bohr: np.ndarray,
    vel0_au: np.ndarray,
    eval_fn: Any,
    *,
    dt_fs: float = 1.0,
    max_steps: int = 220,
) -> dict[str, Any]:
    """Integrate one Velocity-Verlet wing until product [4+2], [6+4], or reactant forms."""
    masses_me = np.array([ATOMIC_MASS_AMU[s] * AMU_TO_ME for s in syms], dtype=np.float64)[:, None]
    dt_au = dt_fs / AU_TIME_TO_FS
    pos = pos0_bohr.copy()
    vel = vel0_au.copy()
    _, forces = eval_fn(syms, pos)
    acc = forces / masses_me

    t_45: float | None = None
    t_42: float | None = None
    t_64: float | None = None
    outcome = "timeout"

    for step in range(1, max_steps + 1):
        pos = pos + vel * dt_au + 0.5 * acc * (dt_au * dt_au)
        _, forces_new = eval_fn(syms, pos)
        acc_new = forces_new / masses_me
        vel = vel + 0.5 * (acc + acc_new) * dt_au
        acc = acc_new

        t_fs = step * dt_fs
        d45 = _bond_dist_ang(pos, BOND_SHARED)
        d42 = _bond_dist_ang(pos, BOND_42)
        d64 = _bond_dist_ang(pos, BOND_64)
        if t_45 is None and d45 < 1.65:
            t_45 = t_fs
        if t_42 is None and d42 < 1.65:
            t_42 = t_fs
        if t_64 is None and d64 < 1.65:
            t_64 = t_fs

        if d45 < 1.65 and d42 < 1.65 and d64 > 2.3:
            outcome = "4+2"
            break
        if d45 < 1.65 and d64 < 1.65 and d42 > 2.3:
            outcome = "6+4"
            break
        if d45 > 3.10 and d42 > 3.10 and d64 > 3.10:
            outcome = "reactant"
            break

    return {
        "outcome": outcome,
        "steps": step,
        "t_45_fs": t_45,
        "t_42_fs": t_42,
        "t_64_fs": t_64,
        "final_d45": round(_bond_dist_ang(pos, BOND_SHARED), 3),
        "final_d42": round(_bond_dist_ang(pos, BOND_42), 3),
        "final_d64": round(_bond_dist_ang(pos, BOND_64), 3),
    }


def optimize_ts_prfo(
    syms: list[str],
    init_pos_bohr: np.ndarray,
    eval_fn: Any,
    *,
    init_hess: np.ndarray | None = None,
    max_steps: int = 35,
    fmax_tol: float = 4.5e-4,
    trust_radius: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Optimize exact ambimodal TS via P-RFO with Bofill Hessian updates and final exact Hessian."""
    pos = init_pos_bohr.copy()
    ndof = 3 * len(syms)
    hess = (
        np.asarray(init_hess, dtype=np.float64).copy()
        if init_hess is not None
        else compute_central_hessian(syms, pos, eval_fn, step_bohr=5.0e-3)
    )
    e_prev, f_prev = eval_fn(syms, pos)
    g_prev = -f_prev.ravel()
    converged = False
    for step in range(1, max_steps + 1):
        fmax = float(np.max(np.abs(g_prev)))
        if fmax <= fmax_tol:
            converged = True
            break
        # Project out 6 trans/rot modes in Cartesian space via eigendecomposition
        evals, evecs = np.linalg.eigh(0.5 * (hess + hess.T))
        # Sort by |eval| to drop 6 translational/rotational near-zero modes
        tr_idx = set(sorted(range(ndof), key=lambda i: abs(evals[i]))[:6])
        active = [i for i in range(ndof) if i not in tr_idx]
        act_evals = evals[active]
        act_vecs = evecs[:, active]
        g_act = act_vecs.T @ g_prev

        # Mode 0 (lowest eigenvalue) maximized; remaining modes minimized (P-RFO)
        ts_idx = int(np.argmin(act_evals))
        lam_p = 0.5 * (
            act_evals[ts_idx] + math.sqrt(act_evals[ts_idx] ** 2 + 4.0 * g_act[ts_idx] ** 2)
        )
        # Minimization shift lam_n <= min(other_evals)
        other_idx = [j for j in range(len(active)) if j != ts_idx]
        other_ev = act_evals[other_idx]
        other_g = g_act[other_idx]
        lo = min(float(np.min(other_ev)) - 1.0, -1.0)
        hi = min(float(np.min(other_ev)) - 1.0e-6, -1.0e-6)
        # Bisect RFO secular equation: sum_j g_j^2 / (ev_j - lam) = lam
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            val = float(np.sum((other_g * other_g) / (other_ev - mid))) - mid
            if val > 0.0:
                hi = mid
            else:
                lo = mid
        lam_n = 0.5 * (lo + hi)

        dq_act = np.zeros(len(active), dtype=np.float64)
        denom_ts = act_evals[ts_idx] - lam_p
        dq_act[ts_idx] = -g_act[ts_idx] / (denom_ts if abs(denom_ts) > 1.0e-6 else -1.0e-6)
        for j in other_idx:
            dq_act[j] = -g_act[j] / (act_evals[j] - lam_n)
        dq = act_vecs @ dq_act
        step_norm = float(np.linalg.norm(dq))
        if step_norm > trust_radius:
            dq *= trust_radius / step_norm

        pos = pos + dq.reshape(-1, 3)
        e_cur, f_cur = eval_fn(syms, pos)
        g_cur = -f_cur.ravel()
        dg = g_cur - g_prev
        # Bofill update (ideal for TS optimization)
        j_vec = dg - hess @ dq
        dq_norm2 = float(np.dot(dq, dq))
        if dq_norm2 > 1.0e-14:
            j_dot_dq = float(np.dot(j_vec, dq))
            j_norm2 = float(np.dot(j_vec, j_vec))
            phi = (j_dot_dq * j_dot_dq) / max(dq_norm2 * j_norm2, 1.0e-24)
            # Symmetric rank-1 + Powell-symmetric-Broyden blend
            h_sr1 = np.outer(j_vec, j_vec) / j_dot_dq if abs(j_dot_dq) > 1.0e-12 else 0.0
            h_psb = (
                np.outer(j_vec, dq) + np.outer(dq, j_vec) - (j_dot_dq / dq_norm2) * np.outer(dq, dq)
            ) / dq_norm2
            hess = hess + phi * h_sr1 + (1.0 - phi) * h_psb
            hess = 0.5 * (hess + hess.T)
        g_prev = g_cur
        e_prev = e_cur
        print(
            f"[spnf_prfo] step {step:2d}: E={e_cur:.6f} Eh "
            f"max|F|={float(np.max(np.abs(g_cur))):.5f} "
            f"d45={_bond_dist_ang(pos, BOND_SHARED):.3f} d42={_bond_dist_ang(pos, BOND_42):.3f} "
            f"d64={_bond_dist_ang(pos, BOND_64):.3f}",
            flush=True,
        )
    # Recompute exact central-FD Hessian at the optimized ambimodal TS
    hess_final = compute_central_hessian(syms, pos, eval_fn, step_bohr=5.0e-3)
    meta = {
        "ts_opt_converged": converged,
        "ts_energy_eh": round(float(e_prev), 8),
        "ts_max_force_eh_bohr": round(float(np.max(np.abs(g_prev))), 6),
        "ts_d45_ang": round(_bond_dist_ang(pos, BOND_SHARED), 4),
        "ts_d42_ang": round(_bond_dist_ang(pos, BOND_42), 4),
        "ts_d64_ang": round(_bond_dist_ang(pos, BOND_64), 4),
    }
    return pos, hess_final, meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Case B: SpnF Ambimodal TS QCT Bifurcation Dynamics")
    p.add_argument("--ts-xyz", type=Path, required=True)
    p.add_argument(
        "--engine",
        choices=("gqc-cuda", "gqc-gpu4pyscf", "m062x", "mace-omol", "atb"),
        required=True,
    )
    p.add_argument("--basis-bse", type=Path, default=None)
    p.add_argument("--candidate", type=Path, default=None)
    p.add_argument("--mace-model", type=str, default=None)
    p.add_argument("--amesp-bin-dir", type=Path, default=None)
    p.add_argument("--hessian-cache", type=Path, default=None)
    p.add_argument(
        "--init-hessian",
        type=Path,
        default=None,
        help="Optional initial Hessian JSON to warm-start P-RFO",
    )
    p.add_argument("--optimize-ts", action="store_true")
    p.add_argument("--n-traj", type=int, default=40)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--dt-fs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=220)
    p.add_argument(
        "--hessian-only", action="store_true", help="Compute/cache TS opt + Hessian only"
    )
    p.add_argument("--merge-shards", type=Path, nargs="*", default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    if args.merge_shards:
        trajs_all: list[dict[str, Any]] = []
        counts_all = {"r2_4+2": 0, "r2_6+4": 0, "recross_r2r": 0, "recross_p2p": 0, "other": 0}
        total_ef = 0
        total_wall = 0.0
        mode_meta_m: dict[str, Any] = {}
        ts_opt_meta_m: dict[str, Any] = {}
        seen_ids: set[int] = set()
        for sh in args.merge_shards:
            d = json.loads(sh.read_text(encoding="utf-8"))
            if not mode_meta_m:
                mode_meta_m = d.get("mode_meta", {})
            if not ts_opt_meta_m:
                ts_opt_meta_m = d.get("ts_opt_meta", {})
            total_ef += int(d.get("total_ef_calls", 0))
            total_wall += float(d.get("total_wall_seconds", 0.0))
            for t in d.get("trajectories", []):
                tid = int(t["traj_id"])
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                trajs_all.append(t)
                counts_all[t["class"]] = counts_all.get(t["class"], 0) + 1
        trajs_all.sort(key=lambda x: int(x["traj_id"]))
        n_prod = counts_all["r2_4+2"] + counts_all["r2_6+4"]
        gaps_42 = [
            t["dt_gap_fs"]
            for t in trajs_all
            if t["class"] == "r2_4+2" and t["dt_gap_fs"] is not None
        ]
        gaps_64 = [
            t["dt_gap_fs"]
            for t in trajs_all
            if t["class"] == "r2_6+4" and t["dt_gap_fs"] is not None
        ]
        merged = {
            "schema": "gqc-rxn.case-b-spnf-qct.v1",
            "engine": args.engine,
            "n_traj": len(trajs_all),
            "seed_offset": 0,
            "mode_meta": mode_meta_m,
            "ts_opt_meta": ts_opt_meta_m,
            "counts": counts_all,
            "ratio_42_to_64": round(counts_all["r2_4+2"] / max(counts_all["r2_6+4"], 1), 3)
            if n_prod
            else None,
            "pct_42": round(100.0 * counts_all["r2_4+2"] / n_prod, 1) if n_prod else None,
            "pct_64": round(100.0 * counts_all["r2_6+4"] / n_prod, 1) if n_prod else None,
            "mean_dt_gap_42_fs": round(float(np.mean(gaps_42)), 2) if gaps_42 else None,
            "mean_dt_gap_64_fs": round(float(np.mean(gaps_64)), 2) if gaps_64 else None,
            "total_ef_calls": total_ef,
            "total_wall_seconds": round(total_wall, 2),
            "trajectories": trajs_all,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps({k: v for k, v in merged.items() if k != "trajectories"}, indent=2),
            flush=True,
        )
        return 0

    syms, pos_ang = read_first_xyz_frame(args.ts_xyz)
    pos_bohr = pos_ang * ANGSTROM_TO_BOHR
    eval_fn = _build_force_engine(
        engine=args.engine,
        basis_bse=args.basis_bse,
        candidate_path=args.candidate,
        mace_model=args.mace_model,
        amesp_bin_dir=args.amesp_bin_dir,
    )

    ts_opt_meta: dict[str, Any] = {}
    if args.hessian_cache is not None and args.hessian_cache.exists():
        h_data = json.loads(args.hessian_cache.read_text(encoding="utf-8"))
        pos_bohr = np.asarray(h_data["ts_pos_bohr"], dtype=np.float64)
        hess_au = np.asarray(h_data["hessian_au"], dtype=np.float64)
        ts_opt_meta = h_data.get("ts_opt_meta", {})
        print(f"[spnf_qct] Loaded cached TS Hessian from {args.hessian_cache}", flush=True)
    elif args.optimize_ts:
        t0 = time.perf_counter()
        init_h = None
        if args.init_hessian is not None and args.init_hessian.exists():
            init_h = np.asarray(
                json.loads(args.init_hessian.read_text(encoding="utf-8"))["hessian_au"],
                dtype=np.float64,
            )
            print(
                f"[spnf_qct] Loaded initial P-RFO Hessian guess from {args.init_hessian}",
                flush=True,
            )
        print("[spnf_qct] Optimizing exact ambimodal TS via P-RFO + exact Hessian...", flush=True)
        pos_bohr, hess_au, ts_opt_meta = optimize_ts_prfo(syms, pos_bohr, eval_fn, init_hess=init_h)
        print(
            f"[spnf_qct] TS opt + Hessian done in {time.perf_counter() - t0:.1f}s: {ts_opt_meta}",
            flush=True,
        )
        if args.hessian_cache is not None:
            args.hessian_cache.parent.mkdir(parents=True, exist_ok=True)
            args.hessian_cache.write_text(
                json.dumps(
                    {
                        "ts_pos_bohr": pos_bohr.tolist(),
                        "hessian_au": hess_au.tolist(),
                        "ts_opt_meta": ts_opt_meta,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
    else:
        t0 = time.perf_counter()
        print(f"[spnf_qct] Computing exact central-FD Hessian ({3 * len(syms)} DOF)...", flush=True)
        hess_au = compute_central_hessian(syms, pos_bohr, eval_fn)
        print(f"[spnf_qct] Hessian done in {time.perf_counter() - t0:.1f}s", flush=True)
        if args.hessian_cache is not None:
            args.hessian_cache.parent.mkdir(parents=True, exist_ok=True)
            args.hessian_cache.write_text(
                json.dumps({"ts_pos_bohr": pos_bohr.tolist(), "hessian_au": hess_au.tolist()})
                + "\n",
                encoding="utf-8",
            )

    if args.hessian_only:
        return 0

    trajs: list[dict[str, Any]] = []
    counts = {"r2_4+2": 0, "r2_6+4": 0, "recross_r2r": 0, "recross_p2p": 0, "other": 0}
    total_ef_calls = 0
    t_start = time.perf_counter()
    mode_meta: dict[str, Any] = {}
    done_ids: set[int] = set()
    if args.out.exists():
        try:
            prev = json.loads(args.out.read_text(encoding="utf-8"))
            for t in prev.get("trajectories", []):
                tid0 = int(t["traj_id"])
                if tid0 not in done_ids:
                    done_ids.add(tid0)
                    trajs.append(t)
                    counts[t["class"]] = counts.get(t["class"], 0) + 1
                    total_ef_calls += int(t["fwd"]["steps"]) + int(t["bwd"]["steps"]) + 2
            mode_meta = prev.get("mode_meta", {})
            print(
                f"[spnf_qct/{args.engine}] Resumed {len(trajs)} trajectories from {args.out}",
                flush=True,
            )
        except Exception:
            pass

    def _build_summary() -> dict[str, Any]:
        n_prod = counts["r2_4+2"] + counts["r2_6+4"]
        gaps_42 = [
            t["dt_gap_fs"] for t in trajs if t["class"] == "r2_4+2" and t["dt_gap_fs"] is not None
        ]
        gaps_64 = [
            t["dt_gap_fs"] for t in trajs if t["class"] == "r2_6+4" and t["dt_gap_fs"] is not None
        ]
        return {
            "schema": "gqc-rxn.case-b-spnf-qct.v1",
            "engine": args.engine,
            "n_traj": len(trajs),
            "seed_offset": args.seed_offset,
            "mode_meta": mode_meta,
            "ts_opt_meta": ts_opt_meta,
            "counts": dict(counts),
            "ratio_42_to_64": round(counts["r2_4+2"] / max(counts["r2_6+4"], 1), 3)
            if n_prod
            else None,
            "pct_42": round(100.0 * counts["r2_4+2"] / n_prod, 1) if n_prod else None,
            "pct_64": round(100.0 * counts["r2_6+4"] / n_prod, 1) if n_prod else None,
            "mean_dt_gap_42_fs": round(float(np.mean(gaps_42)), 2) if gaps_42 else None,
            "mean_dt_gap_64_fs": round(float(np.mean(gaps_64)), 2) if gaps_64 else None,
            "total_ef_calls": total_ef_calls,
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
            "trajectories": trajs,
        }

    for k in range(args.n_traj):
        tid = args.seed_offset + k
        if tid in done_ids:
            continue
        rng = np.random.default_rng(20261206 + tid)
        pos0, vel0, mode_meta = normal_modes_and_sample_qct(syms, pos_bohr, hess_au, rng)
        t_t0 = time.perf_counter()
        fwd = propagate_wing(syms, pos0, vel0, eval_fn, dt_fs=args.dt_fs, max_steps=args.max_steps)
        bwd = propagate_wing(syms, pos0, -vel0, eval_fn, dt_fs=args.dt_fs, max_steps=args.max_steps)
        total_ef_calls += fwd["steps"] + bwd["steps"] + 2
        outs = {fwd["outcome"], bwd["outcome"]}
        if outs == {"reactant", "4+2"}:
            cls = "r2_4+2"
            prod_wing = fwd if fwd["outcome"] == "4+2" else bwd
            dt_gap = (
                round(float(prod_wing["t_42_fs"] - prod_wing["t_45_fs"]), 2)
                if prod_wing["t_42_fs"] is not None and prod_wing["t_45_fs"] is not None
                else None
            )
        elif outs == {"reactant", "6+4"}:
            cls = "r2_6+4"
            prod_wing = fwd if fwd["outcome"] == "6+4" else bwd
            dt_gap = (
                round(float(prod_wing["t_64_fs"] - prod_wing["t_45_fs"]), 2)
                if prod_wing["t_64_fs"] is not None and prod_wing["t_45_fs"] is not None
                else None
            )
        elif fwd["outcome"] == "reactant" and bwd["outcome"] == "reactant":
            cls = "recross_r2r"
            dt_gap = None
        elif fwd["outcome"] in ("4+2", "6+4") and bwd["outcome"] in ("4+2", "6+4"):
            cls = "recross_p2p"
            dt_gap = None
        else:
            cls = "other"
            dt_gap = None
        counts[cls] += 1
        trajs.append(
            {
                "traj_id": tid,
                "class": cls,
                "dt_gap_fs": dt_gap,
                "fwd": fwd,
                "bwd": bwd,
                "wall_seconds": round(time.perf_counter() - t_t0, 2),
            }
        )
        print(
            f"[spnf_qct/{args.engine}] traj {k + 1}/{args.n_traj} (id={tid}): "
            f"{fwd['outcome']}<->{bwd['outcome']} => {cls} "
            f"(dt_gap={dt_gap} fs, {trajs[-1]['wall_seconds']}s)",
            flush=True,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = args.out.with_suffix(".tmp")
        tmp_out.write_text(json.dumps(_build_summary(), indent=2) + "\n", encoding="utf-8")
        tmp_out.replace(args.out)

    summary = _build_summary()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({k: v for k, v in summary.items() if k != "trajectories"}, indent=2), flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
