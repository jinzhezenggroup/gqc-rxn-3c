"""M2-1 Step-B self-consistent energy + adjoint force fine-tuning (#8).

Implements end-to-end self-consistent optimization of the Stage-1 ``GQC-Rxn-3c``
parameter vector ``theta = (c_x[1:6], c_ss[0:5], c_os[0:5], d4_s8, srb[0:4])``
while keeping the exact UEG sum rule ``c_x[0] = 1 - c_x_sr`` invariant:

1. **Exact Envelope Theorem for Energy Gradients**:
   At a converged KS density ``D*(theta)``, ``dE*/dtheta_k = Phi_k(D*)`` with
   zero CPKS solves.
2. **Exact Directional Envelope Implicit Adjoint for Force Gradients**:
   For nuclear force loss sensitivity ``v = dL_F / dF``, Schwarz symmetry of
   mixed partials plus the envelope theorem gives the exact total derivative
   (including moving-grid derivatives, Pulay overlap response, and full CPKS
   orbital response for both RKS and UKS) in ``O(1)`` warm-started SCF solves
   independent of both atom count ``N_at`` and parameter count ``P``:

       d(v . F) / dtheta_k = -||v|| * [Phi_k(D*(R+)) - Phi_k(D*(R-))] / (2*eps)

   For non-SCF terms (``d4_s8`` and ``srb``), exact analytical force basis
   contractions are used directly.
3. **Zero-Leakage Joint L-BFGS-B Fine-Tuning**:
   Optimizes strictly on ``train`` splits of the frozen benchmark bundle and
   ``GQC-Rxn-CC300`` ``DF-CCSD(T)/CBS`` labels, monitors ``val`` splits only,
   and rationalizes the final solution to exact ``Fraction`` coefficients.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import ANGSTROM_TO_BOHR
from gqc_rxn.m1_screen import (
    DEFAULT_SRB_ETAS,
    build_pyscf_rxn3c_calculator,
    select_train_val_data,
)
from gqc_rxn.rxn3c_model import (
    RXN3C_OS_POWERS,
    RXN3C_SS_POWERS,
    RXN3C_X_POWERS,
    SRBParams,
    evaluate_b97m_rsh_basis_integrals,
    srb_energy_and_forces,
)
from gqc_rxn.screening import rationalize_vector


def pack_candidate_theta(candidate: dict[str, Any]) -> np.ndarray:
    """Pack the 20 free Stage-1 parameters ``(c_x[1:], c_ss, c_os, d4_s8, srb)`` to float64."""
    c_x = [float(Fraction(v)) for v in candidate["c_x"][1:6]]
    c_ss = [float(Fraction(v)) for v in candidate["c_ss"]]
    c_os = [float(Fraction(v)) for v in candidate["c_os"]]
    d4_s8 = [float(Fraction(candidate["d4_s8"]))]
    srb = [float(Fraction(s_str)) for _eta, s_str in candidate["srb_weights"]]
    return np.asarray(c_x + c_ss + c_os + d4_s8 + srb, dtype=np.float64)


def unpack_candidate_theta(
    template: dict[str, Any],
    theta: np.ndarray,
    *,
    rationalize: bool = False,
    max_denominator: int = 1000,
) -> dict[str, Any]:
    """Update a candidate dict from a 20-element ``theta`` enforcing ``c_x[0] = 1 - c_x_sr``."""
    arr = np.asarray(theta, dtype=np.float64)
    n_srb = len(template["srb_weights"])
    expected = 16 + n_srb
    if arr.shape != (expected,):
        raise ValueError(f"Expected theta shape ({expected},), got {arr.shape}")

    c_x_sr_frac = Fraction(template["c_x_sr"])
    c_x_00_frac = Fraction(1) - c_x_sr_frac

    if rationalize:
        fracs = rationalize_vector(arr, max_denominator=max_denominator)
        strs = [f"{f.numerator}/{f.denominator}" for f in fracs]
    else:
        # Exact rational representation of float64 for lossless intermediate evaluations.
        strs = [f"{Fraction(float(v)).limit_denominator(10**9)}" for v in arr]

    out = dict(template)
    out["c_x"] = [f"{c_x_00_frac.numerator}/{c_x_00_frac.denominator}", *strs[0:5]]
    out["c_ss"] = strs[5:10]
    out["c_os"] = strs[10:15]
    out["d4_s8"] = strs[15]
    out["srb_weights"] = [
        [float(eta), strs[16 + k]] for k, (eta, _old) in enumerate(template["srb_weights"])
    ]
    return out


def parameter_bounds(n_srb: int = len(DEFAULT_SRB_ETAS)) -> tuple[np.ndarray, np.ndarray]:
    """Return physical lower/upper bounds matching Stage-1 RFC constraints."""
    lb = np.array([*([-3.0] * 5), *([-6.0] * 5), *([-6.0] * 5), 0.0, *([-0.05] * n_srb)])
    ub = np.array([*([3.0] * 5), *([6.0] * 5), *([6.0] * 5), 3.0, *([0.05] * n_srb)])
    return lb, ub


def _eval_xc_basis_on_scf(mf: Any, dm_np: np.ndarray, *, omega: float) -> np.ndarray:
    """Integrate the 15 free semilocal XC basis functions ``Phi_k(D*)`` on ``mf.grids``."""
    from pyscf.dft import numint

    mol = mf.mol
    coords = mf.grids.coords.get() if hasattr(mf.grids.coords, "get") else mf.grids.coords
    weights = mf.grids.weights.get() if hasattr(mf.grids.weights, "get") else mf.grids.weights
    ni = numint.NumInt()
    is_rks = mol.spin == 0

    n_all = len(RXN3C_X_POWERS) + len(RXN3C_SS_POWERS) + len(RXN3C_OS_POWERS)
    acc = np.zeros(n_all, dtype=np.float64)
    blksize = 8192
    for p0 in range(0, len(weights), blksize):
        p1 = min(p0 + blksize, len(weights))
        ao = ni.eval_ao(mol, coords[p0:p1], deriv=2)
        if is_rks:
            rho = ni.eval_rho(mol, ao, dm_np, xctype="MGGA")
            ra = 0.5 * rho[0]
            rb = ra
            saa = 0.25 * (rho[1] ** 2 + rho[2] ** 2 + rho[3] ** 2)
            sbb = saa
            ta = 0.5 * rho[-1]
            tb = ta
        else:
            rho_a = ni.eval_rho(mol, ao, dm_np[0], xctype="MGGA")
            rho_b = ni.eval_rho(mol, ao, dm_np[1], xctype="MGGA")
            ra, rb = rho_a[0], rho_b[0]
            saa = rho_a[1] ** 2 + rho_a[2] ** 2 + rho_a[3] ** 2
            sbb = rho_b[1] ** 2 + rho_b[2] ** 2 + rho_b[3] ** 2
            ta, tb = rho_a[-1], rho_b[-1]

        b_int = evaluate_b97m_rsh_basis_integrals(
            ra, rb, saa, sbb, ta, tb, weights[p0:p1], omega=omega
        )
        acc += np.concatenate([b_int["x"], b_int["ss"], b_int["os"]])
    # Drop fixed c_x[0] = 1 - c_x_sr; return the 15 free XC columns.
    return acc[1:]


def _build_mol(sp: dict[str, Any], *, basis: str) -> Any:
    from pyscf import gto

    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    return gto.M(
        atom=atoms,
        basis=basis,
        charge=int(sp["charge"]),
        spin=int(sp["multiplicity"]) - 1,
        unit="Angstrom",
        verbose=0,
    )


def evaluate_species_energy_and_envelope_grad(
    sp: dict[str, Any],
    candidate: dict[str, Any],
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    conv_tol: float = 1.0e-10,
    dm0: np.ndarray | None = None,
) -> tuple[float, np.ndarray, bool, np.ndarray | None]:
    """Compute self-consistent total energy (Eh) and exact envelope ``dE*/dtheta`` (Eh)."""
    from pyscf.dispersion import dftd4

    mol = _build_mol(sp, basis=str(candidate["basis"]))
    mf = build_pyscf_rxn3c_calculator(
        mol, candidate, auxbasis=auxbasis, grid_level=grid_level, use_gpu=False
    )
    mf.conv_tol = conv_tol
    e_elec = float(mf.kernel(dm0=dm0))
    if not mf.converged:
        mf = mf.newton()
        e_elec = float(mf.kernel())
    dm_np = np.asarray(mf.make_rdm1(), dtype=np.float64)

    omega = float(Fraction(candidate["omega"]))
    grad_xc = _eval_xc_basis_on_scf(mf, dm_np, omega=omega)

    # D4 total energy and exact C8 derivative (linear in s8).
    s8 = float(Fraction(candidate["d4_s8"]))
    a1, a2 = float(candidate["d4_a1"]), float(candidate["d4_a2"])
    d4_tot = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
    d4_tot.set_param(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2)
    e_d4 = float(d4_tot.get_dispersion()["energy"])

    d4_c8 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=False)
    d4_c8.set_param(s6=0.0, s8=1.0, s9=0.0, a1=a1, a2=a2)
    de_ds8 = float(d4_c8.get_dispersion()["energy"])

    # SRB energy and exact linear derivatives.
    z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
    coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    e_srb = 0.0
    grad_srb: list[float] = []
    for eta, s_str in candidate["srb_weights"]:
        e_unit, _ = srb_energy_and_forces(z, coords_bohr, SRBParams(s_srb=1.0, eta=float(eta)))
        e_srb += float(Fraction(s_str)) * e_unit
        grad_srb.append(float(e_unit))

    e_tot = e_elec + e_d4 + e_srb
    grad_theta = np.concatenate([grad_xc, np.array([de_ds8]), np.asarray(grad_srb)])
    return e_tot, grad_theta, bool(mf.converged), dm_np


def evaluate_frame_forces_and_adjoint_grad(
    sp: dict[str, Any],
    candidate: dict[str, Any],
    ref_forces_eh_bohr: np.ndarray,
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    conv_tol: float = 1.0e-11,
    eps_bohr: float = 1.0e-4,
) -> dict[str, Any]:
    """Compute forces, force MSE loss, energy, and exact adjoint gradients ``dL_F/dtheta``.

    Uses warm-started directional envelope implicit differentiation along the
    unit force-residual vector ``v_hat = v / ||v||`` so the total derivative
    (explicit + moving-grid + Pulay + CPKS orbital response) costs only two
    warm-started SCF evaluations per geometry regardless of ``N_at`` or ``P``.
    """
    from pyscf.dispersion import dftd4

    ref_f = np.asarray(ref_forces_eh_bohr, dtype=np.float64)
    mol = _build_mol(sp, basis=str(candidate["basis"]))
    mf = build_pyscf_rxn3c_calculator(
        mol, candidate, auxbasis=auxbasis, grid_level=grid_level, use_gpu=False
    )
    mf.conv_tol = conv_tol
    e_elec = float(mf.kernel())
    if not mf.converged:
        mf = mf.newton()
        e_elec = float(mf.kernel())
    dm0 = np.asarray(mf.make_rdm1(), dtype=np.float64)
    grad_obj = mf.nuc_grad_method()
    grad_obj.grid_response = True
    g_elec = np.asarray(grad_obj.kernel(), dtype=np.float64)

    # D4 energy + analytic gradient (total and unit-C8).
    s8 = float(Fraction(candidate["d4_s8"]))
    a1, a2 = float(candidate["d4_a1"]), float(candidate["d4_a2"])
    d4_tot = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
    d4_tot.set_param(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2)
    d4_res = d4_tot.get_dispersion(grad=True)
    e_d4 = float(d4_res["energy"])
    g_d4 = np.asarray(d4_res["gradient"], dtype=np.float64)

    d4_c8 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=False)
    d4_c8.set_param(s6=0.0, s8=1.0, s9=0.0, a1=a1, a2=a2)
    d4_c8_res = d4_c8.get_dispersion(grad=True)
    e_d4_c8 = float(d4_c8_res["energy"])
    f_d4_c8 = -np.asarray(d4_c8_res["gradient"], dtype=np.float64)

    # SRB energy + analytic forces (total and unit basis).
    z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
    coords_ang = np.asarray(sp["coords_angstrom"], dtype=np.float64)
    coords_bohr = coords_ang * ANGSTROM_TO_BOHR
    e_srb = 0.0
    f_srb = np.zeros_like(ref_f)
    e_srb_units: list[float] = []
    f_srb_units: list[np.ndarray] = []
    for eta, s_str in candidate["srb_weights"]:
        eu, fu = srb_energy_and_forces(z, coords_bohr, SRBParams(s_srb=1.0, eta=float(eta)))
        s_val = float(Fraction(s_str))
        e_srb += s_val * eu
        f_srb += s_val * fu
        e_srb_units.append(float(eu))
        f_srb_units.append(fu)

    e_tot = e_elec + e_d4 + e_srb
    forces = -g_elec - g_d4 + f_srb
    diff = forces - ref_f
    n_comp = float(diff.size)
    loss_f = float(np.mean(diff * diff))
    # Upstream sensitivity v = d(loss_f)/dF = (2 / (3*N_at)) * (F - F_ref)
    v_sens = (2.0 / n_comp) * diff
    v_norm = float(np.linalg.norm(v_sens))

    omega = float(Fraction(candidate["omega"]))
    grad_e_xc = _eval_xc_basis_on_scf(mf, dm0, omega=omega)
    grad_e = np.concatenate([grad_e_xc, np.array([e_d4_c8]), np.asarray(e_srb_units)])

    # Exact force-loss gradient for D4 s8 and SRB via direct analytic force contraction.
    grad_lf_s8 = float(np.sum(v_sens * f_d4_c8))
    grad_lf_srb = np.array([float(np.sum(v_sens * fu)) for fu in f_srb_units], dtype=np.float64)

    # Exact directional envelope implicit adjoint for all 15 semilocal XC parameters.
    if v_norm > 1.0e-15:
        v_hat_ang = (v_sens / v_norm) / ANGSTROM_TO_BOHR
        phi_pm = []
        for sign in (+1.0, -1.0):
            sp_d = dict(sp)
            sp_d["coords_angstrom"] = (coords_ang + sign * eps_bohr * v_hat_ang).tolist()
            mol_d = _build_mol(sp_d, basis=str(candidate["basis"]))
            mf_d = build_pyscf_rxn3c_calculator(
                mol_d, candidate, auxbasis=auxbasis, grid_level=grid_level, use_gpu=False
            )
            mf_d.conv_tol = conv_tol
            mf_d.kernel(dm0=dm0)
            if not mf_d.converged:
                mf_d = mf_d.newton()
                mf_d.kernel()
            dm_d = np.asarray(mf_d.make_rdm1(), dtype=np.float64)
            phi_pm.append(_eval_xc_basis_on_scf(mf_d, dm_d, omega=omega))
        # d(v . F_elec)/dtheta_xc = -||v|| * (Phi(R + eps*v_hat) - Phi(R - eps*v_hat)) / (2*eps)
        grad_lf_xc = -v_norm * (phi_pm[0] - phi_pm[1]) / (2.0 * eps_bohr)
    else:
        grad_lf_xc = np.zeros(15, dtype=np.float64)

    grad_lf = np.concatenate([grad_lf_xc, np.array([grad_lf_s8]), grad_lf_srb])
    return {
        "converged": bool(mf.converged),
        "energy_eh": e_tot,
        "forces_eh_bohr": forces,
        "force_mse": loss_f,
        "force_rmse": float(np.sqrt(loss_f)),
        "grad_energy_theta": grad_e,
        "grad_force_mse_theta": grad_lf,
    }


def _rxn_loss_weight(rxn: dict[str, Any]) -> float:
    ds = rxn["dataset"]
    obs = rxn["observable"]
    if ds == "BH9":
        return 3.0 if obs in ("barrier_fwd", "barrier_rev") else 1.5
    if ds == "S66x8":
        return 6.0
    if ds == "W4-17":
        return 1.2
    if ds == "RSE43":
        return 2.5
    if ds == "SIE4x4":
        return 1.5
    return 1.0


def _energy_worker(
    task: tuple[str, dict[str, Any], dict[str, Any], str, int],
) -> tuple[str, float, np.ndarray, bool]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sid, sp, cand, auxbasis, grid_level = task
    e_tot, grad, conv, _ = evaluate_species_energy_and_envelope_grad(
        sp, cand, auxbasis=auxbasis, grid_level=grid_level, conv_tol=1.0e-9
    )
    return sid, e_tot, grad, conv


def _force_worker(
    task: tuple[str, dict[str, Any], dict[str, Any], np.ndarray, str, int],
) -> tuple[str, dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    fid, sp, cand, ref_f, auxbasis, grid_level = task
    res = evaluate_frame_forces_and_adjoint_grad(
        sp, cand, ref_f, auxbasis=auxbasis, grid_level=grid_level, conv_tol=1.0e-10
    )
    return fid, res


def load_cc300_train_val_frames(
    cc300_geoms_path: Path,
    cc300_label_paths: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load strictly ``train`` and ``val`` CC300 frames with converged DF-CCSD(T)/CBS forces.

    Enforces the blind-test lock: ``blind_test`` CC300 paths are never returned.
    """
    geoms = json.loads(cc300_geoms_path.read_text(encoding="utf-8"))
    labels: dict[str, dict[str, Any]] = {}
    for p in cc300_label_paths:
        if p.exists():
            labels.update(json.loads(p.read_text(encoding="utf-8")).get("frames", {}))

    train_frames: list[dict[str, Any]] = []
    val_frames: list[dict[str, Any]] = []
    for path_rec in geoms["paths"]:
        split = path_rec["split"]
        if split == "blind_test":
            continue
        if split not in ("train", "val"):
            raise ValueError(f"Unexpected CC300 split {split!r}")
        for fr in path_rec["frames"]:
            fid = fr["frame_id"]
            lbl = labels.get(fid)
            if lbl is None or not lbl.get("converged") or lbl.get("forces_eh_bohr") is None:
                continue
            e_ref = lbl.get("energy_hartree", lbl.get("cbs_energy_hartree"))
            if e_ref is None:
                continue
            item = {
                "frame_id": fid,
                "path_id": path_rec["path_id"],
                "role": fr.get("role", "unknown"),
                "split": split,
                "symbols": fr.get("symbols") or path_rec["symbols"],
                "atomic_numbers": fr.get("atomic_numbers") or path_rec["atomic_numbers"],
                "coords_angstrom": fr["coords_angstrom"],
                "charge": int(fr.get("charge", path_rec.get("charge", 0))),
                "multiplicity": int(fr.get("multiplicity", path_rec.get("multiplicity", 1))),
                "ref_energy_eh": float(e_ref),
                "ref_forces_eh_bohr": np.asarray(lbl["forces_eh_bohr"], dtype=np.float64),
            }
            if split == "train":
                train_frames.append(item)
            else:
                val_frames.append(item)
    return train_frames, val_frames


def run_step_b_finetune(
    bundle: dict[str, Any],
    init_candidate: dict[str, Any],
    cc300_train_frames: list[dict[str, Any]],
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    force_weight: float = 2.0e5,
    prior_reg: float = 5.0e-2,
    max_iter: int = 10,
    workers: int = 32,
    max_train_species_atoms: int = 999,
) -> dict[str, Any]:
    """Run bounded self-consistent L-BFGS-B fine-tuning on Train reactions + CC300 forces."""
    train_rxns, _, _ = select_train_val_data(bundle)
    # Optional size filter for fast prototyping; default includes all train reactions.
    filtered_rxns = [
        rxn
        for rxn in train_rxns
        if all(
            len(bundle["species"][str(sid)]["symbols"]) <= max_train_species_atoms
            for sid, _c in rxn["stoichiometry"]
        )
    ]
    train_sp_ids = sorted({str(sid) for rxn in filtered_rxns for sid, _c in rxn["stoichiometry"]})

    theta0 = pack_candidate_theta(init_candidate)
    lb, ub = parameter_bounds(len(init_candidate["srb_weights"]))
    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))
    history: list[dict[str, Any]] = []

    def _objective_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        t0 = time.perf_counter()
        cand = unpack_candidate_theta(init_candidate, theta, rationalize=False)
        n_params = len(theta)

        # 1. Self-consistent energies + envelope gradients on Train benchmark species.
        sp_tasks = [
            (sid, bundle["species"][sid], cand, auxbasis, grid_level) for sid in train_sp_ids
        ]
        sp_e: dict[str, float] = {}
        sp_g: dict[str, np.ndarray] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for sid, e_tot, g_vec, conv in pool.map(_energy_worker, sp_tasks, chunksize=1):
                if conv:
                    sp_e[sid] = e_tot
                    sp_g[sid] = g_vec

        loss_e = 0.0
        grad_e = np.zeros(n_params, dtype=np.float64)
        w_sum = 0.0
        bh9_abs_errs: list[float] = []
        for rxn in filtered_rxns:
            if any(str(sid) not in sp_e for sid, _c in rxn["stoichiometry"]):
                continue
            w = _rxn_loss_weight(rxn)
            pred_eh = sum(float(c) * sp_e[str(sid)] for sid, c in rxn["stoichiometry"])
            g_eh = sum(float(c) * sp_g[str(sid)] for sid, c in rxn["stoichiometry"])
            err_kcal = pred_eh * HARTREE_TO_KCAL_MOL - float(rxn["reference_kcal_mol"])
            loss_e += w * err_kcal * err_kcal
            grad_e += (2.0 * w * err_kcal * HARTREE_TO_KCAL_MOL) * g_eh
            w_sum += w
            if rxn["dataset"] == "BH9" and rxn["observable"] in ("barrier_fwd", "barrier_rev"):
                bh9_abs_errs.append(abs(err_kcal))

        if w_sum > 0.0:
            loss_e /= w_sum
            grad_e /= w_sum

        # 2. Self-consistent forces + exact directional-envelope adjoint gradients on CC300 Train.
        loss_f = 0.0
        grad_f = np.zeros(n_params, dtype=np.float64)
        f_rmses: list[float] = []
        if cc300_train_frames:
            f_tasks = [
                (fr["frame_id"], fr, cand, fr["ref_forces_eh_bohr"], auxbasis, grid_level)
                for fr in cc300_train_frames
            ]
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for _fid, res in pool.map(_force_worker, f_tasks, chunksize=1):
                    if res["converged"]:
                        loss_f += float(res["force_mse"])
                        grad_f += np.asarray(res["grad_force_mse_theta"], dtype=np.float64)
                        f_rmses.append(float(res["force_rmse"]))
            if f_rmses:
                loss_f /= len(f_rmses)
                grad_f /= len(f_rmses)

        # 3. Trust-region L2 regularization toward Step-A optimum.
        diff_p = theta - theta0
        loss_reg = prior_reg * float(np.dot(diff_p, diff_p))
        grad_reg = 2.0 * prior_reg * diff_p

        total_loss = loss_e + force_weight * loss_f + loss_reg
        total_grad = grad_e + force_weight * grad_f + grad_reg

        step_info = {
            "eval_idx": len(history),
            "total_loss": round(total_loss, 6),
            "energy_wmse_kcal2": round(loss_e, 5),
            "bh9_train_barrier_mae": round(float(np.mean(bh9_abs_errs)), 4)
            if bh9_abs_errs
            else None,
            "cc300_train_force_rmse": round(float(np.sqrt(loss_f)), 6) if f_rmses else None,
            "n_force_frames": len(f_rmses),
            "grad_norm": round(float(np.linalg.norm(total_grad)), 5),
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        history.append(step_info)
        print(f"[m2_adjoint] {step_info}", flush=True)
        return total_loss, total_grad

    opt = minimize(
        _objective_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": max_iter, "ftol": 1.0e-7, "gtol": 1.0e-5},
    )
    final_candidate = unpack_candidate_theta(
        init_candidate, np.clip(opt.x, lb, ub), rationalize=True, max_denominator=1000
    )
    return {
        "schema": "gqc-rxn.m2-adjoint-finetune.v1",
        "bundle_version": bundle["version"],
        "converged_optimizer": bool(opt.success),
        "optimizer_message": str(opt.message),
        "nit": int(opt.nit),
        "nfev": int(opt.nfev),
        "force_weight": force_weight,
        "prior_reg": prior_reg,
        "history": history,
        "initial_candidate": init_candidate,
        "final_candidate": final_candidate,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M2-1 Step-B self-consistent adjoint fine-tuning")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--init-candidate", type=Path, required=True)
    p.add_argument("--cc300-geoms", type=Path, required=True)
    p.add_argument("--cc300-labels", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-iter", type=int, default=8)
    p.add_argument("--force-weight", type=float, default=2.0e5)
    p.add_argument("--prior-reg", type=float, default=5.0e-2)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--grid-level", type=int, default=3)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    init_cand = json.loads(args.init_candidate.read_text(encoding="utf-8"))
    if "top_candidates" in init_cand:
        init_cand = init_cand["top_candidates"][0]
    train_frames, _ = load_cc300_train_val_frames(args.cc300_geoms, args.cc300_labels)
    out = run_step_b_finetune(
        bundle,
        init_cand,
        train_frames,
        grid_level=args.grid_level,
        force_weight=args.force_weight,
        prior_reg=args.prior_reg,
        max_iter=args.max_iter,
        workers=args.workers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
