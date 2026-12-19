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
import contextlib
import json
import os
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import ANGSTROM_TO_BOHR
from gqc_rxn.m1_screen import (
    DEFAULT_SRB_ETAS,
    _assemble_rxn_arrays,
    _run_scf_with_safe_fallback,
    _summarize_rxn_errors,
    build_pyscf_rxn3c_calculator,
    select_train_val_data,
)
from gqc_rxn.rxn3c_model import (
    RXN3C_OS_POWERS,
    RXN3C_SS_POWERS,
    RXN3C_X_POWERS,
    SRBParams,
    evaluate_b97m_rsh_basis_integrals,
    resolve_pyscf_basis,
    resolve_pyscf_ecp,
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


SRB_COORD_SCALE = 1.0e-3


def unpack_candidate_theta(
    template: dict[str, Any],
    theta: np.ndarray,
    *,
    rationalize: bool = False,
    max_denominator: int = 1000,
    fix_cos00_ueg: bool = False,
) -> dict[str, Any]:
    """Update a candidate dict from a 20-element ``theta`` enforcing ``c_x[0] = 1 - c_x_sr``.

    When ``rationalize=True``, SRB weights (which have physical magnitude ``O(1e-3)``)
    are scaled by ``1 / SRB_COORD_SCALE = 1000`` before applying ``limit_denominator``
    and divided back by ``1000`` as exact ``Fraction`` values, matching Step-A so
    rationalization never quantizes small BSSE corrections to zero.
    """
    arr = np.asarray(theta, dtype=np.float64)
    n_srb = len(template["srb_weights"])
    expected = 16 + n_srb
    if arr.shape != (expected,):
        raise ValueError(f"Expected theta shape ({expected},), got {arr.shape}")

    c_x_sr_frac = Fraction(template["c_x_sr"])
    c_x_00_frac = Fraction(1) - c_x_sr_frac

    if rationalize:
        xc_d4_fracs = rationalize_vector(arr[:16], max_denominator=max_denominator)
        srb_scaled_fracs = rationalize_vector(
            arr[16:] / SRB_COORD_SCALE, max_denominator=max_denominator
        )
        srb_fracs = [f / 1000 for f in srb_scaled_fracs]
        strs = [f"{f.numerator}/{f.denominator}" for f in (*xc_d4_fracs, *srb_fracs)]
    else:
        # Exact rational representation of float64 for lossless intermediate evaluations.
        strs = [f"{Fraction(float(v)).limit_denominator(10**9)}" for v in arr]

    out = dict(template)
    out["c_x"] = [f"{c_x_00_frac.numerator}/{c_x_00_frac.denominator}", *strs[0:5]]
    out["c_ss"] = strs[5:10]
    out["c_os"] = ["1/1", *strs[11:15]] if fix_cos00_ueg else strs[10:15]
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
    ecp = resolve_pyscf_ecp(basis, sp["symbols"])
    return gto.M(
        atom=atoms,
        basis=resolve_pyscf_basis(basis, sp["symbols"]),
        ecp=ecp or {},
        charge=int(sp["charge"]),
        spin=int(sp["multiplicity"]) - 1,
        unit="Angstrom",
        verbose=0,
    )


def _to_numpy(arr: Any) -> np.ndarray:
    """Detach CuPy or NumPy arrays cleanly to host float64 NumPy."""
    return np.asarray(arr.get() if hasattr(arr, "get") else arr, dtype=np.float64)


def evaluate_species_energy_and_envelope_grad(
    sp: dict[str, Any],
    candidate: dict[str, Any],
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    conv_tol: float = 1.0e-10,
    dm0: np.ndarray | None = None,
    use_gpu: bool = False,
) -> tuple[float, np.ndarray, bool, np.ndarray | None]:
    """Compute self-consistent total energy (Eh) and exact envelope ``dE*/dtheta`` (Eh)."""
    from pyscf.dispersion import dftd4

    mol = _build_mol(sp, basis=str(candidate["basis"]))
    mf = build_pyscf_rxn3c_calculator(
        mol, candidate, auxbasis=auxbasis, grid_level=grid_level, use_gpu=use_gpu
    )
    mf.conv_tol = conv_tol
    e_elec = _run_scf_with_safe_fallback(mf, dm0=dm0)
    dm_np = _to_numpy(mf.make_rdm1())

    omega = float(Fraction(candidate["omega"]))
    grad_xc = _eval_xc_basis_on_scf(mf, dm_np, omega=omega)

    # D4 total energy and exact C8 derivative (linear in s8); single atoms have zero dispersion.
    z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
    if len(z) >= 2:
        s8 = float(Fraction(candidate["d4_s8"]))
        a1, a2 = float(candidate["d4_a1"]), float(candidate["d4_a2"])
        d4_tot = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
        d4_tot.set_param(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2)
        e_d4 = float(d4_tot.get_dispersion()["energy"])

        d4_c8 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=False)
        d4_c8.set_param(s6=0.0, s8=1.0, s9=0.0, a1=a1, a2=a2)
        de_ds8 = float(d4_c8.get_dispersion()["energy"])
    else:
        e_d4 = 0.0
        de_ds8 = 0.0

    # SRB energy and exact linear derivatives.
    coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    z_exp = float(candidate.get("srb_z_exp", 1.5))
    z_mode = str(candidate.get("srb_z_mode", "z_eff"))
    e_srb = 0.0
    grad_srb: list[float] = []
    for eta, s_str in candidate["srb_weights"]:
        e_unit, _ = srb_energy_and_forces(
            z, coords_bohr, SRBParams(s_srb=1.0, eta=float(eta), z_exp=z_exp, z_mode=z_mode)
        )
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
    use_gpu: bool = False,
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
        mol, candidate, auxbasis=auxbasis, grid_level=grid_level, use_gpu=use_gpu
    )
    mf.conv_tol = conv_tol
    e_elec = _run_scf_with_safe_fallback(mf)
    dm0_raw = mf.make_rdm1()
    dm0 = _to_numpy(dm0_raw)
    grad_obj = mf.nuc_grad_method()
    grad_obj.grid_response = True
    g_elec = _to_numpy(grad_obj.kernel())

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
    z_exp = float(candidate.get("srb_z_exp", 1.5))
    z_mode = str(candidate.get("srb_z_mode", "z_eff"))
    e_srb = 0.0
    f_srb = np.zeros_like(ref_f)
    e_srb_units: list[float] = []
    f_srb_units: list[np.ndarray] = []
    for eta, s_str in candidate["srb_weights"]:
        eu, fu = srb_energy_and_forces(
            z, coords_bohr, SRBParams(s_srb=1.0, eta=float(eta), z_exp=z_exp, z_mode=z_mode)
        )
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
                mol_d, candidate, auxbasis=auxbasis, grid_level=grid_level, use_gpu=use_gpu
            )
            mf_d.conv_tol = conv_tol
            _run_scf_with_safe_fallback(mf_d, dm0=dm0_raw)
            dm_d = _to_numpy(mf_d.make_rdm1())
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
        return 10.0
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


def load_w417_train_eq_force_frames(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Build exact zero-force equilibrium anchors from strictly ``train`` W4-17 polyatomics.

    Karton's W4-17 reference geometries are CCSD(T)/cc-pV(Q+d)Z equilibrium structures
    whose exact nuclear gradient is identically zero.  Restricting strictly to
    ``split == "train"`` guarantees zero leakage into ``W4-17-val`` (58 species) or any
    blind test set while supplying heavy main-group (B, F, Si, P, S, Cl) and open-shell
    UKS force supervision at zero additional CCSD(T) cost.
    """
    sp_map = bundle["species"]
    train_sids: set[str] = set()
    for rxn in bundle["reactions"]:
        if rxn.get("dataset") == "W4-17" and rxn.get("split") == "train":
            for sid, _coeff in rxn["stoichiometry"]:
                if len(sp_map[str(sid)]["symbols"]) >= 2:
                    train_sids.add(str(sid))

    frames: list[dict[str, Any]] = []
    for sid in sorted(train_sids):
        sp = sp_map[sid]
        n_at = len(sp["symbols"])
        frames.append(
            {
                "frame_id": f"W417_EQ::{sid}",
                "path_id": sid,
                "role": "w417_eq",
                "split": "train",
                "symbols": list(sp["symbols"]),
                "atomic_numbers": list(sp["atomic_numbers"]),
                "coords_angstrom": list(sp["coords_angstrom"]),
                "charge": int(sp["charge"]),
                "multiplicity": int(sp["multiplicity"]),
                "ref_energy_eh": 0.0,
                "ref_forces_eh_bohr": np.zeros((n_at, 3), dtype=np.float64),
            }
        )
    return frames


def _val_energy_worker(
    task: tuple[str, dict[str, Any], dict[str, Any], str, int],
) -> tuple[str, float, bool]:
    """Compute self-consistent total energy (Eh) for validation without extra basis integrals."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from pyscf.dispersion import dftd4

    sid, sp, cand, auxbasis, grid_level = task
    mol = _build_mol(sp, basis=str(cand["basis"]))
    mf = build_pyscf_rxn3c_calculator(
        mol, cand, auxbasis=auxbasis, grid_level=grid_level, use_gpu=False
    )
    mf.conv_tol = 1.0e-9
    e_elec = _run_scf_with_safe_fallback(mf)
    s8 = float(Fraction(cand["d4_s8"]))
    d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
    d4.set_param(s6=1.0, s8=s8, s9=1.0, a1=float(cand["d4_a1"]), a2=float(cand["d4_a2"]))
    e_d4 = float(d4.get_dispersion()["energy"])
    z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
    coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    z_exp = float(cand.get("srb_z_exp", 1.5))
    z_mode = str(cand.get("srb_z_mode", "z_eff"))
    e_srb = sum(
        float(Fraction(s_str))
        * srb_energy_and_forces(
            z, coords_bohr, SRBParams(s_srb=1.0, eta=float(eta), z_exp=z_exp, z_mode=z_mode)
        )[0]
        for eta, s_str in cand["srb_weights"]
    )
    return sid, float(e_elec + e_d4 + e_srb), bool(mf.converged)


def _val_force_worker(
    task: tuple[str, dict[str, Any], dict[str, Any], np.ndarray, str, int],
) -> tuple[str, dict[str, Any]]:
    """Compute self-consistent validation energy and moving-grid forces (Eh/bohr)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from pyscf.dispersion import dftd4

    fid, sp, cand, ref_f, auxbasis, grid_level = task
    mol = _build_mol(sp, basis=str(cand["basis"]))
    mf = build_pyscf_rxn3c_calculator(
        mol, cand, auxbasis=auxbasis, grid_level=grid_level, use_gpu=False
    )
    mf.conv_tol = 1.0e-10
    e_elec = _run_scf_with_safe_fallback(mf)
    grad_obj = mf.nuc_grad_method()
    grad_obj.grid_response = True
    g_elec = np.asarray(grad_obj.kernel(), dtype=np.float64)
    s8 = float(Fraction(cand["d4_s8"]))
    d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
    d4.set_param(s6=1.0, s8=s8, s9=1.0, a1=float(cand["d4_a1"]), a2=float(cand["d4_a2"]))
    d4_res = d4.get_dispersion(grad=True)
    e_d4 = float(d4_res["energy"])
    g_d4 = np.asarray(d4_res["gradient"], dtype=np.float64)
    z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
    coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    z_exp = float(cand.get("srb_z_exp", 1.5))
    z_mode = str(cand.get("srb_z_mode", "z_eff"))
    e_srb = 0.0
    f_srb = np.zeros_like(ref_f)
    for eta, s_str in cand["srb_weights"]:
        eu, fu = srb_energy_and_forces(
            z, coords_bohr, SRBParams(s_srb=1.0, eta=float(eta), z_exp=z_exp, z_mode=z_mode)
        )
        s_val = float(Fraction(s_str))
        e_srb += s_val * eu
        f_srb += s_val * fu
    forces = -g_elec - g_d4 + f_srb
    diff = forces - ref_f
    mse = float(np.mean(diff * diff))
    return fid, {
        "frame_id": fid,
        "path_id": sp.get("path_id", ""),
        "role": sp.get("role", "unknown"),
        "spin_treatment": "rks" if int(sp["multiplicity"]) == 1 else "uks",
        "converged": bool(mf.converged),
        "energy_eh": float(e_elec + e_d4 + e_srb),
        "ref_energy_eh": float(sp["ref_energy_eh"]),
        "force_mse": mse,
        "force_rmse": float(np.sqrt(mse)),
        "max_abs_force_err": float(np.max(np.abs(diff))),
    }


def evaluate_validation_suite(
    bundle: dict[str, Any],
    candidate: dict[str, Any],
    cc300_val_frames: list[dict[str, Any]],
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    workers: int = 32,
    use_gpu: bool = False,
) -> dict[str, Any]:
    """Evaluate a frozen candidate self-consistently on all Val energies and CC300 Val forces."""
    _, val_rxns, _ = select_train_val_data(bundle)
    val_sp_ids = sorted(
        {str(sid) for rxn in val_rxns for sid, _c in rxn["stoichiometry"]},
        key=lambda s: -len(bundle["species"][s]["symbols"]),
    )
    sp_e: dict[str, float] = {}
    conv_counts = {"rks": [0, 0], "uks": [0, 0]}
    val_frames_sorted = sorted(cc300_val_frames, key=lambda fr: -len(fr["symbols"]))
    val_cc300_records: list[dict[str, Any]] = []

    if use_gpu:
        for sid in val_sp_ids:
            sp = bundle["species"][sid]
            e_tot, _g, conv, _dm = evaluate_species_energy_and_envelope_grad(
                sp,
                candidate,
                auxbasis=auxbasis,
                grid_level=grid_level,
                conv_tol=1.0e-9,
                use_gpu=True,
            )
            sp_key = "rks" if int(sp["multiplicity"]) == 1 else "uks"
            conv_counts[sp_key][1] += 1
            if conv:
                conv_counts[sp_key][0] += 1
                sp_e[sid] = e_tot
        for fr in val_frames_sorted:
            res = evaluate_frame_forces_and_adjoint_grad(
                fr,
                candidate,
                fr["ref_forces_eh_bohr"],
                auxbasis=auxbasis,
                grid_level=grid_level,
                conv_tol=1.0e-10,
                use_gpu=True,
            )
            diff = res["forces_eh_bohr"] - np.asarray(fr["ref_forces_eh_bohr"], dtype=np.float64)
            val_cc300_records.append(
                {
                    "frame_id": fr["frame_id"],
                    "path_id": fr.get("path_id", ""),
                    "role": fr.get("role", "unknown"),
                    "spin_treatment": "rks" if int(fr["multiplicity"]) == 1 else "uks",
                    "converged": bool(res["converged"]),
                    "energy_eh": float(res["energy_eh"]),
                    "ref_energy_eh": float(fr["ref_energy_eh"]),
                    "force_mse": float(res["force_mse"]),
                    "force_rmse": float(res["force_rmse"]),
                    "max_abs_force_err": float(np.max(np.abs(diff))),
                }
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            e_futs = [
                pool.submit(
                    _val_energy_worker,
                    (sid, bundle["species"][sid], candidate, auxbasis, grid_level),
                )
                for sid in val_sp_ids
            ]
            for fut in concurrent.futures.as_completed(e_futs):
                sid, e_tot, conv = fut.result()
                sp_key = "rks" if int(bundle["species"][sid]["multiplicity"]) == 1 else "uks"
                conv_counts[sp_key][1] += 1
                if conv:
                    conv_counts[sp_key][0] += 1
                    sp_e[sid] = e_tot

            f_futs = [
                pool.submit(
                    _val_force_worker,
                    (fr["frame_id"], fr, candidate, fr["ref_forces_eh_bohr"], auxbasis, grid_level),
                )
                for fr in val_frames_sorted
            ]
            for fut in concurrent.futures.as_completed(f_futs):
                _fid, rec = fut.result()
                val_cc300_records.append(rec)

    used_rxns: list[dict[str, Any]] = []
    errs: list[float] = []
    for rxn in val_rxns:
        if any(str(sid) not in sp_e for sid, _c in rxn["stoichiometry"]):
            continue
        pred = (
            sum(float(c) * sp_e[str(sid)] for sid, c in rxn["stoichiometry"]) * HARTREE_TO_KCAL_MOL
        )
        used_rxns.append(rxn)
        errs.append(pred - float(rxn["reference_kcal_mol"]))
    val_metrics = _summarize_rxn_errors(used_rxns, np.asarray(errs, dtype=np.float64))
    conv_frames = [r for r in val_cc300_records if r["converged"]]
    force_rmse_all = (
        float(np.sqrt(np.mean([r["force_mse"] for r in conv_frames]))) if conv_frames else None
    )
    by_role: dict[str, float] = {}
    for role in sorted({r["role"] for r in conv_frames}):
        sub = [r["force_mse"] for r in conv_frames if r["role"] == role]
        by_role[role] = round(float(np.sqrt(np.mean(sub))), 6)
    by_spin: dict[str, float] = {}
    for spin_k in ("rks", "uks"):
        sub = [r["force_mse"] for r in conv_frames if r["spin_treatment"] == spin_k]
        if sub:
            by_spin[spin_k] = round(float(np.sqrt(np.mean(sub))), 6)

    return {
        "val_metrics": val_metrics,
        "val_species_energies": sp_e,
        "val_scf_convergence": {
            "rks_converged": conv_counts["rks"][0],
            "rks_total": conv_counts["rks"][1],
            "rks_rate": round(conv_counts["rks"][0] / max(conv_counts["rks"][1], 1), 6),
            "uks_converged": conv_counts["uks"][0],
            "uks_total": conv_counts["uks"][1],
            "uks_rate": round(conv_counts["uks"][0] / max(conv_counts["uks"][1], 1), 6),
        },
        "cc300_val_force_summary": {
            "converged_frames": len(conv_frames),
            "total_frames": len(val_cc300_records),
            "force_rmse_eh_bohr": round(force_rmse_all, 6) if force_rmse_all is not None else None,
            "by_role_rmse": by_role,
            "by_spin_rmse": by_spin,
        },
        "val_cc300_frames": sorted(val_cc300_records, key=lambda r: r["frame_id"]),
    }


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
    step_a_features_payload: dict[str, Any] | None = None,
    step_a_anchor_weight: float = 1.0,
    checkpoint_out: Path | None = None,
    use_gpu: bool = False,
    fix_cos00_ueg: bool = False,
    h_atom_norm_weight: float = 0.0,
    whitening_force_frames: list[dict[str, Any]] | None = None,
    whitening_force_weight: float | None = None,
) -> dict[str, Any]:
    """Run bounded preconditioned self-consistent L-BFGS-B fine-tuning on Train + CC300 forces.

    Optional ``whitening_force_frames`` and ``whitening_force_weight`` allow controlled
    energy-only ablations (``force_weight=0.0``) to share the exact Cholesky whitening
    transform and feasible trust-box of a force-supervised reference model.
    """
    train_rxns, _, _ = select_train_val_data(bundle)
    filtered_rxns = [
        rxn
        for rxn in train_rxns
        if all(
            len(bundle["species"][str(sid)]["symbols"]) <= max_train_species_atoms
            for sid, _c in rxn["stoichiometry"]
        )
    ]
    # Optional full-dataset Step-A energy anchor across ALL Train reactions (0.001s/eval)
    # so large 30-95 atom BH9 reactions remain anchored while self-consistent SCF + adjoint
    # forces run at high speed on compact reactions and CC300-Train frames.
    anchor_x: np.ndarray | None = None
    anchor_y: np.ndarray | None = None
    anchor_w: np.ndarray | None = None
    anchor_rxns: list[dict[str, Any]] = []
    if step_a_features_payload is not None:
        omega_target = Fraction(init_candidate["omega"])
        omega_idx = next(
            i
            for i, s in enumerate(step_a_features_payload["omegas"])
            if Fraction(s) == omega_target
        )
        d4_idx = next(
            i
            for i, pair in enumerate(step_a_features_payload["d4_dampings"])
            if abs(float(pair[0]) - float(init_candidate["d4_a1"])) < 1.0e-9
            and abs(float(pair[1]) - float(init_candidate["d4_a2"])) < 1.0e-9
        )
        z_exp_init = float(init_candidate.get("srb_z_exp", 1.5))
        z_mode_init = str(init_candidate.get("srb_z_mode", "z_eff"))
        etas_anchor = tuple(float(eta) for eta, _s in init_candidate["srb_weights"])
        stored_etas = tuple(
            float(e) for e in step_a_features_payload.get("srb_etas", DEFAULT_SRB_ETAS)
        )
        feats_for_anchor = step_a_features_payload["features"]
        if (
            abs(z_exp_init - float(step_a_features_payload.get("srb_z_exp", 1.5))) > 1.0e-12
            or z_mode_init != str(step_a_features_payload.get("srb_z_mode", "z_eff"))
            or etas_anchor != stored_etas
        ):
            # Recompute analytic SRB anchor columns when candidate uses custom z_exp/z_mode/etas.
            feats_for_anchor = {}
            for sid, fd in step_a_features_payload["features"].items():
                fd_c = dict(fd)
                if sid in bundle["species"] and fd_c.get("converged"):
                    sp_a = bundle["species"][sid]
                    z_a = np.asarray(sp_a["atomic_numbers"], dtype=np.int64)
                    pos_a = np.asarray(sp_a["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
                    fd_c["srb_basis"] = [
                        float(
                            srb_energy_and_forces(
                                z_a,
                                pos_a,
                                SRBParams(s_srb=1.0, eta=eta, z_exp=z_exp_init, z_mode=z_mode_init),
                            )[0]
                        )
                        for eta in etas_anchor
                    ]
                feats_for_anchor[sid] = fd_c
        anchor_x, anchor_y, anchor_w, anchor_rxns = _assemble_rxn_arrays(
            train_rxns,
            feats_for_anchor,
            omega_idx=omega_idx,
            c_x_sr_float=float(Fraction(init_candidate["c_x_sr"])),
            d4_idx=d4_idx,
        )
        # Boost S66x8 and BH9 reaction-barrier anchor weights so neither noncovalent
        # interactions nor closed-/open-shell barrier heights drift during force fine-tuning.
        for idx, rxn in enumerate(anchor_rxns):
            if rxn["dataset"] == "S66x8":
                anchor_w[idx] *= 2.0
            elif rxn["dataset"] == "BH9" and rxn["observable"] in ("barrier_fwd", "barrier_rev"):
                anchor_w[idx] *= 2.5
    # Schedule largest molecules first to eliminate process-pool tail latency.
    train_sp_ids = sorted(
        {str(sid) for rxn in filtered_rxns for sid, _c in rxn["stoichiometry"]},
        key=lambda s: -len(bundle["species"][s]["symbols"]),
    )
    train_frames_sorted = sorted(cc300_train_frames, key=lambda fr: -len(fr["symbols"]))

    n_srb = len(init_candidate["srb_weights"])
    coord_scale = np.array([*([1.0] * 16), *([SRB_COORD_SCALE] * n_srb)], dtype=np.float64)
    theta0 = pack_candidate_theta(init_candidate)
    if fix_cos00_ueg:
        theta0[10] = 1.0
    u0 = theta0 / coord_scale
    lb, ub = parameter_bounds(n_srb)
    if fix_cos00_ueg:
        lb[10] = 1.0
        ub[10] = 1.0
    u_lb = lb / coord_scale
    u_ub = ub / coord_scale
    free_mask = np.ones(len(u0), dtype=bool)
    if fix_cos00_ueg:
        free_mask[10] = False
    bounds = list(zip(u_lb[free_mask].tolist(), u_ub[free_mask].tolist(), strict=True))
    history: list[dict[str, Any]] = []
    best_state: dict[str, Any] = {"loss": float("inf"), "u": u0.copy()}

    # Optional basis-matched exact 1-electron H-atom norm E_UHF(H) to anchor the per-electron
    # energy gauge (eliminates the ΔN_e = 0 null-space shift on IP, EA, and DIPCS).
    h_atom_sp: dict[str, Any] | None = None
    h_atom_ref_eh: float | None = None
    if h_atom_norm_weight > 0.0:
        from pyscf import scf as pyscf_scf

        h_atom_sp = {
            "symbols": ["H"],
            "atomic_numbers": [1],
            "coords_angstrom": [[0.0, 0.0, 0.0]],
            "charge": 0,
            "multiplicity": 2,
        }
        mol_h = _build_mol(h_atom_sp, basis=str(init_candidate["basis"]))
        mf_h_uhf = pyscf_scf.UHF(mol_h)
        mf_h_uhf.verbose = 0
        h_atom_ref_eh = float(mf_h_uhf.kernel())

    # When the full-dataset Step-A energy matrix is supplied, whiten optimization
    # coordinates by the Cholesky factor L of H_anchor + H_force_srb + trust damping
    # (reducing the condition number from ~1e6 to ~1 across BOTH energy and stiff SRB
    # force directions so L-BFGS-B descends immediately on Eval 1 without overshooting).
    chol_l: np.ndarray | None = None
    if anchor_x is not None and anchor_w is not None:
        w_tot = max(float(np.sum(anchor_w)), 1.0)
        h_anchor = step_a_anchor_weight * (2.0 / w_tot) * (
            anchor_x.T @ (anchor_w[:, None] * anchor_x)
        ) + 2.0 * max(prior_reg, 5.0e-1) * np.eye(len(u0), dtype=np.float64)
        # Add exact analytical Gauss-Newton SRB force Hessian (zero SCF cost) so stiff
        # short-range basis force curvature is properly whitened on Eval 1.
        whiten_frames = (
            sorted(whitening_force_frames, key=lambda fr: -len(fr["symbols"]))
            if whitening_force_frames is not None
            else train_frames_sorted
        )
        whiten_fw = (
            force_weight if whitening_force_weight is None else float(whitening_force_weight)
        )
        if whiten_frames and whiten_fw > 0.0 and n_srb > 0:
            h_srb = np.zeros((n_srb, n_srb), dtype=np.float64)
            etas = [float(eta) for eta, _s in init_candidate["srb_weights"]]
            z_exp_init = float(init_candidate.get("srb_z_exp", 1.5))
            z_mode_init = str(init_candidate.get("srb_z_mode", "z_eff"))
            for fr in whiten_frames:
                z = np.asarray(fr["atomic_numbers"], dtype=np.int64)
                coords_bohr = np.asarray(fr["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
                j_srb = np.column_stack(
                    [
                        SRB_COORD_SCALE
                        * srb_energy_and_forces(
                            z,
                            coords_bohr,
                            SRBParams(s_srb=1.0, eta=eta, z_exp=z_exp_init, z_mode=z_mode_init),
                        )[1].ravel()
                        for eta in etas
                    ]
                )
                h_srb += (2.0 / float(j_srb.shape[0])) * (j_srb.T @ j_srb)
            h_anchor[16:, 16:] += (whiten_fw / float(len(whiten_frames))) * h_srb
        # Add exact H-atom Gauss-Newton Hessian so the stiff 1-electron energy gauge
        # direction is whitened before Eval 1 (prevents L-BFGS-B line-search overshoot).
        if h_atom_sp is not None and h_atom_ref_eh is not None:
            _e_h0, g_h0, conv_h0, _ = evaluate_species_energy_and_envelope_grad(
                h_atom_sp,
                init_candidate,
                auxbasis=auxbasis,
                grid_level=grid_level,
                conv_tol=1.0e-10,
                use_gpu=False,
            )
            if conv_h0:
                g_h_u = g_h0 * HARTREE_TO_KCAL_MOL * coord_scale
                h_anchor += 2.0 * h_atom_norm_weight * np.outer(g_h_u, g_h_u)
        # Symmetrize numerically and compute lower-triangular Cholesky factor L (L L^T = H_free).
        h_anchor = 0.5 * (h_anchor + h_anchor.T)
        h_free = h_anchor[np.ix_(free_mask, free_mask)]
        chol_l = np.linalg.cholesky(h_free)

    pool_cm = (
        contextlib.nullcontext(None)
        if use_gpu
        else concurrent.futures.ProcessPoolExecutor(max_workers=workers)
    )
    with pool_cm as pool:

        def _objective_and_grad(x_opt: np.ndarray) -> tuple[float, np.ndarray]:
            t0 = time.perf_counter()
            if chol_l is not None:
                # Map whitened z -> u_raw = u0 + L^{-T} z on free coordinates.
                u_raw = u0.copy()
                u_raw[free_mask] = u0[free_mask] + solve_triangular(chol_l.T, x_opt, lower=False)
                u_box = np.clip(u_raw, u_lb, u_ub)
                box_viol = u_raw - u_box
                u = np.clip(u_raw, u_lb - 0.5, u_ub + 0.5)
                if fix_cos00_ueg:
                    u[10] = 1.0
                    box_viol[10] = 0.0
            else:
                u = u0.copy()
                u[free_mask] = x_opt
                if fix_cos00_ueg:
                    u[10] = 1.0
                box_viol = np.zeros_like(u)
            theta = u * coord_scale
            cand = unpack_candidate_theta(
                init_candidate, theta, rationalize=False, fix_cos00_ueg=fix_cos00_ueg
            )
            n_params = len(theta)

            # 1. Self-consistent energies + envelope gradients on Train benchmark species.
            sp_e: dict[str, float] = {}
            sp_g: dict[str, np.ndarray] = {}
            if use_gpu:
                for sid in train_sp_ids:
                    e_tot, g_vec, conv, _ = evaluate_species_energy_and_envelope_grad(
                        bundle["species"][sid],
                        cand,
                        auxbasis=auxbasis,
                        grid_level=grid_level,
                        conv_tol=1.0e-9,
                        use_gpu=True,
                    )
                    if conv:
                        sp_e[sid] = e_tot
                        sp_g[sid] = g_vec
            else:
                assert pool is not None
                e_futs = [
                    pool.submit(
                        _energy_worker, (sid, bundle["species"][sid], cand, auxbasis, grid_level)
                    )
                    for sid in train_sp_ids
                ]
                for fut in concurrent.futures.as_completed(e_futs):
                    sid, e_tot, g_vec, conv = fut.result()
                    if conv:
                        sp_e[sid] = e_tot
                        sp_g[sid] = g_vec

            loss_e = 0.0
            grad_e = np.zeros(n_params, dtype=np.float64)
            w_sum = 0.0
            bh9_abs_errs: list[float] = []
            s66_abs_errs: list[float] = []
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
                elif rxn["dataset"] == "S66x8":
                    s66_abs_errs.append(abs(err_kcal))

            if w_sum > 0.0:
                loss_e /= w_sum
                grad_e /= w_sum

            # 2. Self-consistent forces + directional-envelope adjoint gradients on CC300 Train.
            loss_f = 0.0
            grad_f = np.zeros(n_params, dtype=np.float64)
            f_rmses: list[float] = []
            if train_frames_sorted:
                if use_gpu:
                    for fr in train_frames_sorted:
                        res = evaluate_frame_forces_and_adjoint_grad(
                            fr,
                            cand,
                            fr["ref_forces_eh_bohr"],
                            auxbasis=auxbasis,
                            grid_level=grid_level,
                            conv_tol=1.0e-10,
                            use_gpu=True,
                        )
                        if res["converged"]:
                            loss_f += float(res["force_mse"])
                            grad_f += np.asarray(res["grad_force_mse_theta"], dtype=np.float64)
                            f_rmses.append(float(res["force_rmse"]))
                else:
                    assert pool is not None
                    f_futs = [
                        pool.submit(
                            _force_worker,
                            (
                                fr["frame_id"],
                                fr,
                                cand,
                                fr["ref_forces_eh_bohr"],
                                auxbasis,
                                grid_level,
                            ),
                        )
                        for fr in train_frames_sorted
                    ]
                    for fut in concurrent.futures.as_completed(f_futs):
                        _fid, res = fut.result()
                        if res["converged"]:
                            loss_f += float(res["force_mse"])
                            grad_f += np.asarray(res["grad_force_mse_theta"], dtype=np.float64)
                            f_rmses.append(float(res["force_rmse"]))
                if f_rmses:
                    loss_f /= len(f_rmses)
                    grad_f /= len(f_rmses)

            # 2b. Optional full-dataset Step-A energy anchor across ALL 947 Train reactions.
            loss_anchor = 0.0
            grad_anchor_u = np.zeros(n_params, dtype=np.float64)
            anchor_bh9_mae = None
            anchor_s66_mae = None
            if anchor_x is not None and anchor_y is not None and anchor_w is not None:
                resid = anchor_x @ u - anchor_y
                w_tot = float(np.sum(anchor_w))
                loss_anchor = float(np.sum(anchor_w * resid * resid) / max(w_tot, 1.0))
                grad_anchor_u = (2.0 / max(w_tot, 1.0)) * (anchor_x.T @ (anchor_w * resid))
                a_bh9 = [
                    abs(float(r))
                    for rxn, r in zip(anchor_rxns, resid, strict=True)
                    if rxn["dataset"] == "BH9"
                    and rxn["observable"] in ("barrier_fwd", "barrier_rev")
                ]
                a_s66 = [
                    abs(float(r))
                    for rxn, r in zip(anchor_rxns, resid, strict=True)
                    if rxn["dataset"] == "S66x8"
                ]
                if a_bh9:
                    anchor_bh9_mae = round(float(np.mean(a_bh9)), 4)
                if a_s66:
                    anchor_s66_mae = round(float(np.mean(a_s66)), 4)

            # 2c. Optional exact basis-matched 1-electron H-atom energy norm.
            loss_h = 0.0
            grad_h_theta = np.zeros(n_params, dtype=np.float64)
            h_atom_err_kcal = None
            if h_atom_sp is not None and h_atom_ref_eh is not None:
                e_h, g_h, conv_h, _ = evaluate_species_energy_and_envelope_grad(
                    h_atom_sp,
                    cand,
                    auxbasis=auxbasis,
                    grid_level=grid_level,
                    conv_tol=1.0e-10,
                    use_gpu=False,
                )
                if conv_h:
                    err_h = (e_h - h_atom_ref_eh) * HARTREE_TO_KCAL_MOL
                    h_atom_err_kcal = round(float(err_h), 4)
                    loss_h = h_atom_norm_weight * (err_h * err_h)
                    grad_h_theta = (2.0 * h_atom_norm_weight * err_h * HARTREE_TO_KCAL_MOL) * g_h

            # 3. Preconditioned trust-region L2 regularization toward Step-A optimum.
            diff_u = u - u0
            loss_reg = prior_reg * float(np.dot(diff_u, diff_u))
            grad_reg_u = 2.0 * prior_reg * diff_u

            # C1-smooth quadratic penalty in whitened mode so u stays near [u_lb, u_ub]
            # without creating a gradient discontinuity when u0 lies on a box boundary.
            box_penalty_w = 50.0
            loss_box = box_penalty_w * float(np.dot(box_viol, box_viol))
            grad_box_u = 2.0 * box_penalty_w * box_viol

            total_loss = (
                loss_e
                + step_a_anchor_weight * loss_anchor
                + force_weight * loss_f
                + loss_h
                + loss_reg
                + loss_box
            )
            total_grad_u = (
                (grad_e + force_weight * grad_f + grad_h_theta) * coord_scale
                + step_a_anchor_weight * grad_anchor_u
                + grad_reg_u
                + grad_box_u
            )
            grad_free = total_grad_u[free_mask]
            if chol_l is not None:
                out_grad = solve_triangular(chol_l, grad_free, lower=True)
            else:
                out_grad = grad_free

            if total_loss < best_state["loss"]:
                best_state["loss"] = total_loss
                best_state["u"] = u.copy()
                if checkpoint_out is not None:
                    best_cand = unpack_candidate_theta(
                        init_candidate,
                        np.clip(best_state["u"] * coord_scale, lb, ub),
                        rationalize=True,
                        max_denominator=1000,
                        fix_cos00_ueg=fix_cos00_ueg,
                    )
                    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
                    checkpoint_out.write_text(
                        json.dumps(
                            {
                                "eval_idx": len(history),
                                "best_loss": round(total_loss, 6),
                                "best_candidate": best_cand,
                            },
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n"
                    )

            step_info = {
                "eval_idx": len(history),
                "total_loss": round(total_loss, 6),
                "energy_wmse_kcal2": round(loss_e, 5),
                "anchor_wmse_kcal2": round(loss_anchor, 5) if anchor_x is not None else None,
                "anchor_bh9_train_mae": anchor_bh9_mae,
                "anchor_s66_train_mae": anchor_s66_mae,
                "bh9_train_barrier_mae": round(float(np.mean(bh9_abs_errs)), 4)
                if bh9_abs_errs
                else None,
                "s66_train_mae": round(float(np.mean(s66_abs_errs)), 4) if s66_abs_errs else None,
                "cc300_train_force_rmse": round(float(np.sqrt(loss_f)), 6) if f_rmses else None,
                "n_force_frames": len(f_rmses),
                "h_atom_err_kcal": h_atom_err_kcal,
                "grad_norm_u": round(float(np.linalg.norm(out_grad)), 5),
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
            history.append(step_info)
            print(f"[m2_adjoint] {step_info}", flush=True)
            return total_loss, out_grad

        n_free = int(np.sum(free_mask))
        if chol_l is not None:
            x_init = np.zeros(n_free, dtype=np.float64)
            # In whitened space, ||z||^2 ≈ 2 * delta_anchor_wmse, so |z_i| <= 6 bounds
            # each orthogonal direction to a safe trust region around Step-A.
            opt_bounds = [(-6.0, 6.0)] * n_free
        else:
            x_init = u0[free_mask]
            opt_bounds = bounds

        opt = minimize(
            _objective_and_grad,
            x_init,
            method="L-BFGS-B",
            jac=True,
            bounds=opt_bounds,
            options={"maxiter": max_iter, "ftol": 1.0e-7, "gtol": 1.0e-4},
        )

    best_theta = np.clip(best_state["u"] * coord_scale, lb, ub)
    final_candidate = unpack_candidate_theta(
        init_candidate,
        best_theta,
        rationalize=True,
        max_denominator=1000,
        fix_cos00_ueg=fix_cos00_ueg,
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


def _unwrap_init_candidate(payload: dict[str, Any]) -> dict[str, Any]:
    """Accept raw candidate dicts, Step-A screening files, or M1 replay manifests."""
    if "final_candidate" in payload:
        return payload["final_candidate"]
    if "replayed_candidates" in payload and payload["replayed_candidates"]:
        return payload["replayed_candidates"][0]["candidate"]
    if "overall_best_all_grid" in payload and payload["overall_best_all_grid"]:
        return payload["overall_best_all_grid"][0]
    if "top_candidates" in payload and payload["top_candidates"]:
        return payload["top_candidates"][0]
    return payload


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
    p.add_argument("--max-train-atoms", type=int, default=999)
    p.add_argument("--step-a-features", type=Path, default=None)
    p.add_argument("--step-a-anchor-weight", type=float, default=1.0)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument(
        "--include-w417-train-forces",
        action="store_true",
        help="Include train-split W4-17 CCSD(T)/cc-pV(Q+d)Z zero-force equilibrium anchors.",
    )
    p.add_argument(
        "--skip-val-eval",
        action="store_true",
        help="Skip the final self-consistent Val + CC300-Val evaluation pass.",
    )
    p.add_argument(
        "--fix-cos00-ueg",
        action="store_true",
        help="Fix opposite-spin correlation UEG limit c_os[0] = 1 (16 free parameters).",
    )
    p.add_argument(
        "--h-atom-norm-weight",
        type=float,
        default=0.0,
        help="Weight on exact basis-matched 1-electron H-atom energy norm E(H) = E_UHF(H).",
    )
    p.add_argument(
        "--max-cc300-frames",
        type=int,
        default=0,
        help="Optional deterministic stratified cap on CC300 training force frames (0 = all).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    init_cand = _unwrap_init_candidate(json.loads(args.init_candidate.read_text(encoding="utf-8")))
    train_frames, val_frames = load_cc300_train_val_frames(args.cc300_geoms, args.cc300_labels)
    if args.max_cc300_frames > 0 and len(train_frames) > args.max_cc300_frames:
        # Deterministic evenly-spaced stratified subsample preserving all IRC roles.
        by_role: dict[str, list[dict[str, Any]]] = {}
        for fr in train_frames:
            by_role.setdefault(str(fr.get("role", "unknown")), []).append(fr)
        per_role = max(1, args.max_cc300_frames // max(len(by_role), 1))
        sub: list[dict[str, Any]] = []
        for role in sorted(by_role):
            rlist = sorted(by_role[role], key=lambda x: str(x["frame_id"]))
            if len(rlist) <= per_role:
                sub.extend(rlist)
            else:
                idx = np.linspace(0, len(rlist) - 1, per_role, dtype=int)
                sub.extend(rlist[i] for i in idx)
        train_frames = sub
        print(
            f"[m2_adjoint] Stratified CC300 train force frames to {len(train_frames)}",
            flush=True,
        )
    if args.include_w417_train_forces:
        w417_eq_frames = load_w417_train_eq_force_frames(bundle)
        train_frames = [*train_frames, *w417_eq_frames]
        print(
            f"[m2_adjoint] Added {len(w417_eq_frames)} W4-17-train equilibrium zero-force anchors "
            f"(total force frames={len(train_frames)})",
            flush=True,
        )
    step_a_feats = (
        json.loads(args.step_a_features.read_text(encoding="utf-8"))
        if args.step_a_features is not None
        else None
    )
    ckpt_path = args.out.with_suffix(".best_ckpt.json")
    out = run_step_b_finetune(
        bundle,
        init_cand,
        train_frames,
        grid_level=args.grid_level,
        force_weight=args.force_weight,
        prior_reg=args.prior_reg,
        max_iter=args.max_iter,
        workers=args.workers,
        max_train_species_atoms=args.max_train_atoms,
        step_a_features_payload=step_a_feats,
        step_a_anchor_weight=args.step_a_anchor_weight,
        checkpoint_out=ckpt_path,
        use_gpu=args.use_gpu,
        fix_cos00_ueg=args.fix_cos00_ueg,
        h_atom_norm_weight=args.h_atom_norm_weight,
    )
    if not args.skip_val_eval:
        val_eval = evaluate_validation_suite(
            bundle,
            out["final_candidate"],
            val_frames,
            grid_level=args.grid_level,
            workers=args.workers,
            use_gpu=args.use_gpu,
        )
        out.update(val_eval)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
