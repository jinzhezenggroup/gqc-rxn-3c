"""M1-2 Step-A fixed-density feature extraction, bounded Ridge screening, and SCF replay (#7).

Implements the two-stage linear pre-screening workflow from Design RFC Section 5:

1. **Zero-leakage Train/Val selection** (``select_train_val_data``): strictly excludes
   all ``blind_test`` reactions and any species appearing exclusively in ``blind_test``.
2. **Fixed-density basis feature extraction** (``extract_fixed_density_features``):
   evaluates a single converged DF-RSH baseline density ``D^(0)`` per species and
   records exact ``E_base``, ``E_K_full``, ``E_K_lr(omega)``, the 16 low-order (k<=2)
   B97M-RSH semilocal XC basis integrals per ``omega``, linear DFT-D4 basis terms
   ``(C6, C8, ATM)``, and smooth pairwise SRB basis energies.
3. **Bounded weighted Ridge QP screening** (``run_step_a_screening``): sweeps the
   discrete ``(omega, c_x_sr, d4_damping, lambda)`` grid in milliseconds while
   enforcing the exact UEG sum rule ``c_x,00 = 1 - c_x_sr``, rationalizes every
   candidate to exact ``Fraction`` values, and ranks Top-3 candidates on validation
   barriers with anchor-regression guards.
4. **Full self-consistent SCF replay & FD force audit** (``replay_candidate_scf``,
   ``verify_analytic_vs_fd_forces``): plugs exact rationalized coefficients back into
   PySCF/GPU4PySCF via ``define_xc_`` (with exact ``evaluate_b97m_rsh_xc_vxc`` + D4 +
   SRB) to verify true self-consistent validation metrics, separate RKS/UKS convergence
   rates, and analytic-vs-central-FD nuclear force agreement <= 5e-6 Eh/bohr.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import ANGSTROM_TO_BOHR
from gqc_rxn.rxn3c_model import (
    RXN3C_OS_POWERS,
    RXN3C_SS_POWERS,
    RXN3C_X_POWERS,
    SRBParams,
    evaluate_b97m_rsh_basis_integrals,
    evaluate_b97m_rsh_xc_vxc,
    resolve_pyscf_basis,
    resolve_pyscf_ecp,
    srb_energy_and_forces,
)
from gqc_rxn.screening import solve_bounded_ridge

# Discrete Stage-1 RFC grids (exact rational strings for deterministic identity).
DEFAULT_OMEGAS: tuple[str, ...] = ("1/5", "1/4", "3/10", "7/20")
DEFAULT_CX_SRS: tuple[str, ...] = ("1/10", "3/20", "1/5", "1/4")
DEFAULT_SRB_ETAS: tuple[float, ...] = (2.0, 3.5, 4.5, 5.5)
DEFAULT_D4_DAMPINGS: tuple[tuple[float, float], ...] = (
    (0.45, 4.50),
    (0.52, 5.00),
)
DEFAULT_LAMBDAS: tuple[float, ...] = (
    1.0e-2,
    3.0e-2,
    1.0e-1,
    3.0e-1,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
)

# Sealed GMTKN55 barrier subsets that must NEVER enter M1/M2 fitting or selection.
SEALED_BLIND_DATASETS: frozenset[str] = frozenset(
    {"BH76", "BHPERI", "BHDIV10", "INV24", "PX13", "WCPT18"}
)


def select_train_val_data(
    bundle: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Return ``(train_rxns, val_rxns, species_ids)`` with a strict blind-test lock.

    Raises ``RuntimeError`` if any sealed GMTKN55 subset or ``blind_test`` reaction
    leaks into the returned lists.
    """
    train_rxns: list[dict[str, Any]] = []
    val_rxns: list[dict[str, Any]] = []
    used_species: set[str] = set()

    for rxn in bundle["reactions"]:
        split = rxn["split"]
        ds = rxn["dataset"]
        if split == "blind_test":
            continue
        if ds in SEALED_BLIND_DATASETS:
            raise RuntimeError(f"Blind-test lock violation: sealed dataset {ds!r} in split {split}")
        if split == "train":
            train_rxns.append(rxn)
        elif split == "val":
            val_rxns.append(rxn)
        else:
            raise ValueError(f"Unexpected split label {split!r}")
        for sid, _coeff in rxn["stoichiometry"]:
            used_species.add(str(sid))

    if not train_rxns or not val_rxns:
        raise RuntimeError("Empty train or val split in benchmark bundle")

    return train_rxns, val_rxns, sorted(used_species)


def _species_to_pyscf_mol(sp: dict[str, Any], *, basis: str) -> Any:
    """Build a PySCF ``Mole`` object from a frozen benchmark species record."""
    from pyscf import gto

    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    charge = int(sp["charge"])
    spin = int(sp["multiplicity"]) - 1
    ecp = resolve_pyscf_ecp(basis, sp["symbols"])
    return gto.M(
        atom=atoms,
        basis=resolve_pyscf_basis(basis, sp["symbols"]),
        ecp=ecp or {},
        charge=charge,
        spin=spin,
        unit="Angstrom",
        verbose=0,
    )


def _compute_d4_basis(
    mol: Any,
    dampings: tuple[tuple[float, float], ...] = DEFAULT_D4_DAMPINGS,
) -> list[list[float]]:
    """Compute exact linear DFT-D4 ``(E_C6, E_C8, E_ATM)`` basis energies per ``(a1, a2)``."""
    from pyscf.dispersion import dftd4

    out: list[list[float]] = []
    for a1, a2 in dampings:
        row: list[float] = []
        for s6, s8, s9 in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=(s9 != 0.0))
            d4.set_param(s6=s6, s8=s8, s9=s9, a1=a1, a2=a2)
            res = d4.get_dispersion()
            row.append(float(res["energy"]))
        out.append(row)
    return out


def _compute_srb_basis(
    sp: dict[str, Any],
    etas: tuple[float, ...] = DEFAULT_SRB_ETAS,
    z_exp: float = 1.5,
) -> list[float]:
    """Evaluate unit-amplitude (``s_srb=1.0``) pairwise SRB energies for each ``eta``."""
    z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
    coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    return [
        float(srb_energy_and_forces(z, coords_bohr, SRBParams(s_srb=1.0, eta=eta, z_exp=z_exp))[0])
        for eta in etas
    ]


def _extract_one_species(
    sid: str,
    sp: dict[str, Any],
    *,
    basis: str,
    auxbasis: str,
    omegas: tuple[float, ...],
    grid_level: int,
    use_gpu: bool,
) -> dict[str, Any]:
    """Extract fixed-density B97M-RSH + D4 + SRB features for one species."""
    from pyscf import dft
    from pyscf.dft import numint

    t0 = time.perf_counter()
    spin_pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
    try:
        mol = _species_to_pyscf_mol(sp, basis=basis)
        if use_gpu:
            from gpu4pyscf.dft import rks as gpu_rks
            from gpu4pyscf.dft import uks as gpu_uks

            mf = (gpu_rks.RKS if spin_pol == "rks" else gpu_uks.UKS)(mol).density_fit(
                auxbasis=auxbasis
            )
        else:
            mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(auxbasis=auxbasis)

        mf.xc = "HYB_MGGA_XC_WB97M_V"
        mf.do_nlc = lambda: False  # Baseline density uses pure RSH B97M-V semilocal+HFX.
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-9
        mf.max_cycle = 120
        mf.kernel()

        if not mf.converged:
            # Retry with level shift / Newton-SOSCF fallback for difficult radical TSs.
            mf = mf.newton()
            mf.kernel()

        dm = mf.make_rdm1()
        dm_np = dm.get() if use_gpu and hasattr(dm, "get") else np.asarray(dm)

        # Core + Coulomb baseline E_base = E_nuc + E_1e + E_J (independent of XC/HFX/D4/SRB).
        e_nuc = float(mol.energy_nuc())
        h1e = mf.get_hcore()
        if hasattr(h1e, "get"):
            h1e = h1e.get()
        dm_tot = dm_np if spin_pol == "rks" else (dm_np[0] + dm_np[1])
        e_1e = float(np.einsum("ij,ji->", h1e, dm_tot))

        # Full-range J and K (note: use CPU/GPU mf.get_jk then mf.get_k(..., omega=w)!)
        vj, vk_full = mf.get_jk(mol, dm, hermi=1)
        if hasattr(vj, "get"):
            vj = vj.get()
        if hasattr(vk_full, "get"):
            vk_full = vk_full.get()

        if spin_pol == "rks":
            e_j = 0.5 * float(np.einsum("ij,ji->", vj, dm_np))
            e_k_full = -0.25 * float(np.einsum("ij,ji->", vk_full, dm_np))
        else:
            vj_tot = vj[0] + vj[1]
            e_j = 0.5 * float(np.einsum("ij,ji->", vj_tot, dm_tot))
            e_k_full = -0.5 * (
                float(np.einsum("ij,ji->", vk_full[0], dm_np[0]))
                + float(np.einsum("ij,ji->", vk_full[1], dm_np[1]))
            )
        e_base = e_nuc + e_1e + e_j

        # Genuine long-range exact exchange E_K_lr(omega) for each omega in grid.
        e_k_lr: list[float] = []
        for om in omegas:
            vk_lr = mf.get_k(mol, dm, hermi=1, omega=float(om))
            if hasattr(vk_lr, "get"):
                vk_lr = vk_lr.get()
            if spin_pol == "rks":
                ek = -0.25 * float(np.einsum("ij,ji->", vk_lr, dm_np))
            else:
                ek = -0.5 * (
                    float(np.einsum("ij,ji->", vk_lr[0], dm_np[0]))
                    + float(np.einsum("ij,ji->", vk_lr[1], dm_np[1]))
                )
            e_k_lr.append(ek)

        # Evaluate density, |grad rho|^2, and tau on the SCF quadrature grid in blocks.
        coords = mf.grids.coords
        weights = mf.grids.weights
        if hasattr(coords, "get"):
            coords = coords.get()
        if hasattr(weights, "get"):
            weights = weights.get()

        ni = numint.NumInt()
        n_terms = len(RXN3C_X_POWERS) + len(RXN3C_SS_POWERS) + len(RXN3C_OS_POWERS)
        xc_basis = np.zeros((len(omegas), n_terms), dtype=np.float64)

        blksize = 8192
        n_pts = len(weights)
        for p0 in range(0, n_pts, blksize):
            p1 = min(p0 + blksize, n_pts)
            c_blk = coords[p0:p1]
            w_blk = weights[p0:p1]
            ao = ni.eval_ao(mol, c_blk, deriv=2)
            if spin_pol == "rks":
                rho_tot = ni.eval_rho(mol, ao, dm_np, xctype="MGGA")
                ra = 0.5 * rho_tot[0]
                rb = ra
                saa = 0.25 * (rho_tot[1] ** 2 + rho_tot[2] ** 2 + rho_tot[3] ** 2)
                sbb = saa
                ta = 0.5 * rho_tot[-1]
                tb = ta
            else:
                rho_a = ni.eval_rho(mol, ao, dm_np[0], xctype="MGGA")
                rho_b = ni.eval_rho(mol, ao, dm_np[1], xctype="MGGA")
                ra, rb = rho_a[0], rho_b[0]
                saa = rho_a[1] ** 2 + rho_a[2] ** 2 + rho_a[3] ** 2
                sbb = rho_b[1] ** 2 + rho_b[2] ** 2 + rho_b[3] ** 2
                ta, tb = rho_a[-1], rho_b[-1]

            for wi, om in enumerate(omegas):
                b_int = evaluate_b97m_rsh_basis_integrals(
                    ra, rb, saa, sbb, ta, tb, w_blk, omega=float(om)
                )
                xc_basis[wi] += np.concatenate([b_int["x"], b_int["ss"], b_int["os"]])

        d4_basis = _compute_d4_basis(mol)
        srb_basis = _compute_srb_basis(sp)

        return {
            "species_id": sid,
            "spin_policy": spin_pol,
            "converged": bool(mf.converged),
            "wall_seconds": round(time.perf_counter() - t0, 4),
            "e_scf_baseline": float(mf.e_tot),
            "e_base": e_base,
            "e_k_full": e_k_full,
            "e_k_lr": e_k_lr,
            "xc_basis": xc_basis.tolist(),
            "d4_basis": d4_basis,
            "srb_basis": srb_basis,
            "error": None if mf.converged else "scf_not_converged",
        }
    except Exception as exc:
        return {
            "species_id": sid,
            "spin_policy": spin_pol,
            "converged": False,
            "wall_seconds": round(time.perf_counter() - t0, 4),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _extract_worker_cpu(
    task: tuple[str, dict[str, Any], str, str, tuple[float, ...], int],
) -> dict[str, Any]:
    """Process-pool wrapper for CPU fixed-density extraction (1 thread per worker)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sid, sp, basis, auxbasis, omegas, grid_level = task
    return _extract_one_species(
        sid, sp, basis=basis, auxbasis=auxbasis, omegas=omegas, grid_level=grid_level, use_gpu=False
    )


def save_feature_checkpoint(
    path: Path,
    *,
    basis: str,
    auxbasis: str,
    omegas: tuple[str, ...],
    grid_level: int,
    bundle_version: str,
    features: dict[str, dict[str, Any]],
) -> None:
    """Atomically write compact per-species fixed-density feature checkpoint JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "gqc-rxn.m1-fixed-density-features.v1",
        "bundle_version": bundle_version,
        "basis": basis,
        "auxbasis": auxbasis,
        "omegas": list(omegas),
        "srb_etas": list(DEFAULT_SRB_ETAS),
        "d4_dampings": [list(pair) for pair in DEFAULT_D4_DAMPINGS],
        "grid_level": grid_level,
        "features": features,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    tmp.replace(path)


def load_feature_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    """Load an existing feature checkpoint if present."""
    if not path.exists():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")).get("features", {}))


def extract_fixed_density_features(
    bundle: dict[str, Any],
    *,
    basis: str,
    auxbasis: str = "def2-universal-jkfit",
    omegas: tuple[str, ...] = DEFAULT_OMEGAS,
    grid_level: int = 3,
    checkpoint_path: Path,
    use_gpu: bool = False,
    workers: int = 1,
    shard_index: int = 0,
    shard_count: int = 1,
    largest_first: bool = False,
) -> dict[str, dict[str, Any]]:
    """Extract fixed-density features strictly over Train + Val species."""
    _, _, tv_species_ids = select_train_val_data(bundle)
    shard_ids = [sid for i, sid in enumerate(tv_species_ids) if i % shard_count == shard_index]
    features = load_feature_checkpoint(checkpoint_path)
    pending = [
        sid for sid in shard_ids if sid not in features or not features[sid].get("converged")
    ]
    # Sort by atom count (smallest-first for CPU, largest-first for GPU).
    pending.sort(key=lambda s: len(bundle["species"][s]["symbols"]), reverse=largest_first)
    omega_floats = tuple(float(Fraction(w)) for w in omegas)

    print(
        f"[m1_screen.extract] basis={basis} shard={shard_index}/{shard_count} "
        f"total={len(shard_ids)} done={len(shard_ids) - len(pending)} pending={len(pending)} "
        f"gpu={use_gpu} workers={workers}",
        flush=True,
    )

    done_since_save = 0
    if use_gpu or workers <= 1:
        for sid in pending:
            rec = _extract_one_species(
                sid,
                bundle["species"][sid],
                basis=basis,
                auxbasis=auxbasis,
                omegas=omega_floats,
                grid_level=grid_level,
                use_gpu=use_gpu,
            )
            features[sid] = rec
            done_since_save += 1
            if done_since_save >= 20:
                save_feature_checkpoint(
                    checkpoint_path,
                    basis=basis,
                    auxbasis=auxbasis,
                    omegas=omegas,
                    grid_level=grid_level,
                    bundle_version=bundle["version"],
                    features=features,
                )
                ok = sum(1 for v in features.values() if v.get("converged"))
                print(
                    f"[m1_screen.extract] checkpoint {len(features)}/{len(shard_ids)} ({ok} ok)",
                    flush=True,
                )
                done_since_save = 0
    else:
        tasks = [
            (sid, bundle["species"][sid], basis, auxbasis, omega_floats, grid_level)
            for sid in pending
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_extract_worker_cpu, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                features[rec["species_id"]] = rec
                done_since_save += 1
                if done_since_save >= 25:
                    save_feature_checkpoint(
                        checkpoint_path,
                        basis=basis,
                        auxbasis=auxbasis,
                        omegas=omegas,
                        grid_level=grid_level,
                        bundle_version=bundle["version"],
                        features=features,
                    )
                    ok = sum(1 for v in features.values() if v.get("converged"))
                    print(
                        f"[m1_screen.extract] checkpoint {len(features)}/{len(shard_ids)}"
                        f" ({ok} ok)",
                        flush=True,
                    )
                    done_since_save = 0

    save_feature_checkpoint(
        checkpoint_path,
        basis=basis,
        auxbasis=auxbasis,
        omegas=omegas,
        grid_level=grid_level,
        bundle_version=bundle["version"],
        features=features,
    )
    return features


@dataclass(frozen=True, slots=True)
class StepACandidateSummary:
    """Exact rationalized Stage-1 candidate evaluated on fixed-density validation splits."""

    rank: int
    basis: str
    omega: str
    c_x_sr: str
    d4_a1: float
    d4_a2: float
    reg_lambda: float
    c_x: tuple[str, ...]  # Length 6, with c_x[0] == 1 - c_x_sr (exact UEG sum rule)
    c_ss: tuple[str, ...]  # Length 5
    c_os: tuple[str, ...]  # Length 5
    d4_s8: str
    srb_weights: tuple[tuple[float, str], ...]
    selection_score: float
    val_metrics: dict[str, Any]
    train_metrics: dict[str, Any]
    srb_z_exp: float = 1.5


def _reaction_weight(rxn: dict[str, Any]) -> float:
    """Dataset/observable sample weight matching RFC multi-objective balancing."""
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


def _assemble_rxn_arrays(
    rxns: list[dict[str, Any]],
    features: dict[str, dict[str, Any]],
    *,
    omega_idx: int,
    c_x_sr_float: float,
    d4_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Assemble ``(X, y, weights, kept_rxns)`` in kcal/mol for one ``(omega, c_x_sr, d4)``."""
    # Free linear columns (16 + n_srb total):
    #   [0:5]       c_x[1:6]  (x_powers[1:], since c_x[0] = 1 - c_x_sr is fixed by UEG)
    #   [5:10]      c_ss[0:5]
    #   [10:15]     c_os[0:5]
    #   [15]        d4_s8     (s6=1, s9=1 fixed by exact asymptotic London dispersion)
    #   [16:16+k]   srb[0:k]  (1-scale or multi-scale SRB)
    first_conv = next((fd for fd in features.values() if fd.get("converged")), None)
    n_srb = len(first_conv["srb_basis"]) if first_conv is not None else len(DEFAULT_SRB_ETAS)
    n_cols = 5 + 5 + 5 + 1 + n_srb
    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    w_rows: list[float] = []
    kept: list[dict[str, Any]] = []

    c_x_00 = 1.0 - c_x_sr_float

    for rxn in rxns:
        stoich = rxn["stoichiometry"]
        if any(
            str(sid) not in features or not features[str(sid)].get("converged")
            for sid, _coef in stoich
        ):
            continue

        e_fixed_eh = 0.0
        row_eh = np.zeros(n_cols, dtype=np.float64)

        for sid, coef_raw in stoich:
            coef = float(coef_raw)
            f = features[str(sid)]
            xc = np.asarray(f["xc_basis"][omega_idx], dtype=np.float64)
            d4 = f["d4_basis"][d4_idx]
            srb = np.asarray(f["srb_basis"], dtype=np.float64)

            e_hf = c_x_sr_float * float(f["e_k_full"]) + (1.0 - c_x_sr_float) * float(
                f["e_k_lr"][omega_idx]
            )
            e_sp_fixed = (
                float(f["e_base"]) + e_hf + c_x_00 * float(xc[0]) + float(d4[0]) + float(d4[2])
            )
            e_fixed_eh += coef * e_sp_fixed

            row_eh[0:5] += coef * xc[1:6]
            row_eh[5:10] += coef * xc[6:11]
            row_eh[10:15] += coef * xc[11:16]
            row_eh[15] += coef * float(d4[1])
            # Scale SRB basis by 1e-3 so fitted weights are O(1) for Ridge conditioning
            # and exact Fraction rationalization (1e-3 / 1000 = 1e-6 precision in s_srb).
            row_eh[16 : 16 + n_srb] += coef * (1.0e-3 * srb)

        x_rows.append(row_eh * HARTREE_TO_KCAL_MOL)
        y_rows.append(float(rxn["reference_kcal_mol"]) - e_fixed_eh * HARTREE_TO_KCAL_MOL)
        w_rows.append(_reaction_weight(rxn))
        kept.append(rxn)

    return (
        np.asarray(x_rows, dtype=np.float64),
        np.asarray(y_rows, dtype=np.float64),
        np.asarray(w_rows, dtype=np.float64),
        kept,
    )


def _summarize_rxn_errors(rxns: list[dict[str, Any]], errs: np.ndarray) -> dict[str, Any]:
    """Compute per-dataset and RKS/UKS reaction MAE/RMSE statistics in kcal/mol."""
    buckets: dict[str, list[float]] = defaultdict(list)
    for rxn, err in zip(rxns, errs, strict=True):
        ds = rxn["dataset"]
        pol = rxn["spin_policy"]
        obs = rxn["observable"]
        buckets[ds].append(float(err))
        buckets[f"{ds}::{pol}"].append(float(err))
        if ds == "BH9":
            grp = "barrier" if obs in ("barrier_fwd", "barrier_rev") else "re"
            buckets[f"BH9_{grp}"].append(float(err))
            buckets[f"BH9_{grp}::{pol}"].append(float(err))

    summary: dict[str, Any] = {}
    for k, vals in sorted(buckets.items()):
        arr = np.asarray(vals, dtype=np.float64)
        summary[k] = {
            "count": int(len(arr)),
            "mae": round(float(np.mean(np.abs(arr))), 4),
            "rmse": round(float(np.sqrt(np.mean(arr * arr))), 4),
            "md": round(float(np.mean(arr)), 4),
        }
    return summary


def run_step_a_screening(
    bundle: dict[str, Any],
    feature_payload: dict[str, Any],
    *,
    c_x_srs: tuple[str, ...] = DEFAULT_CX_SRS,
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    top_k: int = 3,
    max_denominator: int = 1000,
    srb_z_exp: float | None = None,
) -> dict[str, Any]:
    """Run Step-A bounded weighted Ridge QP sweep and select Top-K exact candidates."""
    train_rxns, val_rxns, _ = select_train_val_data(bundle)
    resolved_z_exp = float(
        srb_z_exp if srb_z_exp is not None else feature_payload.get("srb_z_exp", 1.5)
    )
    if (
        srb_z_exp is not None
        and abs(resolved_z_exp - float(feature_payload.get("srb_z_exp", 1.5))) > 1.0e-12
    ):
        # Recompute analytic SRB basis columns on the fly without re-running SCF.
        sp_map = bundle["species"]
        features = {}
        for sid, fd in feature_payload["features"].items():
            fd_copy = dict(fd)
            if sid in sp_map and fd_copy.get("converged"):
                fd_copy["srb_basis"] = _compute_srb_basis(sp_map[sid], z_exp=resolved_z_exp)
            features[sid] = fd_copy
    else:
        features = feature_payload["features"]
    omegas_str = tuple(feature_payload["omegas"])
    dampings = tuple(tuple(pair) for pair in feature_payload["d4_dampings"])
    basis = str(feature_payload["basis"])
    n_srb = len(DEFAULT_SRB_ETAS)

    # Physical priors (gently regularize toward ωB97M-like smooth low-order enhancement).
    prior = np.array(
        [
            1.0,
            0.25,
            0.0,
            0.0,
            0.0,  # c_x[1:6]
            0.5,
            0.0,
            -1.0,
            0.0,
            0.0,  # c_ss[0:5]
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,  # c_os[0:5]
            0.5,  # d4_s8
            *([0.0] * n_srb),  # srb weights
        ],
        dtype=np.float64,
    )
    # Signed scaled SRB/gCP weights (in units of 1e-3): negative = repulsive BSSE/gCP,
    # positive = attractive SRB bond-length correction; O(1) scale matches XC coefficients.
    lb = np.array(
        [*([-3.0] * 5), *([-6.0] * 5), *([-6.0] * 5), 0.0, *([-20.0] * n_srb)],
        dtype=np.float64,
    )
    ub = np.array(
        [*([3.0] * 5), *([6.0] * 5), *([6.0] * 5), 3.0, *([20.0] * n_srb)],
        dtype=np.float64,
    )

    all_candidates: list[StepACandidateSummary] = []

    for om_idx, om_str in enumerate(omegas_str):
        for cx_str in c_x_srs:
            cx_frac = Fraction(cx_str)
            cx_00_frac = Fraction(1) - cx_frac
            for d4_idx, (a1, a2) in enumerate(dampings):
                x_tr, y_tr, w_tr, kept_tr = _assemble_rxn_arrays(
                    train_rxns,
                    features,
                    omega_idx=om_idx,
                    c_x_sr_float=float(cx_frac),
                    d4_idx=d4_idx,
                )
                x_va, y_va, _, kept_va = _assemble_rxn_arrays(
                    val_rxns,
                    features,
                    omega_idx=om_idx,
                    c_x_sr_float=float(cx_frac),
                    d4_idx=d4_idx,
                )
                if len(kept_tr) == 0 or len(kept_va) == 0:
                    continue

                for lam in lambdas:
                    res = solve_bounded_ridge(
                        x_tr,
                        y_tr,
                        weights_train=w_tr,
                        theta_prior=prior,
                        lower_bounds=lb,
                        upper_bounds=ub,
                        reg_lambda=lam,
                        design_val=x_va,
                        target_val=y_va,
                        max_denominator=max_denominator,
                    )
                    theta_exact = res.theta_exact
                    theta_q = np.array([float(f) for f in theta_exact], dtype=np.float64)
                    theta_q = np.clip(theta_q, lb, ub)
                    tr_metrics = _summarize_rxn_errors(kept_tr, x_tr @ theta_q - y_tr)
                    va_metrics = _summarize_rxn_errors(kept_va, x_va @ theta_q - y_va)

                    bh9_b = va_metrics.get("BH9_barrier", {}).get("mae", 99.0)
                    bh9_re = va_metrics.get("BH9_re", {}).get("mae", 99.0)
                    s66 = va_metrics.get("S66x8", {}).get("mae", 99.0)
                    w4 = va_metrics.get("W4-17", {}).get("mae", 99.0)
                    rse = va_metrics.get("RSE43", {}).get("mae", 99.0)

                    # Anchor-guarded multi-objective selection score (strictly on Val!).
                    anchor_pen = 5.0 * max(0.0, s66 - 0.65) + 1.0 * max(0.0, w4 - 4.0)
                    score = bh9_b + 0.35 * bh9_re + 0.25 * rse + anchor_pen

                    def _fstr(f: Fraction) -> str:
                        return f"{f.numerator}/{f.denominator}"

                    c_x_exact = (_fstr(cx_00_frac), *(_fstr(f) for f in theta_exact[0:5]))
                    c_ss_exact = tuple(_fstr(f) for f in theta_exact[5:10])
                    c_os_exact = tuple(_fstr(f) for f in theta_exact[10:15])
                    d4_s8_exact = _fstr(theta_exact[15])
                    # Undo 1e-3 SRB column scaling into exact rational s_srb = theta / 1000.
                    srb_exact = tuple(
                        (eta, _fstr(theta_exact[16 + k] / 1000))
                        for k, eta in enumerate(DEFAULT_SRB_ETAS)
                    )

                    all_candidates.append(
                        StepACandidateSummary(
                            rank=0,
                            basis=basis,
                            omega=om_str,
                            c_x_sr=cx_str,
                            d4_a1=a1,
                            d4_a2=a2,
                            reg_lambda=lam,
                            c_x=c_x_exact,
                            c_ss=c_ss_exact,
                            c_os=c_os_exact,
                            d4_s8=d4_s8_exact,
                            srb_weights=srb_exact,
                            selection_score=round(float(score), 5),
                            val_metrics=va_metrics,
                            train_metrics=tr_metrics,
                            srb_z_exp=resolved_z_exp,
                        )
                    )

    all_candidates.sort(key=lambda c: c.selection_score)
    # Pick Top-K with distinct (omega, c_x_sr) pairs so SCF replay explores diversity.
    selected: list[StepACandidateSummary] = []
    seen_pairs: set[tuple[str, str]] = set()
    for cand in all_candidates:
        pair = (cand.omega, cand.c_x_sr)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        selected.append(
            StepACandidateSummary(
                **{**asdict(cand), "rank": len(selected) + 1},
            )
        )
        if len(selected) >= top_k:
            break

    return {
        "schema": "gqc-rxn.m1-step-a-screening.v1",
        "bundle_version": bundle["version"],
        "basis": basis,
        "total_grid_evaluated": len(all_candidates),
        "top_candidates": [asdict(c) for c in selected],
        "overall_best_all_grid": [asdict(c) for c in all_candidates[:10]],
    }


def build_pyscf_rxn3c_calculator(
    mol: Any,
    candidate: dict[str, Any],
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    use_gpu: bool = False,
) -> Any:
    """Attach exact ``GQC-Rxn-3c`` custom RSH XC to a PySCF/GPU4PySCF DF-RKS/UKS object."""
    from pyscf import dft

    range_omega = float(Fraction(candidate["omega"]))
    c_x_sr = float(Fraction(candidate["c_x_sr"]))
    c_x = np.array([float(Fraction(v)) for v in candidate["c_x"]], dtype=np.float64)
    c_ss = np.array([float(Fraction(v)) for v in candidate["c_ss"]], dtype=np.float64)
    c_os = np.array([float(Fraction(v)) for v in candidate["c_os"]], dtype=np.float64)

    def _eval_xc(
        xc_code: Any,
        rho: Any,
        spin: int = 0,
        relativity: int = 0,
        deriv: int = 1,
        omega: Any = None,
        verbose: Any = None,
    ) -> tuple[Any, tuple[Any, ...], None, None]:
        eff_omega = range_omega if omega is None else float(omega)
        is_cupy = hasattr(rho, "get") or (
            isinstance(rho, (tuple, list)) and len(rho) > 0 and hasattr(rho[0], "get")
        )
        cp = None
        if is_cupy:
            import cupy as cp  # type: ignore[import-not-found]

            rho_np = tuple(r.get() for r in rho) if isinstance(rho, (tuple, list)) else rho.get()
        else:
            rho_np = rho

        if spin == 0:
            ra = 0.5 * rho_np[0]
            rb = ra
            saa = 0.25 * (rho_np[1] ** 2 + rho_np[2] ** 2 + rho_np[3] ** 2)
            sbb = saa
            ta = 0.5 * rho_np[-1]
            tb = ta
            res = evaluate_b97m_rsh_xc_vxc(
                ra,
                rb,
                saa,
                sbb,
                ta,
                tb,
                omega=eff_omega,
                c_x=c_x,
                c_ss=c_ss,
                c_os=c_os,
                x_powers=RXN3C_X_POWERS,
                ss_powers=RXN3C_SS_POWERS,
                os_powers=RXN3C_OS_POWERS,
            )
            rho_tot = rho_np[0]
            exc = np.where(rho_tot > 1.0e-13, res["e_xc"] / np.maximum(rho_tot, 1.0e-30), 0.0)
            vxc = (res["vrho_a"], 0.5 * res["vsigma_aa"], None, res["vtau_a"])
            if cp is not None:
                return (
                    cp.asarray(exc),
                    (cp.asarray(vxc[0]), cp.asarray(vxc[1]), None, cp.asarray(vxc[3])),
                    None,
                    None,
                )
            return exc, vxc, None, None

        rho_a, rho_b = rho_np
        ra, rb = rho_a[0], rho_b[0]
        saa = rho_a[1] ** 2 + rho_a[2] ** 2 + rho_a[3] ** 2
        sbb = rho_b[1] ** 2 + rho_b[2] ** 2 + rho_b[3] ** 2
        ta, tb = rho_a[-1], rho_b[-1]
        res = evaluate_b97m_rsh_xc_vxc(
            ra,
            rb,
            saa,
            sbb,
            ta,
            tb,
            omega=eff_omega,
            c_x=c_x,
            c_ss=c_ss,
            c_os=c_os,
            x_powers=RXN3C_X_POWERS,
            ss_powers=RXN3C_SS_POWERS,
            os_powers=RXN3C_OS_POWERS,
        )
        rho_tot = ra + rb
        exc = np.where(rho_tot > 1.0e-13, res["e_xc"] / np.maximum(rho_tot, 1.0e-30), 0.0)
        vrho = np.stack([res["vrho_a"], res["vrho_b"]], axis=-1)
        vsigma = np.stack([res["vsigma_aa"], np.zeros_like(ra), res["vsigma_bb"]], axis=-1)
        vtau = np.stack([res["vtau_a"], res["vtau_b"]], axis=-1)
        if cp is not None:
            return (
                cp.asarray(exc),
                (cp.asarray(vrho), cp.asarray(vsigma), None, cp.asarray(vtau)),
                None,
                None,
            )
        return exc, (vrho, vsigma, None, vtau), None, None

    if use_gpu:
        import cupy as cp  # type: ignore[import-not-found]
        from gpu4pyscf.dft import rks as gpu_rks
        from gpu4pyscf.dft import uks as gpu_uks
        from pyscf.dft import xc_deriv

        mf = (gpu_rks.RKS if mol.spin == 0 else gpu_uks.UKS)(mol).density_fit(auxbasis=auxbasis)
        mf.xc = "HYB_MGGA_XC_WB97M_V"
        mf.do_nlc = lambda: False

        def _gpu_eval_xc_eff(
            xc_code: Any,
            rho: Any,
            deriv: int = 1,
            omega: Any = None,
            xctype: Any = None,
            verbose: Any = None,
            spin: Any = None,
            work: Any = None,
        ) -> tuple[Any, Any, None, None]:
            if spin is None:
                spin = 1 if (rho.ndim >= 2 and rho.shape[0] == 2) else 0
            rho_np = rho.get() if hasattr(rho, "get") else np.asarray(rho)
            exc, vxc_raw, _, _ = _eval_xc(xc_code, rho_np, spin=int(spin), deriv=deriv, omega=omega)
            vxc_eff = xc_deriv.transform_vxc(rho_np, vxc_raw, "MGGA", int(spin))
            return cp.asarray(exc), cp.asarray(vxc_eff), None, None

        mf._numint.eval_xc_eff = _gpu_eval_xc_eff
        mf._numint.rsh_and_hybrid_coeff = lambda xc_code, spin=0: (range_omega, 1.0, c_x_sr)
        mf._numint._xc_type = lambda xc_code: "MGGA"
    else:
        mf = (dft.RKS if mol.spin == 0 else dft.UKS)(mol).density_fit(auxbasis=auxbasis)
        # PySCF RSH convention: rsh=(omega, alpha=c_LR, beta=c_SR - c_LR), hyb=c_SR.
        mf.define_xc_(_eval_xc, xctype="MGGA", hyb=c_x_sr, rsh=(range_omega, 1.0, c_x_sr - 1.0))
        mf._numint.libxc.is_hybrid_xc = lambda *args, **kwargs: True
    mf.grids.level = grid_level
    mf.conv_tol = 1.0e-9
    mf.max_cycle = 120
    return mf


def _run_scf_with_safe_fallback(mf: Any, dm0: np.ndarray | None = None) -> float:
    """Run SCF with damped/level-shifted DIIS fallback (avoids ``newton()`` fxc=None hangs)."""
    e_elec = float(mf.kernel(dm0=dm0))
    if not mf.converged:
        dm_last = mf.make_rdm1()
        mf.level_shift = 0.3
        mf.damp = 0.5
        mf.diis_space = 12
        mf.max_cycle = 150
        e_elec = float(mf.kernel(dm0=dm_last))
        if mf.converged:
            # Remove level shift and refine cleanly to exact stationary density.
            dm_shift = mf.make_rdm1()
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.max_cycle = 80
            e_elec = float(mf.kernel(dm0=dm_shift))
    return e_elec


def evaluate_rxn3c_energy_and_forces(
    sp: dict[str, Any],
    candidate: dict[str, Any],
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    compute_forces: bool = False,
    use_gpu: bool = False,
) -> tuple[float, np.ndarray | None, bool]:
    """Evaluate total self-consistent ``GQC-Rxn-3c`` energy (Eh) and optional forces (Eh/bohr)."""
    if use_gpu and compute_forces:
        # gpu4pyscf.grad.rks.get_exc_full_response instantiates a fresh NumInt()
        # that ignores instance-level eval_xc_eff hooks; keep GPU path energy-only.
        raise NotImplementedError(
            "Custom GQC-Rxn-3c forces with grid_response=True require CPU PySCF (use_gpu=False)"
        )

    mol = _species_to_pyscf_mol(sp, basis=str(candidate["basis"]))
    mf = build_pyscf_rxn3c_calculator(
        mol, candidate, auxbasis=auxbasis, grid_level=grid_level, use_gpu=use_gpu
    )
    e_elec = _run_scf_with_safe_fallback(mf)

    # D4 energy and optional analytic gradient (supports pyscf.dispersion or standalone dftd4).
    s8 = float(Fraction(candidate["d4_s8"]))
    a1 = float(candidate["d4_a1"])
    a2 = float(candidate["d4_a2"])
    z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
    coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
    try:
        from pyscf.dispersion import dftd4

        d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
        d4.set_param(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2)
        d4_res = d4.get_dispersion(grad=compute_forces)
    except ModuleNotFoundError:
        from dftd4.interface import DampingParam, DispersionModel

        model = DispersionModel(z.astype(np.int32), coords_bohr, charge=float(sp.get("charge", 0)))
        d4_res = model.get_dispersion(
            DampingParam(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2),
            grad=compute_forces,
        )
    e_d4 = float(d4_res["energy"])

    # Smooth pairwise SRB energy and analytic forces.
    z_exp = float(candidate.get("srb_z_exp", 1.5))
    z_mode = str(candidate.get("srb_z_mode", "z_eff"))
    e_srb = 0.0
    f_srb = np.zeros((len(z), 3), dtype=np.float64)
    for eta, s_str in candidate["srb_weights"]:
        s_val = float(Fraction(s_str))
        if s_val == 0.0:
            continue
        es, fs = srb_energy_and_forces(
            z, coords_bohr, SRBParams(s_srb=s_val, eta=float(eta), z_exp=z_exp, z_mode=z_mode)
        )
        e_srb += es
        f_srb += fs

    e_tot = e_elec + e_d4 + e_srb
    if not compute_forces:
        return e_tot, None, bool(mf.converged)

    grad_obj = mf.nuc_grad_method()
    grad_obj.grid_response = True
    g_elec = grad_obj.kernel()
    if hasattr(g_elec, "get"):
        g_elec = g_elec.get()
    g_d4 = np.asarray(d4_res["gradient"], dtype=np.float64)
    forces = -np.asarray(g_elec, dtype=np.float64) - g_d4 + f_srb
    return e_tot, forces, bool(mf.converged)


def verify_analytic_vs_fd_forces(
    sp: dict[str, Any],
    candidate: dict[str, Any],
    *,
    step_bohr: float = 1.0e-4,
    grid_level: int = 4,
) -> float:
    """Return max |F_analytic - F_central_FD| (Eh/bohr) for M1 force gate verification."""
    _, f_ana, conv = evaluate_rxn3c_energy_and_forces(
        sp, candidate, grid_level=grid_level, compute_forces=True, use_gpu=False
    )
    if not conv or f_ana is None:
        raise RuntimeError("SCF did not converge during analytic force verification")

    coords_ang = np.asarray(sp["coords_angstrom"], dtype=np.float64)
    step_ang = step_bohr / ANGSTROM_TO_BOHR
    f_fd = np.zeros_like(f_ana)
    for atom_i in range(len(coords_ang)):
        for axis in range(3):
            sp_p = dict(sp)
            cp = coords_ang.copy()
            cp[atom_i, axis] += step_ang
            sp_p["coords_angstrom"] = cp.tolist()
            ep, _, _ = evaluate_rxn3c_energy_and_forces(
                sp_p, candidate, grid_level=grid_level, compute_forces=False, use_gpu=False
            )

            sp_m = dict(sp)
            cm = coords_ang.copy()
            cm[atom_i, axis] -= step_ang
            sp_m["coords_angstrom"] = cm.tolist()
            em, _, _ = evaluate_rxn3c_energy_and_forces(
                sp_m, candidate, grid_level=grid_level, compute_forces=False, use_gpu=False
            )
            f_fd[atom_i, axis] = -(ep - em) / (2.0 * step_bohr)
    return float(np.max(np.abs(f_ana - f_fd)))


def _replay_worker(
    task: tuple[str, dict[str, Any], dict[str, Any], str, int],
) -> tuple[str, float | None, bool, float, str]:
    """Process-pool worker for self-consistent validation replay."""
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


def replay_candidate_scf(
    bundle: dict[str, Any],
    candidate: dict[str, Any],
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    workers: int = 16,
    use_gpu: bool = False,
) -> dict[str, Any]:
    """Run full self-consistent SCF replay strictly on validation species/reactions."""
    _, val_rxns, _ = select_train_val_data(bundle)
    # Schedule largest molecules first to eliminate worker-pool tail latency.
    val_species_ids = sorted(
        {str(sid) for rxn in val_rxns for sid, _coef in rxn["stoichiometry"]},
        key=lambda s: -len(bundle["species"][s]["symbols"]),
    )
    tasks = [
        (sid, bundle["species"][sid], candidate, auxbasis, grid_level) for sid in val_species_ids
    ]

    energies: dict[str, float] = {}
    conv_counts = {"rks": [0, 0], "uks": [0, 0]}
    total_wall = 0.0
    done = 0

    def _record(sid: str, e_tot: float | None, conv: bool, wall: float, pol: str) -> None:
        nonlocal total_wall, done
        conv_counts[pol][1] += 1
        total_wall += wall
        done += 1
        if conv and e_tot is not None:
            conv_counts[pol][0] += 1
            energies[sid] = e_tot
        if done % 50 == 0 or done == len(tasks):
            print(
                f"[m1_replay rank={candidate.get('rank')}] {done}/{len(tasks)} "
                f"(rks={conv_counts['rks'][0]}/{conv_counts['rks'][1]}, "
                f"uks={conv_counts['uks'][0]}/{conv_counts['uks'][1]})",
                flush=True,
            )

    if use_gpu:
        for sid, sp, cand, ab, gl in tasks:
            pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
            t0 = time.perf_counter()
            try:
                e_tot, _, conv = evaluate_rxn3c_energy_and_forces(
                    sp, cand, auxbasis=ab, grid_level=gl, compute_forces=False, use_gpu=True
                )
                _record(sid, e_tot if conv else None, conv, time.perf_counter() - t0, pol)
            except Exception:
                _record(sid, None, False, time.perf_counter() - t0, pol)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_replay_worker, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                _record(*fut.result())

    kept_val: list[dict[str, Any]] = []
    errs: list[float] = []
    for rxn in val_rxns:
        if any(str(sid) not in energies for sid, _coef in rxn["stoichiometry"]):
            continue
        e_rxn = (
            sum(float(coef) * energies[str(sid)] for sid, coef in rxn["stoichiometry"])
            * HARTREE_TO_KCAL_MOL
        )
        errs.append(e_rxn - float(rxn["reference_kcal_mol"]))
        kept_val.append(rxn)

    return {
        "rank": candidate.get("rank"),
        "basis": candidate["basis"],
        "omega": candidate["omega"],
        "c_x_sr": candidate["c_x_sr"],
        "val_species_total": len(val_species_ids),
        "scf_convergence": {
            pol: {
                "converged": c[0],
                "total": c[1],
                "rate": round(c[0] / c[1], 6) if c[1] else 1.0,
            }
            for pol, c in conv_counts.items()
        },
        "total_species_cpu_seconds": round(total_wall, 2),
        "val_metrics": _summarize_rxn_errors(kept_val, np.asarray(errs, dtype=np.float64)),
        "val_species_energies": energies,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="M1-2 Step-A screening and SCF replay driver")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract fixed-density Train+Val features")
    p_ext.add_argument("--bundle", type=Path, required=True)
    p_ext.add_argument("--basis", type=str, default="def2-svp")
    p_ext.add_argument("--auxbasis", type=str, default="def2-universal-jkfit")
    p_ext.add_argument("--grid-level", type=int, default=3)
    p_ext.add_argument("--checkpoint", type=Path, required=True)
    p_ext.add_argument("--use-gpu", action="store_true")
    p_ext.add_argument("--largest-first", action="store_true")
    p_ext.add_argument("--workers", type=int, default=1)
    p_ext.add_argument("--shard-index", type=int, default=0)
    p_ext.add_argument("--shard-count", type=int, default=1)
    p_ext.add_argument(
        "--omegas",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of exact rational omega values (e.g. 3/10) for faster extraction.",
    )

    p_mrg = sub.add_parser("merge", help="Merge feature shards into one compact file")
    p_mrg.add_argument("--shards", type=Path, nargs="+", required=True)
    p_mrg.add_argument("--out", type=Path, required=True)

    p_scr = sub.add_parser("screen", help="Run Step-A bounded weighted Ridge QP sweep")
    p_scr.add_argument("--bundle", type=Path, required=True)
    p_scr.add_argument("--features", type=Path, required=True)
    p_scr.add_argument("--out", type=Path, required=True)
    p_scr.add_argument("--top-k", type=int, default=3)
    p_scr.add_argument(
        "--srb-z-exp",
        type=float,
        default=None,
        help="Optional override for SRB nuclear-charge exponent z_exp (default: 1.5).",
    )

    p_rep = sub.add_parser("replay", help="Run full self-consistent SCF replay on Top-K Val splits")
    p_rep.add_argument("--bundle", type=Path, required=True)
    p_rep.add_argument("--screen-json", type=Path, required=True)
    p_rep.add_argument("--out", type=Path, required=True)
    p_rep.add_argument("--workers", type=int, default=32)
    p_rep.add_argument("--grid-level", type=int, default=3)
    p_rep.add_argument("--use-gpu", action="store_true")
    p_rep.add_argument("--max-candidates", type=int, default=3)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "extract":
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        extract_fixed_density_features(
            bundle,
            basis=args.basis,
            auxbasis=args.auxbasis,
            omegas=tuple(args.omegas) if args.omegas else DEFAULT_OMEGAS,
            grid_level=args.grid_level,
            checkpoint_path=args.checkpoint,
            use_gpu=args.use_gpu,
            largest_first=args.largest_first,
            workers=args.workers,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )
        return 0

    if args.cmd == "merge":
        merged: dict[str, Any] | None = None
        all_feats: dict[str, dict[str, Any]] = {}
        for spath in args.shards:
            payload = json.loads(spath.read_text(encoding="utf-8"))
            if merged is None:
                merged = dict(payload)
            all_feats.update(payload.get("features", {}))
        assert merged is not None
        merged["features"] = all_feats
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(merged, separators=(",", ":"), sort_keys=True) + "\n")
        ok = sum(1 for v in all_feats.values() if v.get("converged"))
        print(f"Merged {len(all_feats)} species ({ok} converged) -> {args.out}")
        return 0

    if args.cmd == "screen":
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        feat_payload = json.loads(args.features.read_text(encoding="utf-8"))
        out = run_step_a_screening(bundle, feat_payload, top_k=args.top_k, srb_z_exp=args.srb_z_exp)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        for cand in out["top_candidates"]:
            vm = cand["val_metrics"]
            print(
                f"Rank {cand['rank']}: omega={cand['omega']} cx_sr={cand['c_x_sr']} "
                f"lam={cand['reg_lambda']:.0e} | "
                f"BH9_bar={vm.get('BH9_barrier', {}).get('mae')} "
                f"(RKS={vm.get('BH9_barrier::rks', {}).get('mae')}, "
                f"UKS={vm.get('BH9_barrier::uks', {}).get('mae')}) "
                f"S66x8={vm.get('S66x8', {}).get('mae')} "
                f"W4-17={vm.get('W4-17', {}).get('mae')} "
                f"RSE43={vm.get('RSE43', {}).get('mae')}"
            )
        return 0

    if args.cmd == "replay":
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        screen = json.loads(args.screen_json.read_text(encoding="utf-8"))
        replays = []
        candidates = (screen.get("top_candidates") or screen.get("overall_best_all_grid", []))[
            : args.max_candidates
        ]
        for cand in candidates:
            rep = replay_candidate_scf(
                bundle,
                cand,
                grid_level=args.grid_level,
                workers=args.workers,
                use_gpu=args.use_gpu,
            )
            replays.append(rep)
            vm = rep["val_metrics"]
            print(
                f"[Replay Rank {rep['rank']}] BH9_bar={vm.get('BH9_barrier', {}).get('mae')} "
                f"S66x8={vm.get('S66x8', {}).get('mae')} W4-17={vm.get('W4-17', {}).get('mae')} "
                f"RKS_conv={rep['scf_convergence']['rks']['rate']:.4f} "
                f"UKS_conv={rep['scf_convergence']['uks']['rate']:.4f}",
                flush=True,
            )
            out = {
                "schema": "gqc-rxn.m1-scf-replay.v1",
                "bundle_version": bundle["version"],
                "basis": screen["basis"],
                "replays": replays,
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
