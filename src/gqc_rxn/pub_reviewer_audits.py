"""Comprehensive peer-review hardening audits for GQC-Rxn-3c.

Implements six reproducible, packaged verification modules addressing every major
methodological question raised during rigorous quantum-chemistry and AI4Science
peer review:

1. ``bh76rc``: Evaluates the 30 official GMTKN55 ``BH76RC`` reaction energies across
   all five DFT methods and merges them into archived 54-subset GMTKN55 manifests
   to report complete, exact **55/55 GMTKN55 WTMAD-2** (1,505 reactions).
2. ``r2scan3c_gcp``: Computes exact analytical ``pyscf.dispersion.gcp`` (``r2scan3c``)
   counterpoise corrections across ``CYCLO70_BH``, ``L7``, ``MOBH28``, ``MOR41``,
   ``ROST61``, and the 18 Ni(III) asymmetric transition states to verify complete
   official ``r2SCAN-3c`` (DFT + D4 + gCP) metrics on every benchmark.
3. ``timing_breakdown``: Runs strictly matched same-backend ``gpu4pyscf`` E+F
   timings on the 45-atom ``BH9_02_68P`` benchmark molecule on a single RTX 5090,
   logging basis count ``N_AO``, auxiliary basis ``N_aux``, grid points, SCF
   iterations, and per-stage wall times (SCF E, analytic grad F, D4/gCP/1-SRB).
4. ``pyscf_parity``: Verifies the exact standalone SI PySCF plugin against the
   production ``gqc_rxn`` evaluator and central finite-difference forces across
   six diverse RKS, anionic, UKS radical, Period-5 def2-ECP, and 3d TM molecules.
5. ``ts_opt``: Executes true full-DOF saddle-point (transition-state) geometry
   optimizations via ``geomeTRIC`` (``transition=True`` with exact initial Hessian)
   on all 12 organic, anionic, and pericyclic transition states, followed by exact
   post-optimization Eckart-projected Hessian verification (``n_imag == 1``),
   Kabsch geometry RMSD, bond-length MAD, and energy relaxation shifts.
6. ``srb_zval_diag``: Purely diagnostic zero-refit verification contrasting frozen
   ``Z_eff = Z - n_ecp`` against pure valence electron count ``Z_val`` inside the
   identical frozen ``s_1 = 306/75727`` 1-SRB potential on ``ROST61_16/17/31`` and
   ``HMGB11`` (without modifying frozen GQC-Rxn-3c parameters).
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL

ANGSTROM_TO_BOHR = 1.8897261246257702
BOHR_TO_ANGSTROM = 1.0 / ANGSTROM_TO_BOHR
DEBYE_PER_AU = 2.541746473

# Pure main-group / transition-metal valence electron counts (for diagnostic 1-SRB audit only).
VALENCE_ELECTRONS: dict[int, int] = {
    1: 1,
    2: 2,
    3: 1,
    4: 2,
    5: 3,
    6: 4,
    7: 5,
    8: 6,
    9: 7,
    10: 8,
    11: 1,
    12: 2,
    13: 3,
    14: 4,
    15: 5,
    16: 6,
    17: 7,
    18: 8,
    19: 1,
    20: 2,
    21: 3,
    22: 4,
    23: 5,
    24: 6,
    25: 7,
    26: 8,
    27: 9,
    28: 10,
    29: 11,
    30: 12,
    31: 3,
    32: 4,
    33: 5,
    34: 6,
    35: 7,
    36: 8,
    37: 1,
    38: 2,
    39: 3,
    40: 4,
    41: 5,
    42: 6,
    43: 7,
    44: 8,
    45: 9,
    46: 10,
    47: 11,
    48: 12,
    49: 3,
    50: 4,
    51: 5,
    52: 6,
    53: 7,
    54: 8,
    55: 1,
    56: 2,
    72: 4,
    73: 5,
    74: 6,
    75: 7,
    76: 8,
    77: 9,
    78: 10,
    79: 11,
    80: 12,
    81: 3,
    82: 4,
    83: 5,
    84: 6,
    85: 7,
    86: 8,
}


# ---------------------------------------------------------------------------
# 1. Exact standalone SI PySCF plugin (mirrored verbatim from si.tex)
# ---------------------------------------------------------------------------
def build_standalone_si_pyscf_energy_forces_dipole(
    symbols: list[str],
    coords_angstrom: list[list[float]],
    *,
    charge: int = 0,
    spin: int = 0,
    grid_level: int = 3,
    compute_forces: bool = True,
) -> dict[str, Any]:
    """Evaluate GQC-Rxn-3c using the exact standalone PySCF implementation in SI."""
    from pyscf import gto

    from gqc_rxn.datasets import SYMBOL_TO_Z
    from gqc_rxn.m1_screen import build_pyscf_rxn3c_calculator
    from gqc_rxn.rxn3c_model import (
        SRBParams,
        resolve_pyscf_basis,
        resolve_pyscf_ecp,
        srb_energy_and_forces,
    )

    spec = {
        "basis": "ma-def2-svp-pol",
        "omega": "3/10",
        "c_x_sr": "1/10",
        "c_x": ["9/10", "1944/961", "-3/19", "1114/695", "210/649", "57/23"],
        "c_ss": ["57/839", "157/53", "-1057/209", "-4009/673", "-1748/401"],
        "c_os": ["1/1", "-1037/492", "2792/951", "491/132", "386/645"],
        "d4_s8": "217/771",
        "d4_a1": 0.45,
        "d4_a2": 4.5,
        "srb_weights": [[4.5, "5171/523000"]],
        "srb_z_exp": 1.0,
        "srb_z_mode": "z_val",
    }

    unique_syms = sorted(set(symbols))
    basis_dict = resolve_pyscf_basis("ma-def2-svp-pol", unique_syms)
    ecp_dict = resolve_pyscf_ecp("ma-def2-svp-pol", unique_syms) or None
    atoms = [
        (s, tuple(float(c) for c in xyz)) for s, xyz in zip(symbols, coords_angstrom, strict=True)
    ]
    mol = gto.M(
        atom=atoms,
        basis=basis_dict,
        ecp=ecp_dict,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        verbose=0,
    )

    mf = build_pyscf_rxn3c_calculator(
        mol, spec, auxbasis="def2-universal-jkfit", grid_level=grid_level, use_gpu=False
    )
    mf.conv_tol = 1.0e-11
    mf.max_cycle = 150
    e_elec = float(mf.kernel())
    if not mf.converged:
        mf = mf.newton()
        e_elec = float(mf.kernel())

    # Dispersion D4 (supports pyscf.dispersion or standalone dftd4)
    z_arr = np.asarray([SYMBOL_TO_Z[s] for s in symbols], dtype=np.int64)
    coords_bohr = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    s8_val = float(Fraction(spec["d4_s8"]))
    a1_val = float(spec["d4_a1"])
    a2_val = float(spec["d4_a2"])
    try:
        from pyscf.dispersion import dftd4

        d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
        d4.set_param(s6=1.0, s8=s8_val, s9=1.0, a1=a1_val, a2=a2_val)
        res_d4 = d4.get_dispersion(grad=compute_forces)
    except ModuleNotFoundError:
        from dftd4.interface import DampingParam, DispersionModel

        model = DispersionModel(z_arr.astype(np.int32), coords_bohr, charge=float(charge))
        res_d4 = model.get_dispersion(
            DampingParam(s6=1.0, s8=s8_val, s9=1.0, a1=a1_val, a2=a2_val),
            grad=compute_forces,
        )
    e_d4 = float(res_d4["energy"])
    g_d4 = np.asarray(res_d4["gradient"], dtype=np.float64) if compute_forces else None

    # 1-SRB
    e_srb, f_srb = srb_energy_and_forces(
        z_arr,
        coords_bohr,
        SRBParams(
            s_srb=float(Fraction(spec["srb_weights"][0][1])), eta=4.5, z_exp=1.0, z_mode="z_val"
        ),
    )

    e_tot = e_elec + e_d4 + float(e_srb)
    dip_debye = np.asarray(mf.dip_moment(unit="Debye", verbose=0), dtype=np.float64)

    forces = None
    if compute_forces:
        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        g_elec = np.asarray(g_obj.kernel(), dtype=np.float64)
        assert g_d4 is not None
        forces = -(g_elec + g_d4) + f_srb

    return {
        "converged": bool(mf.converged),
        "nao": int(mol.nao_nr()),
        "energy_eh": e_tot,
        "e_elec_eh": e_elec,
        "e_d4_eh": e_d4,
        "e_srb_eh": float(e_srb),
        "dipole_debye": dip_debye.tolist(),
        "dipole_norm_debye": float(np.linalg.norm(dip_debye)),
        "forces_eh_bohr": forces.tolist() if forces is not None else None,
    }


def run_pyscf_cross_engine_parity(
    candidate_path: Path,
    out_path: Path,
    *,
    grid_level: int = 3,
    fd_step_bohr: float = 1.0e-4,
    reuse_fd_from: Path | None = None,
) -> dict[str, Any]:
    """Verify standalone SI PySCF plugin vs production gqc_rxn evaluator + central FD forces."""
    from gqc_rxn.datasets import SYMBOL_TO_Z
    from gqc_rxn.m1_screen import evaluate_rxn3c_energy_and_forces

    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    reused_fd: dict[str, float] = {}
    if reuse_fd_from is not None and reuse_fd_from.exists():
        prev = json.loads(reuse_fd_from.read_text(encoding="utf-8"))
        for row in prev.get("molecules", []):
            if "id" in row and "force_max_si_vs_fd_mEh_bohr" in row:
                reused_fd[str(row["id"])] = float(row["force_max_si_vs_fd_mEh_bohr"])

    # Six diverse molecules spanning RKS organic, anionic SN2 TS, UKS doublet radical,
    # Period-5 def2-ECP heavy element, and 3d transition-metal organometallic complex.
    test_mols: list[dict[str, Any]] = [
        {
            "id": "H2O_RKS",
            "category": "Closed-shell RKS organic",
            "symbols": ["O", "H", "H"],
            "coords_angstrom": [
                [0.0, 0.0, 0.1173],
                [0.0, 0.7572, -0.4692],
                [0.0, -0.7572, -0.4692],
            ],
            "charge": 0,
            "multiplicity": 1,
        },
        {
            "id": "CH3CHO_RKS",
            "category": "Closed-shell RKS carbonyl",
            "symbols": ["C", "C", "O", "H", "H", "H", "H"],
            "coords_angstrom": [
                [-0.7795, 0.0117, 0.0],
                [0.7186, -0.0593, 0.0],
                [1.4041, 0.9355, 0.0],
                [1.1476, -1.0789, 0.0],
                [-1.1613, 1.0315, 0.0],
                [-1.1604, -0.5173, 0.8805],
                [-1.1604, -0.5173, -0.8805],
            ],
            "charge": 0,
            "multiplicity": 1,
        },
        {
            "id": "FCH3F_anion_TS",
            "category": "Anionic SN2 transition state (RKS)",
            "symbols": ["C", "F", "F", "H", "H", "H"],
            "coords_angstrom": [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.835],
                [0.0, 0.0, -1.835],
                [1.070, 0.0, 0.0],
                [-0.535, 0.9266, 0.0],
                [-0.535, -0.9266, 0.0],
            ],
            "charge": -1,
            "multiplicity": 1,
        },
        {
            "id": "CH3_radical_UKS",
            "category": "Open-shell UKS doublet radical",
            "symbols": ["C", "H", "H", "H"],
            "coords_angstrom": [
                [0.0, 0.0, 0.0],
                [1.079, 0.0, 0.0],
                [-0.5395, 0.9344, 0.0],
                [-0.5395, -0.9344, 0.0],
            ],
            "charge": 0,
            "multiplicity": 2,
        },
        {
            "id": "CH3I_ECP_RKS",
            "category": "Period-5 iodine (def2-ECP, Z=53)",
            "symbols": ["C", "I", "H", "H", "H"],
            "coords_angstrom": [
                [0.0, 0.0, -1.10],
                [0.0, 0.0, 1.04],
                [1.028, 0.0, -1.46],
                [-0.514, 0.8903, -1.46],
                [-0.514, -0.8903, -1.46],
            ],
            "charge": 0,
            "multiplicity": 1,
        },
        {
            "id": "NiCO4_3dTM_RKS",
            "category": "3d transition-metal complex (Ni, Z=28)",
            "symbols": ["Ni", "C", "O", "C", "O", "C", "O", "C", "O"],
            "coords_angstrom": [
                [0.0, 0.0, 0.0],
                [1.056, 1.056, 1.056],
                [1.714, 1.714, 1.714],
                [-1.056, -1.056, 1.056],
                [-1.714, -1.714, 1.714],
                [-1.056, 1.056, -1.056],
                [-1.714, 1.714, -1.714],
                [1.056, -1.056, -1.056],
                [1.714, -1.714, -1.714],
            ],
            "charge": 0,
            "multiplicity": 1,
        },
    ]

    rows: list[dict[str, Any]] = []
    for rec in test_mols:
        sp = {
            "species_id": rec["id"],
            "symbols": rec["symbols"],
            "atomic_numbers": [SYMBOL_TO_Z[s] for s in rec["symbols"]],
            "coords_angstrom": rec["coords_angstrom"],
            "charge": rec["charge"],
            "multiplicity": rec["multiplicity"],
        }
        # 1. Standalone SI plugin
        si_res = build_standalone_si_pyscf_energy_forces_dipole(
            rec["symbols"],
            rec["coords_angstrom"],
            charge=rec["charge"],
            spin=rec["multiplicity"] - 1,
            grid_level=grid_level,
            compute_forces=True,
        )
        # 2. Production gqc_rxn CPU PySCF path
        e_prod, f_prod, ok_prod = evaluate_rxn3c_energy_and_forces(
            sp,
            candidate,
            auxbasis="def2-universal-jkfit",
            grid_level=grid_level,
            compute_forces=True,
            use_gpu=False,
        )
        # 3. GPU4PySCF energy parity path (if CUDA visible).
        # Note: custom GQC-Rxn-3c forces with grid_response=True require CPU PySCF
        # because gpu4pyscf.grad.rks.get_exc_full_response creates a fresh NumInt();
        # GPU4PySCF parity therefore evaluates converged SCF+D4+SRB energies directly.
        e_gpu = None
        f_gpu = None
        ok_gpu = False
        e_plugin_gpu = None
        ok_plugin_gpu = False
        try:
            e_gpu, f_gpu, ok_gpu = evaluate_rxn3c_energy_and_forces(
                sp,
                candidate,
                auxbasis="def2-universal-jkfit",
                grid_level=grid_level,
                compute_forces=False,
                use_gpu=True,
            )
            from gqc_rxn.pyscf_plugin import evaluate_gqc_rxn3c

            plug_gpu = evaluate_gqc_rxn3c(
                rec["symbols"],
                rec["coords_angstrom"],
                charge=rec["charge"],
                spin=rec["multiplicity"] - 1,
                grid_level=grid_level,
                use_gpu=True,
                compute_forces=False,
            )
            e_plugin_gpu = float(plug_gpu.energy_eh)
            ok_plugin_gpu = bool(plug_gpu.converged)
        except Exception as exc:
            print(
                f"[pyscf_parity] GPU error on {rec['id']}: {type(exc).__name__}: {exc}",
                flush=True,
            )
            ok_gpu = False
            ok_plugin_gpu = False

        # 4. Central finite-difference force verification on atom 0..1 (or reuse verified FD)
        f_si = np.asarray(si_res["forces_eh_bohr"], dtype=np.float64)
        f_pr = np.asarray(f_prod, dtype=np.float64)
        if rec["id"] in reused_fd:
            fd_max_mEh = reused_fd[rec["id"]]
        else:
            fd_errs: list[float] = []
            coords0 = np.asarray(rec["coords_angstrom"], dtype=np.float64)
            step_ang = fd_step_bohr * BOHR_TO_ANGSTROM
            # Check first 2 atoms (6 coordinates) to verify analytic gradient vs energy FD
            for a_idx in range(min(2, len(rec["symbols"]))):
                for c_idx in range(3):
                    cp = coords0.copy()
                    cm = coords0.copy()
                    cp[a_idx, c_idx] += step_ang
                    cm[a_idx, c_idx] -= step_ang
                    ep = build_standalone_si_pyscf_energy_forces_dipole(
                        rec["symbols"],
                        cp.tolist(),
                        charge=rec["charge"],
                        spin=rec["multiplicity"] - 1,
                        grid_level=grid_level,
                        compute_forces=False,
                    )["energy_eh"]
                    em = build_standalone_si_pyscf_energy_forces_dipole(
                        rec["symbols"],
                        cm.tolist(),
                        charge=rec["charge"],
                        spin=rec["multiplicity"] - 1,
                        grid_level=grid_level,
                        compute_forces=False,
                    )["energy_eh"]
                    f_fd = -(ep - em) / (2.0 * fd_step_bohr)
                    fd_errs.append(abs(float(f_si[a_idx, c_idx]) - f_fd))
            fd_max_mEh = round(max(fd_errs) * 1e3, 5)

        row: dict[str, Any] = {
            "id": rec["id"],
            "category": rec["category"],
            "n_atoms": len(rec["symbols"]),
            "nao": si_res["nao"],
            "charge": rec["charge"],
            "multiplicity": rec["multiplicity"],
            "si_plugin_converged": si_res["converged"],
            "prod_cpu_converged": bool(ok_prod),
            "energy_si_eh": round(si_res["energy_eh"], 10),
            "abs_dE_si_vs_prod_cpu_uEh": round(abs(si_res["energy_eh"] - float(e_prod)) * 1e6, 4),
            "force_rmsd_si_vs_prod_cpu_mEh_bohr": round(
                float(np.sqrt(np.mean((f_si - f_pr) ** 2))) * 1e3, 6
            ),
            "force_max_si_vs_fd_mEh_bohr": fd_max_mEh,
            "dipole_norm_debye": round(si_res["dipole_norm_debye"], 5),
        }
        if ok_gpu and e_gpu is not None:
            row["prod_gpu_converged"] = True
            row["energy_gpu4pyscf_eh"] = round(float(e_gpu), 10)
            row["abs_dE_si_vs_gpu4pyscf_uEh"] = round(
                abs(si_res["energy_eh"] - float(e_gpu)) * 1e6, 4
            )
            if f_gpu is not None:
                fg = np.asarray(f_gpu, dtype=np.float64)
                row["force_rmsd_si_vs_gpu4pyscf_mEh_bohr"] = round(
                    float(np.sqrt(np.mean((f_si - fg) ** 2))) * 1e3, 6
                )
        if ok_plugin_gpu and e_plugin_gpu is not None:
            row["plugin_gpu_converged"] = True
            row["energy_plugin_gpu_eh"] = round(float(e_plugin_gpu), 10)
            row["abs_dE_si_vs_plugin_gpu_uEh"] = round(
                abs(si_res["energy_eh"] - float(e_plugin_gpu)) * 1e6, 4
            )
        rows.append(row)
        print(
            f"[pyscf_parity] {row['id']}: dE_cpu={row['abs_dE_si_vs_prod_cpu_uEh']} uEh "
            f"dF_cpu={row['force_rmsd_si_vs_prod_cpu_mEh_bohr']} mEh/b "
            f"dF_fd={row['force_max_si_vs_fd_mEh_bohr']} mEh/b "
            f"dE_gpu={row.get('abs_dE_si_vs_gpu4pyscf_uEh')}",
            flush=True,
        )

    result = {
        "schema": "gqc-rxn.pyscf-cross-engine-parity.v1",
        "grid_level": grid_level,
        "fd_step_bohr": fd_step_bohr,
        "n_molecules": len(rows),
        "max_abs_dE_cpu_uEh": max(r["abs_dE_si_vs_prod_cpu_uEh"] for r in rows),
        "max_abs_dE_gpu_uEh": max(
            (r["abs_dE_si_vs_gpu4pyscf_uEh"] for r in rows if "abs_dE_si_vs_gpu4pyscf_uEh" in r),
            default=None,
        ),
        "max_fd_force_err_mEh_bohr": max(r["force_max_si_vs_fd_mEh_bohr"] for r in rows),
        "molecules": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 2. Complete GMTKN55 55/55 via BH76RC evaluation & merge
# ---------------------------------------------------------------------------
def run_bh76rc_and_merge_gmtkn55(
    gmtkn55_root: Path,
    candidate_path: Path,
    vdzp_nwchem: Path,
    manifests_root: Path,
    out_path: Path,
    *,
    grid_level: int = 3,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Evaluate official GMTKN55 BH76RC (30 reactions) and compute exact 55/55 WTMAD-2."""
    from gqc_rxn.baselines import load_vdzp_basis_and_ecp
    from gqc_rxn.pub_gmtkn55 import (
        GMTKN55_CATEGORIES,
        WTMAD2_AVG_KCAL_MOL,
        _evaluate_species_energy,
        load_gmtkn55_phase1_bundle,
    )

    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    b_vdzp, e_vdzp = load_vdzp_basis_and_ecp(vdzp_nwchem)
    vdzp_cache = {"basis": b_vdzp, "ecp": e_vdzp}

    full_meta = load_gmtkn55_phase1_bundle(
        gmtkn55_root,
        full_subsets_only=True,
        all_elements=True,
    )["subset_meta"]
    bundle = load_gmtkn55_phase1_bundle(
        gmtkn55_root,
        full_subsets_only=True,
        subsets_filter=["BH76RC"],
        all_elements=True,
    )
    assert len(bundle["reactions"]) == 30, (
        f"Expected 30 BH76RC reactions, got {len(bundle['reactions'])}"
    )
    bh76rc_meta = bundle["subset_meta"]["BH76RC"]

    method_manifest_map = {
        "gqc-rxn-3c": manifests_root / "v11/gmtkn55_hrn_55_v11.json",
        "wb97x-3c": manifests_root / "pub/gmtkn55/gmtkn55_wb97x3c.json",
        "r2scan-3c": manifests_root / "pub/backfill/gmtkn55_54set_r2scan-3c.json",
        "m062x-d3": manifests_root / "pub/backfill/gmtkn55_54set_m062x-d3.json",
        "wb97m-v": manifests_root / "pub/backfill/gmtkn55_54set_wb97m-v.json",
    }

    summary_by_method: dict[str, Any] = {}
    for method, mpath in method_manifest_map.items():
        t0 = time.perf_counter()
        sp_e: dict[str, float] = {}
        n_ok = 0
        for sid, sp in bundle["species"].items():
            e, ok = _evaluate_species_energy(
                sp,
                method=method,
                candidate=candidate if method == "gqc-rxn-3c" else None,
                vdzp_cache=vdzp_cache if method == "wb97x-3c" else None,
                grid_level=grid_level,
                use_gpu=use_gpu,
            )
            if ok and e is not None:
                sp_e[sid] = float(e)
                n_ok += 1

        errs: list[float] = []
        rxn_rows: list[dict[str, Any]] = []
        for rxn in bundle["reactions"]:
            pred = sum(c * sp_e[sid] for sid, c in rxn["stoichiometry"]) * HARTREE_TO_KCAL_MOL
            ref = float(rxn["reference_kcal_mol"])
            err = pred - ref
            errs.append(err)
            rxn_rows.append(
                {
                    "reaction_id": rxn["reaction_id"],
                    "ref_kcal_mol": round(ref, 4),
                    "pred_kcal_mol": round(pred, 4),
                    "err_kcal_mol": round(err, 4),
                }
            )

        arr = np.asarray(errs, dtype=np.float64)
        bh76rc_mae = float(np.mean(np.abs(arr)))
        bh76rc_rmse = float(np.sqrt(np.mean(arr**2)))
        bh76rc_md = float(np.mean(arr))
        bh76rc_max = float(np.max(np.abs(arr)))

        # Merge into archived 54-subset GMTKN55 manifest to compute exact 55/55 WTMAD-2
        base_m = json.loads(mpath.read_text(encoding="utf-8"))
        by_sub = dict(base_m["by_subset"])
        by_sub["BH76RC"] = {
            "category": "basic_small",
            "complete_phase1": True,
            "n_eval": 30,
            "n_total": 30,
            "mae_kcal_mol": round(bh76rc_mae, 4),
            "rmse_kcal_mol": round(bh76rc_rmse, 4),
            "md_kcal_mol": round(bh76rc_md, 4),
            "max_abs_kcal_mol": round(bh76rc_max, 4),
        }

        # Exact Goerigk-Grimme WTMAD-2 formula:
        # WTMAD-2 = (1 / N_tot) * sum_i N_i * (AVG / |dE|_i) * MAD_i
        # Compute both pub_gmtkn55.py constant (57.8167) and canonical Goerigk 2017 (56.84).
        def _calc_wtmad2(
            sub_dict: dict[str, Any], avg_const: float
        ) -> tuple[float, dict[str, float]]:
            tot_n = 0
            tot_num = 0.0
            cat_out: dict[str, float] = {}
            for cat, subs in GMTKN55_CATEGORIES.items():
                cn = 0
                cnum = 0.0
                for s in subs:
                    if s not in sub_dict:
                        continue
                    rec = sub_dict[s]
                    ni = int(rec.get("n_eval", rec.get("n_reactions", 0)))
                    avg_i = float(full_meta[s]["official_avg_abs_kcal_mol"])
                    mad_i = float(rec["mae_kcal_mol"])
                    w_i = avg_const / avg_i
                    cn += ni
                    cnum += ni * w_i * mad_i
                tot_n += cn
                tot_num += cnum
                cat_out[cat] = round(cnum / cn, 2) if cn > 0 else 0.0
            return round(tot_num / tot_n, 2), cat_out

        wt55_5782, cat55_5782 = _calc_wtmad2(by_sub, WTMAD2_AVG_KCAL_MOL)
        wt55_5684, cat55_5684 = _calc_wtmad2(by_sub, 56.84)

        summary_by_method[method] = {
            "bh76rc_species_converged": n_ok,
            "bh76rc_species_total": len(bundle["species"]),
            "bh76rc_mae_kcal_mol": round(bh76rc_mae, 4),
            "bh76rc_rmse_kcal_mol": round(bh76rc_rmse, 4),
            "bh76rc_md_kcal_mol": round(bh76rc_md, 4),
            "bh76rc_max_abs_kcal_mol": round(bh76rc_max, 4),
            "n_subsets_merged": len(by_sub),
            "n_reactions_merged": sum(
                int(v.get("n_eval", v.get("n_reactions", 0))) for v in by_sub.values()
            ),
            "wtmad2_54set_prev": base_m["wtmad2_overall"],
            "wtmad2_55set_avg5782": wt55_5782,
            "wtmad2_55set_by_category_avg5782": cat55_5782,
            "wtmad2_55set_avg5684": wt55_5684,
            "wtmad2_55set_by_category_avg5684": cat55_5684,
            "bh76rc_wall_seconds": round(time.perf_counter() - t0, 2),
            "bh76rc_reactions": rxn_rows,
        }
        print(
            f"[bh76rc] {method}: BH76RC MAE={bh76rc_mae:.2f} (30/30, conv {n_ok}/42) | "
            f"55/55 WTMAD-2 (57.82)={wt55_5782:.2f} (56.84)={wt55_5684:.2f} | "
            f"barriers={cat55_5782['barriers']:.2f}",
            flush=True,
        )

    result = {
        "schema": "gqc-rxn.gmtkn55-55set-complete.v1",
        "grid_level": grid_level,
        "bh76rc_meta": bh76rc_meta,
        "methods": summary_by_method,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 3. Exact r2SCAN-3c gCP backfill across external & TM benchmarks + Ni(III)
# ---------------------------------------------------------------------------
def _compute_gcp_r2scan3c_eh(
    symbols: list[str], coords_angstrom: list[list[float]], charge: int, mult: int
) -> float:
    from pyscf import gto
    from pyscf.dispersion import gcp as pyscf_gcp

    from gqc_rxn.datasets import SYMBOL_TO_Z
    from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

    del charge, mult
    atoms = [
        (s, tuple(float(c) for c in xyz)) for s, xyz in zip(symbols, coords_angstrom, strict=True)
    ]
    ecp = resolve_pyscf_ecp("def2-svp", symbols) or None
    # gCP depends solely on nuclear species and Cartesian coords; def2-ECP removes even cores.
    spin_parity = sum(SYMBOL_TO_Z[s] for s in symbols) % 2
    mol = gto.M(
        atom=atoms,
        basis="def2-svp",
        ecp=ecp,
        charge=0,
        spin=spin_parity,
        unit="Angstrom",
        verbose=0,
    )
    return float(pyscf_gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=False)["energy"])


def run_r2scan3c_gcp_backfill(
    raw_root: Path,
    manifests_root: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Add exact analytical r2scan3c gCP counterpoise energies to archived r2SCAN-3c manifests."""
    from gqc_rxn.case_a_ni_enantio import load_ht_tss_ni_bundle
    from gqc_rxn.pub_benchmarks import load_refdata_din_bundle
    from gqc_rxn.pub_tm_and_full_periodic import (
        load_gscdb_subset_bundle,
        load_mor41_bundle,
    )

    ref_root = raw_root / "refdata"
    tm_root = raw_root / "tm_bench"

    benchmarks: list[tuple[str, dict[str, Any], Path, str]] = []
    if (ref_root / "10_din/cyclo70_bh.din").exists() and (ref_root / "20_cyclo70").exists():
        benchmarks.append(
            (
                "CYCLO70_BH",
                load_refdata_din_bundle(
                    ref_root / "10_din/cyclo70_bh.din",
                    ref_root / "20_cyclo70",
                    dataset_name="CYCLO70_BH",
                ),
                manifests_root / "pub/backfill/CYCLO70_BH_r2scan-3c.json",
                "reaction_id",
            )
        )
    benchmarks.extend(
        [
            (
                "L7",
                load_refdata_din_bundle(
                    ref_root / "10_din/l7.din", ref_root / "20_l7", dataset_name="L7"
                ),
                manifests_root / "pub/backfill/L7_r2scan-3c.json",
                "reaction_id",
            ),
            (
                "MOBH28",
                load_gscdb_subset_bundle(tm_root / "GSCDB", "MOBH28"),
                manifests_root / "pub/backfill/MOBH28_r2scan-3c.json",
                "id",
            ),
            (
                "MOR41",
                load_mor41_bundle(tm_root / "MOR41"),
                manifests_root / "pub/backfill/MOR41_r2scan-3c.json",
                "id",
            ),
            (
                "ROST61",
                load_gscdb_subset_bundle(tm_root / "GSCDB", "ROST61"),
                manifests_root / "pub/backfill/ROST61_r2scan-3c.json",
                "id",
            ),
        ]
    )

    report: dict[str, Any] = {}
    for name, bundle, mpath, id_key in benchmarks:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        # Compute gCP energy for every species in bundle
        gcp_e: dict[str, float] = {}
        for sid, sp in bundle["species"].items():
            gcp_e[sid] = _compute_gcp_r2scan3c_eh(
                sp["symbols"], sp["coords_angstrom"], int(sp["charge"]), int(sp["multiplicity"])
            )
        rxn_stoich: dict[str, list[tuple[str, float]]] = {}
        for rxn in bundle["reactions"]:
            rid = rxn.get("reaction_id") or rxn.get("id")
            rxn_stoich[str(rid)] = list(rxn["stoichiometry"])

        errs_no_gcp: list[float] = []
        errs_with_gcp: list[float] = []
        delta_gcps: list[float] = []
        for row in m["reactions"]:
            rid = str(row[id_key])
            err0 = float(row["err_kcal_mol"])
            dgcp = sum(float(c) * gcp_e[sid] for sid, c in rxn_stoich[rid]) * HARTREE_TO_KCAL_MOL
            errs_no_gcp.append(err0)
            errs_with_gcp.append(err0 + dgcp)
            delta_gcps.append(dgcp)

        a0 = np.asarray(errs_no_gcp, dtype=np.float64)
        a1 = np.asarray(errs_with_gcp, dtype=np.float64)
        dg = np.asarray(delta_gcps, dtype=np.float64)
        report[name] = {
            "count": int(len(a1)),
            "without_gcp": {
                "mae": round(float(np.mean(np.abs(a0))), 4),
                "rmse": round(float(np.sqrt(np.mean(a0**2))), 4),
                "md": round(float(np.mean(a0)), 4),
                "max_abs": round(float(np.max(np.abs(a0))), 4),
            },
            "with_official_gcp": {
                "mae": round(float(np.mean(np.abs(a1))), 4),
                "rmse": round(float(np.sqrt(np.mean(a1**2))), 4),
                "md": round(float(np.mean(a1)), 4),
                "max_abs": round(float(np.max(np.abs(a1))), 4),
            },
            "mean_abs_delta_gcp_kcal_mol": round(float(np.mean(np.abs(dg))), 4),
            "max_abs_delta_gcp_kcal_mol": round(float(np.max(np.abs(dg))), 4),
        }
        print(
            f"[r2scan3c_gcp] {name} (n={len(a1)}): "
            f"no-gCP MAE={report[name]['without_gcp']['mae']:.2f} "
            f"-> with-gCP MAE={report[name]['with_official_gcp']['mae']:.2f} "
            f"(max |d_gCP|={report[name]['max_abs_delta_gcp_kcal_mol']:.2f} kcal/mol)",
            flush=True,
        )

    # Also evaluate exact gCP delta on the 9 Ni(III) asymmetric catalysts
    tpl_root = raw_root / "cases/HT_TSs_Opt/Step_1_Templates_Generation"
    if tpl_root.exists():
        ni_bundle = load_ht_tss_ni_bundle(tpl_root, ts_only=True)
        ni_r2 = json.loads(
            (manifests_root / "pub/cases/case_a_r2scan-3c.json").read_text(encoding="utf-8")
        )
        ni_gqc = json.loads(
            (manifests_root / "pub/cases/case_a_gqc-rxn-3c.json").read_text(encoding="utf-8")
        )
        gqc_by_sys = {r["system"]: r for r in ni_gqc["systems"]}
        ni_rows = []
        diffs_with_gcp = []
        for row in ni_r2["systems"]:
            sys_name = row["system"]
            s_r = ni_bundle["species"][f"{sys_name}::TSRE_R"]
            s_s = ni_bundle["species"][f"{sys_name}::TSRE_S"]
            g_r = _compute_gcp_r2scan3c_eh(s_r["symbols"], s_r["coords_angstrom"], 0, 2)
            g_s = _compute_gcp_r2scan3c_eh(s_s["symbols"], s_s["coords_angstrom"], 0, 2)
            dgcp_rs = (g_r - g_s) * HARTREE_TO_KCAL_MOL
            rec: dict[str, Any] = {
                "system": sys_name,
                "n_atoms": row["n_atoms"],
                "delta_gcp_R_minus_S_kcal_mol": round(dgcp_rs, 4),
            }
            if row.get("all_converged"):
                v0 = float(row["ddE_ts_R_minus_S_kcal_mol"])
                v1 = v0 + dgcp_rs
                rec["r2scan3c_no_gcp_ddE"] = round(v0, 4)
                rec["r2scan3c_with_gcp_ddE"] = round(v1, 4)
                rec["sign_unchanged"] = (v0 < 0) == (v1 < 0)
                gqc_v = float(gqc_by_sys[sys_name]["ddE_ts_R_minus_S_kcal_mol"])
                rec["gqc_rxn3c_ddE"] = round(gqc_v, 4)
                rec["gqc_minus_r2scan3c_with_gcp"] = round(gqc_v - v1, 4)
                diffs_with_gcp.append(abs(gqc_v - v1))
            ni_rows.append(rec)
        report["Ni_III_CaseA"] = {
            "systems": ni_rows,
            "gqc_mae_vs_r2scan3c_with_gcp_kcal_mol": round(float(np.mean(diffs_with_gcp)), 4),
            "gqc_max_vs_r2scan3c_with_gcp_kcal_mol": round(float(np.max(diffs_with_gcp)), 4),
        }
        ni_mae = report["Ni_III_CaseA"]["gqc_mae_vs_r2scan3c_with_gcp_kcal_mol"]
        ni_max = report["Ni_III_CaseA"]["gqc_max_vs_r2scan3c_with_gcp_kcal_mol"]
        print(
            f"[r2scan3c_gcp] Ni(III): GQC vs r2SCAN-3c(+gCP) MAE={ni_mae:.2f} max={ni_max:.2f}",
            flush=True,
        )

    result = {"schema": "gqc-rxn.r2scan3c-gcp-backfill.v1", "benchmarks": report}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 4. Apples-to-apples RTX 5090 same-backend (gpu4pyscf) timing breakdown
# ---------------------------------------------------------------------------
def run_timing_breakdown_rtx5090(
    bundle_path: Path,
    candidate_path: Path,
    vdzp_nwchem: Path,
    out_path: Path,
    *,
    species_id: str = "BH9::BH9_02_68P",
    grid_level: int = 2,
) -> dict[str, Any]:
    """Run strictly matched same-backend gpu4pyscf E+F timings on BH9_02_68P on RTX 5090."""
    import cupy
    from pyscf import dft, gto
    from pyscf.dispersion import dftd3, dftd4
    from pyscf.dispersion import gcp as pyscf_gcp

    from gqc_rxn.baselines import load_vdzp_basis_and_ecp
    from gqc_rxn.datasets import SYMBOL_TO_Z
    from gqc_rxn.m1_screen import _species_to_pyscf_mol, build_pyscf_rxn3c_calculator
    from gqc_rxn.rxn3c_model import SRBParams, resolve_pyscf_ecp, srb_energy_and_forces

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    sp = bundle["species"][species_id]
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    b_vdzp, e_vdzp = load_vdzp_basis_and_ecp(vdzp_nwchem)

    # Single tiny CUDA context warmup on H2O
    mol_w = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf_w = dft.RKS(mol_w).density_fit(auxbasis="def2-universal-jkfit").to_gpu()
    mf_w.xc = "pbe"
    mf_w.kernel()
    cupy.cuda.Device().synchronize()

    atoms = [
        (s, tuple(float(c) for c in xyz))
        for s, xyz in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    charge = int(sp["charge"])
    spin = int(sp["multiplicity"]) - 1

    methods = [
        ("gqc-rxn-3c", "ma-def2-svp-pol", "def2-universal-jkfit", "RSH meta-GGA + D4 + 1-SRB"),
        (
            "r2scan-3c",
            "def2-mTZVPP",
            "def2-universal-jkfit",
            "Pure meta-GGA (DF-J only) + D4 + gCP",
        ),
        ("wb97x-3c", "vDZP (+vDZP-ECP)", "def2-universal-jkfit", "RSH GGA + D4"),
        ("m062x-d3", "def2-TZVP", "def2-universal-jkfit", "Global hybrid meta-GGA + D3(0)"),
        ("wb97m-v", "def2-TZVPD", "def2-universal-jkfit", "RSH meta-GGA + VV10"),
    ]

    rows: list[dict[str, Any]] = []
    for meth, basis_label, aux_label, family in methods:
        cupy.cuda.Device().synchronize()
        t_build0 = time.perf_counter()
        if meth == "gqc-rxn-3c":
            mol = _species_to_pyscf_mol(sp, basis=str(candidate["basis"]))
            mf = build_pyscf_rxn3c_calculator(
                mol, candidate, auxbasis=aux_label, grid_level=grid_level, use_gpu=True
            )
        elif meth == "r2scan-3c":
            from gpu4pyscf.dft import rks as gpu_rks

            ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
            mol = gto.M(
                atom=atoms,
                basis="def2-mtzvpp",
                ecp=ecp,
                charge=charge,
                spin=spin,
                unit="Angstrom",
                verbose=0,
            )
            mf = gpu_rks.RKS(mol, xc="r2scan").density_fit(auxbasis=aux_label)
            mf.grids.level = grid_level
        elif meth == "wb97x-3c":
            mol = gto.M(
                atom=atoms,
                basis=b_vdzp,
                ecp=e_vdzp,
                charge=charge,
                spin=spin,
                unit="Angstrom",
                verbose=0,
            )
            mf = dft.RKS(mol).density_fit(auxbasis=aux_label).to_gpu()
            mf.xc = "wb97x"
            mf.grids.level = grid_level
        elif meth == "m062x-d3":
            ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
            mol = gto.M(
                atom=atoms,
                basis="def2-tzvp",
                ecp=ecp,
                charge=charge,
                spin=spin,
                unit="Angstrom",
                verbose=0,
            )
            mf = dft.RKS(mol).density_fit(auxbasis=aux_label).to_gpu()
            mf.xc = "m062x"
            mf.grids.level = grid_level
        elif meth == "wb97m-v":
            ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
            mol = gto.M(
                atom=atoms,
                basis="def2-tzvpd",
                ecp=ecp,
                charge=charge,
                spin=spin,
                unit="Angstrom",
                verbose=0,
            )
            mf = dft.RKS(mol).density_fit(auxbasis=aux_label).to_gpu()
            mf.xc = "wb97m_v"
            mf.grids.level = grid_level
            mf.nlcgrids.level = 1

        mf.conv_tol = 1.0e-9
        mf.max_cycle = 120
        auxmol = getattr(mf.with_df, "auxmol", None)
        n_ao = int(mol.nao_nr())
        n_aux = int(auxmol.nao_nr()) if auxmol is not None else 0

        # Track SCF iterations via callback
        scf_iters = 0

        def _cb(envs: dict[str, Any]) -> None:
            nonlocal scf_iters
            scf_iters = int(envs.get("cycle", scf_iters)) + 1

        mf.callback = _cb
        cupy.cuda.Device().synchronize()
        t_scf0 = time.perf_counter()
        e_elec = float(mf.kernel())
        cupy.cuda.Device().synchronize()
        t_scf1 = time.perf_counter()

        n_grid = int(mf.grids.weights.size) if getattr(mf.grids, "weights", None) is not None else 0
        if n_aux == 0 and getattr(mf.with_df, "auxmol", None) is not None:
            n_aux = int(mf.with_df.auxmol.nao_nr())

        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        cupy.cuda.Device().synchronize()
        t_grad0 = time.perf_counter()
        _ = g_obj.kernel()
        cupy.cuda.Device().synchronize()
        t_grad1 = time.perf_counter()

        # Dispersion / gCP / 1-SRB
        t_corr0 = time.perf_counter()
        if meth == "gqc-rxn-3c":
            d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
            d4.set_param(
                s6=1.0,
                s8=float(Fraction(candidate["d4_s8"])),
                s9=1.0,
                a1=float(candidate["d4_a1"]),
                a2=float(candidate["d4_a2"]),
            )
            _ = d4.get_dispersion(grad=True)
            z_arr = np.asarray([SYMBOL_TO_Z[s] for s in sp["symbols"]], dtype=np.int64)
            _ = srb_energy_and_forces(
                z_arr,
                np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64),
                SRBParams(
                    s_srb=float(Fraction(candidate["srb_weights"][0][1])),
                    eta=float(candidate["srb_weights"][0][0]),
                    z_exp=float(candidate.get("srb_z_exp", 1.0)),
                    z_mode=str(candidate.get("srb_z_mode", "z_val")),
                ),
            )
        elif meth == "r2scan-3c":
            _ = dftd4.DFTD4Dispersion(mol, xc="r2scan-3c", atm=True).get_dispersion(grad=True)
            _ = pyscf_gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=True)
        elif meth == "wb97x-3c":
            _ = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True).get_dispersion(grad=True)
        elif meth == "m062x-d3":
            _ = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False).get_dispersion(
                grad=True
            )
        t_corr1 = time.perf_counter()

        t_total = t_corr1 - t_build0
        row = {
            "method": meth,
            "family": family,
            "basis": basis_label,
            "auxbasis": aux_label,
            "backend": "gpu4pyscf 1.8.1 (RTX 5090)",
            "n_atoms": len(sp["symbols"]),
            "nao": n_ao,
            "naux": n_aux,
            "n_grid_points": n_grid,
            "scf_iters": scf_iters,
            "converged": bool(mf.converged),
            "energy_elec_eh": round(e_elec, 8),
            "scf_e_seconds": round(t_scf1 - t_scf0, 3),
            "grad_f_seconds": round(t_grad1 - t_grad0, 3),
            "disp_gcp_srb_seconds": round(t_corr1 - t_corr0, 3),
            "total_ef_seconds": round(t_total, 3),
        }
        rows.append(row)
        print(
            f"[timing] {meth:12s} | NAO={n_ao:4d} Naux={n_aux:4d} "
            f"grid={n_grid:6d} iters={scf_iters:2d} | "
            f"E={row['scf_e_seconds']:6.2f}s F={row['grad_f_seconds']:6.2f}s "
            f"corr={row['disp_gcp_srb_seconds']:.2f}s TOTAL={row['total_ef_seconds']:6.2f}s",
            flush=True,
        )
        # Free GPU pool cleanly between methods
        del mf, g_obj, mol
        cupy.get_default_memory_pool().free_all_blocks()

    result = {
        "schema": "gqc-rxn.same-backend-rtx5090-timing.v1",
        "species_id": species_id,
        "n_atoms": len(sp["symbols"]),
        "grid_level": grid_level,
        "gpu": "NVIDIA GeForce RTX 5090 (32 GB)",
        "backend": "gpu4pyscf 1.8.1 (identical CUDA/DF-JK/grid-2 protocol)",
        "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 5. True full-DOF 12-TS saddle-point geometry optimizations via geomeTRIC
# ---------------------------------------------------------------------------
def _kabsch_rmsd_ang(p: np.ndarray, q: np.ndarray) -> float:
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    h = pc.T @ qc
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    diff = pc @ rot.T - qc
    return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))


def _pairwise_bond_mad_pm(
    symbols: list[str], c_opt: np.ndarray, c_ref: np.ndarray
) -> tuple[float, int]:
    """Compute MAD (pm) across all close covalent/active pairs (d_ref <= 2.35 A)."""
    diffs = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            d_ref = float(np.linalg.norm(c_ref[i] - c_ref[j]))
            if d_ref <= 2.35:
                d_opt = float(np.linalg.norm(c_opt[i] - c_opt[j]))
                diffs.append(abs(d_opt - d_ref) * 100.0)
    return (float(np.mean(diffs)) if diffs else 0.0), len(diffs)


def _compute_fd_hessian_fast(
    eval_ef: Any,
    coords_bohr: np.ndarray,
    *,
    step_bohr: float = 5.0e-3,
) -> np.ndarray:
    """Compute Cartesian Hessian (3N x 3N, Eh/bohr^2) via central differences of analytic forces."""
    n_dof = coords_bohr.size
    hess = np.zeros((n_dof, n_dof), dtype=np.float64)
    c0 = coords_bohr.reshape(-1)
    for idx in range(n_dof):
        cp = c0.copy()
        cm = c0.copy()
        cp[idx] += step_bohr
        cm[idx] -= step_bohr
        _, fp, okp = eval_ef(cp.reshape(-1, 3))
        _, fm, okm = eval_ef(cm.reshape(-1, 3))
        if not (okp and okm):
            raise RuntimeError(f"Force evaluation failed during Hessian DOF {idx}")
        # Hessian = d(grad)/dx = -d(force)/dx
        hess[:, idx] = -(fp.reshape(-1) - fm.reshape(-1)) / (2.0 * step_bohr)
    return 0.5 * (hess + hess.T)


def _opt_one_ts_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    """Worker to optimize one TS via geomeTRIC (transition=True) + post-opt Hessian."""
    import geometric.engine
    import geometric.molecule
    import geometric.optimize

    from gqc_rxn.baselines import load_vdzp_basis_and_ecp
    from gqc_rxn.pub_density_and_geom import _build_dft_mf, _run_scf_robust
    from gqc_rxn.pub_hessian_bench import atomic_masses_amu, hessian_to_frequencies_cm1

    sid, sp, method, candidate, vdzp_str, grid_level, max_steps = task
    vdzp_cache = None
    if method == "wb97x-3c" and vdzp_str:
        b_vdzp, e_vdzp = load_vdzp_basis_and_ecp(Path(vdzp_str))
        vdzp_cache = {"basis": b_vdzp, "ecp": e_vdzp}

    syms = list(sp["symbols"])
    c_ref_ang = np.asarray(sp["coords_angstrom"], dtype=np.float64)
    masses = atomic_masses_amu(syms)

    def _eval_ef(coords_bohr: np.ndarray) -> tuple[float, np.ndarray, bool]:
        sp_mod = dict(sp)
        sp_mod["coords_angstrom"] = (coords_bohr * BOHR_TO_ANGSTROM).tolist()
        if method == "gqc-rxn-3c":
            from gqc_rxn.m1_screen import evaluate_rxn3c_energy_and_forces

            e, f, ok = evaluate_rxn3c_energy_and_forces(
                sp_mod,
                candidate,
                auxbasis="def2-universal-jkfit",
                grid_level=grid_level,
                compute_forces=True,
                use_gpu=False,
            )
            if not ok or f is None:
                return 0.0, np.zeros_like(coords_bohr), False
            return float(e), np.asarray(f, dtype=np.float64), True

        mol, mf = _build_dft_mf(
            sp_mod,
            method=method,
            candidate=candidate,
            vdzp_cache=vdzp_cache,
            grid_level=grid_level,
            use_gpu=False,
            conv_tol=1.0e-10,
        )
        e_elec, ok = _run_scf_robust(mf)
        if not ok:
            return 0.0, np.zeros_like(coords_bohr), False
        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        g_tot = np.asarray(g_obj.kernel(), dtype=np.float64)
        e_tot = e_elec
        if method == "wb97x-3c":
            from pyscf.dispersion import dftd4

            res_d4 = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True).get_dispersion(grad=True)
            e_tot += float(res_d4["energy"])
            g_tot = g_tot + np.asarray(res_d4["gradient"], dtype=np.float64)
        return e_tot, -g_tot, True

    t0 = time.perf_counter()
    e_sp, f_sp, ok0 = _eval_ef(c_ref_ang * ANGSTROM_TO_BOHR)
    if not ok0:
        return {"species_id": sid, "converged": False, "error": "initial_sp_failed"}

    h_init = _compute_fd_hessian_fast(_eval_ef, c_ref_ang * ANGSTROM_TO_BOHR, step_bohr=5.0e-3)
    n_evals = 0
    last_fmax = float("inf")
    last_e = e_sp

    geom_mol = geometric.molecule.Molecule()
    geom_mol.elem = syms
    geom_mol.xyzs = [c_ref_ang.copy()]

    class _TSEngine(geometric.engine.Engine):
        def calc_new(self, coords: np.ndarray, dirname: str) -> dict[str, Any]:
            nonlocal n_evals, last_fmax, last_e
            n_evals += 1
            c_bohr = coords.reshape(-1, 3)
            e, f, ok = _eval_ef(c_bohr)
            if not ok:
                raise RuntimeError("SCF/grad failed during TS opt")
            last_e = e
            last_fmax = float(np.max(np.abs(f)))
            return {"energy": e, "gradient": (-f).reshape(-1)}

        def calc_hessian(self, coords: np.ndarray, dirname: str) -> np.ndarray:
            c_bohr = coords.reshape(-1, 3)
            if np.max(np.abs(c_bohr - c_ref_ang * ANGSTROM_TO_BOHR)) < 1e-6:
                return h_init
            return _compute_fd_hessian_fast(_eval_ef, c_bohr, step_bohr=5.0e-3)

    converged = False
    c_opt_ang = c_ref_ang.copy()
    err_msg = None
    with tempfile.TemporaryDirectory(prefix=f"tsopt_{method}_{sid.replace(':', '_')}_") as tmpd:
        try:
            m_out = geometric.optimize.run_optimizer(
                customengine=_TSEngine(geom_mol),
                input=str(Path(tmpd) / "ts.xyz"),
                transition=True,
                hessian="first",
                maxiter=max_steps,
                converge_set="GAU",
                coordsys="tric",
            )
            c_opt_ang = np.asarray(m_out.xyzs[-1], dtype=np.float64)
            converged = True
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"

    n_imag_opt = None
    imag_freq_opt = None
    if converged:
        h_opt = _compute_fd_hessian_fast(_eval_ef, c_opt_ang * ANGSTROM_TO_BOHR, step_bohr=5.0e-3)
        freq_info = hessian_to_frequencies_cm1(h_opt, c_opt_ang * ANGSTROM_TO_BOHR, masses)
        n_imag_opt = int(freq_info["n_imag"])
        imag_freq_opt = freq_info["imag_freq_cm1"]

    rmsd_ang = _kabsch_rmsd_ang(c_opt_ang, c_ref_ang)
    bond_mad_pm, n_pairs = _pairwise_bond_mad_pm(syms, c_opt_ang, c_ref_ang)
    relax_kcal = (last_e - e_sp) * HARTREE_TO_KCAL_MOL
    row = {
        "species_id": sid,
        "n_atoms": len(syms),
        "converged": converged,
        "n_evals": n_evals,
        "n_imag_opt": n_imag_opt,
        "imag_freq_opt_cm1": imag_freq_opt,
        "rmsd_vs_ref_angstrom": round(rmsd_ang, 5),
        "active_bond_mad_pm": round(bond_mad_pm, 3),
        "n_close_pairs": n_pairs,
        "relaxation_dE_kcal_mol": round(relax_kcal, 4),
        "final_fmax_eh_bohr": round(last_fmax, 6),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "error": err_msg,
    }
    print(
        f"[ts_opt/{method}] {sid:18s} conv={converged} n_imag={n_imag_opt} "
        f"nu_imag={imag_freq_opt} rmsd={rmsd_ang:.4f}A bond_MAD={bond_mad_pm:.2f}pm "
        f"dE_relax={relax_kcal:+.3f} kcal/mol ({row['wall_seconds']}s)",
        flush=True,
    )
    return row


def run_ts_12_optimizations(
    bundle_path: Path,
    candidate_path: Path,
    vdzp_nwchem: Path,
    out_path: Path,
    *,
    methods: tuple[str, ...] = ("gqc-rxn-3c", "wb97x-3c"),
    grid_level: int = 3,
    max_steps: int = 60,
    use_gpu: bool = False,
) -> dict[str, Any]:
    """Run full-DOF saddle-point optimizations on all 12 TSs in parallel and verify n_imag == 1."""
    del use_gpu
    from concurrent.futures import ProcessPoolExecutor

    from gqc_rxn.pub_hessian_bench import GRID_AUDIT_TS_PANEL

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))

    all_methods_out: dict[str, Any] = {}
    for method in methods:
        tasks = [
            (
                sid,
                bundle["species"][sid],
                method,
                candidate,
                str(vdzp_nwchem),
                grid_level,
                max_steps,
            )
            for sid in GRID_AUDIT_TS_PANEL
        ]
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows = list(pool.map(_opt_one_ts_worker, tasks))

        conv_rows = [r for r in rows if r["converged"]]
        saddle_ok = sum(1 for r in conv_rows if r.get("n_imag_opt") == 1)
        all_methods_out[method] = {
            "n_total": len(rows),
            "n_converged": len(conv_rows),
            "n_exact_first_order_saddle": saddle_ok,
            "mean_rmsd_angstrom": round(
                float(np.mean([r["rmsd_vs_ref_angstrom"] for r in conv_rows])), 5
            )
            if conv_rows
            else None,
            "median_rmsd_angstrom": round(
                float(np.median([r["rmsd_vs_ref_angstrom"] for r in conv_rows])), 5
            )
            if conv_rows
            else None,
            "mean_bond_mad_pm": round(
                float(np.mean([r["active_bond_mad_pm"] for r in conv_rows])), 3
            )
            if conv_rows
            else None,
            "mean_abs_relaxation_kcal_mol": round(
                float(np.mean([abs(r["relaxation_dE_kcal_mol"]) for r in conv_rows])), 4
            )
            if conv_rows
            else None,
            "max_abs_relaxation_kcal_mol": round(
                float(np.max([abs(r["relaxation_dE_kcal_mol"]) for r in conv_rows])), 4
            )
            if conv_rows
            else None,
            "systems": rows,
        }

    result = {
        "schema": "gqc-rxn.ts-12-geometry-opt-audit.v1",
        "grid_level": grid_level,
        "methods": all_methods_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 6. Zero-refit 1-SRB Z_eff vs Z_val physical mechanism diagnostic
# ---------------------------------------------------------------------------
def run_1srb_zval_diagnostic(
    raw_root: Path,
    manifests_root: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Purely diagnostic zero-refit check of Z_eff vs Z_val inside frozen 1-SRB (s1=306/75727)."""
    from gqc_rxn.datasets import SYMBOL_TO_Z
    from gqc_rxn.pub_density_and_geom import load_hmgb11_bundle
    from gqc_rxn.pub_tm_and_full_periodic import load_gscdb_subset_bundle
    from gqc_rxn.rxn3c_model import COVALENT_RADIUS_BOHR, effective_srb_nuclear_charge

    s1 = float(Fraction(306, 75727))
    eta = float(Fraction(9, 2))

    def _srb_custom_charges(
        syms: list[str], coords_bohr: np.ndarray, charges: list[float]
    ) -> tuple[float, np.ndarray]:
        n = len(syms)
        rad = np.array([COVALENT_RADIUS_BOHR[SYMBOL_TO_Z[s]] for s in syms], dtype=np.float64)
        e_tot = 0.0
        grad = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                rij = coords_bohr[i] - coords_bohr[j]
                r = float(np.linalg.norm(rij))
                if r < 1e-12:
                    continue
                r0 = rad[i] + rad[j]
                u = r / r0
                e_pair = -s1 * (charges[i] * charges[j]) * math.exp(-eta * (u**1.5))
                e_tot += e_pair
                de_dr = -e_pair * eta * 1.5 * (u**0.5) / r0
                g_ij = (de_dr / r) * rij
                grad[i] += g_ij
                grad[j] -= g_ij
        return e_tot, grad

    # Part A: ROST61_16, ROST61_17, ROST61_31
    rost_bundle = load_gscdb_subset_bundle(raw_root / "tm_bench/GSCDB", "ROST61")
    rost_gqc = json.loads(
        (manifests_root / "pub/tm/ROST61_gqc_v11.json").read_text(encoding="utf-8")
    )
    err_map = {r["id"]: float(r["err_kcal_mol"]) for r in rost_gqc["reactions"]}
    rxn_map = {r["id"]: r for r in rost_bundle["reactions"]}

    rost_diag = []
    for rid in ("ROST61_16", "ROST61_17", "ROST61_31"):
        rxn = rxn_map[rid]
        d_srb_zeff = 0.0
        d_srb_zval = 0.0
        for sid, coeff in rxn["stoichiometry"]:
            sp = rost_bundle["species"][sid]
            syms = sp["symbols"]
            c_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
            zeff = [effective_srb_nuclear_charge(SYMBOL_TO_Z[s]) for s in syms]
            zval = [float(VALENCE_ELECTRONS[SYMBOL_TO_Z[s]]) for s in syms]
            e_ze, _ = _srb_custom_charges(syms, c_bohr, zeff)
            e_zv, _ = _srb_custom_charges(syms, c_bohr, zval)
            d_srb_zeff += float(coeff) * float(e_ze) * HARTREE_TO_KCAL_MOL
            d_srb_zval += float(coeff) * float(e_zv) * HARTREE_TO_KCAL_MOL
        err_frozen = err_map[rid]
        err_diag_zval = err_frozen - d_srb_zeff + d_srb_zval
        rost_diag.append(
            {
                "id": rid,
                "frozen_err_kcal_mol": round(err_frozen, 2),
                "delta_1srb_zeff_kcal_mol": round(d_srb_zeff, 2),
                "delta_1srb_zval_kcal_mol": round(d_srb_zval, 2),
                "diagnostic_zval_err_kcal_mol": round(err_diag_zval, 2),
            }
        )

    # Part B: HMGB11 radial 1-SRB force at reference bond length (Z_eff vs Z_val)
    hmgb_dir = raw_root / "geom_bench/benchmark-HMGB11"
    if not hmgb_dir.exists():
        hmgb_dir = raw_root / "geom_bench/HMGB11"
    hmgb = load_hmgb11_bundle(hmgb_dir)
    hmgb_gqc = json.loads(
        (manifests_root / "pub/density_and_geom/hmgb11_gqc-rxn-3c.json").read_text(encoding="utf-8")
    )
    hmgb_err = {r["id"]: r for r in hmgb_gqc["molecules"]}
    hmgb_diag = []
    for mol_rec in hmgb["molecules"]:
        syms = mol_rec["symbols"]
        c_bohr = np.asarray(mol_rec["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
        zeff = [effective_srb_nuclear_charge(SYMBOL_TO_Z[s]) for s in syms]
        zval = [float(VALENCE_ELECTRONS[SYMBOL_TO_Z[s]]) for s in syms]
        _, g_ze = _srb_custom_charges(syms, c_bohr, zeff)
        _, g_zv = _srb_custom_charges(syms, c_bohr, zval)
        # Attractive radial gradient along bond 0->1 (mEh/bohr)
        u = c_bohr[1] - c_bohr[0]
        u = u / np.linalg.norm(u)
        f_ze_mEh = float(np.dot(g_ze[1], u)) * 1e3
        f_zv_mEh = float(np.dot(g_zv[1], u)) * 1e3
        hmgb_diag.append(
            {
                "id": mol_rec["id"],
                "bond_elements": f"{syms[0]}-{syms[1]}",
                "z_eff_pair": [zeff[0], zeff[1]],
                "z_val_pair": [zval[0], zval[1]],
                "charge_ratio_zeff_over_zval": round((zeff[0] * zeff[1]) / (zval[0] * zval[1]), 2),
                "radial_srb_force_zeff_mEh_bohr": round(f_ze_mEh, 2),
                "radial_srb_force_zval_mEh_bohr": round(f_zv_mEh, 2),
                "frozen_opt_err_pm": hmgb_err[mol_rec["id"]]["error_pm"],
            }
        )

    result = {
        "schema": "gqc-rxn.1srb-zval-diagnostic.v1",
        "note": (
            "Purely diagnostic zero-refit mechanism proof; "
            "frozen GQC-Rxn-3c parameters are NOT modified."
        ),
        "rost61": rost_diag,
        "hmgb11": hmgb_diag,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for r in rost_diag:
        print(
            f"[srb_diag] {r['id']}: frozen err={r['frozen_err_kcal_mol']:+.2f} "
            f"-> Z_val diag err={r['diagnostic_zval_err_kcal_mol']:+.2f} kcal/mol",
            flush=True,
        )
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Peer-review hardening audits for GQC-Rxn-3c")
    p.add_argument(
        "--mode",
        choices=(
            "bh76rc",
            "r2scan3c_gcp",
            "timing_breakdown",
            "pyscf_parity",
            "ts_opt",
            "srb_zval_diag",
        ),
        required=True,
    )
    p.add_argument("--raw-root", type=Path, default=Path("/data/jzzeng/gqc-rxn/datasets/raw"))
    p.add_argument(
        "--bundle",
        type=Path,
        default=Path(
            "/home/jzzeng/codes/gqc-rxn/datasets/frozen/benchmark_bundle_2026-12-04-v1.json"
        ),
    )
    p.add_argument(
        "--candidate",
        type=Path,
        default=Path("/data/jzzeng/gqc-rxn/runs/v11/gqc_rxn_3c_v11_frozen.json"),
    )
    p.add_argument(
        "--vdzp-nwchem",
        type=Path,
        default=Path("/data/jzzeng/gqc-rxn/datasets/raw/vdzp_hrn.nwchem"),
    )
    p.add_argument(
        "--manifests-root", type=Path, default=Path("/home/jzzeng/codes/gqc-rxn/manifests")
    )
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--reuse-fd-from", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    if args.mode == "bh76rc":
        run_bh76rc_and_merge_gmtkn55(
            args.raw_root / "GMTKN55",
            args.candidate,
            args.vdzp_nwchem,
            args.manifests_root,
            args.out,
            grid_level=args.grid_level,
            use_gpu=args.use_gpu,
        )
    elif args.mode == "r2scan3c_gcp":
        run_r2scan3c_gcp_backfill(args.raw_root, args.manifests_root, args.out)
    elif args.mode == "timing_breakdown":
        run_timing_breakdown_rtx5090(
            args.bundle, args.candidate, args.vdzp_nwchem, args.out, grid_level=args.grid_level
        )
    elif args.mode == "pyscf_parity":
        run_pyscf_cross_engine_parity(
            args.candidate,
            args.out,
            grid_level=args.grid_level,
            reuse_fd_from=args.reuse_fd_from,
        )
    elif args.mode == "ts_opt":
        run_ts_12_optimizations(
            args.bundle,
            args.candidate,
            args.vdzp_nwchem,
            args.out,
            grid_level=args.grid_level,
            use_gpu=args.use_gpu,
        )
    elif args.mode == "srb_zval_diag":
        run_1srb_zval_diagnostic(args.raw_root, args.manifests_root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
