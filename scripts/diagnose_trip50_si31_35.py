"""Physical error-decomposition diagnosis on TRIP50-BH reactions 31-35 (silicon triplet rearrangements).

Diagnoses the physical root cause of the systematic +8.8 to +9.3 kcal/mol reaction-energy
shift observed for frozen **GQC-Rxn-3c v1.3** on ``TRIP50_31`` through ``TRIP50_35``
(triplet Brook-type 1,2-silyl migrations of acylsilanes ``R-C(=O)-SiMe3 -> R-C-O-SiMe3``):

1. Exact energy decomposition of ``dE_fwd``, ``dE_rev``, and ``dE_rxn = dE_fwd - dE_rev``
   into ``E_SCF_XC`` (``ma-def2-svp-pol``), ``E_D4``, and ``E_1-SRB`` (including an
   element-pair breakdown of ``E_1-SRB`` for ``Si-O``, ``Si-C``, ``C-O``, and remaining pairs).
2. Basis-set diagnostic: evaluates the **exact same frozen v1.3 XC + D4 functional** (without
   the double-zeta 1-SRB correction) in ``def2-TZVP``, ``def2-TZVPP``, and ``ma-def2-TZVP``
   on all 15 unique species of ``TRIP50_31..35`` on GPU4PySCF 1.9.3 (compiled FP64 CUDA/NVRTC
   UKS XC kernel, ``grid_level=3``, ``conv_tol=1e-9``, ``auxbasis="def2-universal-jkfit"``) to
   separate double-zeta Si basis incompleteness from intrinsic XC functional error and 1-SRB.
3. Electronic-state stability audit: runs PySCF's exact internal orbital stability check
   (``mf.stability(internal=True, external=False, return_status=True)`` using the validated
   ``deriv=2`` ``fxc`` evaluator) and multi-guess checks (``minao``, ``atom``, ``hcore``,
   frontier spin-orbital swaps) on ``31-R1``, ``31-TS``, and ``31-P1`` to verify whether
   electronic-state instability plays any role.

GPU execution must be launched via Slurm ``srun`` (without modifying ``CUDA_VISIBLE_DEVICES``)::

    srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:15:00 \\
      bash -lc 'cd /home/jzzeng/codes/gqc-rxn && PYTHONPATH=src \\
        /data/jzzeng/gqc-rxn/tools/ai-env/bin/python scripts/diagnose_trip50_si31_35.py'
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent

DEFAULT_TRIP50_DIR = Path("/data/jzzeng/gqc-rxn/datasets/raw/tm_bench/GSCDB/AdditionalSets/TRIP50")
DEFAULT_PROSPECTIVE = REPO / "manifests/v13/prospective_blind_gscdb_barriers_v13.json"
DEFAULT_CANDIDATE = REPO / "manifests/v13/gqc_rxn_3c_v13_frozen.json"
DEFAULT_OUT = REPO / "manifests/v13/trip50_si31_35_diagnosis_v13.json"
TARGET_RXNS: tuple[int, ...] = (31, 32, 33, 34, 35)
DEFAULT_TZ_BASES: tuple[str, ...] = ("def2-tzvp", "def2-tzvpp")

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import SYMBOL_TO_Z
from gqc_rxn.pyscf_plugin import build_gqc_rxn3c_mol
from gqc_rxn.rxn3c_model import (
    COVALENT_RADIUS_BOHR,
    SRBParams,
    effective_srb_nuclear_charge,
    resolve_pyscf_ecp,
    srb_energy_and_forces,
    valence_electron_count,
)


def _import_sibling_scripts() -> tuple[Any, Any]:
    """Import verified frozen-v1.3 CUDA XC and orbital-stability helpers."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import audit_trip50_stability_v13 as stab_mod
    import benchmark_gpu4pyscf_v13_forces as cuda_mod

    return cuda_mod, stab_mod


def _formula(symbols: list[str]) -> str:
    counts = Counter(symbols)
    order = ["C", "H"] + sorted(el for el in counts if el not in ("C", "H"))
    return "".join(f"{el}{counts[el] if counts[el] > 1 else ''}" for el in order if el in counts)


def _describe_si_o_geometry(sp: dict[str, Any]) -> dict[str, Any]:
    """Extract Si-O distance and immediate covalent neighbors of Si and O (in Angstrom)."""
    syms = sp["symbols"]
    xyz = np.asarray(sp["coords_angstrom"], dtype=np.float64)
    si = syms.index("Si")
    ox = syms.index("O")
    d_sio = float(np.linalg.norm(xyz[si] - xyz[ox]))
    si_nb = sorted(
        [
            {"element": syms[j], "dist_ang": round(float(np.linalg.norm(xyz[si] - xyz[j])), 4)}
            for j in range(len(syms))
            if j != si and float(np.linalg.norm(xyz[si] - xyz[j])) < 2.35
        ],
        key=lambda item: item["dist_ang"],
    )
    o_nb = sorted(
        [
            {"element": syms[j], "dist_ang": round(float(np.linalg.norm(xyz[ox] - xyz[j])), 4)}
            for j in range(len(syms))
            if j != ox and float(np.linalg.norm(xyz[ox] - xyz[j])) < 2.25
        ],
        key=lambda item: item["dist_ang"],
    )
    return {
        "formula": _formula(syms),
        "n_atoms": len(syms),
        "d_Si_O_ang": round(d_sio, 4),
        "Si_neighbors": si_nb,
        "O_neighbors": o_nb,
    }


def load_trip50_si_subset(
    trip50_dir: Path,
    prospective_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Load the 15 unique species and 5 reactions (fwd/rev/rxn) for TRIP50_31..35."""
    allmols = json.loads((trip50_dir / "Allmols_info.json").read_text(encoding="utf-8"))
    prospective = json.loads(prospective_path.read_text(encoding="utf-8"))
    archived_by_raw = {
        r["raw_id"]: r for r in prospective["reactions"] if r["subset"] == "TRIP50-BH"
    }

    species_map: dict[str, dict[str, Any]] = {}
    rxns: dict[int, dict[str, Any]] = {}

    with (trip50_dir / "DatasetEval.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["Label"] not in ("fwd", "rev"):
                continue
            raw_id = row["Reaction"]
            num = int(raw_id.split("_")[1])
            if num not in TARGET_RXNS:
                continue
            toks = row["Stoichiometry"].split(",")
            stoich = [(int(toks[i]), toks[i + 1]) for i in range(0, len(toks), 2)]
            for _, sid in stoich:
                if sid not in species_map:
                    info = allmols[sid]
                    syms: list[str] = []
                    coords: list[list[float]] = []
                    for line in info["molecule"].strip().splitlines():
                        parts = line.split()
                        if parts:
                            syms.append(parts[0])
                            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    species_map[sid] = {
                        "species_id": sid,
                        "symbols": syms,
                        "coords_angstrom": coords,
                        "charge": int(info["charge"]),
                        "multiplicity": int(info["multiplicity"]),
                        "spin": int(info["multiplicity"]) - 1,
                        "spin_policy": "rks" if int(info["multiplicity"]) == 1 else "uks",
                        "n_atoms": len(syms),
                        "geometry_summary": _describe_si_o_geometry(
                            {"symbols": syms, "coords_angstrom": coords}
                        ),
                    }
            rxns.setdefault(num, {})[row["Label"]] = {
                "raw_id": raw_id,
                "reference_kcal_mol": float(row["Reference_in_kcal_mol"]),
                "stoichiometry": stoich,
                "archived_methods": archived_by_raw[raw_id]["methods"],
            }

    return species_map, rxns


def compute_d4_and_srb_breakdown(
    mol: Any,
    symbols: list[str],
    cand: dict[str, Any],
) -> tuple[float, float, dict[str, float]]:
    """Compute exact frozen-v1.3 DFT-D4 energy, total 1-SRB energy, and element-pair 1-SRB sum (Eh)."""
    from pyscf.dispersion import dftd4

    s8 = float(Fraction(str(cand["d4_s8"])))
    a1 = float(Fraction(str(cand["d4_a1"])))
    a2 = float(Fraction(str(cand["d4_a2"])))
    d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
    d4.set_param(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2)
    e_d4 = float(d4.get_dispersion(grad=False)["energy"])

    z_arr = np.asarray([SYMBOL_TO_Z[s] for s in symbols], dtype=np.int64)
    coords_bohr = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    params = SRBParams(
        s_srb=float(Fraction(str(cand["srb_weights"][0][1]))),
        eta=float(Fraction(str(cand["srb_weights"][0][0]))),
        z_exp=float(Fraction(str(cand.get("srb_z_exp", 1.0)))),
        z_mode=str(cand.get("srb_z_mode", "z_val")),
    )
    e_srb, _ = srb_energy_and_forces(z_arr, coords_bohr, params)

    # Exact element-pair decomposition of the identical 1-SRB formula
    rad = np.array([COVALENT_RADIUS_BOHR[int(zi)] for zi in z_arr], dtype=np.float64)
    z_fn = valence_electron_count if params.z_mode == "z_val" else effective_srb_nuclear_charge
    z_eff = np.array([z_fn(int(zi)) for zi in z_arr], dtype=np.float64)
    pair_sums: dict[str, float] = defaultdict(float)
    n = len(z_arr)
    for i in range(n):
        for j in range(i + 1, n):
            r = float(np.linalg.norm(coords_bohr[i] - coords_bohr[j]))
            if r < 1.0e-12:
                continue
            u = r / (rad[i] + rad[j])
            e_pair = (
                -params.s_srb
                * ((float(z_eff[i] * z_eff[j])) ** params.z_exp)
                * math.exp(-params.eta * (u**params.gamma))
            )
            a, b = sorted((symbols[i], symbols[j]))
            pair_sums[f"{a}-{b}"] += e_pair

    assert abs(sum(pair_sums.values()) - e_srb) < 1.0e-12
    return e_d4, float(e_srb), dict(pair_sums)


def _eval_gpu_v13_singlepoint(
    sp: dict[str, Any],
    cand: dict[str, Any],
    cuda_mod: Any,
    cuda_eval_fn: Any,
    omega_val: float,
    c_x_sr: float,
    *,
    basis_name: str,
    grid_level: int = 3,
    conv_tol: float = 1.0e-9,
    auxbasis: str = "def2-universal-jkfit",
) -> dict[str, Any]:
    """Evaluate exact frozen-v1.3 SCF energy on RTX 5090 in either ma-def2-svp-pol or a TZ basis."""
    import cupy as cp
    from gpu4pyscf.dft import rks as gpu_rks
    from gpu4pyscf.dft import uks as gpu_uks
    from pyscf import gto

    if basis_name == "ma-def2-svp-pol":
        mol = build_gqc_rxn3c_mol(
            sp["symbols"], sp["coords_angstrom"], charge=sp["charge"], spin=sp["spin"]
        )
    else:
        atoms = [
            (sym, tuple(float(c) for c in xyz))
            for sym, xyz in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
        ]
        ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
        mol = gto.M(
            atom=atoms,
            basis=basis_name,
            ecp=ecp,
            charge=sp["charge"],
            spin=sp["spin"],
            unit="Angstrom",
            verbose=0,
        )

    t0 = time.perf_counter()
    with cuda_mod.patch_gpu_numint_class(cuda_eval_fn, omega_val, c_x_sr):
        cls = gpu_rks.RKS if sp["spin"] == 0 else gpu_uks.UKS
        mf = cls(mol).density_fit(auxbasis=auxbasis)
        mf.xc = "HYB_MGGA_XC_WB97M_V"
        mf.do_nlc = lambda: False
        mf.grids.level = grid_level
        mf.conv_tol = conv_tol
        mf.max_cycle = 150
        e_elec = float(mf.kernel())
        converged = bool(mf.converged)
        if not converged:
            mf.diis_space = 12
            mf.level_shift = 0.2
            e_elec = float(mf.kernel(dm0=mf.make_rdm1()))
            converged = bool(mf.converged)
        s2, mult = mf.spin_square()
        s2_val = float(s2)
        mult_val = float(mult)
        nao = int(mol.nao_nr())
        naux = int(mf.with_df.auxmol.nao_nr())
    cp.cuda.Device().synchronize()
    wall_s = time.perf_counter() - t0

    res = {
        "basis": basis_name,
        "nao": nao,
        "naux": naux,
        "converged": converged,
        "e_scf_xc_eh": e_elec,
        "s2": round(s2_val, 6),
        "mult_2s1": round(mult_val, 6),
        "wall_seconds": round(wall_s, 3),
    }
    del mf, mol
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    return res


def _run_stability_worker(
    sp: dict[str, Any],
    n_threads: int = 16,
    grid_level: int = 2,
    conv_tol: float = 1.0e-8,
) -> dict[str, Any]:
    """Run exact multi-threaded CPU internal orbital-stability + multi-guess check for one species.

    Uses the validated ``deriv=2`` ``fxc`` evaluator from ``audit_trip50_stability_v13.py``
    so PySCF's ``mf.stability(internal=True, external=False, return_status=True)`` evaluates
    the exact UKS electronic Hessian, while keeping ``n_threads`` OpenMP/BLAS threads active.
    """
    import os

    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    from pyscf import lib as pyscf_lib

    pyscf_lib.num_threads(n_threads)

    _, stab_mod = _import_sibling_scripts()
    from gqc_rxn.pyscf_plugin import GQC_RXN_3C_FROZEN_SPEC

    t0 = time.perf_counter()
    sid = sp["species_id"]
    mol = build_gqc_rxn3c_mol(
        sp["symbols"], sp["coords_angstrom"], charge=sp["charge"], spin=sp["spin"]
    )
    e_d4, e_srb = stab_mod.compute_d4_and_srb(mol, sp["symbols"], GQC_RXN_3C_FROZEN_SPEC)
    mf = stab_mod.build_gqc_rxn3c_mf_with_fxc(
        mol, GQC_RXN_3C_FROZEN_SPEC, grid_level=grid_level, conv_tol=conv_tol
    )

    known_states: list[dict[str, Any]] = []
    guesses: dict[str, Any] = {}

    # 1. Default minao guess + exact internal orbital stability check (+ follow if unstable)
    mf.init_guess = "minao"
    e_minao, ok_minao = stab_mod._run_scf_safe(mf)
    res_minao = stab_mod._follow_stability_to_minimum(
        mf, e_minao, ok_minao, known_states, force_check_first=True, max_steps=5
    )
    guesses["minao"] = res_minao

    # 2. Alternative guesses (atom, hcore) to verify absence of lower-energy triplet states
    for gname in ("atom", "hcore"):
        mf.init_guess = gname
        e_g, ok_g = stab_mod._run_scf_safe(mf)
        res_g = stab_mod._follow_stability_to_minimum(
            mf, e_g, ok_g, known_states, force_check_first=False, max_steps=5
        )
        guesses[gname] = res_g

    best_guess = "minao"
    best_e = float(res_minao["final_e_elec_eh"])
    for gname, rec in guesses.items():
        if rec["converged"] and rec["final_internal_stable"]:
            if float(rec["final_e_elec_eh"]) < best_e - 1.0e-7:
                best_e = float(rec["final_e_elec_eh"])
                best_guess = gname

    lowering_kcal = (best_e - float(res_minao["initial_e_elec_eh"])) * HARTREE_TO_KCAL_MOL
    return {
        "species_id": sid,
        "n_atoms": sp["n_atoms"],
        "multiplicity": sp["multiplicity"],
        "grid_level": grid_level,
        "conv_tol": conv_tol,
        "e_d4_eh": e_d4,
        "e_1srb_eh": e_srb,
        "default_minao": {
            "converged": bool(res_minao["converged"]),
            "e_elec_eh": round(float(res_minao["initial_e_elec_eh"]), 10),
            "e_total_eh": round(float(res_minao["initial_e_elec_eh"]) + e_d4 + e_srb, 10),
            "s2": round(float(res_minao["initial_s2"]), 6)
            if res_minao["initial_s2"] is not None
            else None,
            "internal_stable": res_minao["initial_internal_stable"],
            "lowest_stab_eig": round(float(res_minao["initial_lowest_stab_eig"]), 6)
            if res_minao["initial_lowest_stab_eig"] is not None
            else None,
        },
        "lowest_stable": {
            "source_guess": best_guess,
            "e_elec_eh": round(best_e, 10),
            "e_total_eh": round(best_e + e_d4 + e_srb, 10),
            "s2": round(float(guesses[best_guess]["final_s2"]), 6)
            if guesses[best_guess]["final_s2"] is not None
            else None,
            "internal_stable": bool(guesses[best_guess]["final_internal_stable"]),
            "lowest_stab_eig": round(float(guesses[best_guess]["final_lowest_stab_eig"]), 6)
            if guesses[best_guess]["final_lowest_stab_eig"] is not None
            else None,
        },
        "lowering_kcal_mol": round(float(lowering_kcal), 6),
        "guesses_checked": list(guesses.keys()),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _stoich_kcal(stoich: list[tuple[int, str]], energy_map: dict[str, float]) -> float:
    return sum(coef * energy_map[sid] for coef, sid in stoich) * HARTREE_TO_KCAL_MOL


def run_diagnosis(
    *,
    trip50_dir: Path,
    prospective_path: Path,
    candidate_path: Path,
    out_path: Path,
    tz_bases: tuple[str, ...] = DEFAULT_TZ_BASES,
    grid_level: int = 3,
    conv_tol: float = 1.0e-9,
    phase: str = "all",
    cache_dir: Path | None = None,
    stability_threads: int = 16,
    stability_grid_level: int = 2,
    stability_conv_tol: float = 1.0e-8,
) -> dict[str, Any]:
    """Run full component decomposition, TZ basis diagnostic, and TRIP50_31 stability audit."""
    species_map, rxns = load_trip50_si_subset(trip50_dir, prospective_path)
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    gpu_cache_path = (cache_dir / "gpu_species_cache.json") if cache_dir else None
    stab_cache_path = (cache_dir / "stability_cache.json") if cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    gpu_meta: dict[str, Any] = {}
    sp_results: dict[str, dict[str, Any]] = {}
    stability_audit: dict[str, Any] = {}

    if phase in ("all", "gpu"):
        import cupy as cp
        import gpu4pyscf
        import pyscf

        cuda_mod, _ = _import_sibling_scripts()
        gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8")
        gpu_meta = {
            "gpu": gpu_name,
            "pyscf_version": str(pyscf.__version__),
            "gpu4pyscf_version": str(gpu4pyscf.__version__),
        }
        print(
            f"=== TRIP50_31..35 Silicon-Triplet Physical Error-Decomposition Diagnosis ===\n"
            f"GPU: {gpu_name} | PySCF: {pyscf.__version__} | GPU4PySCF: {gpu4pyscf.__version__} | "
            f"grid_level={grid_level} | conv_tol={conv_tol:.0e} | tz_bases={list(tz_bases)}",
            flush=True,
        )

        cuda_eval_fn, omega_val, c_x_sr = cuda_mod.make_cuda_eval_xc_eff(cand)
        all_bases = ("ma-def2-svp-pol", *tz_bases)
        for sid in sorted(species_map):
            sp = species_map[sid]
            mol_dz = build_gqc_rxn3c_mol(
                sp["symbols"], sp["coords_angstrom"], charge=sp["charge"], spin=sp["spin"]
            )
            e_d4, e_srb, srb_pairs = compute_d4_and_srb_breakdown(mol_dz, sp["symbols"], cand)
            del mol_dz

            basis_evals: dict[str, Any] = {}
            for bname in all_bases:
                basis_evals[bname] = _eval_gpu_v13_singlepoint(
                    sp,
                    cand,
                    cuda_mod,
                    cuda_eval_fn,
                    omega_val,
                    c_x_sr,
                    basis_name=bname,
                    grid_level=grid_level,
                    conv_tol=conv_tol,
                )

            dz_scf = basis_evals["ma-def2-svp-pol"]["e_scf_xc_eh"]
            sp_results[sid] = {
                "species_id": sid,
                "formula": sp["geometry_summary"]["formula"],
                "n_atoms": sp["n_atoms"],
                "charge": sp["charge"],
                "multiplicity": sp["multiplicity"],
                "geometry_summary": sp["geometry_summary"],
                "e_d4_eh": e_d4,
                "e_1srb_eh": e_srb,
                "e_1srb_pairs_eh": srb_pairs,
                "e_v13_total_eh": dz_scf + e_d4 + e_srb,
                "basis_evaluations": basis_evals,
            }
            tz_str = " ".join(
                f"{b}={basis_evals[b]['e_scf_xc_eh']:13.6f}({basis_evals[b]['wall_seconds']:.1f}s)"
                for b in tz_bases
            )
            print(
                f"  [{sid:6s}] {sp['geometry_summary']['formula']:12s} | "
                f"DZ={dz_scf:13.6f}({basis_evals['ma-def2-svp-pol']['wall_seconds']:.1f}s) "
                f"{tz_str} | D4={e_d4:9.6f} 1-SRB={e_srb:9.6f} | "
                f"S2(DZ)={basis_evals['ma-def2-svp-pol']['s2']:.4f}",
                flush=True,
            )

        if gpu_cache_path is not None:
            gpu_cache_path.write_text(
                json.dumps({"meta": gpu_meta, "species": sp_results}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Saved GPU species cache to {gpu_cache_path}", flush=True)
        if phase == "gpu":
            return {"meta": gpu_meta, "species": sp_results}
    elif phase == "finalize":
        assert gpu_cache_path is not None and gpu_cache_path.exists(), (
            f"GPU cache not found at {gpu_cache_path}"
        )
        cached = json.loads(gpu_cache_path.read_text(encoding="utf-8"))
        gpu_meta = cached["meta"]
        sp_results = cached["species"]

    if phase in ("all", "stability"):
        import multiprocessing as mp

        print(
            f"\n--- Running CPU internal orbital-stability & multi-guess audit on TRIP50_31 "
            f"(R1, TS, P1; grid={stability_grid_level}, tol={stability_conv_tol:.0e}, "
            f"{stability_threads} threads/worker, spawn) ---",
            flush=True,
        )
        stab_sids = ("31-R1", "31-TS", "31-P1")
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as pool:
            futs = {
                pool.submit(
                    _run_stability_worker,
                    species_map[sid],
                    stability_threads,
                    stability_grid_level,
                    stability_conv_tol,
                ): sid
                for sid in stab_sids
            }
            for fut in as_completed(futs):
                sid = futs[fut]
                rec = fut.result()
                stability_audit[sid] = rec
                print(
                    f"  [stab {sid:5s}] minao_stable={rec['default_minao']['internal_stable']} "
                    f"eig={rec['default_minao']['lowest_stab_eig']} "
                    f"S2={rec['default_minao']['s2']:.4f} | "
                    f"lowest_lowering_kcal={rec['lowering_kcal_mol']:+.4f} "
                    f"best_guess={rec['lowest_stable']['source_guess']} "
                    f"({rec['wall_seconds']:.1f}s)",
                    flush=True,
                )
        if stab_cache_path is not None:
            stab_cache_path.write_text(json.dumps(stability_audit, indent=2) + "\n", encoding="utf-8")
            print(f"Saved stability cache to {stab_cache_path}", flush=True)
        if phase == "stability":
            return stability_audit
    else:
        assert stab_cache_path is not None and stab_cache_path.exists(), (
            f"Stability cache not found at {stab_cache_path}"
        )
        stability_audit = json.loads(stab_cache_path.read_text(encoding="utf-8"))

    gpu_name = gpu_meta["gpu"]
    pyscf_ver = gpu_meta["pyscf_version"]
    g4p_ver = gpu_meta["gpu4pyscf_version"]

    # 3. Assemble reaction-level decomposition (dE_fwd, dE_rev, dE_rxn = dE_fwd - dE_rev)
    e_maps: dict[str, dict[str, float]] = {
        "e_scf_dz": {s: sp_results[s]["basis_evaluations"]["ma-def2-svp-pol"]["e_scf_xc_eh"] for s in sp_results},
        "e_d4": {s: sp_results[s]["e_d4_eh"] for s in sp_results},
        "e_1srb": {s: sp_results[s]["e_1srb_eh"] for s in sp_results},
        "e_v13_total": {s: sp_results[s]["e_v13_total_eh"] for s in sp_results},
        "e_v13_no_srb_dz": {
            s: sp_results[s]["basis_evaluations"]["ma-def2-svp-pol"]["e_scf_xc_eh"] + sp_results[s]["e_d4_eh"]
            for s in sp_results
        },
    }
    for bname in tz_bases:
        e_maps[f"e_scf_{bname}"] = {
            s: sp_results[s]["basis_evaluations"][bname]["e_scf_xc_eh"] for s in sp_results
        }
        e_maps[f"e_xc_d4_{bname}"] = {
            s: sp_results[s]["basis_evaluations"][bname]["e_scf_xc_eh"] + sp_results[s]["e_d4_eh"]
            for s in sp_results
        }

    # Element-pair 1-SRB energy maps
    all_pair_keys = sorted({k for s in sp_results for k in sp_results[s]["e_1srb_pairs_eh"]})
    pair_maps = {
        pk: {s: sp_results[s]["e_1srb_pairs_eh"].get(pk, 0.0) for s in sp_results}
        for pk in all_pair_keys
    }

    rxn_rows: list[dict[str, Any]] = []
    for num in TARGET_RXNS:
        fwd = rxns[num]["fwd"]
        rev = rxns[num]["rev"]
        r_sid, ts_sid, p_sid = f"{num}-R1", f"{num}-TS", f"{num}-P1"
        stoich_rxn = [(-1, r_sid), (1, p_sid)]
        ref_fwd = fwd["reference_kcal_mol"]
        ref_rev = rev["reference_kcal_mol"]
        ref_rxn = ref_fwd - ref_rev

        def _decomp(stoich: list[tuple[int, str]], ref_val: float) -> dict[str, Any]:
            d_scf_dz = _stoich_kcal(stoich, e_maps["e_scf_dz"])
            d_d4 = _stoich_kcal(stoich, e_maps["e_d4"])
            d_srb = _stoich_kcal(stoich, e_maps["e_1srb"])
            d_v13 = _stoich_kcal(stoich, e_maps["e_v13_total"])
            d_no_srb_dz = _stoich_kcal(stoich, e_maps["e_v13_no_srb_dz"])
            tz_vals = {}
            tz_errs = {}
            bsie_vals = {}
            for bname in tz_bases:
                val = _stoich_kcal(stoich, e_maps[f"e_xc_d4_{bname}"])
                tz_vals[bname] = round(val, 4)
                tz_errs[bname] = round(val - ref_val, 4)
                # Basis-set incompleteness error of DZ relative to TZ (pure SCF+XC shift):
                # delta_BS = E_SCF(DZ) - E_SCF(TZ)
                bsie_vals[bname] = round(d_scf_dz - _stoich_kcal(stoich, e_maps[f"e_scf_{bname}"]), 4)
            srb_pair_kcal = {
                pk: round(_stoich_kcal(stoich, pair_maps[pk]), 4)
                for pk in all_pair_keys
                if abs(_stoich_kcal(stoich, pair_maps[pk])) >= 0.005
            }
            return {
                "ref_kcal_mol": round(ref_val, 4),
                "e_scf_dz_kcal_mol": round(d_scf_dz, 4),
                "e_d4_kcal_mol": round(d_d4, 4),
                "e_1srb_kcal_mol": round(d_srb, 4),
                "e_1srb_pair_breakdown_kcal_mol": srb_pair_kcal,
                "v13_no_srb_dz_kcal_mol": round(d_no_srb_dz, 4),
                "v13_no_srb_dz_err_kcal_mol": round(d_no_srb_dz - ref_val, 4),
                "v13_total_kcal_mol": round(d_v13, 4),
                "v13_total_err_kcal_mol": round(d_v13 - ref_val, 4),
                "v13_xc_d4_tz_kcal_mol": tz_vals,
                "v13_xc_d4_tz_err_kcal_mol": tz_errs,
                "dz_minus_tz_scf_shift_kcal_mol": bsie_vals,
            }

        # Comparator dE_rxn errors from archived prospective manifest
        comp_rxn: dict[str, dict[str, float]] = {}
        for mname in ("gqc-rxn-3c", "r2scan-3c", "wb97x-3c", "m062x-d3", "wb97m-v", "mace-omol"):
            p_fwd = fwd["archived_methods"][mname]["pred_kcal_mol"]
            p_rev = rev["archived_methods"][mname]["pred_kcal_mol"]
            p_rxn = p_fwd - p_rev
            comp_rxn[mname] = {
                "fwd_err": round(fwd["archived_methods"][mname]["err_kcal_mol"], 4),
                "rev_err": round(rev["archived_methods"][mname]["err_kcal_mol"], 4),
                "rxn_pred": round(p_rxn, 4),
                "rxn_err": round(p_rxn - ref_rxn, 4),
            }

        d_fwd = _decomp(fwd["stoichiometry"], ref_fwd)
        d_rev = _decomp(rev["stoichiometry"], ref_rev)
        d_rxn = _decomp(stoich_rxn, ref_rxn)

        # Verify exact reproduction of archived prospective v1.3 barriers
        parity_fwd = abs(d_fwd["v13_total_kcal_mol"] - fwd["archived_methods"]["gqc-rxn-3c"]["pred_kcal_mol"])
        parity_rev = abs(d_rev["v13_total_kcal_mol"] - rev["archived_methods"]["gqc-rxn-3c"]["pred_kcal_mol"])

        rxn_rows.append(
            {
                "reaction": f"TRIP50_{num}",
                "rxn_num": num,
                "formula": sp_results[r_sid]["formula"],
                "bond_change": "Triplet 1,2-silyl Brook migration: R-C(=O)-SiMe3 -> R-C-O-SiMe3 (breaks Si-C, forms Si-O)",
                "d_Si_O_R_TS_P_ang": [
                    sp_results[r_sid]["geometry_summary"]["d_Si_O_ang"],
                    sp_results[ts_sid]["geometry_summary"]["d_Si_O_ang"],
                    sp_results[p_sid]["geometry_summary"]["d_Si_O_ang"],
                ],
                "archived_parity_abs_kcal_mol": {
                    "fwd": round(parity_fwd, 5),
                    "rev": round(parity_rev, 5),
                },
                "dE_fwd": d_fwd,
                "dE_rev": d_rev,
                "dE_rxn": d_rxn,
                "archived_comparators": comp_rxn,
            }
        )

    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 4)

    def _mae(vals: list[float]) -> float:
        return round(float(np.mean(np.abs(vals))), 4)

    summary = {}
    for prop in ("dE_rxn", "dE_fwd", "dE_rev"):
        summary[prop] = {
            "mean_ref_kcal_mol": _mean([r[prop]["ref_kcal_mol"] for r in rxn_rows]),
            "mean_e_scf_dz_kcal_mol": _mean([r[prop]["e_scf_dz_kcal_mol"] for r in rxn_rows]),
            "mean_e_d4_kcal_mol": _mean([r[prop]["e_d4_kcal_mol"] for r in rxn_rows]),
            "mean_e_1srb_kcal_mol": _mean([r[prop]["e_1srb_kcal_mol"] for r in rxn_rows]),
            "mean_v13_no_srb_dz_err_kcal_mol": _mean([r[prop]["v13_no_srb_dz_err_kcal_mol"] for r in rxn_rows]),
            "mae_v13_no_srb_dz_kcal_mol": _mae([r[prop]["v13_no_srb_dz_err_kcal_mol"] for r in rxn_rows]),
            "mean_v13_total_err_kcal_mol": _mean([r[prop]["v13_total_err_kcal_mol"] for r in rxn_rows]),
            "mae_v13_total_kcal_mol": _mae([r[prop]["v13_total_err_kcal_mol"] for r in rxn_rows]),
            "tz_basis_summary": {
                bname: {
                    "mean_err_kcal_mol": _mean([r[prop]["v13_xc_d4_tz_err_kcal_mol"][bname] for r in rxn_rows]),
                    "mae_kcal_mol": _mae([r[prop]["v13_xc_d4_tz_err_kcal_mol"][bname] for r in rxn_rows]),
                    "mean_dz_minus_tz_scf_shift_kcal_mol": _mean(
                        [r[prop]["dz_minus_tz_scf_shift_kcal_mol"][bname] for r in rxn_rows]
                    ),
                }
                for bname in tz_bases
            },
            "archived_comparator_mae_kcal_mol": {
                mname: _mae(
                    [
                        r["archived_comparators"][mname][
                            "rxn_err" if prop == "dE_rxn" else ("fwd_err" if prop == "dE_fwd" else "rev_err")
                        ]
                        for r in rxn_rows
                    ]
                )
                for mname in ("gqc-rxn-3c", "r2scan-3c", "wb97x-3c", "m062x-d3", "wb97m-v", "mace-omol")
            },
        }

    # Print crisp component-attribution tables
    tz_hdr = " ".join(f"{b + '_E':>10s}" for b in tz_bases)
    for prop_label, prop_key in (
        ("dE_rxn = dE_fwd - dE_rev", "dE_rxn"),
        ("dE_fwd (TS - R1)", "dE_fwd"),
        ("dE_rev (TS - P1)", "dE_rev"),
    ):
        print(f"\n=== Component Attribution: {prop_label} (kcal/mol) ===", flush=True)
        print(
            f"{'Rxn':9s} {'Formula':11s} {'Ref':>8s} | {'SCF(DZ)':>8s} {'D4':>7s} {'1-SRB':>7s} | "
            f"{'v1.3':>8s} {'Err':>7s} | {'noSRB_E':>7s} | {tz_hdr} | {'DZ-TZVP':>7s} | {'wB97MV':>7s} {'M062X':>7s}",
            flush=True,
        )
        for r in rxn_rows:
            d = r[prop_key]
            ek = "rxn_err" if prop_key == "dE_rxn" else ("fwd_err" if prop_key == "dE_fwd" else "rev_err")
            tz_vals_str = " ".join(f"{d['v13_xc_d4_tz_err_kcal_mol'][b]:+10.2f}" for b in tz_bases)
            dz_tz = d["dz_minus_tz_scf_shift_kcal_mol"][tz_bases[0]]
            print(
                f"{r['reaction']:9s} {r['formula']:11s} {d['ref_kcal_mol']:8.2f} | "
                f"{d['e_scf_dz_kcal_mol']:8.2f} {d['e_d4_kcal_mol']:7.2f} {d['e_1srb_kcal_mol']:7.2f} | "
                f"{d['v13_total_kcal_mol']:8.2f} {d['v13_total_err_kcal_mol']:+7.2f} | "
                f"{d['v13_no_srb_dz_err_kcal_mol']:+7.2f} | "
                f"{tz_vals_str} | {dz_tz:+7.2f} | "
                f"{r['archived_comparators']['wb97m-v'][ek]:+7.2f} "
                f"{r['archived_comparators']['m062x-d3'][ek]:+7.2f}",
                flush=True,
            )
        s = summary[prop_key]
        tz_mae_str = " ".join(f"{s['tz_basis_summary'][b]['mae_kcal_mol']:10.2f}" for b in tz_bases)
        dz_tz_mean = s["tz_basis_summary"][tz_bases[0]]["mean_dz_minus_tz_scf_shift_kcal_mol"]
        print(
            f"{'MEAN/MAE':9s} {'(n=5)':11s} {s['mean_ref_kcal_mol']:8.2f} | "
            f"{s['mean_e_scf_dz_kcal_mol']:8.2f} {s['mean_e_d4_kcal_mol']:7.2f} {s['mean_e_1srb_kcal_mol']:7.2f} | "
            f"{'':8s} {s['mae_v13_total_kcal_mol']:7.2f} | "
            f"{s['mae_v13_no_srb_dz_kcal_mol']:7.2f} | "
            f"{tz_mae_str} | {dz_tz_mean:+7.2f} | "
            f"{s['archived_comparator_mae_kcal_mol']['wb97m-v']:7.2f} "
            f"{s['archived_comparator_mae_kcal_mol']['m062x-d3']:7.2f}",
            flush=True,
        )

    print("\n=== 1-SRB Element-Pair Breakdown for dE_rxn (P1 - R1, kcal/mol) ===", flush=True)
    for r in rxn_rows:
        print(f"  {r['reaction']}: total={r['dE_rxn']['e_1srb_kcal_mol']:+.3f} | {r['dE_rxn']['e_1srb_pair_breakdown_kcal_mol']}", flush=True)

    manifest = {
        "schema": "gqc-rxn.trip50-si31-35-diagnosis.v1",
        "dataset": "TRIP50-BH (reactions 31-35: triplet 1,2-silyl Brook migrations of acylsilanes)",
        "gpu": gpu_name,
        "pyscf_version": pyscf_ver,
        "gpu4pyscf_version": g4p_ver,
        "grid_level": grid_level,
        "conv_tol": conv_tol,
        "auxbasis": "def2-universal-jkfit",
        "summary": summary,
        "reactions": rxn_rows,
        "trip50_31_orbital_stability_audit": stability_audit,
        "species": sp_results,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved diagnosis manifest to {out_path}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Physical error-decomposition diagnosis on TRIP50-BH silicon reactions 31-35."
    )
    parser.add_argument("--trip50-dir", type=Path, default=DEFAULT_TRIP50_DIR)
    parser.add_argument("--prospective", type=Path, default=DEFAULT_PROSPECTIVE)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--grid-level", type=int, default=3)
    parser.add_argument("--conv-tol", type=float, default=1.0e-9)
    parser.add_argument(
        "--tz-bases",
        type=str,
        default=",".join(DEFAULT_TZ_BASES),
        help="Comma-separated triple-zeta diagnostic basis sets (default: def2-tzvp,def2-tzvpp).",
    )
    parser.add_argument(
        "--phase",
        choices=("all", "gpu", "stability", "finalize"),
        default="all",
        help="Execution phase: all (default), gpu-only, cpu stability-only, or finalize from caches.",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--stability-threads", type=int, default=16)
    parser.add_argument("--stability-grid-level", type=int, default=2)
    parser.add_argument("--stability-conv-tol", type=float, default=1.0e-8)
    args = parser.parse_args()
    tz_bases = tuple(b.strip() for b in args.tz_bases.split(",") if b.strip())
    run_diagnosis(
        trip50_dir=args.trip50_dir,
        prospective_path=args.prospective,
        candidate_path=args.candidate,
        out_path=args.out,
        tz_bases=tz_bases,
        grid_level=args.grid_level,
        conv_tol=args.conv_tol,
        phase=args.phase,
        cache_dir=args.cache_dir,
        stability_threads=args.stability_threads,
        stability_grid_level=args.stability_grid_level,
        stability_conv_tol=args.stability_conv_tol,
    )


if __name__ == "__main__":
    main()
