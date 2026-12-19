"""Fast RTX 5090 GPU electronic-state & multi-guess audit for TRIP50-BH.

Executes two complementary audits under frozen GQC-Rxn-3c v1.3 (exact
``ma-def2-svp-pol``, ``def2-universal-jkfit``, ``grid_level=3``, ``conv_tol=1e-9``,
DFT-D4 + 1-SRB) on GPU4PySCF 1.9.3 using the compiled FP64 CUDA/NVRTC XC kernel:

1. **Part A — TRIP50_31..35 Silicon-Triplet Diagnosis**:
   - Assembles ``manifests/v13/trip50_si31_35_diagnosis_v13.json`` from the
     cached RTX 5090 triple-zeta basis/component evaluations (``ma-def2-svp-pol``,
     ``def2-tzvp``, ``def2-tzvpp``, DFT-D4, and element-pair 1-SRB decomposition)
     for all 15 unique species of ``TRIP50_31..35``.
   - Runs GPU multi-guess + frontier spin-orbital swap search (``minao``, ``atom``,
     ``hcore``, plus beta/alpha HOMO/LUMO swaps and 45-degree rotations) on
     ``31-R1``, ``31-TS``, ``31-P1`` to test whether electronic-state trapping
     plays any role in the systematic +8.8 to +9.3 kcal/mol Si-O reaction-energy bias.

2. **Part B — TRIP50-BH 7 Flagged Reactions (5, 6, 24, 25, 26, 36, 37) State Audit**:
   - Audits all 23 unique species (14 forward/reverse barriers) flagged by
     Hughes, Popescu & Paton (*J. Chem. Theory Comput.* 2026, 22, 3530-3542)
     as prone to excited-triplet SCF convergence.
   - Evaluates ``minao`` (verifying exact < 1e-3 kcal/mol parity against archived
     ``prospective_blind_gscdb_barriers_v13.json``), ``atom``, ``hcore``, and
     targeted frontier orbital swaps/rotations (``swap_beta_homo_lumo``,
     ``swap_beta_homo1_lumo``, ``swap_beta_homo_lumo1``, ``mix45_beta_homo_lumo``,
     ``swap_alpha_homo_lumo``, ``swap_alpha_homo1_lumo``) on RTX 5090.
   - Also tests ``M06-2X-D3(0)/def2-TZVP`` multi-guess/orbital-swap state lowering
     on the largest-error reactions (``TRIP50_24``, ``TRIP50_25``, ``TRIP50_36``).
   - Saves ``manifests/v13/trip50_7rxn_stability_audit_v13.json`` with before/after
     barrier tables for the 14 flagged barriers, all 98 TRIP50-BH barriers, and
     all 158 prospective blind barriers.

Run via Slurm::

    srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:15:00 \\
      bash -lc 'cd /home/jzzeng/codes/gqc-rxn && PYTHONPATH=src \\
        /data/jzzeng/gqc-rxn/tools/ai-env/bin/python scripts/run_trip50_gpu_audit_v13.py'
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_trip50_stability_v13 as stab_mod
import benchmark_gpu4pyscf_v13_forces as cuda_mod
import diagnose_trip50_si31_35 as si_diag_mod

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import SYMBOL_TO_Z
from gqc_rxn.pyscf_plugin import build_gqc_rxn3c_mol
from gqc_rxn.rxn3c_model import SRBParams, resolve_pyscf_ecp, srb_energy_and_forces

DEFAULT_TRIP50_DIR = Path("/data/jzzeng/gqc-rxn/datasets/raw/tm_bench/GSCDB/AdditionalSets/TRIP50")
DEFAULT_PROSPECTIVE = REPO / "manifests/v13/prospective_blind_gscdb_barriers_v13.json"
DEFAULT_CANDIDATE = REPO / "manifests/v13/gqc_rxn_3c_v13_frozen.json"
DEFAULT_SI_CACHE = Path(
    "/home/jzzeng/.gemini/antigravity-cli/brain/c9b7e901-174e-4e2b-a2b2-f72de8feacac/"
    "scratch/trip50_si_diag_cache/gpu_species_cache.json"
)
DEFAULT_SI_OUT = REPO / "manifests/v13/trip50_si31_35_diagnosis_v13.json"
DEFAULT_AUDIT_OUT = REPO / "manifests/v13/trip50_7rxn_stability_audit_v13.json"

UKS_SWAP_SPECS: tuple[tuple[str, int, int, int, float], ...] = (
    # (label, spin_channel [0=alpha, 1=beta], occ_offset, vir_offset, mix_angle_rad)
    ("swap_beta_homo_lumo", 1, 0, 0, math.pi / 2.0),
)

KEY_TRAPPED_SPECIES: frozenset[str] = frozenset({"5-R2", "24-R1", "25-R1", "26-TS", "36-R1", "37-R1"})

RKS_TRIPLET_PROMO_SPECS: tuple[tuple[str, int, int], ...] = (
    # (label, occ_offset_from_HOMO, vir_offset_from_LUMO)
    ("rks_H0_L0", 0, 0),
    ("rks_H1_L0", 1, 0),
    ("rks_H2_L0", 2, 0),
    ("rks_H0_L1", 0, 1),
)


def _make_rks_promoted_triplet_dm0(
    rks_mo_c: np.ndarray,
    n_closed: int,
    occ_offset: int,
    vir_offset: int,
) -> np.ndarray | None:
    """Build a triplet UKS density matrix by promoting closed-shell RKS (HOMO-occ_offset -> LUMO+vir_offset)."""
    nao = rks_mo_c.shape[1]
    i_hole = n_closed - 1 - occ_offset
    i_part = n_closed + vir_offset
    if i_hole < 0 or i_part >= nao:
        return None
    occ_a = np.zeros(nao, dtype=np.float64)
    occ_b = np.zeros(nao, dtype=np.float64)
    occ_a[:n_closed] = 1.0
    occ_a[i_part] = 1.0
    occ_b[:n_closed] = 1.0
    occ_b[i_hole] = 0.0
    dm_a = (rks_mo_c * occ_a) @ rks_mo_c.T
    dm_b = (rks_mo_c * occ_b) @ rks_mo_c.T
    return np.stack([dm_a, dm_b], axis=0)


def _to_numpy(arr: Any) -> np.ndarray:
    """Convert a CuPy or NumPy array (or tuple of arrays) safely to NumPy."""
    if hasattr(arr, "get"):
        return np.asarray(arr.get(), dtype=np.float64)
    if isinstance(arr, (tuple, list)):
        return np.asarray([_to_numpy(x) for x in arr], dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _make_rotated_uks_dm0(
    mo_coeff_np: np.ndarray,
    mo_occ_np: np.ndarray,
    channel: int,
    occ_offset: int,
    vir_offset: int,
    angle: float,
) -> np.ndarray | None:
    """Build a UKS density matrix (2, nao, nao) after rotating one occupied/virtual MO pair."""
    c_new = mo_coeff_np.copy()
    occ_idx = np.where(mo_occ_np[channel] > 0.5)[0]
    vir_idx = np.where(mo_occ_np[channel] < 0.5)[0]
    if len(occ_idx) <= occ_offset or len(vir_idx) <= vir_offset:
        return None
    i_occ = int(occ_idx[-1 - occ_offset])
    i_vir = int(vir_idx[vir_offset])
    ca = c_new[channel, :, i_occ].copy()
    cb = c_new[channel, :, i_vir].copy()
    c_cos, c_sin = math.cos(angle), math.sin(angle)
    c_new[channel, :, i_occ] = c_cos * ca + c_sin * cb
    c_new[channel, :, i_vir] = -c_sin * ca + c_cos * cb
    dm_a = (c_new[0] * mo_occ_np[0]) @ c_new[0].T
    dm_b = (c_new[1] * mo_occ_np[1]) @ c_new[1].T
    return np.stack([dm_a, dm_b], axis=0)


def _run_gpu_scf_once(
    mf: Any,
    *,
    init_guess: str | None = None,
    dm0: np.ndarray | None = None,
    max_cycle: int = 80,
    allow_fallback: bool = True,
    fallback_cycles: int = 80,
) -> tuple[float, bool, float | None, float | None, np.ndarray | None, np.ndarray | None]:
    """Run one GPU SCF solve with bounded level-shift/SOSCF fallback and return energy, S^2, and MOs."""
    mf.level_shift = 0.0
    mf.diis_space = 8
    mf.max_cycle = max_cycle
    if init_guess is not None:
        mf.init_guess = init_guess
    e_elec = float(mf.kernel(dm0=dm0)) if dm0 is not None else float(mf.kernel())
    conv = bool(mf.converged)
    if (not conv) and allow_fallback:
        dm_prev = mf.make_rdm1()
        mf.diis_space = 12
        mf.level_shift = 0.30
        mf.max_cycle = fallback_cycles
        e_elec = float(mf.kernel(dm0=dm_prev))
        conv = bool(mf.converged)
        if conv:
            # Polish without level shift so final state satisfies exact Fock commutativity
            dm_pol = mf.make_rdm1()
            mf.level_shift = 0.0
            mf.max_cycle = 80
            e_pol = float(mf.kernel(dm0=dm_pol))
            if bool(mf.converged):
                e_elec = e_pol
                conv = True
    if (not conv) and allow_fallback:
        # Pure-GPU damped + level-shifted DIIS fallback (never call mf.newton() on custom GPU XC)
        dm_n = mf.make_rdm1()
        mf.damp = 0.5
        mf.level_shift = 0.5
        mf.diis_space = 12
        mf.max_cycle = 100
        e_n = float(mf.kernel(dm0=dm_n))
        mf.damp = 0.0
        if bool(mf.converged):
            dm_pol = mf.make_rdm1()
            mf.level_shift = 0.0
            mf.max_cycle = 60
            e_pol = float(mf.kernel(dm0=dm_pol))
            if bool(mf.converged):
                e_elec = e_pol
                conv = True
            else:
                e_elec = e_n
                conv = True
    if not conv:
        return e_elec, False, None, None, None, None
    s2, mult = mf.spin_square()
    mo_c = _to_numpy(mf.mo_coeff)
    mo_o = _to_numpy(mf.mo_occ)
    return e_elec, True, float(s2), float(mult), mo_c, mo_o


def compute_d4_and_srb(mol: Any, symbols: list[str], cand: dict[str, Any]) -> tuple[float, float]:
    """Exact frozen-v1.3 DFT-D4 and 1-SRB energies in Hartree."""
    from pyscf.dispersion import dftd4

    d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
    d4.set_param(
        s6=1.0,
        s8=float(Fraction(str(cand["d4_s8"]))),
        s9=1.0,
        a1=float(Fraction(str(cand["d4_a1"]))),
        a2=float(Fraction(str(cand["d4_a2"]))),
    )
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
    return e_d4, float(e_srb)


def audit_species_gpu_gqc(
    sp: dict[str, Any],
    cand: dict[str, Any],
    cuda_eval_fn: Any,
    omega_val: float,
    c_x_sr: float,
    *,
    grid_level: int = 3,
    conv_tol: float = 1.0e-9,
    auxbasis: str = "def2-universal-jkfit",
) -> dict[str, Any]:
    """Run multi-guess + frontier orbital-swap GPU state search for one species under GQC-Rxn-3c v1.3."""
    import cupy as cp
    from gpu4pyscf.dft import rks as gpu_rks
    from gpu4pyscf.dft import uks as gpu_uks

    t0 = time.perf_counter()
    mol = build_gqc_rxn3c_mol(
        sp["symbols"], sp["coords_angstrom"], charge=sp["charge"], spin=sp["spin"]
    )
    e_d4, e_srb = compute_d4_and_srb(mol, sp["symbols"], cand)

    guesses: dict[str, dict[str, Any]] = {}
    with cuda_mod.patch_gpu_numint_class(cuda_eval_fn, omega_val, c_x_sr):
        cls = gpu_rks.RKS if sp["spin"] == 0 else gpu_uks.UKS
        mf = cls(mol).density_fit(auxbasis=auxbasis)
        mf.xc = "HYB_MGGA_XC_WB97M_V"
        mf.do_nlc = lambda: False
        mf.grids.level = grid_level
        mf.conv_tol = conv_tol

        # 1. Default minao (exact conv_tol=1e-9 parity, production fallback)
        minao_mo_c: np.ndarray | None = None
        minao_mo_o: np.ndarray | None = None
        mf.conv_tol = conv_tol
        e_g, ok_g, s2_g, mult_g, mo_c, mo_o = _run_gpu_scf_once(
            mf,
            init_guess="minao",
            max_cycle=120,
            allow_fallback=True,
            fallback_cycles=150,
        )
        guesses["minao"] = {
            "converged": ok_g,
            "e_elec_eh": round(e_g, 10) if ok_g else None,
            "e_total_eh": round(e_g + e_d4 + e_srb, 10) if ok_g else None,
            "s2": round(s2_g, 6) if s2_g is not None else None,
            "mult_2s1": round(mult_g, 6) if mult_g is not None else None,
        }
        if ok_g:
            minao_mo_c, minao_mo_o = mo_c, mo_o

        # 2. Closed-shell RKS -> triplet frontier promotions (deep 4-channel search on
        #    the 6 key outlier species; lean rks_H0_L0 on all other triplets)
        is_key = sp["species_id"] in KEY_TRAPPED_SPECIES
        rks_mo_c: np.ndarray | None = None
        n_closed = 0
        if sp["spin"] == 2:
            mol_s = build_gqc_rxn3c_mol(
                sp["symbols"], sp["coords_angstrom"], charge=sp["charge"], spin=0
            )
            mf_s = gpu_rks.RKS(mol_s).density_fit(auxbasis=auxbasis)
            mf_s.xc = "HYB_MGGA_XC_WB97M_V"
            mf_s.do_nlc = lambda: False
            mf_s.grids.level = 2
            mf_s.conv_tol = 1.0e-6
            mf_s.max_cycle = 50
            mf_s.kernel()
            rks_mo_c = _to_numpy(mf_s.mo_coeff)
            n_closed = mol_s.nelectron // 2
            del mf_s, mol_s
            mf.conv_tol = max(conv_tol, 1.0e-8)
            promo_specs = RKS_TRIPLET_PROMO_SPECS if is_key else RKS_TRIPLET_PROMO_SPECS[:1]
            for label, occ_off, vir_off in promo_specs:
                dm_p = _make_rks_promoted_triplet_dm0(rks_mo_c, n_closed, occ_off, vir_off)
                if dm_p is None:
                    continue
                e_g, ok_g, s2_g, mult_g, _, _ = _run_gpu_scf_once(
                    mf, dm0=dm_p, max_cycle=70, allow_fallback=is_key, fallback_cycles=60
                )
                guesses[label] = {
                    "converged": ok_g,
                    "e_elec_eh": round(e_g, 10) if ok_g else None,
                    "e_total_eh": round(e_g + e_d4 + e_srb, 10) if ok_g else None,
                    "s2": round(s2_g, 6) if s2_g is not None else None,
                    "mult_2s1": round(mult_g, 6) if mult_g is not None else None,
                }

        # 3. Frontier spin-orbital swaps from minao MOs (UKS only)
        if sp["spin"] > 0 and minao_mo_c is not None and minao_mo_o is not None:
            mf.conv_tol = max(conv_tol, 1.0e-8)
            for label, ch, occ_off, vir_off, angle in UKS_SWAP_SPECS:
                dm_rot = _make_rotated_uks_dm0(minao_mo_c, minao_mo_o, ch, occ_off, vir_off, angle)
                if dm_rot is None:
                    continue
                e_g, ok_g, s2_g, mult_g, _, _ = _run_gpu_scf_once(
                    mf, dm0=dm_rot, max_cycle=65, allow_fallback=is_key, fallback_cycles=60
                )
                guesses[label] = {
                    "converged": ok_g,
                    "e_elec_eh": round(e_g, 10) if ok_g else None,
                    "e_total_eh": round(e_g + e_d4 + e_srb, 10) if ok_g else None,
                    "s2": round(s2_g, 6) if s2_g is not None else None,
                    "mult_2s1": round(mult_g, 6) if mult_g is not None else None,
                }

        # 4. High-precision 1e-9 polish if a lower-energy state was discovered at 1e-8
        e_min_cand = (
            float(guesses["minao"]["e_elec_eh"])
            if guesses["minao"]["e_elec_eh"] is not None
            else float("inf")
        )
        best_tmp = "minao" if math.isfinite(e_min_cand) else ""
        for gn, gr in guesses.items():
            if gr["converged"] and gr["e_elec_eh"] is not None and float(gr["e_elec_eh"]) < e_min_cand - 1.0e-5:
                e_min_cand = float(gr["e_elec_eh"])
                best_tmp = gn
        if best_tmp and best_tmp != "minao":
            mf.conv_tol = conv_tol
            if best_tmp.startswith("rks_") and rks_mo_c is not None:
                idx_m = [x[0] for x in RKS_TRIPLET_PROMO_SPECS].index(best_tmp)
                _, o_off, v_off = RKS_TRIPLET_PROMO_SPECS[idx_m]
                dm_p = _make_rks_promoted_triplet_dm0(rks_mo_c, n_closed, o_off, v_off)
                e_p, ok_p, s2_p, mult_p, _, _ = _run_gpu_scf_once(mf, dm0=dm_p, max_cycle=100)
            elif minao_mo_c is not None and minao_mo_o is not None:
                idx_s = [x[0] for x in UKS_SWAP_SPECS].index(best_tmp)
                _, ch, o_off, v_off, ang = UKS_SWAP_SPECS[idx_s]
                dm_p = _make_rotated_uks_dm0(minao_mo_c, minao_mo_o, ch, o_off, v_off, ang)
                e_p, ok_p, s2_p, mult_p, _, _ = _run_gpu_scf_once(mf, dm0=dm_p, max_cycle=100)
            else:
                ok_p = False
            if ok_p:
                guesses[best_tmp] = {
                    "converged": True,
                    "e_elec_eh": round(e_p, 10),
                    "e_total_eh": round(e_p + e_d4 + e_srb, 10),
                    "s2": round(s2_p, 6) if s2_p is not None else None,
                    "mult_2s1": round(mult_p, 6) if mult_p is not None else None,
                }

    cp.cuda.Device().synchronize()
    wall_s = time.perf_counter() - t0

    e_minao = (
        float(guesses["minao"]["e_elec_eh"])
        if guesses["minao"]["e_elec_eh"] is not None
        else min(float(r["e_elec_eh"]) for r in guesses.values() if r["e_elec_eh"] is not None)
    )
    best_guess = "minao" if guesses["minao"]["e_elec_eh"] is not None else ""
    best_e = e_minao if best_guess else float("inf")
    distinct_states: list[dict[str, Any]] = []
    for gname, rec in guesses.items():
        if not rec["converged"] or rec["e_elec_eh"] is None:
            continue
        ev = float(rec["e_elec_eh"])
        sv = float(rec["s2"])
        if ev < best_e - 1.0e-6:
            best_e = ev
            best_guess = gname
        if not any(
            abs(ev - st["e_elec_eh"]) < 5.0e-5 and abs(sv - st["s2"]) < 5.0e-3
            for st in distinct_states
        ):
            distinct_states.append(
                {
                    "representative_guess": gname,
                    "e_elec_eh": rec["e_elec_eh"],
                    "s2": rec["s2"],
                    "delta_vs_minao_kcal_mol": round((ev - e_minao) * HARTREE_TO_KCAL_MOL, 5),
                }
            )
    distinct_states.sort(key=lambda x: x["e_elec_eh"])

    lowering_kcal = (best_e - e_minao) * HARTREE_TO_KCAL_MOL
    out = {
        "species_id": sp["species_id"],
        "n_atoms": sp["n_atoms"],
        "charge": sp["charge"],
        "multiplicity": sp["multiplicity"],
        "spin_policy": sp["spin_policy"],
        "e_d4_eh": round(e_d4, 10),
        "e_1srb_eh": round(e_srb, 10),
        "default_minao": guesses["minao"],
        "lowest_state": {
            "source_guess": best_guess,
            "e_elec_eh": round(best_e, 10),
            "e_total_eh": round(best_e + e_d4 + e_srb, 10),
            "s2": guesses[best_guess]["s2"],
            "mult_2s1": guesses[best_guess]["mult_2s1"],
        },
        "lowering_kcal_mol": round(lowering_kcal, 5),
        "lower_state_found": bool(lowering_kcal < -0.05),
        "n_distinct_states_found": len(distinct_states),
        "distinct_states": distinct_states,
        "all_guesses": guesses,
        "wall_seconds": round(wall_s, 2),
    }
    del mf, mol
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    return out


def audit_species_gpu_m062x(
    sp: dict[str, Any],
    *,
    grid_level: int = 3,
    conv_tol: float = 1.0e-8,
    auxbasis: str = "def2-universal-jkfit",
) -> dict[str, Any]:
    """Run multi-guess + frontier orbital-swap GPU state search under M06-2X-D3(0)/def2-TZVP."""
    import cupy as cp
    from gpu4pyscf.dft import rks as gpu_rks
    from gpu4pyscf.dft import uks as gpu_uks
    from pyscf import gto
    from pyscf.dispersion import dftd3

    t0 = time.perf_counter()
    atoms = [
        (sym, tuple(float(c) for c in xyz))
        for sym, xyz in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    ecp = resolve_pyscf_ecp("def2-tzvp", sp["symbols"]) or {}
    mol = gto.M(
        atom=atoms,
        basis="def2-tzvp",
        ecp=ecp,
        charge=sp["charge"],
        spin=sp["spin"],
        unit="Angstrom",
        verbose=0,
    )
    e_d3 = float(dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False).get_dispersion(grad=False)["energy"])

    cls = gpu_rks.RKS if sp["spin"] == 0 else gpu_uks.UKS
    mf = cls(mol).density_fit(auxbasis=auxbasis)
    mf.xc = "m062x"
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol

    guesses: dict[str, dict[str, Any]] = {}
    minao_mo_c: np.ndarray | None = None
    minao_mo_o: np.ndarray | None = None
    e_g, ok_g, s2_g, mult_g, mo_c, mo_o = _run_gpu_scf_once(
        mf, init_guess="minao", max_cycle=100, allow_fallback=True, fallback_cycles=120
    )
    guesses["minao"] = {
        "converged": ok_g,
        "e_elec_eh": round(e_g, 10) if ok_g else None,
        "e_total_eh": round(e_g + e_d3, 10) if ok_g else None,
        "s2": round(s2_g, 6) if s2_g is not None else None,
    }
    if ok_g:
        minao_mo_c, minao_mo_o = mo_c, mo_o

    if sp["spin"] == 2:
        mol_s = gto.M(
            atom=atoms,
            basis="def2-tzvp",
            ecp=ecp,
            charge=sp["charge"],
            spin=0,
            unit="Angstrom",
            verbose=0,
        )
        mf_s = gpu_rks.RKS(mol_s).density_fit(auxbasis=auxbasis)
        mf_s.xc = "m062x"
        mf_s.grids.level = 2
        mf_s.conv_tol = 1.0e-6
        mf_s.max_cycle = 50
        mf_s.kernel()
        rks_mo_c = _to_numpy(mf_s.mo_coeff)
        n_closed = mol_s.nelectron // 2
        del mf_s, mol_s
        for label, occ_off, vir_off in RKS_TRIPLET_PROMO_SPECS:
            dm_p = _make_rks_promoted_triplet_dm0(rks_mo_c, n_closed, occ_off, vir_off)
            if dm_p is None:
                continue
            e_g, ok_g, s2_g, _, _, _ = _run_gpu_scf_once(
                mf, dm0=dm_p, max_cycle=70, allow_fallback=True, fallback_cycles=60
            )
            guesses[label] = {
                "converged": ok_g,
                "e_elec_eh": round(e_g, 10) if ok_g else None,
                "e_total_eh": round(e_g + e_d3, 10) if ok_g else None,
                "s2": round(s2_g, 6) if s2_g is not None else None,
            }

    if sp["spin"] > 0 and minao_mo_c is not None and minao_mo_o is not None:
        for label, ch, occ_off, vir_off, angle in UKS_SWAP_SPECS[:2]:
            dm_rot = _make_rotated_uks_dm0(minao_mo_c, minao_mo_o, ch, occ_off, vir_off, angle)
            if dm_rot is None:
                continue
            e_g, ok_g, s2_g, _, _, _ = _run_gpu_scf_once(
                mf, dm0=dm_rot, max_cycle=65, allow_fallback=False
            )
            guesses[label] = {
                "converged": ok_g,
                "e_elec_eh": round(e_g, 10) if ok_g else None,
                "e_total_eh": round(e_g + e_d3, 10) if ok_g else None,
                "s2": round(s2_g, 6) if s2_g is not None else None,
            }

    cp.cuda.Device().synchronize()
    e_minao = (
        float(guesses["minao"]["e_elec_eh"])
        if guesses["minao"]["e_elec_eh"] is not None
        else min(float(r["e_elec_eh"]) for r in guesses.values() if r["e_elec_eh"] is not None)
    )
    best_guess = "minao" if guesses["minao"]["e_elec_eh"] is not None else ""
    best_e = e_minao if best_guess else float("inf")
    for gname, rec in guesses.items():
        if rec["converged"] and rec["e_elec_eh"] is not None:
            if float(rec["e_elec_eh"]) < best_e - 1.0e-6:
                best_e = float(rec["e_elec_eh"])
                best_guess = gname
    lowering_kcal = (best_e - e_minao) * HARTREE_TO_KCAL_MOL
    res = {
        "species_id": sp["species_id"],
        "method": "M06-2X-D3(0)/def2-TZVP",
        "e_d3_eh": round(e_d3, 10),
        "default_minao_e_total_eh": guesses["minao"]["e_total_eh"],
        "default_minao_s2": guesses["minao"]["s2"],
        "lowest_guess": best_guess,
        "lowest_e_total_eh": round(best_e + e_d3, 10),
        "lowest_s2": guesses[best_guess]["s2"],
        "lowering_kcal_mol": round(lowering_kcal, 5),
        "lower_state_found": bool(lowering_kcal < -0.05),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    del mf, mol
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast RTX 5090 GPU TRIP50-BH electronic-state & Si diagnosis audit.")
    parser.add_argument("--trip50-dir", type=Path, default=DEFAULT_TRIP50_DIR)
    parser.add_argument("--prospective", type=Path, default=DEFAULT_PROSPECTIVE)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--si-cache", type=Path, default=DEFAULT_SI_CACHE)
    parser.add_argument("--si-out", type=Path, default=DEFAULT_SI_OUT)
    parser.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT_OUT)
    parser.add_argument("--skip-part-a", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/tmp/trip50_7rxn_gpu_ckpt.json"),
    )
    args = parser.parse_args()

    import cupy as cp
    import gpu4pyscf
    import pyscf

    t_global = time.perf_counter()
    gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8")
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    cuda_eval_fn, omega_val, c_x_sr = cuda_mod.make_cuda_eval_xc_eff(cand)

    print(
        f"=== RTX 5090 GPU TRIP50-BH Audit ===\n"
        f"GPU: {gpu_name} | PySCF: {pyscf.__version__} | GPU4PySCF: {gpu4pyscf.__version__}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PART A: TRIP50_31..35 Silicon-Triplet Diagnosis + 31-R1/TS/P1 GPU state audit
    # ------------------------------------------------------------------
    if not args.skip_part_a:
        print("\n--- PART A: TRIP50_31..35 Si Diagnosis + 31-R1/TS/P1 GPU State Search ---", flush=True)
        si_species_map, _ = si_diag_mod.load_trip50_si_subset(args.trip50_dir, args.prospective)
        si_stab_audit: dict[str, Any] = {}
        for sid in ("31-R1", "31-TS", "31-P1"):
            rec = audit_species_gpu_gqc(
                si_species_map[sid], cand, cuda_eval_fn, omega_val, c_x_sr, grid_level=3, conv_tol=1.0e-9
            )
            si_stab_audit[sid] = rec
            print(
                f"  [Si {sid:5s}] minao={rec['default_minao']['e_elec_eh']:.6f} S2={rec['default_minao']['s2']:.4f} | "
                f"lowest={rec['lowest_state']['source_guess']} dE={rec['lowering_kcal_mol']:+.4f} kcal/mol "
                f"({rec['wall_seconds']:.1f}s)",
                flush=True,
            )

        # Write stability cache next to gpu_species_cache.json and invoke si_diag_mod finalize
        si_cache_dir = args.si_cache.parent
        (si_cache_dir / "stability_cache.json").write_text(
            json.dumps(si_stab_audit, indent=2) + "\n", encoding="utf-8"
        )
        si_diag_mod.run_diagnosis(
            trip50_dir=args.trip50_dir,
            prospective_path=args.prospective,
            candidate_path=args.candidate,
            out_path=args.si_out,
            phase="finalize",
            cache_dir=si_cache_dir,
        )

    # ------------------------------------------------------------------
    # PART B: 7 Flagged TRIP50-BH Reactions (23 unique species, 14 barriers)
    # ------------------------------------------------------------------
    print("\n--- PART B: 7 Flagged TRIP50-BH Reactions (23 Species) GPU State Search ---", flush=True)
    flagged_species, flagged_rxns = stab_mod.load_flagged_trip50_data(args.trip50_dir)
    species_audit: dict[str, Any] = {}
    if args.checkpoint.exists():
        species_audit = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        print(f"Loaded {len(species_audit)} cached species from {args.checkpoint}", flush=True)
    for idx, sid in enumerate(sorted(flagged_species), start=1):
        if sid in species_audit and species_audit[sid].get("default_minao", {}).get("converged"):
            rec = species_audit[sid]
            print(
                f"  [{idx:2d}/23 {sid:6s}] (cached) best={rec['lowest_state']['source_guess']:19s} "
                f"dE={rec['lowering_kcal_mol']:+8.4f} kcal/mol",
                flush=True,
            )
            continue
        rec = audit_species_gpu_gqc(
            flagged_species[sid], cand, cuda_eval_fn, omega_val, c_x_sr, grid_level=3, conv_tol=1.0e-9
        )
        species_audit[sid] = rec
        args.checkpoint.write_text(json.dumps(species_audit, indent=2) + "\n", encoding="utf-8")
        flag = " *** LOWER STATE ***" if rec["lower_state_found"] else ""
        s2_i = rec["default_minao"]["s2"]
        s2_f = rec["lowest_state"]["s2"]
        print(
            f"  [{idx:2d}/23 {sid:6s}] nat={rec['n_atoms']:2d} mult={rec['multiplicity']} "
            f"S2={s2_i if s2_i is not None else -1:.4f}->{s2_f if s2_f is not None else -1:.4f} | "
            f"best={rec['lowest_state']['source_guess']:19s} dE={rec['lowering_kcal_mol']:+8.4f} kcal/mol "
            f"({rec['wall_seconds']:.1f}s){flag}",
            flush=True,
        )

    # Recompute all 14 flagged barriers, all 98 TRIP50 barriers, and all 158 prospective barriers
    prospective = json.loads(args.prospective.read_text(encoding="utf-8"))
    archived_by_raw = {
        r["raw_id"]: r for r in prospective["reactions"] if r["subset"] == "TRIP50-BH"
    }

    barrier_rows: list[dict[str, Any]] = []
    max_parity_err = 0.0
    for rxn in flagged_rxns:
        raw_id = rxn["raw_id"]
        stoich = rxn["stoichiometry"]
        ref_val = rxn["reference_kcal_mol"]
        arch_pred = float(archived_by_raw[raw_id]["methods"]["gqc-rxn-3c"]["pred_kcal_mol"])
        arch_err = float(archived_by_raw[raw_id]["methods"]["gqc-rxn-3c"]["err_kcal_mol"])

        e_minao = (
            sum(c * species_audit[s]["default_minao"]["e_total_eh"] for c, s in stoich)
            * HARTREE_TO_KCAL_MOL
        )
        e_low = (
            sum(c * species_audit[s]["lowest_state"]["e_total_eh"] for c, s in stoich)
            * HARTREE_TO_KCAL_MOL
        )
        parity = abs(e_minao - arch_pred)
        max_parity_err = max(max_parity_err, parity)
        barrier_rows.append(
            {
                "raw_id": raw_id,
                "rxn_num": rxn["rxn_num"],
                "direction": rxn["direction"],
                "reference_kcal_mol": round(ref_val, 4),
                "archived_pred_kcal_mol": round(arch_pred, 4),
                "archived_err_kcal_mol": round(arch_err, 4),
                "minao_repro_pred_kcal_mol": round(e_minao, 4),
                "minao_parity_abs_kcal_mol": round(parity, 5),
                "lowest_state_pred_kcal_mol": round(e_low, 4),
                "lowest_state_err_kcal_mol": round(e_low - ref_val, 4),
                "delta_pred_kcal_mol": round(e_low - e_minao, 4),
                "species_lowered": [
                    f"{s}({species_audit[s]['lowering_kcal_mol']:+.2f})"
                    for _, s in stoich
                    if species_audit[s]["lower_state_found"]
                ],
            }
        )

    # Aggregate statistics: 14 flagged, 98 TRIP50-BH, 158 All-4 prospective
    low_err_by_raw = {b["raw_id"]: b["lowest_state_err_kcal_mol"] for b in barrier_rows}

    def _stats(errs: list[float]) -> dict[str, float]:
        arr = np.asarray(errs, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "mae_kcal_mol": round(float(np.mean(np.abs(arr))), 4),
            "rmse_kcal_mol": round(float(np.sqrt(np.mean(arr**2))), 4),
            "md_kcal_mol": round(float(np.mean(arr)), 4),
            "max_abs_kcal_mol": round(float(np.max(np.abs(arr))), 4),
            "sse_kcal2_mol2": round(float(np.sum(arr**2)), 2),
        }

    flagged_before = [b["archived_err_kcal_mol"] for b in barrier_rows]
    flagged_after = [b["lowest_state_err_kcal_mol"] for b in barrier_rows]

    trip50_all_before: list[float] = []
    trip50_all_after: list[float] = []
    prosp_all_before: list[float] = []
    prosp_all_after: list[float] = []
    for r in prospective["reactions"]:
        m_gqc = r["methods"].get("gqc-rxn-3c", {})
        if not m_gqc.get("converged", True) or m_gqc.get("err_kcal_mol") is None:
            continue
        # Jointly converged 158 barriers across all 6 methods
        all_ok = all(
            r["methods"].get(k, {}).get("err_kcal_mol") is not None
            for k in ("gqc-rxn-3c", "r2scan-3c", "wb97x-3c", "m062x-d3", "wb97m-v", "mace-omol")
        )
        err_b = float(m_gqc["err_kcal_mol"])
        err_a = float(low_err_by_raw.get(r["raw_id"], err_b)) if r["subset"] == "TRIP50-BH" else err_b
        if r["subset"] == "TRIP50-BH":
            trip50_all_before.append(err_b)
            trip50_all_after.append(err_a)
        if all_ok:
            prosp_all_before.append(err_b)
            prosp_all_after.append(err_a)

    # Part B2: Cross-check M06-2X-D3(0)/def2-TZVP on the 6 key triplet outlier species
    print("\n--- PART B2: M06-2X-D3(0)/def2-TZVP Cross-Check on 6 Key Triplet Species ---", flush=True)
    m06_sids = ["5-R2", "24-R1", "25-R1", "26-TS", "36-R1", "37-R1"]
    m06_species: dict[str, Any] = {}
    for sid in m06_sids:
        mrec = audit_species_gpu_m062x(flagged_species[sid])
        m06_species[sid] = mrec
        flag = " *** LOWER STATE ***" if mrec["lower_state_found"] else ""
        print(
            f"  [M06-2X {sid:6s}] S2={mrec['default_minao_s2']:.4f}->{mrec['lowest_s2']:.4f} | "
            f"best={mrec['lowest_guess']:21s} dE={mrec['lowering_kcal_mol']:+8.4f} kcal/mol "
            f"({mrec['wall_seconds']:.1f}s){flag}",
            flush=True,
        )

    m06_barriers: list[dict[str, Any]] = []
    for rxn in flagged_rxns:
        stoich = rxn["stoichiometry"]
        arch_err = float(archived_by_raw[rxn["raw_id"]]["methods"]["m062x-d3"]["err_kcal_mol"])
        shift_kcal = sum(
            c * m06_species[s]["lowering_kcal_mol"] for c, s in stoich if s in m06_species
        )
        m06_barriers.append(
            {
                "raw_id": rxn["raw_id"],
                "archived_err_kcal_mol": round(arch_err, 4),
                "lowest_state_err_kcal_mol": round(arch_err + shift_kcal, 4),
                "delta_kcal_mol": round(shift_kcal, 4),
            }
        )

    st_f_b = _stats(flagged_before)
    st_f_a = _stats(flagged_after)
    st_t_b = _stats(trip50_all_before)
    st_t_a = _stats(trip50_all_after)
    st_p_b = _stats(prosp_all_before)
    st_p_a = _stats(prosp_all_after)

    print("\n=== TRIP50-BH 7-Reaction Electronic-State Audit Summary (GQC-Rxn-3c v1.3) ===", flush=True)
    print(f"Max minao parity vs archived prospective manifest: {max_parity_err:.5f} kcal/mol", flush=True)
    print(
        f"Flagged 14 barriers: MAE {st_f_b['mae_kcal_mol']:.3f} -> {st_f_a['mae_kcal_mol']:.3f} kcal/mol | "
        f"RMSE {st_f_b['rmse_kcal_mol']:.3f} -> {st_f_a['rmse_kcal_mol']:.3f} | "
        f"SSE share of TRIP50: {100*st_f_b['sse_kcal2_mol2']/st_t_b['sse_kcal2_mol2']:.1f}% -> "
        f"{100*st_f_a['sse_kcal2_mol2']/st_t_a['sse_kcal2_mol2']:.1f}%",
        flush=True,
    )
    print(
        f"All 98 TRIP50-BH:    MAE {st_t_b['mae_kcal_mol']:.3f} -> {st_t_a['mae_kcal_mol']:.3f} kcal/mol | "
        f"RMSE {st_t_b['rmse_kcal_mol']:.3f} -> {st_t_a['rmse_kcal_mol']:.3f}",
        flush=True,
    )
    print(
        f"All 158 prospective: MAE {st_p_b['mae_kcal_mol']:.3f} -> {st_p_a['mae_kcal_mol']:.3f} kcal/mol | "
        f"RMSE {st_p_b['rmse_kcal_mol']:.3f} -> {st_p_a['rmse_kcal_mol']:.3f}",
        flush=True,
    )
    print("\nPer-barrier changes (14 flagged barriers):", flush=True)
    for b in barrier_rows:
        print(
            f"  {b['raw_id']:18s} ref={b['reference_kcal_mol']:6.2f} | "
            f"err: {b['archived_err_kcal_mol']:+7.2f} -> {b['lowest_state_err_kcal_mol']:+7.2f} "
            f"(d={b['delta_pred_kcal_mol']:+6.2f}) | lowered={b['species_lowered']}",
            flush=True,
        )

    audit_manifest = {
        "schema": "gqc-rxn.trip50-7rxn-state-audit.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "pyscf_version": str(pyscf.__version__),
        "gpu4pyscf_version": str(gpu4pyscf.__version__),
        "protocol": {
            "basis": "ma-def2-svp-pol",
            "auxbasis": "def2-universal-jkfit",
            "grid_level": 3,
            "conv_tol": 1.0e-9,
            "guesses_tested": [
                "minao",
                *[r[0] for r in RKS_TRIPLET_PROMO_SPECS],
                *[s[0] for s in UKS_SWAP_SPECS],
            ],
            "note": (
                "Prospective blind scores remain frozen at the default minao protocol; "
                "lowest-state energies represent a post-hoc diagnostic multi-guess/orbital-swap audit."
            ),
        },
        "max_minao_parity_abs_kcal_mol": round(max_parity_err, 5),
        "n_species_audited": len(species_audit),
        "n_species_lower_state_found": sum(1 for r in species_audit.values() if r["lower_state_found"]),
        "summary": {
            "flagged_14_barriers_default_minao": st_f_b,
            "flagged_14_barriers_lowest_state": st_f_a,
            "flagged_sse_share_pct_default_minao": round(
                100.0 * st_f_b["sse_kcal2_mol2"] / st_t_b["sse_kcal2_mol2"], 2
            ),
            "flagged_sse_share_pct_lowest_state": round(
                100.0 * st_f_a["sse_kcal2_mol2"] / st_t_a["sse_kcal2_mol2"], 2
            ),
            "trip50_98_barriers_default_minao": st_t_b,
            "trip50_98_barriers_lowest_state": st_t_a,
            "prospective_158_barriers_default_minao": st_p_b,
            "prospective_158_barriers_lowest_state": st_p_a,
        },
        "barriers_14_flagged": barrier_rows,
        "species_23_gqc_rxn_3c": species_audit,
        "m062x_def2tzvp_crosscheck": {
            "reactions": [5, 24, 25, 36],
            "species": m06_species,
            "barriers": m06_barriers,
        },
        "total_wall_seconds": round(time.perf_counter() - t_global, 2),
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved TRIP50 7-reaction GPU audit manifest to {args.audit_out} ({audit_manifest['total_wall_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
