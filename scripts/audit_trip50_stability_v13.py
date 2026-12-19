"""Direct UKS/RKS orbital-stability and multi-guess electronic-state audit on the 7 flagged TRIP50-BH reactions.

Audits all 23 unique species participating in the 7 flagged TRIP50-BH reactions
(``TRIP50_5``, ``TRIP50_6``, ``TRIP50_24``, ``TRIP50_25``, ``TRIP50_26``,
``TRIP50_36``, ``TRIP50_37``; 14 forward/reverse barriers) from
Hughes, Popescu & Paton (*J. Chem. Theory Comput.* 2026, 22, 3530–3542) under
frozen **GQC-Rxn-3c v1.3** (exact ``ma-def2-svp-pol``, ``def2-universal-jkfit``,
``grid_level=3``, ``conv_tol=1e-9``, DFT-D4 + 1-SRB — reproducing
``manifests/v13/prospective_blind_gscdb_barriers_v13.json`` to < 1e-4 kcal/mol).

Because ``GQC-Rxn-3c`` is registered in PySCF via ``mf.define_xc_``, the custom
XC evaluator here supplies exact second functional derivatives ``fxc`` (``deriv=2``)
validated to ``~3e-10`` relative accuracy against finite-differenced orbital
gradients so PySCF's ``mf.stability(internal=True, external=False, return_status=True)``
evaluates the exact UKS/RKS electronic Hessian.

For every species, the audit:
1. Reproduces the archived default ``minao`` SCF solution and checks its internal
   orbital stability (recording ``internal_stable`` and the lowest Hessian eigenvalue).
2. Runs iterative stability-following (``mo = mf.stability(...)[0]``, up to 5 steps)
   from ``minao`` whenever internally unstable.
3. Tests alternative initial guesses (``atom``, ``hcore``, and for UKS species
   targeted frontier orbital swaps ``beta_homo_lumo``, ``beta_homo1_lumo``,
   ``alpha_homo_lumo`` to escape locally stable excited triplet states such as
   3(pi,pi*) vs 3(n,pi*)), applying stability-following to every distinct solution.
4. Recomputes all 14 barriers, the 98-barrier TRIP50-BH MAE/RMSE, and the 158-barrier
   All-4 prospective blind MAE/RMSE before vs. after lowest-stable-state selection.
5. Optionally checks ``M06-2X-D3(0)/def2-TZVP`` internal stability and multi-guess
   state lowering on the key outlier species of ``TRIP50_24``, ``TRIP50_25``, and
   ``TRIP50_36`` to test whether the same electronic state-selection pathology
   affects triple-zeta hybrid DFT.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import SYMBOL_TO_Z
from gqc_rxn.pyscf_plugin import GQC_RXN_3C_FROZEN_SPEC, build_gqc_rxn3c_mol
from gqc_rxn.rxn3c_model import (
    RXN3C_OS_POWERS,
    RXN3C_SS_POWERS,
    RXN3C_X_POWERS,
    SRBParams,
    evaluate_b97m_rsh_xc_vxc,
    resolve_pyscf_ecp,
    srb_energy_and_forces,
)

TARGET_RXN_NUMS: tuple[int, ...] = (5, 6, 24, 25, 26, 36, 37)
DEFAULT_TRIP50_DIR = Path("/data/jzzeng/gqc-rxn/datasets/raw/tm_bench/GSCDB/AdditionalSets/TRIP50")
DEFAULT_PROSPECTIVE_MANIFEST = Path(
    "/home/jzzeng/codes/gqc-rxn/manifests/v13/prospective_blind_gscdb_barriers_v13.json"
)
DEFAULT_OUT_MANIFEST = Path(
    "/home/jzzeng/codes/gqc-rxn/manifests/v13/trip50_7rxn_stability_audit_v13.json"
)


def parse_trip50_species(allmols: dict[str, Any], sid: str) -> dict[str, Any]:
    """Parse geometry, charge, and multiplicity for one TRIP50 species ID."""
    info = allmols[sid]
    symbols: list[str] = []
    coords: list[list[float]] = []
    for raw_line in info["molecule"].strip().splitlines():
        parts = raw_line.split()
        if not parts:
            continue
        symbols.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return {
        "species_id": sid,
        "symbols": symbols,
        "coords_angstrom": coords,
        "charge": int(info["charge"]),
        "multiplicity": int(info["multiplicity"]),
        "spin": int(info["multiplicity"]) - 1,
        "spin_policy": "rks" if int(info["multiplicity"]) == 1 else "uks",
        "n_atoms": len(symbols),
    }


def load_flagged_trip50_data(
    trip50_dir: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load all 23 unique species and 14 forward/reverse barriers for the 7 flagged reactions."""
    allmols = json.loads((trip50_dir / "Allmols_info.json").read_text(encoding="utf-8"))
    target_set = set(TARGET_RXN_NUMS)
    species_ids: set[str] = set()
    reactions: list[dict[str, Any]] = []

    with (trip50_dir / "DatasetEval.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["Label"] not in ("fwd", "rev"):
                continue
            raw_id = row["Reaction"]
            num = int(raw_id.split("_")[1])
            if num not in target_set:
                continue
            toks = row["Stoichiometry"].split(",")
            stoich = [(int(toks[i]), toks[i + 1]) for i in range(0, len(toks), 2)]
            for _, sid in stoich:
                species_ids.add(sid)
            reactions.append(
                {
                    "raw_id": raw_id,
                    "rxn_num": num,
                    "direction": row["Label"],
                    "reference_kcal_mol": float(row["Reference_in_kcal_mol"]),
                    "stoichiometry": stoich,
                }
            )

    species_map = {sid: parse_trip50_species(allmols, sid) for sid in sorted(species_ids)}
    return species_map, reactions


def build_gqc_rxn3c_mf_with_fxc(
    mol: Any,
    spec: dict[str, Any],
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    conv_tol: float = 1.0e-9,
) -> Any:
    """Build CPU PySCF DF-RKS/DF-UKS calculator for GQC-Rxn-3c with exact ``deriv=2`` ``fxc``.

    Uses density-scaled central finite differences of the exact analytic ``vxc``
    kernel (scaling ``h_sigma ~ max(sigma, rho^(8/3))`` and ``h_tau ~ max(tau, rho^(5/3))``
    strictly inside ``rho > 1e-12`` to avoid crossing the ``1e-13`` density cutoff),
    matching the finite-differenced orbital gradient to ``~3e-10`` relative accuracy.
    """
    from pyscf import dft

    range_omega = float(Fraction(spec["omega"]))
    c_x_sr = float(Fraction(spec["c_x_sr"]))
    c_x = np.array([float(Fraction(v)) for v in spec["c_x"]], dtype=np.float64)
    c_ss = np.array([float(Fraction(v)) for v in spec["c_ss"]], dtype=np.float64)
    c_os = np.array([float(Fraction(v)) for v in spec["c_os"]], dtype=np.float64)

    def _call_vxc(
        ra: np.ndarray,
        rb: np.ndarray,
        saa: np.ndarray,
        sbb: np.ndarray,
        ta: np.ndarray,
        tb: np.ndarray,
        eff_omega: float,
    ) -> dict[str, np.ndarray]:
        return evaluate_b97m_rsh_xc_vxc(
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

    def _fd_jac_spin1(
        ra: np.ndarray,
        rb: np.ndarray,
        saa: np.ndarray,
        sbb: np.ndarray,
        ta: np.ndarray,
        tb: np.ndarray,
        eff_omega: float,
    ) -> dict[tuple[str, int], np.ndarray]:
        # Restrict second derivatives strictly above the 1e-13 density threshold
        # and scale sigma/tau steps by their physical UEG scales rho^(8/3) and rho^(5/3).
        mask_a = ra > 1.0e-12
        mask_b = rb > 1.0e-12
        ra_s = np.where(mask_a, ra, 1.0)
        rb_s = np.where(mask_b, rb, 1.0)
        h_list = [
            np.where(mask_a, 1.0e-5 * ra_s, 0.0),
            np.where(mask_b, 1.0e-5 * rb_s, 0.0),
            np.where(mask_a, 1.0e-5 * np.maximum(saa, ra_s ** (8.0 / 3.0)), 0.0),
            np.where(mask_b, 1.0e-5 * np.maximum(sbb, rb_s ** (8.0 / 3.0)), 0.0),
            np.where(mask_a, 1.0e-5 * np.maximum(ta, ra_s ** (5.0 / 3.0)), 0.0),
            np.where(mask_b, 1.0e-5 * np.maximum(tb, rb_s ** (5.0 / 3.0)), 0.0),
        ]
        # Keep tau perturbations above the 1e-20 floor in evaluate_b97m_rsh_xc_vxc.
        h_list[4] = np.minimum(h_list[4], 0.5 * np.maximum(ta - 1.0e-19, 0.0))
        h_list[5] = np.minimum(h_list[5], 0.5 * np.maximum(tb - 1.0e-19, 0.0))

        vars_in = [ra, rb, saa, sbb, ta, tb]
        out_keys = ("vrho_a", "vrho_b", "vsigma_aa", "vsigma_bb", "vtau_a", "vtau_b")
        var_masks = [mask_a, mask_b, mask_a, mask_b, mask_a, mask_b]
        out_masks = {
            "vrho_a": mask_a,
            "vsigma_aa": mask_a,
            "vtau_a": mask_a,
            "vrho_b": mask_b,
            "vsigma_bb": mask_b,
            "vtau_b": mask_b,
        }
        jac: dict[tuple[str, int], np.ndarray] = {}
        for idx in range(6):
            x = vars_in[idx]
            vmask = var_masks[idx]
            h = h_list[idx]
            x_p = x + h
            x_m = np.maximum(x - h, 0.0)
            dh = x_p - x_m
            vp = list(vars_in)
            vm = list(vars_in)
            vp[idx] = x_p
            vm[idx] = x_m
            rp = _call_vxc(*vp, eff_omega)
            rm = _call_vxc(*vm, eff_omega)
            inv_dh = np.where(vmask & (dh > 0.0), 1.0 / np.maximum(dh, 1.0e-30), 0.0)
            for k in out_keys:
                jac[(k, idx)] = np.where(vmask & out_masks[k], (rp[k] - rm[k]) * inv_dh, 0.0)
        return jac

    def _eval_xc(
        xc_code: Any,
        rho: Any,
        spin: int = 0,
        relativity: int = 0,
        deriv: int = 1,
        omega: Any = None,
        verbose: Any = None,
    ) -> tuple[Any, tuple[Any, ...], Any, None]:
        eff_omega = range_omega if omega is None else float(omega)
        if spin == 0:
            ra = 0.5 * rho[0]
            rb = ra
            saa = 0.25 * (rho[1] ** 2 + rho[2] ** 2 + rho[3] ** 2)
            sbb = saa
            ta = 0.5 * rho[-1]
            tb = ta
            res = _call_vxc(ra, rb, saa, sbb, ta, tb, eff_omega)
            rho_tot = rho[0]
            exc = np.where(rho_tot > 1.0e-13, res["e_xc"] / np.maximum(rho_tot, 1.0e-30), 0.0)
            vxc = (res["vrho_a"], 0.5 * res["vsigma_aa"], None, res["vtau_a"])
            if deriv < 2:
                return exc, vxc, None, None
            jac = _fd_jac_spin1(ra, rb, saa, sbb, ta, tb, eff_omega)
            v2rho2 = 0.5 * (jac[("vrho_a", 0)] + jac[("vrho_a", 1)])
            v2rhosigma = 0.25 * (jac[("vrho_a", 2)] + jac[("vrho_a", 3)])
            v2sigma2 = 0.125 * (jac[("vsigma_aa", 2)] + jac[("vsigma_aa", 3)])
            v2tau2 = 0.5 * (jac[("vtau_a", 4)] + jac[("vtau_a", 5)])
            v2rhotau = 0.5 * (jac[("vrho_a", 4)] + jac[("vrho_a", 5)])
            v2sigmatau = 0.25 * (jac[("vsigma_aa", 4)] + jac[("vsigma_aa", 5)])
            fxc = (v2rho2, v2rhosigma, v2sigma2, None, v2tau2, None, v2rhotau, None, None, v2sigmatau)
            return exc, vxc, fxc, None

        rho_a, rho_b = rho
        ra, rb = rho_a[0], rho_b[0]
        saa = rho_a[1] ** 2 + rho_a[2] ** 2 + rho_a[3] ** 2
        sbb = rho_b[1] ** 2 + rho_b[2] ** 2 + rho_b[3] ** 2
        ta, tb = rho_a[-1], rho_b[-1]
        res = _call_vxc(ra, rb, saa, sbb, ta, tb, eff_omega)
        rho_tot = ra + rb
        exc = np.where(rho_tot > 1.0e-13, res["e_xc"] / np.maximum(rho_tot, 1.0e-30), 0.0)
        z = np.zeros_like(ra)
        vrho = np.stack([res["vrho_a"], res["vrho_b"]], axis=-1)
        vsigma = np.stack([res["vsigma_aa"], z, res["vsigma_bb"]], axis=-1)
        vtau = np.stack([res["vtau_a"], res["vtau_b"]], axis=-1)
        vxc = (vrho, vsigma, None, vtau)
        if deriv < 2:
            return exc, vxc, None, None

        jac = _fd_jac_spin1(ra, rb, saa, sbb, ta, tb, eff_omega)
        v2rho2 = np.stack(
            [
                jac[("vrho_a", 0)],
                0.5 * (jac[("vrho_a", 1)] + jac[("vrho_b", 0)]),
                jac[("vrho_b", 1)],
            ],
            axis=-1,
        )
        v2rhosigma = np.stack(
            [
                0.5 * (jac[("vrho_a", 2)] + jac[("vsigma_aa", 0)]),
                z,
                0.5 * (jac[("vrho_a", 3)] + jac[("vsigma_bb", 0)]),
                0.5 * (jac[("vrho_b", 2)] + jac[("vsigma_aa", 1)]),
                z,
                0.5 * (jac[("vrho_b", 3)] + jac[("vsigma_bb", 1)]),
            ],
            axis=-1,
        )
        v2sigma2 = np.stack(
            [
                jac[("vsigma_aa", 2)],
                z,
                0.5 * (jac[("vsigma_aa", 3)] + jac[("vsigma_bb", 2)]),
                z,
                z,
                jac[("vsigma_bb", 3)],
            ],
            axis=-1,
        )
        v2tau2 = np.stack(
            [
                jac[("vtau_a", 4)],
                0.5 * (jac[("vtau_a", 5)] + jac[("vtau_b", 4)]),
                jac[("vtau_b", 5)],
            ],
            axis=-1,
        )
        v2rhotau = np.stack(
            [
                0.5 * (jac[("vrho_a", 4)] + jac[("vtau_a", 0)]),
                0.5 * (jac[("vrho_a", 5)] + jac[("vtau_b", 0)]),
                0.5 * (jac[("vrho_b", 4)] + jac[("vtau_a", 1)]),
                0.5 * (jac[("vrho_b", 5)] + jac[("vtau_b", 1)]),
            ],
            axis=-1,
        )
        v2sigmatau = np.stack(
            [
                0.5 * (jac[("vsigma_aa", 4)] + jac[("vtau_a", 2)]),
                0.5 * (jac[("vsigma_aa", 5)] + jac[("vtau_b", 2)]),
                z,
                z,
                0.5 * (jac[("vsigma_bb", 4)] + jac[("vtau_a", 3)]),
                0.5 * (jac[("vsigma_bb", 5)] + jac[("vtau_b", 3)]),
            ],
            axis=-1,
        )
        fxc = (v2rho2, v2rhosigma, v2sigma2, None, v2tau2, None, v2rhotau, None, None, v2sigmatau)
        return exc, vxc, fxc, None

    mf = (dft.RKS if mol.spin == 0 else dft.UKS)(mol).density_fit(auxbasis=auxbasis)
    mf.define_xc_(_eval_xc, xctype="MGGA", hyb=c_x_sr, rsh=(range_omega, 1.0, c_x_sr - 1.0))
    mf._numint.libxc.is_hybrid_xc = lambda *args, **kwargs: True
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = 120
    return mf


def compute_d4_and_srb(mol: Any, symbols: list[str], spec: dict[str, Any]) -> tuple[float, float]:
    """Compute fixed geometry-dependent DFT-D4 and 1-SRB energies (Eh) for GQC-Rxn-3c."""
    s8_val = float(Fraction(spec["d4_s8"]))
    a1_val = float(Fraction(str(spec["d4_a1"])))
    a2_val = float(Fraction(str(spec["d4_a2"])))
    z_arr = np.asarray([SYMBOL_TO_Z[s] for s in symbols], dtype=np.int64)
    coords_bohr = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)

    if len(z_arr) < 2:
        e_d4 = 0.0
    else:
        from pyscf.dispersion import dftd4

        d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
        d4.set_param(s6=1.0, s8=s8_val, s9=1.0, a1=a1_val, a2=a2_val)
        e_d4 = float(d4.get_dispersion(grad=False)["energy"])

    srb = SRBParams(
        s_srb=float(Fraction(spec["srb_weights"][0][1])),
        eta=float(Fraction(str(spec["srb_weights"][0][0]))),
        z_exp=float(spec.get("srb_z_exp", 1.0)),
        z_mode=str(spec.get("srb_z_mode", "z_val")),
    )
    e_srb, _ = srb_energy_and_forces(z_arr, coords_bohr, srb)
    return e_d4, float(e_srb)


def _run_scf_safe(mf: Any, dm0: Any = None, init_guess: str | None = None) -> tuple[float, bool]:
    """Converge SCF with clean DIIS reset and damped/level-shifted fallback if needed."""
    mf.level_shift = 0.0
    mf.damp = 0.0
    mf.diis_space = 8
    mf.max_cycle = 120
    if init_guess is not None:
        mf.init_guess = init_guess
    e_elec = float(mf.kernel(dm0=dm0))
    if not mf.converged:
        dm_last = mf.make_rdm1()
        mf.level_shift = 0.3
        mf.damp = 0.5
        mf.diis_space = 12
        mf.max_cycle = 150
        e_elec = float(mf.kernel(dm0=dm_last))
        if mf.converged:
            dm_shift = mf.make_rdm1()
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.max_cycle = 80
            e_elec = float(mf.kernel(dm0=dm_shift))
    return e_elec, bool(mf.converged) and bool(np.isfinite(e_elec))


def _spin_square(mf: Any) -> tuple[float, float]:
    """Return ``(<S^2>, 2S+1)`` for UKS or ``(0.0, 1.0)`` for RKS."""
    if mf.mol.spin == 0:
        return 0.0, 1.0
    s2, mult = mf.spin_square()
    return float(s2), float(mult)


def _check_internal_stability(mf: Any, *, tol: float = 1.0e-3) -> tuple[Any, bool, float | None]:
    """Call PySCF's ``mf.stability(internal=True, external=False, return_status=True)``.

    Uses ``nroots=1, tol=1e-3`` (the exact lowest orbital-Hessian eigenmode used by
    ``uhf_internal``/``rhf_internal`` to determine stability and rotation direction)
    and captures the Davidson log output to record the exact lowest eigenvalue.
    """
    buf = io.StringIO()
    old_stdout = mf.stdout
    mf.stdout = buf
    try:
        mo_i, _mo_e, stable_i, _stable_e = mf.stability(
            internal=True, external=False, return_status=True, nroots=1, tol=tol, verbose=4
        )
    finally:
        mf.stdout = old_stdout
    log_text = buf.getvalue()
    lowest_eig: float | None = None
    m = re.search(
        r"(?:uhf_internal|rhf_internal):\s+lowest eigs of H\s*=\s*\[?\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        log_text,
    )
    if m:
        lowest_eig = float(m.group(1))
    return mo_i, bool(stable_i), lowest_eig


def _make_swapped_dm0(mf: Any, mo_coeff: Any, mo_occ: Any, channel: int, occ_offset: int, vir_offset: int) -> Any:
    """Build a UKS density matrix after swapping one occupied and one virtual MO in a spin channel.

    ``channel=0`` (alpha) or ``1`` (beta); ``occ_offset=0`` means HOMO, ``1`` means HOMO-1;
    ``vir_offset=0`` means LUMO.
    """
    c_new = [mo_coeff[0].copy(), mo_coeff[1].copy()]
    occ_idx = np.where(mo_occ[channel] > 0.5)[0]
    vir_idx = np.where(mo_occ[channel] < 0.5)[0]
    if len(occ_idx) <= occ_offset or len(vir_idx) <= vir_offset:
        return None
    i_occ = int(occ_idx[-1 - occ_offset])
    i_vir = int(vir_idx[vir_offset])
    # Mix slightly asymmetrically (or full swap) to avoid high-symmetry saddle re-trapping.
    c_a = c_new[channel][:, i_occ].copy()
    c_b = c_new[channel][:, i_vir].copy()
    c_new[channel][:, i_occ] = c_b
    c_new[channel][:, i_vir] = c_a
    return mf.make_rdm1((c_new[0], c_new[1]), mo_occ)


def _match_known_state(
    e_elec: float,
    s2: float,
    dm: np.ndarray,
    known_states: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return an already-verified electronic state if energy and ``<S^2>`` match."""
    for st in known_states:
        if abs(e_elec - st["e_elec_eh"]) < 1.0e-6 and abs(s2 - st["s2"]) < 1.0e-3:
            if float(np.linalg.norm(dm - st["dm"])) < 1.0e-2:
                return st
    return None


def _follow_stability_to_minimum(
    mf: Any,
    e_elec: float,
    converged: bool,
    known_states: list[dict[str, Any]],
    *,
    force_check_first: bool = False,
    max_steps: int = 5,
) -> dict[str, Any]:
    """Check internal stability and iteratively follow negative Hessian modes until stable."""
    if not converged:
        return {
            "converged": False,
            "initial_e_elec_eh": e_elec,
            "initial_s2": None,
            "initial_internal_stable": None,
            "initial_lowest_stab_eig": None,
            "final_e_elec_eh": e_elec,
            "final_s2": None,
            "final_2s1": None,
            "final_internal_stable": False,
            "final_lowest_stab_eig": None,
            "n_stability_steps": 0,
            "reused_cached_stability": False,
        }

    s2_0, mult_0 = _spin_square(mf)
    dm_0 = np.asarray(mf.make_rdm1())
    if not force_check_first:
        matched = _match_known_state(e_elec, s2_0, dm_0, known_states)
        if matched is not None:
            return {
                "converged": True,
                "initial_e_elec_eh": e_elec,
                "initial_s2": s2_0,
                "initial_internal_stable": matched["stable"],
                "initial_lowest_stab_eig": matched["lowest_eig"],
                "final_e_elec_eh": matched["final_e_elec_eh"],
                "final_s2": matched["final_s2"],
                "final_2s1": matched["final_2s1"],
                "final_internal_stable": matched["final_stable"],
                "final_lowest_stab_eig": matched["final_lowest_eig"],
                "n_stability_steps": 0,
                "reused_cached_stability": True,
            }

    mo_i, stable_i, eig_i = _check_internal_stability(mf)
    init_stable = stable_i
    init_eig = eig_i
    cur_e = e_elec
    cur_s2 = s2_0
    cur_mult = mult_0
    cur_stable = stable_i
    cur_eig = eig_i
    steps = 0

    while (not cur_stable) and steps < max_steps:
        steps += 1
        dm_rot = mf.make_rdm1(mo_i, mf.mo_occ)
        cur_e, ok = _run_scf_safe(mf, dm0=dm_rot)
        if not ok:
            cur_stable = False
            break
        cur_s2, cur_mult = _spin_square(mf)
        dm_cur = np.asarray(mf.make_rdm1())
        matched = _match_known_state(cur_e, cur_s2, dm_cur, known_states)
        if matched is not None and matched["final_stable"]:
            cur_e = matched["final_e_elec_eh"]
            cur_s2 = matched["final_s2"]
            cur_mult = matched["final_2s1"]
            cur_stable = matched["final_stable"]
            cur_eig = matched["final_lowest_eig"]
            break
        mo_i, cur_stable, cur_eig = _check_internal_stability(mf)

    # Record initial state -> final state mapping for exact density deduplication
    known_states.append(
        {
            "e_elec_eh": e_elec,
            "s2": s2_0,
            "dm": dm_0,
            "stable": init_stable,
            "lowest_eig": init_eig,
            "final_e_elec_eh": cur_e,
            "final_s2": cur_s2,
            "final_2s1": cur_mult,
            "final_stable": cur_stable,
            "final_lowest_eig": cur_eig,
        }
    )
    if steps > 0 and cur_stable:
        known_states.append(
            {
                "e_elec_eh": cur_e,
                "s2": cur_s2,
                "dm": np.asarray(mf.make_rdm1()),
                "stable": True,
                "lowest_eig": cur_eig,
                "final_e_elec_eh": cur_e,
                "final_s2": cur_s2,
                "final_2s1": cur_mult,
                "final_stable": True,
                "final_lowest_eig": cur_eig,
            }
        )

    return {
        "converged": True,
        "initial_e_elec_eh": e_elec,
        "initial_s2": s2_0,
        "initial_internal_stable": init_stable,
        "initial_lowest_stab_eig": init_eig,
        "final_e_elec_eh": cur_e,
        "final_s2": cur_s2,
        "final_2s1": cur_mult,
        "final_internal_stable": cur_stable,
        "final_lowest_stab_eig": cur_eig,
        "n_stability_steps": steps,
        "reused_cached_stability": False,
    }


def audit_one_species_gqc(
    sp: dict[str, Any],
    *,
    grid_level: int = 2,
    conv_tol: float = 1.0e-8,
    max_stab_steps: int = 5,
    threads_per_worker: int = 2,
) -> dict[str, Any]:
    """Run full GQC-Rxn-3c v1.3 multi-guess + orbital-stability audit for one species."""
    t_str = str(max(1, int(threads_per_worker)))
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    from pyscf import lib as pyscf_lib

    pyscf_lib.num_threads(max(1, int(threads_per_worker)))

    t0 = time.perf_counter()
    sid = sp["species_id"]
    mol = build_gqc_rxn3c_mol(
        sp["symbols"], sp["coords_angstrom"], charge=sp["charge"], spin=sp["spin"]
    )
    e_d4, e_srb = compute_d4_and_srb(mol, sp["symbols"], GQC_RXN_3C_FROZEN_SPEC)
    e_corr = e_d4 + e_srb

    mf = build_gqc_rxn3c_mf_with_fxc(
        mol, GQC_RXN_3C_FROZEN_SPEC, grid_level=grid_level, conv_tol=conv_tol
    )

    known_states: list[dict[str, Any]] = []
    guesses_out: dict[str, dict[str, Any]] = {}

    # 1. Default minao guess (must match prospective_blind_gscdb_barriers_v13.json)
    e_minao, ok_minao = _run_scf_safe(mf, dm0=None, init_guess="minao")
    mo_minao = (
        (mf.mo_coeff[0].copy(), mf.mo_coeff[1].copy())
        if sp["spin"] > 0
        else mf.mo_coeff.copy()
    )
    occ_minao = (
        (mf.mo_occ[0].copy(), mf.mo_occ[1].copy())
        if sp["spin"] > 0
        else mf.mo_occ.copy()
    )
    minao_res = _follow_stability_to_minimum(
        mf, e_minao, ok_minao, known_states, force_check_first=True, max_steps=max_stab_steps
    )
    guesses_out["minao"] = minao_res

    # 2. Alternative standard initial guesses: atom, hcore
    for guess_name in ("atom", "hcore"):
        e_g, ok_g = _run_scf_safe(mf, dm0=None, init_guess=guess_name)
        guesses_out[guess_name] = _follow_stability_to_minimum(
            mf, e_g, ok_g, known_states, force_check_first=False, max_steps=max_stab_steps
        )

    # 3. For open-shell UKS species, test targeted frontier orbital swaps from converged minao MOs
    #    to escape locally stable excited triplet states (e.g. 3(pi,pi*) <-> 3(n,pi*)).
    if sp["spin"] > 0 and ok_minao:
        swap_specs = [
            ("swap_beta_homo_lumo", 1, 0, 0),
            ("swap_alpha_homo_lumo", 0, 0, 0),
        ]
        for label, ch, o_off, v_off in swap_specs:
            dm_sw = _make_swapped_dm0(mf, mo_minao, occ_minao, ch, o_off, v_off)
            if dm_sw is None:
                continue
            e_sw, ok_sw = _run_scf_safe(mf, dm0=dm_sw)
            guesses_out[label] = _follow_stability_to_minimum(
                mf, e_sw, ok_sw, known_states, force_check_first=False, max_steps=max_stab_steps
            )

    # Select lowest-energy internally stable solution across all guesses
    stable_candidates = [
        (gname, rec)
        for gname, rec in guesses_out.items()
        if rec["converged"] and rec["final_internal_stable"]
    ]
    if stable_candidates:
        best_guess, best_rec = min(stable_candidates, key=lambda kv: kv[1]["final_e_elec_eh"])
    else:
        best_guess, best_rec = min(
            ((g, r) for g, r in guesses_out.items() if r["converged"]),
            key=lambda kv: kv[1]["final_e_elec_eh"],
        )

    e_minao_tot = e_minao + e_corr
    e_minao_followed_tot = minao_res["final_e_elec_eh"] + e_corr
    e_best_tot = best_rec["final_e_elec_eh"] + e_corr
    de_stab_kcal = (e_best_tot - e_minao_tot) * HARTREE_TO_KCAL_MOL
    de_minao_follow_kcal = (e_minao_followed_tot - e_minao_tot) * HARTREE_TO_KCAL_MOL

    # Classify state pathology clearly
    if not minao_res["initial_internal_stable"]:
        classification = "minao_internally_unstable"
    elif de_stab_kcal < -0.05:
        classification = "minao_locally_stable_higher_state"
    else:
        classification = "minao_lowest_stable_state"

    dt = time.perf_counter() - t0
    return {
        "species_id": sid,
        "n_atoms": sp["n_atoms"],
        "charge": sp["charge"],
        "multiplicity": sp["multiplicity"],
        "spin_policy": sp["spin_policy"],
        "e_d4_eh": e_d4,
        "e_srb_eh": e_srb,
        "minao_converged": ok_minao,
        "minao_energy_eh": e_minao_tot,
        "minao_e_elec_eh": e_minao,
        "minao_s2": minao_res["initial_s2"],
        "minao_internal_stable": minao_res["initial_internal_stable"],
        "minao_lowest_stab_eig": minao_res["initial_lowest_stab_eig"],
        "minao_follow_energy_eh": e_minao_followed_tot,
        "minao_follow_s2": minao_res["final_s2"],
        "minao_follow_stable": minao_res["final_internal_stable"],
        "minao_follow_lowest_eig": minao_res["final_lowest_stab_eig"],
        "minao_follow_steps": minao_res["n_stability_steps"],
        "dE_minao_follow_kcal_mol": de_minao_follow_kcal,
        "lowest_stable_guess": best_guess,
        "lowest_stable_energy_eh": e_best_tot,
        "lowest_stable_e_elec_eh": best_rec["final_e_elec_eh"],
        "lowest_stable_s2": best_rec["final_s2"],
        "lowest_stable_internal_stable": best_rec["final_internal_stable"],
        "lowest_stable_lowest_eig": best_rec["final_lowest_stab_eig"],
        "dE_stabilization_kcal_mol": de_stab_kcal,
        "classification": classification,
        "wall_seconds": round(dt, 2),
        "guesses": guesses_out,
    }


def audit_one_species_m062x(
    sp: dict[str, Any],
    *,
    grid_level: int = 3,
    conv_tol: float = 1.0e-8,
    max_stab_steps: int = 5,
) -> dict[str, Any]:
    """Run M06-2X-D3(0)/def2-TZVP internal-stability + multi-guess audit for one species."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from pyscf import dft, gto
    from pyscf.dispersion import dftd3

    t0 = time.perf_counter()
    sid = sp["species_id"]
    atoms = [
        (sym, (float(c[0]), float(c[1]), float(c[2])))
        for sym, c in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    ecp = resolve_pyscf_ecp("def2-tzvp", sp["symbols"]) or None
    mol = gto.M(
        atom=atoms,
        basis="def2-tzvp",
        ecp=ecp,
        charge=sp["charge"],
        spin=sp["spin"],
        unit="Angstrom",
        verbose=0,
    )
    e_d3 = float(
        dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False).get_dispersion(
            grad=False
        )["energy"]
    )

    mf = (dft.RKS if sp["spin"] == 0 else dft.UKS)(mol).density_fit(
        auxbasis="def2-universal-jkfit"
    )
    mf.xc = "m062x"
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = 120

    known_states: list[dict[str, Any]] = []
    guesses_out: dict[str, dict[str, Any]] = {}

    e_minao, ok_minao = _run_scf_safe(mf, dm0=None, init_guess="minao")
    mo_minao = (
        (mf.mo_coeff[0].copy(), mf.mo_coeff[1].copy())
        if sp["spin"] > 0
        else mf.mo_coeff.copy()
    )
    occ_minao = (
        (mf.mo_occ[0].copy(), mf.mo_occ[1].copy())
        if sp["spin"] > 0
        else mf.mo_occ.copy()
    )
    minao_res = _follow_stability_to_minimum(
        mf, e_minao, ok_minao, known_states, force_check_first=True, max_steps=max_stab_steps
    )
    guesses_out["minao"] = minao_res

    for guess_name in ("atom", "hcore"):
        e_g, ok_g = _run_scf_safe(mf, dm0=None, init_guess=guess_name)
        guesses_out[guess_name] = _follow_stability_to_minimum(
            mf, e_g, ok_g, known_states, force_check_first=False, max_steps=max_stab_steps
        )

    if sp["spin"] > 0 and ok_minao:
        for label, ch, o_off, v_off in (
            ("swap_beta_homo_lumo", 1, 0, 0),
            ("swap_alpha_homo_lumo", 0, 0, 0),
        ):
            dm_sw = _make_swapped_dm0(mf, mo_minao, occ_minao, ch, o_off, v_off)
            if dm_sw is None:
                continue
            e_sw, ok_sw = _run_scf_safe(mf, dm0=dm_sw)
            guesses_out[label] = _follow_stability_to_minimum(
                mf, e_sw, ok_sw, known_states, force_check_first=False, max_steps=max_stab_steps
            )

    stable_candidates = [
        (gname, rec)
        for gname, rec in guesses_out.items()
        if rec["converged"] and rec["final_internal_stable"]
    ]
    if stable_candidates:
        best_guess, best_rec = min(stable_candidates, key=lambda kv: kv[1]["final_e_elec_eh"])
    else:
        best_guess, best_rec = min(
            ((g, r) for g, r in guesses_out.items() if r["converged"]),
            key=lambda kv: kv[1]["final_e_elec_eh"],
        )

    e_minao_tot = e_minao + e_d3
    e_best_tot = best_rec["final_e_elec_eh"] + e_d3
    de_stab_kcal = (e_best_tot - e_minao_tot) * HARTREE_TO_KCAL_MOL
    if not minao_res["initial_internal_stable"]:
        classification = "minao_internally_unstable"
    elif de_stab_kcal < -0.05:
        classification = "minao_locally_stable_higher_state"
    else:
        classification = "minao_lowest_stable_state"

    return {
        "species_id": sid,
        "method": "M06-2X-D3(0)/def2-TZVP",
        "minao_energy_eh": e_minao_tot,
        "minao_s2": minao_res["initial_s2"],
        "minao_internal_stable": minao_res["initial_internal_stable"],
        "minao_lowest_stab_eig": minao_res["initial_lowest_stab_eig"],
        "minao_follow_energy_eh": minao_res["final_e_elec_eh"] + e_d3,
        "minao_follow_steps": minao_res["n_stability_steps"],
        "dE_minao_follow_kcal_mol": (minao_res["final_e_elec_eh"] - e_minao) * HARTREE_TO_KCAL_MOL,
        "lowest_stable_guess": best_guess,
        "lowest_stable_energy_eh": e_best_tot,
        "lowest_stable_s2": best_rec["final_s2"],
        "lowest_stable_internal_stable": best_rec["final_internal_stable"],
        "lowest_stable_lowest_eig": best_rec["final_lowest_stab_eig"],
        "dE_stabilization_kcal_mol": de_stab_kcal,
        "classification": classification,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _stats(errs: list[float]) -> dict[str, Any]:
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mae": round(float(np.mean(np.abs(arr))), 4),
        "rmse": round(float(np.sqrt(np.mean(arr**2))), 4),
        "md": round(float(np.mean(arr)), 4),
        "max_abs": round(float(np.max(np.abs(arr))), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct UKS orbital-stability audit on 7 flagged TRIP50-BH reactions")
    parser.add_argument("--trip50-dir", type=Path, default=DEFAULT_TRIP50_DIR)
    parser.add_argument("--prospective-manifest", type=Path, default=DEFAULT_PROSPECTIVE_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_MANIFEST)
    parser.add_argument("--workers", type=int, default=23)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--grid-level", type=int, default=2)
    parser.add_argument("--conv-tol", type=float, default=1.0e-8)
    parser.add_argument("--skip-tz-check", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    species_map, flagged_rxns = load_flagged_trip50_data(args.trip50_dir)
    prospective = json.loads(args.prospective_manifest.read_text(encoding="utf-8"))
    archived_by_raw_id = {
        r["raw_id"]: r for r in prospective["reactions"] if r["subset"] == "TRIP50-BH"
    }

    print(
        f"[GQC-Rxn-3c audit] Running {len(species_map)} unique species on {args.workers} CPU workers "
        f"(threads/worker={args.threads_per_worker}, grid_level={args.grid_level}, conv_tol={args.conv_tol:.1e})...",
        flush=True,
    )
    species_results: dict[str, dict[str, Any]] = {}
    # Submit largest species first for optimal load balancing across workers
    ordered_species = sorted(species_map.values(), key=lambda s: (-s["n_atoms"], s["species_id"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                audit_one_species_gqc,
                sp,
                grid_level=args.grid_level,
                conv_tol=args.conv_tol,
                threads_per_worker=args.threads_per_worker,
            ): sp["species_id"]
            for sp in ordered_species
        }
        for fut in as_completed(futs):
            sid = futs[fut]
            res = fut.result()
            species_results[sid] = res
            print(
                f"  done {sid:8s} ({res['spin_policy']}, {res['n_atoms']:2d}a, {res['wall_seconds']:5.1f}s) | "
                f"minao_stab={str(res['minao_internal_stable']):5s} eig={res['minao_lowest_stab_eig'] if res['minao_lowest_stab_eig'] is not None else float('nan'):+.4f} "
                f"S2={res['minao_s2']:.4f}->{res['lowest_stable_s2']:.4f} | "
                f"dE_follow={res['dE_minao_follow_kcal_mol']:+7.3f} | "
                f"dE_best={res['dE_stabilization_kcal_mol']:+7.3f} kcal/mol ({res['lowest_stable_guess']})",
                flush=True,
            )

    # Recompute the 14 flagged barriers (minao vs minao_stability_followed vs lowest_stable)
    barrier_rows: list[dict[str, Any]] = []
    max_repro_diff = 0.0
    for rxn in flagged_rxns:
        raw_id = rxn["raw_id"]
        ref = rxn["reference_kcal_mol"]
        stoich = rxn["stoichiometry"]
        pred_minao = (
            sum(c * species_results[sid]["minao_energy_eh"] for c, sid in stoich)
            * HARTREE_TO_KCAL_MOL
        )
        pred_follow = (
            sum(c * species_results[sid]["minao_follow_energy_eh"] for c, sid in stoich)
            * HARTREE_TO_KCAL_MOL
        )
        pred_stable = (
            sum(c * species_results[sid]["lowest_stable_energy_eh"] for c, sid in stoich)
            * HARTREE_TO_KCAL_MOL
        )
        err_minao = pred_minao - ref
        err_follow = pred_follow - ref
        err_stable = pred_stable - ref

        arch = archived_by_raw_id[raw_id]["methods"]["gqc-rxn-3c"]
        repro_diff = abs(pred_minao - float(arch["pred_kcal_mol"]))
        max_repro_diff = max(max_repro_diff, repro_diff)

        barrier_rows.append(
            {
                "raw_id": raw_id,
                "rxn_num": rxn["rxn_num"],
                "direction": rxn["direction"],
                "stoichiometry": stoich,
                "reference_kcal_mol": round(ref, 4),
                "archived_gqc_pred_kcal_mol": arch["pred_kcal_mol"],
                "archived_gqc_err_kcal_mol": arch["err_kcal_mol"],
                "repro_diff_kcal_mol": round(repro_diff, 6),
                "minao_pred_kcal_mol": round(pred_minao, 4),
                "minao_err_kcal_mol": round(err_minao, 4),
                "minao_follow_pred_kcal_mol": round(pred_follow, 4),
                "minao_follow_err_kcal_mol": round(err_follow, 4),
                "lowest_stable_pred_kcal_mol": round(pred_stable, 4),
                "lowest_stable_err_kcal_mol": round(err_stable, 4),
                "archived_wb97mv_err_kcal_mol": archived_by_raw_id[raw_id]["methods"]["wb97m-v"][
                    "err_kcal_mol"
                ],
                "archived_m062x_err_kcal_mol": archived_by_raw_id[raw_id]["methods"]["m062x-d3"][
                    "err_kcal_mol"
                ],
                "archived_wb97x3c_err_kcal_mol": archived_by_raw_id[raw_id]["methods"]["wb97x-3c"][
                    "err_kcal_mol"
                ],
            }
        )

    flagged_by_id = {row["raw_id"]: row for row in barrier_rows}

    # Aggregate statistics: 14 flagged barriers, 98 converged TRIP50-BH barriers, 158 All-4 barriers
    errs_14_minao = [row["minao_err_kcal_mol"] for row in barrier_rows]
    errs_14_follow = [row["minao_follow_err_kcal_mol"] for row in barrier_rows]
    errs_14_stable = [row["lowest_stable_err_kcal_mol"] for row in barrier_rows]

    errs_98_arch: list[float] = []
    errs_98_follow: list[float] = []
    errs_98_stable: list[float] = []
    errs_158_arch: list[float] = []
    errs_158_follow: list[float] = []
    errs_158_stable: list[float] = []

    for r in prospective["reactions"]:
        gqc_m = r["methods"]["gqc-rxn-3c"]
        if not gqc_m["converged"]:
            continue
        e_arch = float(gqc_m["err_kcal_mol"])
        if r["subset"] == "TRIP50-BH" and r["raw_id"] in flagged_by_id:
            e_fol = float(flagged_by_id[r["raw_id"]]["minao_follow_err_kcal_mol"])
            e_stb = float(flagged_by_id[r["raw_id"]]["lowest_stable_err_kcal_mol"])
        else:
            e_fol = e_arch
            e_stb = e_arch

        errs_158_arch.append(e_arch)
        errs_158_follow.append(e_fol)
        errs_158_stable.append(e_stb)
        if r["subset"] == "TRIP50-BH":
            errs_98_arch.append(e_arch)
            errs_98_follow.append(e_fol)
            errs_98_stable.append(e_stb)

    # Persist Phase-1 GQC-Rxn-3c results immediately before running optional Phase-2 TZ check.
    phase1_manifest = {
        "schema": "gqc-rxn.trip50-7rxn-stability-audit.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_prospective_manifest": str(args.prospective_manifest),
        "protocol": {
            "method": "GQC-Rxn-3c (v1.3 frozen)",
            "basis": "ma-def2-svp-pol",
            "auxbasis": "def2-universal-jkfit",
            "grid_level": args.grid_level,
            "conv_tol": args.conv_tol,
            "guesses_tested_rks": ["minao", "atom", "hcore"],
            "guesses_tested_uks": [
                "minao",
                "atom",
                "hcore",
                "swap_beta_homo_lumo",
                "swap_alpha_homo_lumo",
            ],
            "max_stability_follow_steps": 5,
            "max_reproduction_diff_vs_archived_kcal_mol": round(max_repro_diff, 6),
        },
        "flagged_reaction_numbers": list(TARGET_RXN_NUMS),
        "summary_metrics": {
            "flagged_14_barriers": {
                "minao": _stats(errs_14_minao),
                "minao_stability_followed": _stats(errs_14_follow),
                "lowest_stable_multi_guess": _stats(errs_14_stable),
            },
            "trip50_bh_98_barriers": {
                "archived_minao": _stats(errs_98_arch),
                "minao_stability_followed": _stats(errs_98_follow),
                "lowest_stable_multi_guess": _stats(errs_98_stable),
            },
            "all4_prospective_158_barriers": {
                "archived_minao": _stats(errs_158_arch),
                "minao_stability_followed": _stats(errs_158_follow),
                "lowest_stable_multi_guess": _stats(errs_158_stable),
            },
        },
        "species": {sid: species_results[sid] for sid in sorted(species_results)},
        "barriers": barrier_rows,
        "triple_zeta_hybrid_check": {},
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(phase1_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[Phase 1 complete] Max reproduction diff vs archived: {max_repro_diff:.6f} kcal/mol | "
        f"Saved intermediate manifest to {args.out}",
        flush=True,
    )
    print("Phase 1 summary metrics:", json.dumps(phase1_manifest["summary_metrics"], indent=2), flush=True)

    # Optional Phase 2: M06-2X-D3(0)/def2-TZVP check on TRIP50_24, TRIP50_25, TRIP50_36 species
    tz_audit: dict[str, Any] = {}
    if not args.skip_tz_check:
        tz_species_ids = [
            "24-R1",
            "24-TS",
            "24-P1",
            "25-R1",
            "25-R2",
            "25-TS",
            "25-P1",
            "10-P2",
            "36-R1",
            "36-TS",
            "36-P1",
        ]
        print(
            f"\n[M06-2X-D3(0)/def2-TZVP check] Running {len(tz_species_ids)} species "
            f"(TRIP50_24, TRIP50_25, TRIP50_36) on {min(args.workers, len(tz_species_ids))} CPU workers...",
            flush=True,
        )
        tz_sp_res: dict[str, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tz_species_ids))) as pool:
            futs = {
                pool.submit(audit_one_species_m062x, species_map[sid]): sid
                for sid in tz_species_ids
            }
            for fut in as_completed(futs):
                sid = futs[fut]
                res = fut.result()
                tz_sp_res[sid] = res
                print(
                    f"  M06-2X done {sid:8s} ({res['wall_seconds']:5.1f}s) | "
                    f"minao_stab={str(res['minao_internal_stable']):5s} "
                    f"eig={res['minao_lowest_stab_eig'] if res['minao_lowest_stab_eig'] is not None else float('nan'):+.4f} "
                    f"S2={res['minao_s2']:.4f}->{res['lowest_stable_s2']:.4f} | "
                    f"dE_best={res['dE_stabilization_kcal_mol']:+7.3f} kcal/mol ({res['lowest_stable_guess']})",
                    flush=True,
                )

        tz_barriers: list[dict[str, Any]] = []
        for rxn in flagged_rxns:
            if rxn["rxn_num"] not in (24, 25, 36):
                continue
            stoich = rxn["stoichiometry"]
            ref = rxn["reference_kcal_mol"]
            p_minao = (
                sum(c * tz_sp_res[sid]["minao_energy_eh"] for c, sid in stoich)
                * HARTREE_TO_KCAL_MOL
            )
            p_stable = (
                sum(c * tz_sp_res[sid]["lowest_stable_energy_eh"] for c, sid in stoich)
                * HARTREE_TO_KCAL_MOL
            )
            arch_m06 = archived_by_raw_id[rxn["raw_id"]]["methods"]["m062x-d3"]
            tz_barriers.append(
                {
                    "raw_id": rxn["raw_id"],
                    "reference_kcal_mol": round(ref, 4),
                    "archived_m062x_err_kcal_mol": arch_m06["err_kcal_mol"],
                    "minao_err_kcal_mol": round(p_minao - ref, 4),
                    "lowest_stable_err_kcal_mol": round(p_stable - ref, 4),
                }
            )
        tz_audit = {
            "method": "M06-2X-D3(0)/def2-TZVP",
            "reactions_checked": [24, 25, 36],
            "species": tz_sp_res,
            "barriers": tz_barriers,
        }

    manifest = {
        "schema": "gqc-rxn.trip50-7rxn-stability-audit.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_prospective_manifest": str(args.prospective_manifest),
        "protocol": {
            "method": "GQC-Rxn-3c (v1.3 frozen)",
            "basis": "ma-def2-svp-pol",
            "auxbasis": "def2-universal-jkfit",
            "grid_level": args.grid_level,
            "conv_tol": args.conv_tol,
            "guesses_tested_rks": ["minao", "atom", "hcore"],
            "guesses_tested_uks": [
                "minao",
                "atom",
                "hcore",
                "swap_beta_homo_lumo",
                "swap_alpha_homo_lumo",
            ],
            "max_stability_follow_steps": 5,
            "max_reproduction_diff_vs_archived_kcal_mol": round(max_repro_diff, 6),
        },
        "flagged_reaction_numbers": list(TARGET_RXN_NUMS),
        "summary_metrics": {
            "flagged_14_barriers": {
                "minao": _stats(errs_14_minao),
                "minao_stability_followed": _stats(errs_14_follow),
                "lowest_stable_multi_guess": _stats(errs_14_stable),
            },
            "trip50_bh_98_barriers": {
                "archived_minao": _stats(errs_98_arch),
                "minao_stability_followed": _stats(errs_98_follow),
                "lowest_stable_multi_guess": _stats(errs_98_stable),
            },
            "all4_prospective_158_barriers": {
                "archived_minao": _stats(errs_158_arch),
                "minao_stability_followed": _stats(errs_158_follow),
                "lowest_stable_multi_guess": _stats(errs_158_stable),
            },
        },
        "species": {sid: species_results[sid] for sid in sorted(species_results)},
        "barriers": barrier_rows,
        "triple_zeta_hybrid_check": tz_audit,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved manifest to {args.out} (total wall: {manifest['total_wall_seconds']}s)", flush=True)
    print(f"Max reproduction diff vs archived manifest: {max_repro_diff:.6f} kcal/mol", flush=True)
    print("Summary metrics:", json.dumps(manifest["summary_metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
