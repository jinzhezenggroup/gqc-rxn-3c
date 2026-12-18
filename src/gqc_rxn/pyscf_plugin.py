"""Drop-in PySCF/GPU4PySCF calculator interface for GQC-Rxn-3c (H-La, Hf-Rn; RKS/UKS + solvent).

Provides a minimal, reproducible public entry point so any user can evaluate
GQC-Rxn-3c single-point energies and analytic nuclear forces directly inside
standard PySCF or GPU4PySCF—including optional ddCOSMO / PCM implicit solvation—
without requiring custom C++ compilation. Covers the 72 Karlsruhe ``def2-ECP``
elements H-La (Z=1-57) and Hf-Rn (Z=72-86); 4f lanthanides Ce-Lu (Z=58-71) raise
``ValueError`` rather than silently falling back to unphysical all-electron runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from gqc_rxn.datasets import SYMBOL_TO_Z
from gqc_rxn.m1_screen import build_pyscf_rxn3c_calculator, resolve_pyscf_basis
from gqc_rxn.rxn3c_model import (
    SRBParams,
    resolve_pyscf_ecp,
    srb_energy_and_forces,
    validate_def2_elements,
)

# Exact frozen rational definition of GQC-Rxn-3c v1.3 (16 continuous fitted
# parameters paired with fixed physical limits: exchange UEG c_x[0] = 1 - c_x_sr = 9/10,
# opposite-spin correlation UEG c_os[0] = 1, and discrete simple-fraction
# hyperparameters omega, c_x_sr, d4_a1, d4_a2, and 1-SRB eta).
GQC_RXN_3C_FROZEN_SPEC: dict[str, Any] = {
    "basis": "ma-def2-svp-pol",
    "omega": "3/10",
    "c_x_sr": "1/10",
    "c_x": ["9/10", "1944/961", "-3/19", "1114/695", "210/649", "57/23"],
    "c_ss": ["57/839", "157/53", "-1057/209", "-4009/673", "-1748/401"],
    "c_os": ["1/1", "-1037/492", "2792/951", "491/132", "386/645"],
    "d4_s8": "217/771",
    "d4_a1": "9/20",
    "d4_a2": "9/2",
    "srb_weights": [["9/2", "5171/523000"]],
    "srb_z_exp": 1.0,
    "srb_z_mode": "z_val",
}


@dataclass(frozen=True)
class GQCRxn3cResult:
    """Single-point GQC-Rxn-3c result decomposed into electronic, D4, and 1-SRB terms."""

    energy_eh: float
    e_elec_eh: float
    e_d4_eh: float
    e_srb_eh: float
    converged: bool
    forces_eh_bohr: np.ndarray | None = None


def build_gqc_rxn3c_mol(
    symbols: list[str],
    coords_angstrom: np.ndarray | list[list[float]],
    *,
    charge: int = 0,
    spin: int = 0,
) -> Any:
    """Build a PySCF ``Mole`` with ``ma-def2-svp-pol`` and Karlsruhe ``def2-ECP``.

    Supports the 72 elements H-La (``Z = 1..57``) and Hf-Rn (``Z = 72..86``);
    raises ``ValueError`` for 4f lanthanides Ce-Lu (``58 <= Z <= 71``) or
    elements outside ``Z = 1..86``.
    """
    unique_syms = sorted(set(symbols))
    validate_def2_elements(unique_syms)
    basis = resolve_pyscf_basis("ma-def2-svp-pol", unique_syms)
    ecp = resolve_pyscf_ecp("ma-def2-svp-pol", unique_syms)

    from pyscf import gto

    atoms = [
        (sym, (float(c[0]), float(c[1]), float(c[2])))
        for sym, c in zip(symbols, coords_angstrom, strict=True)
    ]
    return gto.M(
        atom=atoms,
        basis=basis,
        ecp=ecp or None,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        verbose=0,
    )


def evaluate_gqc_rxn3c(
    symbols: list[str],
    coords_angstrom: np.ndarray | list[list[float]],
    *,
    charge: int = 0,
    spin: int = 0,
    grid_level: int = 2,
    use_gpu: bool = False,
    compute_forces: bool = False,
    solvent_eps: float | None = None,
    solvent_model: str = "ddcosmo",
    conv_tol: float = 1.0e-9,
) -> GQCRxn3cResult:
    """Evaluate GQC-Rxn-3c total energy (and optional analytic forces) in PySCF or GPU4PySCF.

    Parameters
    ----------
    grid_level:
        PySCF quadrature grid level (default ``2`` for fast screening; production
        benchmark manifests in the paper use ``grid_level=3``).
    use_gpu:
        Use GPU4PySCF for SCF energy evaluation. Analytic nuclear forces with
        ``use_gpu=True`` raise ``NotImplementedError`` because GPU4PySCF's
        ``get_exc_full_response`` instantiates a fresh ``NumInt`` that bypasses
        instance-level custom ``eval_xc_eff`` hooks; use ``use_gpu=False`` (CPU
        PySCF) or native GenerativeQC CUDA for analytic forces.
    solvent_eps:
        Optional static dielectric constant (e.g., ``78.355`` for water or ``7.58``
        for THF). When provided, attaches a continuum solvent wrapper (``ddCOSMO`` on
        CPU or ``PCM`` / C-PCM on GPU4PySCF) seamlessly to the GQC-Rxn-3c SCF object.
    """
    if use_gpu and compute_forces:
        raise NotImplementedError(
            "GPU4PySCF analytic nuclear gradients bypass instance-level custom "
            "eval_xc_eff hooks inside get_exc_full_response; use use_gpu=False "
            "(CPU PySCF) or native GenerativeQC CUDA for analytic GQC-Rxn-3c forces."
        )
    mol = build_gqc_rxn3c_mol(symbols, coords_angstrom, charge=charge, spin=spin)
    mf = build_pyscf_rxn3c_calculator(
        mol, GQC_RXN_3C_FROZEN_SPEC, grid_level=grid_level, use_gpu=use_gpu
    )
    mf.conv_tol = float(conv_tol)

    if solvent_eps is not None:
        model_key = solvent_model.lower()
        if use_gpu or model_key in ("pcm", "cpcm", "c-pcm"):
            mf = mf.PCM()
            mf.with_solvent.method = "C-PCM"
            mf.with_solvent.eps = float(solvent_eps)
        else:
            mf = mf.ddCOSMO()
            mf.with_solvent.eps = float(solvent_eps)

    e_elec = float(mf.kernel())
    converged = bool(mf.converged) and bool(np.isfinite(e_elec))

    s8_val = float(Fraction(GQC_RXN_3C_FROZEN_SPEC["d4_s8"]))
    a1_val = float(Fraction(str(GQC_RXN_3C_FROZEN_SPEC["d4_a1"])))
    a2_val = float(Fraction(str(GQC_RXN_3C_FROZEN_SPEC["d4_a2"])))
    z_arr = np.asarray([SYMBOL_TO_Z[s] for s in symbols], dtype=np.int64)
    coords_bohr = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)

    g_d4: np.ndarray | None = None
    if len(z_arr) < 2:
        e_d4 = 0.0
        if compute_forces:
            g_d4 = np.zeros_like(coords_bohr, dtype=np.float64)
    else:
        try:
            from pyscf.dispersion import dftd4

            d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
            d4.set_param(s6=1.0, s8=s8_val, s9=1.0, a1=a1_val, a2=a2_val)
            res_d4 = d4.get_dispersion(grad=compute_forces)
            e_d4 = float(res_d4["energy"])
            if compute_forces:
                g_d4 = np.asarray(res_d4["gradient"], dtype=np.float64)
        except ModuleNotFoundError:
            from dftd4.interface import DampingParam, DispersionModel

            model = DispersionModel(z_arr.astype(np.int32), coords_bohr, charge=float(charge))
            res_d4 = model.get_dispersion(
                DampingParam(s6=1.0, s8=s8_val, s9=1.0, a1=a1_val, a2=a2_val),
                grad=compute_forces,
            )
            e_d4 = float(res_d4["energy"])
            if compute_forces:
                g_d4 = np.asarray(res_d4["gradient"], dtype=np.float64)

    srb = SRBParams(
        s_srb=float(Fraction(GQC_RXN_3C_FROZEN_SPEC["srb_weights"][0][1])),
        eta=float(Fraction(str(GQC_RXN_3C_FROZEN_SPEC["srb_weights"][0][0]))),
        z_exp=1.0,
        z_mode=str(GQC_RXN_3C_FROZEN_SPEC.get("srb_z_mode", "z_val")),
    )
    e_srb, f_srb = srb_energy_and_forces(z_arr, coords_bohr, srb)

    forces: np.ndarray | None = None
    if compute_forces:
        assert g_d4 is not None
        g_obj = mf.nuc_grad_method()
        if hasattr(g_obj, "grid_response"):
            g_obj.grid_response = True
        g_elec = g_obj.kernel()
        if hasattr(g_elec, "get"):
            g_elec = g_elec.get()
        forces = -(np.asarray(g_elec, dtype=np.float64) + g_d4) + f_srb

    return GQCRxn3cResult(
        energy_eh=e_elec + e_d4 + float(e_srb),
        e_elec_eh=e_elec,
        e_d4_eh=e_d4,
        e_srb_eh=float(e_srb),
        converged=converged,
        forces_eh_bohr=forces,
    )
