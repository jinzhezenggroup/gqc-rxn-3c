"""Strictly same-version GPU4PySCF 1.9.3 single-RTX 5090 timing benchmark across all 6 DFT methods.

Measures cold-density DF-RKS energy + analytical nuclear gradient (E+F) wall-clock
timings on the 45-atom fluorinated organic molecule ``BH9::BH9_02_68P`` under an
identical software stack (PySCF 2.14.0, GPU4PySCF 1.9.3, Skala 1.1.1) and unified
protocol (grid level 2, ``conv_tol=1e-9``, ``auxbasis="def2-universal-jkfit"``,
``grid_response=True``, after a tiny H2O warmup) across all six DFT comparators:

1. GQC-Rxn-3c (frozen v1.3, compiled FP64 CUDA/NVRTC XC kernel; plus Python/NumPy XC hook)
2. r2SCAN-3c (+gCP) — ``def2-mtzvpp`` / ``def2-universal-jkfit`` + DFT-D4 + gCP
3. wB97X-3c — ``vDZP`` + ``vDZP-ECP`` / ``def2-universal-jkfit`` + DFT-D4
4. M06-2X-D3(0)/def2-TZVP — ``def2-tzvp`` / ``def2-universal-jkfit`` + DFT-D3(0)
5. wB97M-V/def2-TZVPD — ``def2-tzvpd`` / ``def2-universal-jkfit`` + VV10 (``nlcgrids.level=1``)
6. Skala-1.1/def2-TZVP — ``def2-tzvp`` / ``def2-universal-jkfit`` + DFT-D3 (matched grid 2,
   plus an optional reference run at Skala's default grid level 3 for comparison against
   archived grid-3 timings).

GPU execution must be launched through Slurm ``srun`` (without modifying
``CUDA_VISIBLE_DEVICES``), e.g.::

    srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:25:00 \\
      bash -lc 'PYTHONPATH=src /data/jzzeng/gqc-rxn/tools/ai-env/bin/python \\
        scripts/benchmark_gpu4pyscf_193_all_baselines.py'
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent

DEFAULT_BUNDLE = REPO / "datasets/frozen/benchmark_bundle_2026-12-04-v1.json"
DEFAULT_CANDIDATE = REPO / "manifests/v13/gqc_rxn_3c_v13_frozen.json"
DEFAULT_VDZP = Path("/data/jzzeng/gqc-rxn/datasets/raw/vdzp_hrn.nwchem")
DEFAULT_OUT = REPO / "manifests/v13/rtx5090_timing_v13_unified_193.json"
REF_181_SAME_BACKEND = REPO / "manifests/pub/reviewer_audits/rtx5090_same_backend_timing.json"
REF_181_SKALA = REPO / "manifests/pub/ai_tb/skala_gpu_timing.json"
DEFAULT_SPECIES_ID = "BH9::BH9_02_68P"


def _install_skala_gpu4pyscf_compat_shim() -> None:
    """Strip legacy ``strict_grid_order`` kwarg for Skala 1.1.1 on GPU4PySCF >= 1.9.

    GPU4PySCF >= 1.9 unconditionally preserves strict grid ordering and removed the
    ``strict_grid_order`` keyword argument from ``_block_loop``, whereas ``skala==1.1.1``
    still forwards it through ``NumInt.block_loop``.
    """
    import gpu4pyscf.dft.numint as gni

    if "strict_grid_order" not in inspect.signature(gni._block_loop).parameters:
        orig_bl = gni.NumInt.block_loop
        if not getattr(orig_bl, "_gqc_rxn_compat", False):

            def _compat_bl(self: Any, *args: Any, **kwargs: Any) -> Any:
                kwargs.pop("strict_grid_order", None)
                return orig_bl(self, *args, **kwargs)

            _compat_bl._gqc_rxn_compat = True  # type: ignore[attr-defined]
            gni.NumInt.block_loop = _compat_bl


def _sync_cuda(*, with_torch: bool = False) -> None:
    """Synchronize CuPy (and optionally PyTorch) CUDA streams before reading wall clocks."""
    import cupy as cp

    cp.cuda.Device().synchronize()
    if with_torch:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _free_gpu_memory(*, with_torch: bool = False) -> None:
    """Release cached CuPy and PyTorch GPU allocations cleanly between method runs."""
    import cupy as cp

    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    if with_torch:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _load_v13_cuda_helpers() -> Any:
    """Import the verified frozen-v1.3 NVRTC CUDA XC helpers from the sibling script."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import benchmark_gpu4pyscf_v13_forces as v13_mod

    return v13_mod


def _warmup_gpu_contexts(cand: dict[str, Any], *, include_skala: bool = True) -> Any:
    """Warm up CuPy/GPU4PySCF, the NVRTC GQC-Rxn-3c XC kernel, and Skala-1.1 on H2O.

    Running a single tiny H2O E+F warmup excludes one-time CUDA context initialization,
    NVRTC JIT compilation, and TorchScript model-loading overhead from the cold-density
    45-atom SCF/gradient timings.

    Returns the preloaded Skala-1.1 functional object (or ``None`` if Skala is skipped).
    """
    from gpu4pyscf.dft import rks as gpu_rks
    from pyscf import gto

    v13_mod = _load_v13_cuda_helpers()
    cuda_eval_fn, omega_val, c_x_sr = v13_mod.make_cuda_eval_xc_eff(cand)

    mol_w = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="def2-svp",
        verbose=0,
    )

    # 1. Standard GPU4PySCF DF-RKS + gradient warmup
    mf_w = gpu_rks.RKS(mol_w).density_fit(auxbasis="def2-universal-jkfit")
    mf_w.xc = "pbe"
    mf_w.grids.level = 2
    mf_w.kernel()
    g_w = mf_w.nuc_grad_method()
    g_w.grid_response = True
    g_w.kernel()
    del mf_w, g_w

    # 2. Frozen-v1.3 compiled NVRTC CUDA XC kernel warmup
    with v13_mod.patch_gpu_numint_class(cuda_eval_fn, omega_val, c_x_sr):
        mf_w2 = gpu_rks.RKS(mol_w).density_fit(auxbasis="def2-universal-jkfit")
        mf_w2.xc = "HYB_MGGA_XC_WB97M_V"
        mf_w2.do_nlc = lambda: False
        mf_w2.grids.level = 2
        mf_w2.kernel()
        g_w2 = mf_w2.nuc_grad_method()
        g_w2.grid_response = True
        g_w2.kernel()
    del mf_w2, g_w2
    _sync_cuda()

    # 3. Skala-1.1 TorchScript model load + CUDA warmup on H2O
    skala_xc = None
    if include_skala:
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        _install_skala_gpu4pyscf_compat_shim()
        import torch
        from skala.functional import load_functional
        from skala.gpu4pyscf import SkalaKS

        skala_xc = load_functional("skala-1.1", device=torch.device("cuda:0"))
        mf_ws = SkalaKS(
            mol_w,
            xc=skala_xc,
            with_density_fit=True,
            with_dftd3=True,
            auxbasis="def2-universal-jkfit",
        )
        mf_ws.grids.level = 2
        mf_ws.conv_tol = 1.0e-9
        mf_ws.kernel()
        mf_ws.nuc_grad_method().kernel()
        del mf_ws
        _sync_cuda(with_torch=True)

    del mol_w
    _free_gpu_memory(with_torch=include_skala)
    return skala_xc


def _time_gqc_rxn3c(
    sp: dict[str, Any],
    cand: dict[str, Any],
    *,
    grid_level: int,
    conv_tol: float,
    auxbasis: str,
    mode: str,
    pyscf_version: str,
    gpu4pyscf_version: str,
) -> dict[str, Any]:
    """Time frozen v1.3 GQC-Rxn-3c (compiled NVRTC CUDA XC or Python/NumPy XC hook)."""
    from gpu4pyscf.dft import rks as gpu_rks

    from gqc_rxn.m1_screen import _species_to_pyscf_mol, build_pyscf_rxn3c_calculator

    v13_mod = _load_v13_cuda_helpers()
    cuda_eval_fn, omega_val, c_x_sr = v13_mod.make_cuda_eval_xc_eff(cand)

    _sync_cuda()
    t_build0 = time.perf_counter()
    mol = _species_to_pyscf_mol(sp, basis=str(cand["basis"]))

    if mode == "compiled_cuda":
        eval_fn = cuda_eval_fn
        xc_backend = "Compiled FP64 CUDA/NVRTC exact frozen-v1.3 B97M-RSH kernel (zero host transfer)"
        method_key = "gqc-rxn-3c"
        label = "GQC-Rxn-3c (v1.3, compiled CUDA XC)"
    elif mode == "python_hook":
        # Build calculator to obtain exact Python/NumPy eval_xc_eff callback, then
        # class-patch gpu4pyscf.dft.numint.NumInt so analytical gradients also use v1.3 XC.
        mf_tmp = build_pyscf_rxn3c_calculator(
            mol, cand, auxbasis=auxbasis, grid_level=grid_level, use_gpu=True
        )
        eval_fn = mf_tmp._numint.eval_xc_eff
        del mf_tmp
        xc_backend = "Python/NumPy custom XC callback via host-device transfer (exact frozen-v1.3)"
        method_key = "gqc-rxn-3c-pyhook"
        label = "GQC-Rxn-3c (v1.3, Python/NumPy XC hook)"
    else:
        raise ValueError(f"Unsupported GQC-Rxn-3c mode: {mode!r}")

    with v13_mod.patch_gpu_numint_class(eval_fn, omega_val, c_x_sr):
        mf = gpu_rks.RKS(mol).density_fit(auxbasis=auxbasis)
        mf.xc = "HYB_MGGA_XC_WB97M_V"
        mf.do_nlc = lambda: False
        mf.grids.level = grid_level
        mf.conv_tol = conv_tol
        mf.max_cycle = 120

        scf_iters = 0

        def _cb(envs: dict[str, Any]) -> None:
            nonlocal scf_iters
            scf_iters = int(envs.get("cycle", scf_iters)) + 1

        mf.callback = _cb
        _sync_cuda()
        t_scf0 = time.perf_counter()
        e_elec = float(mf.kernel())
        _sync_cuda()
        t_scf1 = time.perf_counter()

        n_ao = int(mol.nao_nr())
        n_aux = int(mf.with_df.auxmol.nao_nr())
        n_grid = int(mf.grids.weights.size)

        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        _sync_cuda()
        t_grad0 = time.perf_counter()
        g_elec = g_obj.kernel()
        if hasattr(g_elec, "get"):
            g_elec = g_elec.get()
        _sync_cuda()
        t_grad1 = time.perf_counter()

    t_corr0 = time.perf_counter()
    e_d4, _g_d4, e_srb, _f_srb = v13_mod.compute_d4_srb(sp, mol, cand, grad=True)
    t_corr1 = time.perf_counter()

    e_disp_other = float(e_d4 + e_srb)
    e_tot = float(e_elec + e_disp_other)
    t_total = t_corr1 - t_build0

    row = {
        "method": method_key,
        "label": label,
        "family": "RSH meta-GGA + D4 + 1-SRB",
        "xc_backend": xc_backend,
        "basis": "ma-def2-svp-pol",
        "auxbasis": auxbasis,
        "grid_level": grid_level,
        "n_atoms": len(sp["symbols"]),
        "nao": n_ao,
        "naux": n_aux,
        "n_grid_points": n_grid,
        "scf_iters": scf_iters,
        "converged": bool(mf.converged),
        "energy_elec_eh": round(e_elec, 10),
        "energy_disp_other_eh": round(e_disp_other, 10),
        "energy_total_eh": round(e_tot, 10),
        "mol_setup_seconds": round(t_scf0 - t_build0, 3),
        "scf_e_seconds": round(t_scf1 - t_scf0, 3),
        "grad_f_seconds": round(t_grad1 - t_grad0, 3),
        "disp_other_seconds": round(t_corr1 - t_corr0, 3),
        "total_ef_seconds": round(t_total, 3),
        "pyscf_version": pyscf_version,
        "gpu4pyscf_version": gpu4pyscf_version,
    }
    del mf, g_obj, mol
    _free_gpu_memory()
    return row


def _time_standard_dft(
    sp: dict[str, Any],
    *,
    method: str,
    b_vdzp: dict[str, Any],
    e_vdzp: dict[str, Any],
    grid_level: int,
    conv_tol: float,
    auxbasis: str,
    pyscf_version: str,
    gpu4pyscf_version: str,
) -> dict[str, Any]:
    """Time r2SCAN-3c (+gCP), wB97X-3c, M06-2X-D3(0)/def2-TZVP, or wB97M-V/def2-TZVPD."""
    from gpu4pyscf.dft import rks as gpu_rks
    from pyscf import gto
    from pyscf.dispersion import dftd3, dftd4
    from pyscf.dispersion import gcp as pyscf_gcp

    from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

    atoms = [
        (s, tuple(float(c) for c in xyz))
        for s, xyz in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    charge = int(sp["charge"])
    spin = int(sp["multiplicity"]) - 1
    present = sorted(set(sp["symbols"]))

    _sync_cuda()
    t_build0 = time.perf_counter()

    if method == "r2scan-3c":
        label = "r2SCAN-3c (+gCP)"
        family = "Pure meta-GGA (DF-J only) + D4 + gCP"
        basis_label = "def2-mTZVPP"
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
        mf = gpu_rks.RKS(mol, xc="r2scan").density_fit(auxbasis=auxbasis)
        mf.grids.level = grid_level
        xc_note = "libxc r2scan (GPU4PySCF native CUDA)"
    elif method == "wb97x-3c":
        label = "wB97X-3c"
        family = "RSH GGA + D4"
        basis_label = "vDZP (+vDZP-ECP)"
        mol = gto.M(
            atom=atoms,
            basis={el: b_vdzp[el] for el in present},
            ecp={el: e_vdzp[el] for el in present if el in e_vdzp},
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        # Official wB97X-3c uses the wB97X-V exchange-correlation functional without VV10,
        # combined with vDZP(+ECP) and DFT-D4(wb97x-3c).
        mf = gpu_rks.RKS(mol).density_fit(auxbasis=auxbasis)
        mf.xc = "HYB_GGA_XC_WB97X_V"
        mf.do_nlc = lambda: False
        mf.grids.level = grid_level
        xc_note = "libxc HYB_GGA_XC_WB97X_V with do_nlc=False (GPU4PySCF native CUDA)"
    elif method == "m062x-d3":
        label = "M06-2X-D3(0)/def2-TZVP"
        family = "Global hybrid meta-GGA + D3(0)"
        basis_label = "def2-TZVP"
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
        mf = gpu_rks.RKS(mol, xc="m062x").density_fit(auxbasis=auxbasis)
        mf.grids.level = grid_level
        xc_note = "libxc m062x (GPU4PySCF native CUDA)"
    elif method == "wb97m-v":
        label = "wB97M-V/def2-TZVPD"
        family = "RSH meta-GGA + VV10"
        basis_label = "def2-TZVPD"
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
        mf = gpu_rks.RKS(mol, xc="wb97m_v").density_fit(auxbasis=auxbasis)
        mf.grids.level = grid_level
        mf.nlcgrids.level = 1
        xc_note = "libxc wb97m_v + VV10 (nlcgrids.level=1, GPU4PySCF native CUDA)"
    else:
        raise ValueError(f"Unsupported standard DFT method: {method!r}")

    mf.conv_tol = conv_tol
    mf.max_cycle = 120

    scf_iters = 0

    def _cb(envs: dict[str, Any]) -> None:
        nonlocal scf_iters
        scf_iters = int(envs.get("cycle", scf_iters)) + 1

    mf.callback = _cb
    _sync_cuda()
    t_scf0 = time.perf_counter()
    e_elec = float(mf.kernel())
    _sync_cuda()
    t_scf1 = time.perf_counter()

    n_ao = int(mol.nao_nr())
    n_aux = int(mf.with_df.auxmol.nao_nr())
    n_grid = int(mf.grids.weights.size)

    g_obj = mf.nuc_grad_method()
    g_obj.grid_response = True
    _sync_cuda()
    t_grad0 = time.perf_counter()
    g_elec = g_obj.kernel()
    if hasattr(g_elec, "get"):
        g_elec = g_elec.get()
    _sync_cuda()
    t_grad1 = time.perf_counter()

    # External analytical dispersion / gCP terms (VV10 is already inside wB97M-V SCF+grad)
    t_corr0 = time.perf_counter()
    e_disp_other = 0.0
    if method == "r2scan-3c":
        res_d4 = dftd4.DFTD4Dispersion(mol, xc="r2scan-3c", atm=True).get_dispersion(grad=True)
        res_gcp = pyscf_gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=True)
        e_disp_other = float(res_d4["energy"]) + float(res_gcp["energy"])
    elif method == "wb97x-3c":
        res_d4 = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True).get_dispersion(grad=True)
        e_disp_other = float(res_d4["energy"])
    elif method == "m062x-d3":
        res_d3 = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False).get_dispersion(
            grad=True
        )
        e_disp_other = float(res_d3["energy"])
    t_corr1 = time.perf_counter()

    e_tot = float(e_elec + e_disp_other)
    t_total = t_corr1 - t_build0

    row = {
        "method": method,
        "label": label,
        "family": family,
        "xc_backend": xc_note,
        "basis": basis_label,
        "auxbasis": auxbasis,
        "grid_level": grid_level,
        "n_atoms": len(sp["symbols"]),
        "nao": n_ao,
        "naux": n_aux,
        "n_grid_points": n_grid,
        "scf_iters": scf_iters,
        "converged": bool(mf.converged),
        "energy_elec_eh": round(e_elec, 10),
        "energy_disp_other_eh": round(e_disp_other, 10),
        "energy_total_eh": round(e_tot, 10),
        "mol_setup_seconds": round(t_scf0 - t_build0, 3),
        "scf_e_seconds": round(t_scf1 - t_scf0, 3),
        "grad_f_seconds": round(t_grad1 - t_grad0, 3),
        "disp_other_seconds": round(t_corr1 - t_corr0, 3),
        "total_ef_seconds": round(t_total, 3),
        "pyscf_version": pyscf_version,
        "gpu4pyscf_version": gpu4pyscf_version,
    }
    del mf, g_obj, mol
    _free_gpu_memory()
    return row


def _time_skala(
    sp: dict[str, Any],
    skala_xc: Any,
    *,
    grid_level: int,
    conv_tol: float,
    auxbasis: str,
    pyscf_version: str,
    gpu4pyscf_version: str,
    skala_version: str,
) -> dict[str, Any]:
    """Time Skala-1.1/def2-TZVP on GPU4PySCF 1.9.3 at the requested grid level."""
    from pyscf import gto
    from skala.gpu4pyscf import SkalaKS

    from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

    atoms = [
        (s, tuple(float(c) for c in xyz))
        for s, xyz in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    charge = int(sp["charge"])
    spin = int(sp["multiplicity"]) - 1

    _sync_cuda(with_torch=True)
    t_build0 = time.perf_counter()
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
    mf = SkalaKS(
        mol,
        xc=skala_xc,
        with_density_fit=True,
        with_dftd3=True,
        auxbasis=auxbasis,
    )
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = 120

    scf_iters = 0

    def _cb(envs: dict[str, Any]) -> None:
        nonlocal scf_iters
        scf_iters = int(envs.get("cycle", scf_iters)) + 1

    mf.callback = _cb
    _sync_cuda(with_torch=True)
    t_scf0 = time.perf_counter()
    e_tot = float(mf.kernel())
    _sync_cuda(with_torch=True)
    t_scf1 = time.perf_counter()

    n_ao = int(mol.nao_nr())
    n_aux = int(mf.with_df.auxmol.nao_nr())
    n_grid = int(mf.grids.weights.size)
    e_disp = float(mf.scf_summary.get("dispersion", 0.0))

    # SkalaRKSGradient always includes full grid-weight and grid-coordinate response
    # as well as the DFT-D3 gradient when with_dftd3=True.
    g_obj = mf.nuc_grad_method()
    _sync_cuda(with_torch=True)
    t_grad0 = time.perf_counter()
    _g = g_obj.kernel()
    _sync_cuda(with_torch=True)
    t_grad1 = time.perf_counter()

    t_total = t_grad1 - t_build0
    row = {
        "method": "skala-1.1" if grid_level == 2 else f"skala-1.1-grid{grid_level}",
        "label": f"Skala-1.1/def2-TZVP (grid {grid_level})",
        "family": "Neural-XC (PyTorch) + D3",
        "xc_backend": f"skala {skala_version} (skala.gpu4pyscf.SkalaKS, DFT-D3 embedded in SCF/grad)",
        "basis": "def2-TZVP",
        "auxbasis": auxbasis,
        "grid_level": grid_level,
        "n_atoms": len(sp["symbols"]),
        "nao": n_ao,
        "naux": n_aux,
        "n_grid_points": n_grid,
        "scf_iters": scf_iters,
        "converged": bool(mf.converged),
        "energy_elec_eh": round(e_tot - e_disp, 10),
        "energy_disp_other_eh": round(e_disp, 10),
        "energy_total_eh": round(e_tot, 10),
        "mol_setup_seconds": round(t_scf0 - t_build0, 3),
        "scf_e_seconds": round(t_scf1 - t_scf0, 3),
        "grad_f_seconds": round(t_grad1 - t_grad0, 3),
        "disp_other_seconds": 0.0,
        "disp_other_note": "DFT-D3 energy and nuclear gradient are computed inside SkalaKS SCF and SkalaRKSGradient.",
        "total_ef_seconds": round(t_total, 3),
        "pyscf_version": pyscf_version,
        "gpu4pyscf_version": gpu4pyscf_version,
        "skala_version": skala_version,
    }
    del mf, g_obj, mol
    _free_gpu_memory(with_torch=True)
    return row


def _build_181_comparison(
    rows: list[dict[str, Any]],
    extra_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare unified GPU4PySCF 1.9.3 timings against archived GPU4PySCF 1.8.1 manifests."""
    old_map: dict[str, dict[str, Any]] = {}
    if REF_181_SAME_BACKEND.exists():
        data_181 = json.loads(REF_181_SAME_BACKEND.read_text(encoding="utf-8"))
        for r in data_181.get("rows", []):
            old_map[str(r["method"])] = {
                "source": str(REF_181_SAME_BACKEND.relative_to(REPO)),
                "gpu4pyscf_version": "1.8.1",
                "grid_level": int(data_181.get("grid_level", 2)),
                "scf_e_seconds": float(r["scf_e_seconds"]),
                "grad_f_seconds": float(r["grad_f_seconds"]),
                "total_ef_seconds": float(r["total_ef_seconds"]),
            }
    if REF_181_SKALA.exists():
        sk_181 = json.loads(REF_181_SKALA.read_text(encoding="utf-8"))
        rec = sk_181.get("def2-tzvp", {}).get(DEFAULT_SPECIES_ID)
        if rec is not None:
            old_map["skala-1.1"] = {
                "source": str(REF_181_SKALA.relative_to(REPO)),
                "gpu4pyscf_version": "1.8.1 (Skala default grid 3)",
                "grid_level": 3,
                "scf_e_seconds": float(rec["t_e_s"]),
                "grad_f_seconds": round(float(rec["t_ef_s"]) - float(rec["t_e_s"]), 3),
                "total_ef_seconds": float(rec["t_ef_s"]),
            }

    gqc_193_s = next(
        float(r["total_ef_seconds"]) for r in rows if r["method"] == "gqc-rxn-3c"
    )
    comparisons: list[dict[str, Any]] = []
    for r in rows + extra_rows:
        m = str(r["method"])
        old_key = "skala-1.1" if m.startswith("skala-1.1") else m
        old = old_map.get(old_key)
        t_new = float(r["total_ef_seconds"])
        comp: dict[str, Any] = {
            "method": m,
            "grid_level_193": int(r["grid_level"]),
            "total_ef_193_seconds": t_new,
            "gqc_speedup_ratio_193": round(t_new / gqc_193_s, 3),
        }
        if old is not None:
            t_old = float(old["total_ef_seconds"])
            comp["total_ef_181_seconds"] = t_old
            comp["grid_level_181"] = old["grid_level"]
            comp["source_181"] = old["source"]
            comp["version_speedup_181_over_193"] = round(t_old / t_new, 3)
        comparisons.append(comp)
    return {
        "gqc_rxn_3c_compiled_cuda_193_seconds": gqc_193_s,
        "entries": comparisons,
    }


def run_benchmark(
    *,
    bundle_path: Path,
    candidate_path: Path,
    vdzp_path: Path,
    out_path: Path,
    species_id: str = DEFAULT_SPECIES_ID,
    grid_level: int = 2,
    conv_tol: float = 1.0e-9,
    auxbasis: str = "def2-universal-jkfit",
    include_python_hook: bool = True,
    include_skala_grid3_ref: bool = True,
) -> dict[str, Any]:
    """Execute the complete unified GPU4PySCF 1.9.3 benchmark and write the JSON manifest."""
    import cupy as cp
    import gpu4pyscf
    import pyscf
    import skala

    from gqc_rxn.baselines import load_vdzp_basis_and_ecp

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    sp = bundle["species"][species_id]
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    b_vdzp, e_vdzp = load_vdzp_basis_and_ecp(vdzp_path)

    gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8")
    pyscf_ver = str(pyscf.__version__)
    g4p_ver = str(gpu4pyscf.__version__)
    skala_ver = str(skala.__version__)

    print(
        f"=== Unified Single-RTX 5090 Timing Benchmark ({species_id}, {len(sp['symbols'])} atoms, grid {grid_level}) ===",
        flush=True,
    )
    print(
        f"GPU: {gpu_name} | PySCF: {pyscf_ver} | GPU4PySCF: {g4p_ver} | Skala: {skala_ver}",
        flush=True,
    )

    skala_xc = _warmup_gpu_contexts(cand, include_skala=True)
    print("H2O warmups completed (GPU4PySCF DF-RKS, NVRTC GQC-Rxn-3c XC, Skala-1.1).", flush=True)

    rows: list[dict[str, Any]] = []
    extra_rows: list[dict[str, Any]] = []

    def _log_row(r: dict[str, Any]) -> None:
        print(
            f"  [{r['method']:18s}] grid={r['grid_level']} NAO={r['nao']:4d} Naux={r['naux']:4d} "
            f"npts={r['n_grid_points']:6d} iters={r['scf_iters']:2d} conv={r['converged']} | "
            f"E_tot={r['energy_total_eh']:15.8f} | "
            f"SCF={r['scf_e_seconds']:7.3f}s GRAD={r['grad_f_seconds']:7.3f}s "
            f"DISP={r['disp_other_seconds']:5.3f}s TOTAL={r['total_ef_seconds']:7.3f}s",
            flush=True,
        )

    # 1. GQC-Rxn-3c (v1.3 frozen, compiled CUDA/NVRTC XC) — run 2 trials to verify stability
    gqc_run1 = _time_gqc_rxn3c(
        sp,
        cand,
        grid_level=grid_level,
        conv_tol=conv_tol,
        auxbasis=auxbasis,
        mode="compiled_cuda",
        pyscf_version=pyscf_ver,
        gpu4pyscf_version=g4p_ver,
    )
    rows.append(gqc_run1)
    _log_row(gqc_run1)

    gqc_run2 = _time_gqc_rxn3c(
        sp,
        cand,
        grid_level=grid_level,
        conv_tol=conv_tol,
        auxbasis=auxbasis,
        mode="compiled_cuda",
        pyscf_version=pyscf_ver,
        gpu4pyscf_version=g4p_ver,
    )
    gqc_run2["method"] = "gqc-rxn-3c-repeat"
    gqc_run2["label"] = "GQC-Rxn-3c (v1.3, compiled CUDA XC, repeat)"
    extra_rows.append(gqc_run2)
    _log_row(gqc_run2)

    if include_python_hook:
        gqc_py = _time_gqc_rxn3c(
            sp,
            cand,
            grid_level=grid_level,
            conv_tol=conv_tol,
            auxbasis=auxbasis,
            mode="python_hook",
            pyscf_version=pyscf_ver,
            gpu4pyscf_version=g4p_ver,
        )
        extra_rows.append(gqc_py)
        _log_row(gqc_py)

    # 2-5. Standard GPU4PySCF DFT baselines at identical grid_level=2, conv_tol=1e-9
    for meth in ("r2scan-3c", "wb97x-3c", "m062x-d3", "wb97m-v"):
        r = _time_standard_dft(
            sp,
            method=meth,
            b_vdzp=b_vdzp,
            e_vdzp=e_vdzp,
            grid_level=grid_level,
            conv_tol=conv_tol,
            auxbasis=auxbasis,
            pyscf_version=pyscf_ver,
            gpu4pyscf_version=g4p_ver,
        )
        rows.append(r)
        _log_row(r)

    # 6a. Skala-1.1/def2-TZVP at strictly matched grid_level=2
    sk_g2 = _time_skala(
        sp,
        skala_xc,
        grid_level=grid_level,
        conv_tol=conv_tol,
        auxbasis=auxbasis,
        pyscf_version=pyscf_ver,
        gpu4pyscf_version=g4p_ver,
        skala_version=skala_ver,
    )
    rows.append(sk_g2)
    _log_row(sk_g2)

    # 6b. Optional reference: Skala-1.1/def2-TZVP at its default grid_level=3
    if include_skala_grid3_ref and grid_level != 3:
        sk_g3 = _time_skala(
            sp,
            skala_xc,
            grid_level=3,
            conv_tol=conv_tol,
            auxbasis=auxbasis,
            pyscf_version=pyscf_ver,
            gpu4pyscf_version=g4p_ver,
            skala_version=skala_ver,
        )
        extra_rows.append(sk_g3)
        _log_row(sk_g3)

    # Attach exact speedup ratio relative to GQC-Rxn-3c (compiled CUDA XC) to every row
    t_gqc = float(gqc_run1["total_ef_seconds"])
    for r in rows + extra_rows:
        r["speedup_of_gqc_rxn_3c"] = round(float(r["total_ef_seconds"]) / t_gqc, 3)

    manifest = {
        "schema": "gqc-rxn.rtx5090-timing-unified-193.v1",
        "species_id": species_id,
        "n_atoms": len(sp["symbols"]),
        "elements": sorted(set(sp["symbols"])),
        "charge": int(sp["charge"]),
        "multiplicity": int(sp["multiplicity"]),
        "grid_level": grid_level,
        "conv_tol": conv_tol,
        "auxbasis": auxbasis,
        "gpu": gpu_name,
        "pyscf_version": pyscf_ver,
        "gpu4pyscf_version": g4p_ver,
        "skala_version": skala_ver,
        "protocol": (
            f"Strictly same-version GPU4PySCF {g4p_ver} / PySCF {pyscf_ver} single-GPU cold-density "
            f"DF-RKS E+F (grid_level={grid_level}, grid_response=True, conv_tol={conv_tol:.0e}, "
            f"auxbasis={auxbasis}) + analytical dispersion/gCP/SRB on {gpu_name} after tiny H2O warmup."
        ),
        "methods": rows,
        "extra_reference_runs": extra_rows,
        "comparison_vs_gpu4pyscf_181": _build_181_comparison(rows, extra_rows),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved unified timing manifest to {out_path}", flush=True)
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run strictly same-version GPU4PySCF 1.9.3 single-RTX 5090 E+F timing benchmark "
            "on BH9::BH9_02_68P across all 6 DFT methods."
        )
    )
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--vdzp", type=Path, default=DEFAULT_VDZP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--species-id", type=str, default=DEFAULT_SPECIES_ID)
    parser.add_argument("--grid-level", type=int, default=2)
    parser.add_argument("--conv-tol", type=float, default=1.0e-9)
    parser.add_argument("--auxbasis", type=str, default="def2-universal-jkfit")
    parser.add_argument("--skip-python-hook", action="store_true")
    parser.add_argument("--skip-skala-grid3", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_benchmark(
        bundle_path=args.bundle,
        candidate_path=args.candidate,
        vdzp_path=args.vdzp,
        out_path=args.out,
        species_id=args.species_id,
        grid_level=args.grid_level,
        conv_tol=args.conv_tol,
        auxbasis=args.auxbasis,
        include_python_hook=not args.skip_python_hook,
        include_skala_grid3_ref=not args.skip_skala_grid3,
    )


if __name__ == "__main__":
    main()
