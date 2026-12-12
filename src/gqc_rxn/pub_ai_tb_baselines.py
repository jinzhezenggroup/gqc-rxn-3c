"""Matched tight-binding (aTB) and open-weight AI/ML baselines (MACE-OMOL, AIMNet2, Skala).

Evaluates semi-empirical/AI baselines under the exact same geometries, charges,
spin multiplicities, and reaction stoichiometries as ``GQC-Rxn-3c`` across:
  1. ``blind``: The 944 sealed blind reactions (518 BH9 barriers + 259 BH9 RE +
     167 GMTKN55 barriers across 6 subsets, reporting RKS and UKS separately).
  2. ``cc300``: The 415 sealed ``GQC-Rxn-CC300`` blind IRC frames (5 roles) and
     166 forward/reverse path barriers against DF-CCSD(T)/CBS references.
  3. ``refdata``: Zero-shot external benchmarks (``CYCLO70_BH``, ``CYCLO70_RE``, ``L7``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.m1_screen import _summarize_rxn_errors
from gqc_rxn.pub_benchmarks import load_refdata_din_bundle

EV_TO_HARTREE: float = 1.0 / 27.211386245988
BOHR_PER_ANGSTROM: float = 1.8897261254578281
EV_ANG_TO_EH_BOHR: float = EV_TO_HARTREE / BOHR_PER_ANGSTROM

AIMNET2_ELEMENTS: frozenset[str] = frozenset(
    {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"}
)


def parse_amesp_aop(
    aop_text: str,
    n_atoms: int,
    *,
    expect_forces: bool = False,
) -> tuple[float | None, np.ndarray | None, bool]:
    """Parse final energy (Eh) and optional Cartesian forces (Eh/bohr) from an Amesp ``.aop``."""
    if "Normal termination of Amesp!" not in aop_text:
        return None, None, False

    energy_eh: float | None = None
    lines = aop_text.splitlines()
    for ln in lines:
        if "Final Energy:" in ln:
            parts = ln.split()
            energy_eh = float(parts[-1])

    if energy_eh is None:
        return None, None, False

    if not expect_forces:
        return energy_eh, None, True

    forces: list[list[float]] = []
    for idx, ln in enumerate(lines):
        if "Cartesian Force (Hartrees/Bohr):" in ln:
            # Skip the "x y z" header line right below the banner.
            for row in lines[idx + 2 : idx + 2 + n_atoms]:
                toks = row.split()
                if len(toks) >= 4:
                    forces.append([float(toks[1]), float(toks[2]), float(toks[3])])
            break
    if len(forces) != n_atoms:
        return energy_eh, None, False
    return energy_eh, np.asarray(forces, dtype=np.float64), True


def eval_atb_species(
    sp: dict[str, Any],
    *,
    amesp_bin_dir: Path,
    compute_forces: bool = False,
    timeout_sec: int = 120,
) -> tuple[float | None, np.ndarray | None, bool, str | None]:
    """Evaluate one species with Amesp aTB (VSTO-3G + D3(BJ)) in an isolated temp directory."""
    kw = "! atb force" if compute_forces else "! atb"
    atom_lines = [
        f"{sym} {x:.10f} {y:.10f} {z:.10f}"
        for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    charge = int(sp["charge"])
    mult = int(sp["multiplicity"])
    aip_text = (
        f"{kw}\n>atb\nrepeleself on\nend\n>xyz {charge} {mult}\n"
        + "\n".join(atom_lines)
        + "\nend\n"
    )
    env = dict(os.environ)
    env["PATH"] = f"{amesp_bin_dir}:{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "mol.aip").write_text(aip_text, encoding="utf-8")
        try:
            subprocess.run(
                [str(amesp_bin_dir / "amesp"), "mol.aip"],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, None, False, "timeout"
        aop_path = td_path / "mol.aop"
        if not aop_path.exists():
            return None, None, False, "missing_aop"
        e_eh, forces, ok = parse_amesp_aop(
            aop_path.read_text(encoding="utf-8", errors="replace"),
            len(sp["symbols"]),
            expect_forces=compute_forces,
        )
        return e_eh, forces, ok, (None if ok else "amesp_failed")


def _atb_worker(
    task: tuple[str, dict[str, Any], str, bool],
) -> tuple[str, float | None, list[list[float]] | None, bool, str | None, float]:
    sid, sp, bin_dir, need_f = task
    t0 = time.perf_counter()
    e, f, ok, err = eval_atb_species(sp, amesp_bin_dir=Path(bin_dir), compute_forces=need_f)
    return sid, e, (f.tolist() if f is not None else None), ok, err, time.perf_counter() - t0


_GXTB_ENERGY_RE = re.compile(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)\s+Eh")


def parse_xtb_gradient_file(grad_text: str, n_atoms: int) -> np.ndarray | None:
    """Parse Turbomole ``$grad`` block into Cartesian forces (``-dE/dR`` in ``Eh/bohr``)."""
    lines = [ln.strip() for ln in grad_text.splitlines() if ln.strip()]
    start = None
    for idx, ln in enumerate(lines):
        if ln.startswith("cycle ="):
            start = idx + 1 + n_atoms
            break
    if start is None or start + n_atoms > len(lines):
        return None
    grads: list[list[float]] = []
    for ln in lines[start : start + n_atoms]:
        parts = ln.replace("D", "E").replace("d", "E").split()
        if len(parts) < 3:
            return None
        grads.append([float(parts[0]), float(parts[1]), float(parts[2])])
    arr = np.asarray(grads, dtype=np.float64)
    if arr.shape != (n_atoms, 3) or not np.all(np.isfinite(arr)):
        return None
    return -arr


def eval_gxtb_species(
    sp: dict[str, Any],
    *,
    gxtb_bin: Path,
    compute_forces: bool = False,
    timeout_sec: int = 120,
) -> tuple[float | None, np.ndarray | None, bool, str | None]:
    """Evaluate one species with pinned ``xtb --gxtb`` (energy and optional ``--grad`` forces)."""
    charge = int(sp["charge"])
    uhf = int(sp["multiplicity"]) - 1
    symbols = sp["symbols"]
    coords = sp["coords_angstrom"]
    xyz_lines = [str(len(symbols)), f"{charge} {uhf + 1}"]
    for sym, (x, y, z) in zip(symbols, coords, strict=True):
        xyz_lines.append(f"{sym} {x:.10f} {y:.10f} {z:.10f}")
    xyz_text = "\n".join(xyz_lines) + "\n"
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    cmd = [
        str(gxtb_bin),
        "mol.xyz",
        "--gxtb",
        "--chrg",
        str(charge),
        "--uhf",
        str(uhf),
        "--etemp",
        "300",
        "--acc",
        "0.1",
    ]
    if compute_forces:
        cmd.append("--grad")
    with tempfile.TemporaryDirectory(prefix="gqc_rxn_gxtb_") as td:
        td_path = Path(td)
        (td_path / "mol.xyz").write_text(xyz_text, encoding="utf-8")
        try:
            proc = subprocess.run(
                cmd,
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, None, False, "timeout"
        m = _GXTB_ENERGY_RE.search(proc.stdout)
        if proc.returncode != 0 or m is None:
            return None, None, False, f"gxtb_rc_{proc.returncode}"
        e_eh = float(m.group(1))
        forces = None
        if compute_forces:
            grad_path = td_path / "gradient"
            if not grad_path.exists():
                return e_eh, None, False, "missing_gradient"
            forces = parse_xtb_gradient_file(grad_path.read_text(encoding="utf-8"), len(symbols))
            if forces is None:
                return e_eh, None, False, "gradient_parse_failed"
        return e_eh, forces, True, None


def _gxtb_worker(
    task: tuple[str, dict[str, Any], str, bool],
) -> tuple[str, float | None, list[list[float]] | None, bool, str | None, float]:
    sid, sp, bin_path, need_f = task
    t0 = time.perf_counter()
    e, f, ok, err = eval_gxtb_species(sp, gxtb_bin=Path(bin_path), compute_forces=need_f)
    return sid, e, (f.tolist() if f is not None else None), ok, err, time.perf_counter() - t0


def _build_mace_omol_evaluator(model_path: str | None, device: str) -> Any:
    """Build MACE-OMOL-0 ASE calculator (supports charge and spin multiplicity)."""
    from ase import Atoms
    from mace.calculators import MACECalculator, mace_omol

    if model_path:
        calc = MACECalculator(model_paths=model_path, device=device, default_dtype="float64")
    else:
        calc = mace_omol(model="extra_large", device=device, default_dtype="float64")

    def _eval(
        sp: dict[str, Any], compute_forces: bool
    ) -> tuple[float | None, np.ndarray | None, bool, str | None]:
        try:
            atoms = Atoms(symbols=sp["symbols"], positions=sp["coords_angstrom"])
            atoms.info["charge"] = int(sp["charge"])
            atoms.info["spin"] = int(sp["multiplicity"])
            atoms.calc = calc
            e_eh = float(atoms.get_potential_energy()) * EV_TO_HARTREE
            forces = (
                np.asarray(atoms.get_forces(), dtype=np.float64) * EV_ANG_TO_EH_BOHR
                if compute_forces
                else None
            )
            return e_eh, forces, True, None
        except Exception as exc:
            return None, None, False, f"{type(exc).__name__}: {exc}"

    return _eval


def _build_aimnet2_evaluator(model_name: str, device: str) -> Any:
    """Build AIMNet2 calculator (standard models are RKS-only; ``aimnet2nse`` supports UKS)."""
    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator(model_name, device=device)
    supports_spin = "nse" in model_name.lower()

    def _eval(
        sp: dict[str, Any], compute_forces: bool
    ) -> tuple[float | None, np.ndarray | None, bool, str | None]:
        mult = int(sp["multiplicity"])
        if mult != 1 and not supports_spin:
            return None, None, False, "uks_unsupported"
        if not all(sym in AIMNET2_ELEMENTS for sym in sp["symbols"]):
            return None, None, False, "element_unsupported"
        try:
            data: dict[str, Any] = {
                "coord": np.asarray(sp["coords_angstrom"], dtype=np.float64),
                "numbers": np.asarray(sp["atomic_numbers"], dtype=np.int64),
                "charge": float(sp["charge"]),
            }
            if supports_spin:
                data["mult"] = float(mult)
            res = calc.eval(data, forces=compute_forces)
            e_val = res["energy"]
            if hasattr(e_val, "detach"):
                e_val = e_val.detach().cpu().numpy()
            e_eh = float(np.asarray(e_val).item()) * EV_TO_HARTREE
            forces = None
            if compute_forces:
                f_val = res["forces"]
                if hasattr(f_val, "detach"):
                    f_val = f_val.detach().cpu().numpy()
                forces = np.asarray(f_val, dtype=np.float64) * EV_ANG_TO_EH_BOHR
            return e_eh, forces, True, None
        except Exception as exc:
            return None, None, False, f"{type(exc).__name__}: {exc}"

    return _eval


def _build_skala_evaluator(basis: str, device: str, xc_version: str = "skala-1.1") -> Any:
    """Build Microsoft Skala Neural-XC evaluator (uses ``skala.gpu4pyscf`` on CUDA)."""
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from pyscf import gto

    use_gpu = device.startswith("cuda")
    if use_gpu:
        import inspect

        import gpu4pyscf.dft.numint as _gni

        # gpu4pyscf >= 1.9 unconditionally preserves strict grid order without exposing
        # the legacy strict_grid_order kwarg expected by skala 1.1.1; strip it safely.
        if "strict_grid_order" not in inspect.signature(_gni._block_loop).parameters:
            _orig_bl = _gni.NumInt.block_loop
            if not getattr(_orig_bl, "_gqc_rxn_compat", False):

                def _compat_bl(self: Any, *args: Any, **kwargs: Any) -> Any:
                    kwargs.pop("strict_grid_order", None)
                    return _orig_bl(self, *args, **kwargs)

                _compat_bl._gqc_rxn_compat = True  # type: ignore[attr-defined]
                _gni.NumInt.block_loop = _compat_bl

        from skala.gpu4pyscf import SkalaKS as _SkalaKS
    else:
        import torch
        from skala.pyscf import SkalaKS as _SkalaKS

        torch_dev = torch.device(device)

    def _eval(
        sp: dict[str, Any], compute_forces: bool
    ) -> tuple[float | None, np.ndarray | None, bool, str | None]:
        try:
            atoms = [
                (sym, (float(x), float(y), float(z)))
                for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
            ]
            mol = gto.M(
                atom=atoms,
                basis=basis,
                charge=int(sp["charge"]),
                spin=int(sp["multiplicity"]) - 1,
                unit="Angstrom",
                verbose=0,
            )
            if use_gpu:
                mf = _SkalaKS(
                    mol,
                    xc=xc_version,
                    with_density_fit=True,
                    with_dftd3=True,
                    auxbasis="def2-universal-jkfit",
                )
            else:
                mf = _SkalaKS(
                    mol,
                    xc=xc_version,
                    with_density_fit=True,
                    with_dftd3=True,
                    auxbasis="def2-universal-jkfit",
                    device=torch_dev,
                )
            mf.conv_tol = 1.0e-8
            mf.max_cycle = 120
            e_eh = float(mf.kernel())
            if not mf.converged:
                return e_eh, None, False, "scf_not_converged"
            forces = None
            if compute_forces:
                g = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
                forces = -g
            return e_eh, forces, True, None
        except Exception as exc:
            return None, None, False, f"{type(exc).__name__}: {exc}"

    return _eval


def _eval_m062x_d3_zero(
    sp: dict[str, Any], *, compute_forces: bool
) -> tuple[float, np.ndarray | None]:
    """Evaluate Grimme zero-damping D3(0) energy (Eh) and optional forces (Eh/bohr) for M06-2X."""
    from pyscf import gto
    from pyscf.dispersion import dftd3

    from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
    # Pass true charge/spin and H-Rn def2-svp+ECP so PySCF gto.M builds cleanly for metals/radicals.
    mol = gto.M(
        atom=atoms,
        basis="def2-svp",
        ecp=ecp,
        charge=int(sp["charge"]),
        spin=int(sp["multiplicity"]) - 1,
        unit="Angstrom",
        verbose=0,
        parse_arg=False,
    )
    d3 = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False)
    res = d3.get_dispersion(grad=compute_forces)
    e_d3 = float(res["energy"])
    f_d3 = (-np.asarray(res["gradient"], dtype=np.float64)) if compute_forces else None
    return e_d3, f_d3


def apply_m062x_d3_zero_to_sp_results(
    species: dict[str, dict[str, Any]],
    sp_res: dict[str, dict[str, Any]],
    *,
    include_forces: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return a copy of ``sp_res`` with post-SCF M06-2X-D3(0) energies (and optional forces)."""
    out: dict[str, dict[str, Any]] = {}
    for sid, rec in sp_res.items():
        new_rec = dict(rec)
        if rec.get("converged") and rec.get("energy_eh") is not None and sid in species:
            has_f = include_forces and rec.get("forces_eh_bohr") is not None
            e_d3, f_d3 = _eval_m062x_d3_zero(species[sid], compute_forces=has_f)
            new_rec["energy_eh"] = float(rec["energy_eh"]) + e_d3
            if has_f and f_d3 is not None:
                f_tot = np.asarray(rec["forces_eh_bohr"], dtype=np.float64) + f_d3
                new_rec["forces_eh_bohr"] = f_tot.tolist()
        out[sid] = new_rec
    return out


def _build_m062x_evaluator(basis: str, device: str, *, with_d3: bool = False) -> Any:
    """Build GPU4PySCF/PySCF DF-M06-2X[-D3(0)] evaluator (E + forces, RKS/UKS, def2-ECP)."""
    from pyscf import dft, gto
    from pyscf.dispersion import dftd3

    from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

    use_gpu = device.startswith("cuda")

    def _eval(
        sp: dict[str, Any], compute_forces: bool
    ) -> tuple[float | None, np.ndarray | None, bool, str | None]:
        try:
            atoms = [
                (sym, (float(x), float(y), float(z)))
                for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
            ]
            spin = int(sp["multiplicity"]) - 1
            ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
            mol = gto.M(
                atom=atoms,
                basis=basis,
                ecp=ecp,
                charge=int(sp["charge"]),
                spin=spin,
                unit="Angstrom",
                verbose=0,
            )
            if use_gpu:
                from gpu4pyscf import dft as gdft

                mf = (
                    gdft.RKS(mol, xc="m062x") if spin == 0 else gdft.UKS(mol, xc="m062x")
                ).density_fit(auxbasis="def2-universal-jkfit")
            else:
                mf = (
                    dft.RKS(mol, xc="m062x") if spin == 0 else dft.UKS(mol, xc="m062x")
                ).density_fit(auxbasis="def2-universal-jkfit")
            mf.grids.level = 3
            mf.conv_tol = 1.0e-9
            mf.max_cycle = 150
            e_eh = float(mf.kernel())
            if not mf.converged and spin != 0:
                dm0 = mf.make_rdm1()
                mf.level_shift = 0.2
                mf.kernel(dm0=dm0)
                if mf.converged:
                    dm_s = mf.make_rdm1()
                    mf.level_shift = 0.0
                    e_eh = float(mf.kernel(dm0=dm_s))
            if not mf.converged:
                mf = mf.newton()
                e_eh = float(mf.kernel())
            if not mf.converged or not np.isfinite(e_eh):
                return None, None, False, "scf_not_converged"
            forces = None
            if compute_forces:
                g_obj = mf.nuc_grad_method()
                g_obj.grid_response = True
                g = g_obj.kernel()
                if hasattr(g, "get"):
                    g = g.get()
                forces = -np.asarray(g, dtype=np.float64)
            if with_d3:
                d3 = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False)
                d3_res = d3.get_dispersion(grad=compute_forces)
                e_eh += float(d3_res["energy"])
                if compute_forces and forces is not None:
                    forces = forces - np.asarray(d3_res["gradient"], dtype=np.float64)
            return e_eh, forces, True, None
        except Exception as exc:
            return None, None, False, f"{type(exc).__name__}: {exc}"

    return _eval


def evaluate_species_map(
    species: dict[str, dict[str, Any]],
    *,
    method: str,
    compute_forces: bool = False,
    amesp_bin_dir: Path | None = None,
    gxtb_bin: Path | None = None,
    mace_model: str | None = None,
    aimnet2_model: str = "aimnet2",
    skala_basis: str = "def2-tzvp",
    device: str = "cuda",
    workers: int = 32,
    checkpoint_path: Path | None = None,
    checkpoint_every: int = 25,
) -> dict[str, dict[str, Any]]:
    """Evaluate all species in ``species`` and return compact per-species records."""
    out: dict[str, dict[str, Any]] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            loaded = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                out.update({k: v for k, v in loaded.items() if k in species})
        except Exception:
            pass
    if method == "atb":
        assert amesp_bin_dir is not None
        tasks = [
            (sid, sp, str(amesp_bin_dir), compute_forces)
            for sid, sp in species.items()
            if sid not in out
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for sid, e, f, ok, err, wall in pool.map(_atb_worker, tasks):
                sp = species[sid]
                out[sid] = {
                    "energy_eh": e,
                    "forces_eh_bohr": f,
                    "converged": ok,
                    "error": err,
                    "wall_seconds": round(wall, 4),
                    "spin_policy": "rks" if int(sp["multiplicity"]) == 1 else "uks",
                }
        return out

    if method == "gxtb":
        bin_path = gxtb_bin or Path("/data/jzzeng/gqc-rxn/tools/gxtb/xtb-6.7.1/bin/xtb")
        tasks = [
            (sid, sp, str(bin_path), compute_forces)
            for sid, sp in species.items()
            if sid not in out
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for sid, e, f, ok, err, wall in pool.map(_gxtb_worker, tasks):
                sp = species[sid]
                out[sid] = {
                    "energy_eh": e,
                    "forces_eh_bohr": f,
                    "converged": ok,
                    "error": err,
                    "wall_seconds": round(wall, 4),
                    "spin_policy": "rks" if int(sp["multiplicity"]) == 1 else "uks",
                }
        return out

    if method == "mace-omol":
        fn = _build_mace_omol_evaluator(mace_model, device)
    elif method == "aimnet2":
        fn = _build_aimnet2_evaluator(aimnet2_model, device)
    elif method == "skala":
        fn = _build_skala_evaluator(skala_basis, device)
    elif method == "m062x":
        fn = _build_m062x_evaluator(skala_basis, device, with_d3=False)
    elif method == "m062x-d3":
        fn = _build_m062x_evaluator(skala_basis, device, with_d3=True)
    else:
        raise ValueError(f"Unsupported method {method!r}")

    sids = sorted(species.keys())
    t_start = time.perf_counter()
    newly_done = 0
    for idx, sid in enumerate(sids, 1):
        if sid in out:
            continue
        sp = species[sid]
        t0 = time.perf_counter()
        e, f, ok, err = fn(sp, compute_forces)
        out[sid] = {
            "energy_eh": e,
            "forces_eh_bohr": (f.tolist() if f is not None else None),
            "converged": ok,
            "error": err,
            "wall_seconds": round(time.perf_counter() - t0, 4),
            "spin_policy": "rks" if int(sp["multiplicity"]) == 1 else "uks",
        }
        newly_done += 1
        if checkpoint_path is not None and (newly_done % checkpoint_every == 0 or idx == len(sids)):
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            tmp.write_text(json.dumps(out) + "\n", encoding="utf-8")
            tmp.replace(checkpoint_path)
        if idx % 25 == 0 or idx == len(sids):
            n_ok = sum(1 for v in out.values() if v["converged"])
            print(
                f"[{method}] {idx}/{len(sids)} ({n_ok} ok, {time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )
    return out


def summarize_blind_reactions(
    bundle: dict[str, Any],
    sp_results: dict[str, dict[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    """Summarize sealed blind reaction errors with explicit RKS/UKS convergence and MAE."""
    blind_rxns = [r for r in bundle["reactions"] if r.get("split") == "blind_test"]
    rks_tot = sum(1 for v in sp_results.values() if v["spin_policy"] == "rks")
    rks_ok = sum(1 for v in sp_results.values() if v["spin_policy"] == "rks" and v["converged"])
    uks_tot = sum(1 for v in sp_results.values() if v["spin_policy"] == "uks")
    uks_ok = sum(1 for v in sp_results.values() if v["spin_policy"] == "uks" and v["converged"])

    kept: list[dict[str, Any]] = []
    errs: list[float] = []
    for r in blind_rxns:
        if all(
            str(sid) in sp_results and sp_results[str(sid)]["converged"]
            for sid, _c in r["stoichiometry"]
        ):
            pred = (
                sum(
                    float(c) * float(sp_results[str(sid)]["energy_eh"])
                    for sid, c in r["stoichiometry"]
                )
                * HARTREE_TO_KCAL_MOL
            )
            kept.append(r)
            errs.append(pred - float(r["reference_kcal_mol"]))

    metrics = _summarize_rxn_errors(kept, np.asarray(errs, dtype=np.float64)) if kept else {}
    gmtkn_sets = ("BH76", "BHPERI", "BHDIV10", "INV24", "PX13", "WCPT18")
    gmtkn_maes = [metrics[s]["mae"] for s in gmtkn_sets if s in metrics]
    return {
        "schema": "gqc-rxn.pub-ai-tb-blind.v1",
        "method": method,
        "scf_convergence": {
            "rks": {
                "converged": rks_ok,
                "total": rks_tot,
                "rate": round(rks_ok / max(rks_tot, 1), 6),
            },
            "uks": {
                "converged": uks_ok,
                "total": uks_tot,
                "rate": round(uks_ok / max(uks_tot, 1), 6),
            },
        },
        "n_reactions_evaluated": len(kept),
        "n_reactions_total": len(blind_rxns),
        "gmtkn55_6subset_unweighted_mean_mae": (
            round(float(np.mean(gmtkn_maes)), 4) if len(gmtkn_maes) == 6 else None
        ),
        "metrics": metrics,
        "total_species_wall_seconds": round(
            sum(float(v["wall_seconds"]) for v in sp_results.values()), 2
        ),
    }


def summarize_cc300_blind(
    geoms: dict[str, Any],
    labels: dict[str, Any],
    sp_results: dict[str, dict[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    """Summarize sealed CC300 blind forces (5 IRC roles) and 166 path barriers."""
    lbl_map = labels["frames"]
    by_role_sq: dict[str, list[np.ndarray]] = defaultdict(list)
    all_abs: list[np.ndarray] = []
    all_sq: list[np.ndarray] = []
    barrier_errs: list[float] = []
    n_conv = 0
    n_tot = 0

    for path_rec in geoms["paths"]:
        if path_rec.get("split") != "blind_test":
            continue
        role_e: dict[str, tuple[float, float]] = {}
        for fr in path_rec["frames"]:
            fid = fr["frame_id"]
            if fid not in lbl_map or not lbl_map[fid].get("converged"):
                continue
            n_tot += 1
            res = sp_results.get(fid)
            if res is None or not res["converged"] or res["forces_eh_bohr"] is None:
                continue
            n_conv += 1
            f_pred = np.asarray(res["forces_eh_bohr"], dtype=np.float64)
            f_ref = np.asarray(lbl_map[fid]["forces_eh_bohr"], dtype=np.float64)
            diff = (f_pred - f_ref).ravel()
            all_abs.append(np.abs(diff))
            all_sq.append(diff * diff)
            by_role_sq[fr["role"]].append(diff * diff)
            e_ref = float(
                lbl_map[fid].get("energy_hartree", lbl_map[fid].get("cbs_energy_hartree"))
            )
            role_e[fr["role"]] = (float(res["energy_eh"]), e_ref)

        if "TS" in role_e:
            ts_p, ts_r = role_e["TS"]
            for end in ("R", "P"):
                if end in role_e:
                    ep, er = role_e[end]
                    barrier_errs.append(((ts_p - ep) - (ts_r - er)) * HARTREE_TO_KCAL_MOL)

    b_arr = np.asarray(barrier_errs, dtype=np.float64)
    return {
        "schema": "gqc-rxn.pub-cc300-ai-tb.v1",
        "method": method,
        "frames_converged": n_conv,
        "frames_total": n_tot,
        "force_mae_eh_bohr": round(float(np.mean(np.concatenate(all_abs))), 6) if all_abs else None,
        "force_rmse_eh_bohr": (
            round(float(np.sqrt(np.mean(np.concatenate(all_sq)))), 6) if all_sq else None
        ),
        "by_role": {
            role: {
                "count": len(arrs),
                "force_rmse_eh_bohr": round(float(np.sqrt(np.mean(np.concatenate(arrs)))), 6),
            }
            for role, arrs in sorted(by_role_sq.items())
        },
        "path_barriers_kcal_mol": (
            {
                "count": int(b_arr.size),
                "mae": round(float(np.mean(np.abs(b_arr))), 4),
                "rmse": round(float(np.sqrt(np.mean(b_arr * b_arr))), 4),
                "md": round(float(np.mean(b_arr)), 4),
            }
            if b_arr.size
            else None
        ),
        "total_wall_seconds": round(sum(float(v["wall_seconds"]) for v in sp_results.values()), 2),
    }


def summarize_refdata_eval(
    ref_bundle: dict[str, Any],
    sp_results: dict[str, dict[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    """Summarize refdata (CYCLO70_BH, CYCLO70_RE, L7) errors."""
    errs: list[float] = []
    for r in ref_bundle["reactions"]:
        if all(
            str(sid) in sp_results and sp_results[str(sid)]["converged"]
            for sid, _c in r["stoichiometry"]
        ):
            pred = (
                sum(
                    float(c) * float(sp_results[str(sid)]["energy_eh"])
                    for sid, c in r["stoichiometry"]
                )
                * HARTREE_TO_KCAL_MOL
            )
            errs.append(pred - float(r["reference_kcal_mol"]))
    arr = np.asarray(errs, dtype=np.float64)
    rks_ok = sum(1 for v in sp_results.values() if v["spin_policy"] == "rks" and v["converged"])
    rks_tot = sum(1 for v in sp_results.values() if v["spin_policy"] == "rks")
    return {
        "schema": "gqc-rxn.pub-refdata-ai-tb.v1",
        "dataset": ref_bundle["dataset"],
        "method": method,
        "n_species_converged": rks_ok,
        "n_species_total": rks_tot,
        "overall": (
            {
                "count": int(arr.size),
                "mae": round(float(np.mean(np.abs(arr))), 4),
                "rmse": round(float(np.sqrt(np.mean(arr * arr))), 4),
                "md": round(float(np.mean(arr)), 4),
                "max_abs": round(float(np.max(np.abs(arr))), 4),
            }
            if arr.size
            else None
        ),
        "total_wall_seconds": round(sum(float(v["wall_seconds"]) for v in sp_results.values()), 2),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run matched aTB and AI/ML baselines")
    p.add_argument("--task", choices=("blind", "cc300", "refdata"), required=True)
    p.add_argument(
        "--method",
        choices=("atb", "gxtb", "mace-omol", "aimnet2", "skala", "m062x", "m062x-d3"),
        required=True,
    )
    p.add_argument(
        "--add-d3-zero", action="store_true", help="Add post-SCF M06-2X-D3(0) when merging shards"
    )
    p.add_argument("--bundle", type=Path, default=None)
    p.add_argument("--cc300-geoms", type=Path, default=None)
    p.add_argument("--cc300-labels", type=Path, default=None)
    p.add_argument("--din", type=Path, default=None)
    p.add_argument("--xyz-dir", type=Path, default=None)
    p.add_argument("--dataset-name", type=str, default=None)
    p.add_argument("--amesp-bin-dir", type=Path, default=None)
    p.add_argument(
        "--gxtb-bin", type=Path, default=Path("/data/jzzeng/gqc-rxn/tools/gxtb/xtb-6.7.1/bin/xtb")
    )
    p.add_argument("--mace-model", type=str, default=None)
    p.add_argument("--aimnet2-model", type=str, default="aimnet2")
    p.add_argument("--skala-basis", type=str, default="def2-tzvp")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--sp-out", type=Path, default=None)
    p.add_argument("--merge-sp-shards", type=Path, nargs="*", default=None)
    p.add_argument("--out", type=Path, required=True)
    return p


def _select_shard(
    species: dict[str, dict[str, Any]], shard_idx: int, n_shards: int
) -> dict[str, dict[str, Any]]:
    if n_shards <= 1:
        return species
    # Sort by atom count descending then sid for balanced round-robin load across GPUs.
    ordered = sorted(species.keys(), key=lambda sid: (-len(species[sid]["symbols"]), sid))
    return {sid: species[sid] for i, sid in enumerate(ordered) if i % n_shards == shard_idx}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.task == "blind":
        assert args.bundle is not None
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        blind_sids = sorted(
            {
                str(sid)
                for r in bundle["reactions"]
                if r.get("split") == "blind_test"
                for sid, _c in r["stoichiometry"]
            }
        )
        species = {sid: bundle["species"][sid] for sid in blind_sids}
        if args.merge_sp_shards:
            sp_res: dict[str, dict[str, Any]] = {}
            for p_sh in args.merge_sp_shards:
                sp_res.update(json.loads(p_sh.read_text(encoding="utf-8")))
            if args.add_d3_zero:
                sp_res = apply_m062x_d3_zero_to_sp_results(species, sp_res, include_forces=False)
        else:
            shard_sp = _select_shard(species, args.shard_idx, args.n_shards)
            sp_res = evaluate_species_map(
                shard_sp,
                method=args.method,
                compute_forces=False,
                amesp_bin_dir=args.amesp_bin_dir,
                gxtb_bin=args.gxtb_bin,
                mace_model=args.mace_model,
                aimnet2_model=args.aimnet2_model,
                skala_basis=args.skala_basis,
                device=args.device,
                workers=args.workers,
                checkpoint_path=args.sp_out,
            )
            if args.sp_out is not None:
                args.sp_out.parent.mkdir(parents=True, exist_ok=True)
                args.sp_out.write_text(json.dumps(sp_res) + "\n", encoding="utf-8")
                if args.n_shards > 1:
                    return 0
        out = summarize_blind_reactions(bundle, sp_res, method=args.method)
    elif args.task == "cc300":
        assert args.cc300_geoms is not None and args.cc300_labels is not None
        geoms = json.loads(args.cc300_geoms.read_text(encoding="utf-8"))
        labels = json.loads(args.cc300_labels.read_text(encoding="utf-8"))
        species: dict[str, dict[str, Any]] = {}
        for path_rec in geoms["paths"]:
            if path_rec.get("split") != "blind_test":
                continue
            for fr in path_rec["frames"]:
                fid = fr["frame_id"]
                if fid in labels["frames"] and labels["frames"][fid].get("converged"):
                    species[fid] = {
                        "symbols": fr.get("symbols") or path_rec["symbols"],
                        "atomic_numbers": fr.get("atomic_numbers") or path_rec["atomic_numbers"],
                        "coords_angstrom": fr["coords_angstrom"],
                        "charge": int(fr.get("charge", path_rec.get("charge", 0))),
                        "multiplicity": int(
                            fr.get("multiplicity", path_rec.get("multiplicity", 1))
                        ),
                    }
        if args.merge_sp_shards:
            sp_res = {}
            for p_sh in args.merge_sp_shards:
                sp_res.update(json.loads(p_sh.read_text(encoding="utf-8")))
            if args.add_d3_zero:
                sp_res = apply_m062x_d3_zero_to_sp_results(species, sp_res, include_forces=True)
        else:
            shard_sp = _select_shard(species, args.shard_idx, args.n_shards)
            sp_res = evaluate_species_map(
                shard_sp,
                method=args.method,
                compute_forces=True,
                amesp_bin_dir=args.amesp_bin_dir,
                gxtb_bin=args.gxtb_bin,
                mace_model=args.mace_model,
                aimnet2_model=args.aimnet2_model,
                skala_basis=args.skala_basis,
                device=args.device,
                workers=args.workers,
                checkpoint_path=args.sp_out,
            )
            if args.sp_out is not None:
                args.sp_out.parent.mkdir(parents=True, exist_ok=True)
                args.sp_out.write_text(json.dumps(sp_res) + "\n", encoding="utf-8")
                if args.n_shards > 1:
                    return 0
        out = summarize_cc300_blind(geoms, labels, sp_res, method=args.method)
    else:
        assert args.din is not None and args.xyz_dir is not None and args.dataset_name is not None
        ref_bundle = load_refdata_din_bundle(args.din, args.xyz_dir, dataset_name=args.dataset_name)
        if args.merge_sp_shards:
            sp_res = {}
            for p_sh in args.merge_sp_shards:
                sp_res.update(json.loads(p_sh.read_text(encoding="utf-8")))
            if args.add_d3_zero:
                sp_res = apply_m062x_d3_zero_to_sp_results(
                    ref_bundle["species"], sp_res, include_forces=False
                )
        else:
            shard_sp = _select_shard(ref_bundle["species"], args.shard_idx, args.n_shards)
            sp_res = evaluate_species_map(
                shard_sp,
                method=args.method,
                compute_forces=False,
                amesp_bin_dir=args.amesp_bin_dir,
                gxtb_bin=args.gxtb_bin,
                mace_model=args.mace_model,
                aimnet2_model=args.aimnet2_model,
                skala_basis=args.skala_basis,
                device=args.device,
                workers=args.workers,
                checkpoint_path=args.sp_out,
            )
            if args.sp_out is not None:
                args.sp_out.parent.mkdir(parents=True, exist_ok=True)
                args.sp_out.write_text(json.dumps(sp_res) + "\n", encoding="utf-8")
                if args.n_shards > 1:
                    return 0
        out = summarize_refdata_eval(ref_bundle, sp_res, method=args.method)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
