"""Matched baseline evaluation and blind-safe metric aggregation (M0-2, #4).

Evaluates the four RFC baseline methods (``xTBloom GFN2-xTB``, ``g-xTB``,
``GenerativeQC r2scan-3c``, and ``GenerativeQC ωB97M-V/def2-TZVPD``) on the
frozen versioned benchmark bundle using identical geometries and explicit
RKS/UKS spin reporting. Stores per-species results in a single compact JSON
checkpoint per method (never loose per-molecule files) and enforces the
blind-test lock by emitting only aggregate statistics on ``blind_test`` splits.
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import ANGSTROM_TO_BOHR

_GXTB_ENERGY_RE = re.compile(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)")


@dataclass(frozen=True, slots=True)
class SpeciesEvalRecord:
    """Compact evaluation record for one molecular species."""

    species_id: str
    energy_hartree: float | None
    converged: bool
    wall_seconds: float
    spin_policy: str
    error: str | None = None


def load_bundle(bundle_path: Path) -> dict[str, Any]:
    """Load a frozen versioned benchmark bundle JSON."""
    return json.loads(bundle_path.read_text(encoding="utf-8"))


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    """Load an existing per-species JSON checkpoint if present."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("species_results", {}))


def save_checkpoint(
    path: Path,
    *,
    method: str,
    bundle_version: str,
    species_results: dict[str, dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically write compact per-species evaluation checkpoint JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "gqc-rxn.baseline-checkpoint.v1",
        "method": method,
        "bundle_version": bundle_version,
        "metadata": metadata or {},
        "species_results": species_results,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    tmp.replace(path)


def _eval_gxtb_one(args: tuple[str, dict[str, Any], str, float]) -> SpeciesEvalRecord:
    """Evaluate a single species with the pinned g-xTB executable in an ephemeral tmpdir."""
    sid, sp, gxtb_bin, timeout_sec = args
    charge = int(sp["charge"])
    uhf = int(sp["multiplicity"]) - 1
    spin_pol = "rks" if uhf == 0 else "uks"
    symbols = sp["symbols"]
    coords = sp["coords_angstrom"]

    lines = [str(len(symbols)), f"{charge} {uhf + 1}"]
    for sym, (x, y, z) in zip(symbols, coords, strict=True):
        lines.append(f"{sym} {x:.10f} {y:.10f} {z:.10f}")
    xyz_text = "\n".join(lines) + "\n"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="gqc_rxn_gxtb_") as tmpdir:
        xyz_path = Path(tmpdir) / "mol.xyz"
        xyz_path.write_text(xyz_text, encoding="utf-8")
        try:
            proc = subprocess.run(
                [
                    gxtb_bin,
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
                ],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            elapsed = time.perf_counter() - t0
            m = _GXTB_ENERGY_RE.search(proc.stdout)
            if proc.returncode == 0 and m is not None:
                return SpeciesEvalRecord(
                    species_id=sid,
                    energy_hartree=float(m.group(1)),
                    converged=True,
                    wall_seconds=elapsed,
                    spin_policy=spin_pol,
                )
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            return SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=None,
                converged=False,
                wall_seconds=elapsed,
                spin_policy=spin_pol,
                error=f"rc={proc.returncode}: {' | '.join(err_tail)}",
            )
        except Exception as exc:
            return SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=None,
                converged=False,
                wall_seconds=time.perf_counter() - t0,
                spin_policy=spin_pol,
                error=f"{type(exc).__name__}: {exc}",
            )


def run_gxtb_baseline(
    bundle: dict[str, Any],
    *,
    gxtb_bin: str,
    checkpoint_path: Path,
    workers: int = 32,
    timeout_sec: float = 120.0,
) -> dict[str, dict[str, Any]]:
    """Run g-xTB across all species in ``bundle`` with multiprocessing and checkpointing."""
    results = load_checkpoint(checkpoint_path)
    species = bundle["species"]
    pending = [
        (sid, species[sid], gxtb_bin, timeout_sec) for sid in sorted(species) if sid not in results
    ]
    if not pending:
        return results

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        done_since_save = 0
        for rec in pool.map(_eval_gxtb_one, pending, chunksize=4):
            results[rec.species_id] = asdict(rec)
            done_since_save += 1
            if done_since_save >= 200:
                save_checkpoint(
                    checkpoint_path,
                    method="g-xTB",
                    bundle_version=bundle["version"],
                    species_results=results,
                    metadata={"gxtb_bin": gxtb_bin, "workers": workers},
                )
                done_since_save = 0

    save_checkpoint(
        checkpoint_path,
        method="g-xTB",
        bundle_version=bundle["version"],
        species_results=results,
        metadata={"gxtb_bin": gxtb_bin, "workers": workers},
    )
    return results


def run_xtbloom_baseline(
    bundle: dict[str, Any],
    *,
    checkpoint_path: Path,
    backend: str = "cuda",
    method: str = "GFN2-xTB",
) -> dict[str, dict[str, Any]]:
    """Run xTBloom GFN2-xTB across all species in ``bundle`` on GPU or CPU."""
    import xtbloom

    results = load_checkpoint(checkpoint_path)
    species = bundle["species"]
    pending_ids = [sid for sid in sorted(species) if sid not in results]

    done_since_save = 0
    for sid in pending_ids:
        sp = species[sid]
        charge = float(sp["charge"])
        uhf = int(sp["multiplicity"]) - 1
        spin_pol = "rks" if uhf == 0 else "uks"
        nums = np.asarray(sp["atomic_numbers"], dtype=np.int32)
        pos_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR

        t0 = time.perf_counter()
        try:
            # xTBloom uses spin_channels=2 for open-shell UHF species when uhf > 0.
            kwargs: dict[str, Any] = {
                "method": method,
                "numbers": nums,
                "positions": pos_bohr,
                "charge": charge,
                "uhf": uhf,
                "backend": backend,
                "electronic_temperature": 300.0,
            }
            if uhf > 0:
                kwargs["spin_channels"] = 2
            calc = xtbloom.Calculator(**kwargs)
            res = calc.singlepoint()
            energy = float(res.get("energy"))
            elapsed = time.perf_counter() - t0
            rec = SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=energy if np.isfinite(energy) else None,
                converged=bool(np.isfinite(energy)),
                wall_seconds=elapsed,
                spin_policy=spin_pol,
            )
        except Exception as exc:
            rec = SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=None,
                converged=False,
                wall_seconds=time.perf_counter() - t0,
                spin_policy=spin_pol,
                error=f"{type(exc).__name__}: {exc}",
            )
        results[sid] = asdict(rec)
        done_since_save += 1
        if done_since_save >= 250:
            save_checkpoint(
                checkpoint_path,
                method=f"xTBloom-{method}",
                bundle_version=bundle["version"],
                species_results=results,
                metadata={"backend": backend},
            )
            done_since_save = 0

    save_checkpoint(
        checkpoint_path,
        method=f"xTBloom-{method}",
        bundle_version=bundle["version"],
        species_results=results,
        metadata={"backend": backend},
    )
    return results


def run_generativeqc_baseline(
    bundle: dict[str, Any],
    *,
    method_rks: str,
    method_uks: str,
    basis: str | None,
    checkpoint_path: Path,
    device: str = "cuda",
    shard_index: int = 0,
    shard_count: int = 1,
    compute_forces: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run a GenerativeQC baseline method across a shard of species on GPU.

    Uses explicit ``method_rks`` for ``multiplicity == 1`` and ``method_uks`` for
    ``multiplicity > 1`` so closed-shell and open-shell convergence are cleanly separated.
    """
    from generativeqc import Calculator

    results = load_checkpoint(checkpoint_path)
    species = bundle["species"]
    all_ids = sorted(species)
    shard_ids = [sid for idx, sid in enumerate(all_ids) if idx % shard_count == shard_index]
    pending_ids = [sid for sid in shard_ids if sid not in results]

    calc_rks_kwargs: dict[str, Any] = {"method": method_rks, "device": device}
    calc_uks_kwargs: dict[str, Any] = {"method": method_uks, "device": device}
    if basis is not None:
        calc_rks_kwargs["basis"] = basis
        calc_uks_kwargs["basis"] = basis

    calc_rks = Calculator(**calc_rks_kwargs)
    calc_uks = Calculator(**calc_uks_kwargs)
    props = ("energy", "forces") if compute_forces else ("energy",)

    done_since_save = 0
    for sid in pending_ids:
        sp = species[sid]
        charge = int(sp["charge"])
        mult = int(sp["multiplicity"])
        spin_pol = "rks" if mult == 1 else "uks"
        atoms = [
            (int(z), (x * ANGSTROM_TO_BOHR, y * ANGSTROM_TO_BOHR, zc * ANGSTROM_TO_BOHR))
            for z, (x, y, zc) in zip(sp["atomic_numbers"], sp["coords_angstrom"], strict=True)
        ]
        calc = calc_rks if spin_pol == "rks" else calc_uks

        t0 = time.perf_counter()
        try:
            res = calc.singlepoint(atoms, charge=charge, multiplicity=mult, properties=props)
            elapsed = time.perf_counter() - t0
            energy = float(res.energy)
            ok = bool(getattr(res, "converged", True)) and bool(np.isfinite(energy))
            rec = SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=energy if ok else None,
                converged=ok,
                wall_seconds=elapsed,
                spin_policy=spin_pol,
                error=None if ok else "scf_not_converged",
            )
        except Exception as exc:
            rec = SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=None,
                converged=False,
                wall_seconds=time.perf_counter() - t0,
                spin_policy=spin_pol,
                error=f"{type(exc).__name__}: {exc}",
            )
        results[sid] = asdict(rec)
        done_since_save += 1
        if done_since_save >= 15:
            save_checkpoint(
                checkpoint_path,
                method=f"GQC-{method_rks}" + (f"/{basis}" if basis else ""),
                bundle_version=bundle["version"],
                species_results=results,
                metadata={
                    "device": device,
                    "shard_index": shard_index,
                    "shard_count": shard_count,
                },
            )
            done_since_save = 0

    save_checkpoint(
        checkpoint_path,
        method=f"GQC-{method_rks}" + (f"/{basis}" if basis else ""),
        bundle_version=bundle["version"],
        species_results=results,
        metadata={
            "device": device,
            "shard_index": shard_index,
            "shard_count": shard_count,
        },
    )
    return results


def run_gpu4pyscf_wb97mv_baseline(
    bundle: dict[str, Any],
    *,
    basis: str = "def2-tzvpd",
    auxbasis: str = "def2-universal-jkfit",
    checkpoint_path: Path,
    shard_index: int = 0,
    shard_count: int = 1,
    grid_level: int = 3,
    nlcgrid_level: int = 1,
) -> dict[str, dict[str, Any]]:
    """Run GPU4PySCF DF-wB97M-V/def2-TZVPD across a shard of species on RTX 5090.

    Matches GenerativeQC's ``wb97m-v/def2-TZVPD`` physics (explicit RKS/UKS spin
    separation, SG-3/level-3 XC grid, VV10 NLC grid) while using GPU DF-JK and
    atomic-density guesses for ~20x higher throughput on large 30-100 atom BH9 species.
    """
    from gpu4pyscf.dft import rks as gpu_rks
    from gpu4pyscf.dft import uks as gpu_uks
    from pyscf import gto

    results = load_checkpoint(checkpoint_path)
    species = bundle["species"]
    all_ids = sorted(species)
    shard_ids = [sid for idx, sid in enumerate(all_ids) if idx % shard_count == shard_index]
    pending_ids = [sid for sid in shard_ids if sid not in results]
    pending_ids.sort(key=lambda s: len(species[s]["symbols"]))

    done_since_save = 0
    for sid in pending_ids:
        sp = species[sid]
        charge = int(sp["charge"])
        mult = int(sp["multiplicity"])
        spin_pol = "rks" if mult == 1 else "uks"
        atoms = [
            (sym, (float(x), float(y), float(z)))
            for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
        ]

        t0 = time.perf_counter()
        try:
            mol = gto.M(
                atom=atoms,
                basis=basis,
                charge=charge,
                spin=mult - 1,
                unit="Angstrom",
                verbose=0,
            )
            mf = (gpu_rks.RKS if spin_pol == "rks" else gpu_uks.UKS)(mol).density_fit(
                auxbasis=auxbasis
            )
            mf.xc = "HYB_MGGA_XC_WB97M_V"
            mf.grids.level = grid_level
            mf.nlcgrids.level = nlcgrid_level
            mf.conv_tol = 1.0e-9
            mf.max_cycle = 120
            energy = float(mf.kernel())
            if not mf.converged:
                mf_cpu = mf.to_cpu().newton()
                energy = float(mf_cpu.kernel())
                ok = bool(mf_cpu.converged) and bool(np.isfinite(energy))
            else:
                ok = bool(np.isfinite(energy))
            elapsed = time.perf_counter() - t0
            rec = SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=energy if ok else None,
                converged=ok,
                wall_seconds=elapsed,
                spin_policy=spin_pol,
                error=None if ok else "scf_not_converged",
            )
        except Exception as exc:
            rec = SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=None,
                converged=False,
                wall_seconds=time.perf_counter() - t0,
                spin_policy=spin_pol,
                error=f"{type(exc).__name__}: {exc}",
            )
        results[sid] = asdict(rec)
        done_since_save += 1
        if done_since_save >= 15:
            save_checkpoint(
                checkpoint_path,
                method=f"wB97M-V/{basis}",
                bundle_version=bundle["version"],
                species_results=results,
                metadata={
                    "engine": "gpu4pyscf-df",
                    "auxbasis": auxbasis,
                    "shard_index": shard_index,
                    "shard_count": shard_count,
                },
            )
            ok_cnt = sum(1 for v in results.values() if v.get("converged"))
            print(
                f"[wb97mv-df] shard={shard_index}/{shard_count} "
                f"{len(results)}/{len(shard_ids)} ({ok_cnt} conv)",
                flush=True,
            )
            done_since_save = 0

    save_checkpoint(
        checkpoint_path,
        method=f"wB97M-V/{basis}",
        bundle_version=bundle["version"],
        species_results=results,
        metadata={
            "engine": "gpu4pyscf-df",
            "auxbasis": auxbasis,
            "shard_index": shard_index,
            "shard_count": shard_count,
        },
    )
    return results


_VDZP_CACHE: dict[Path, tuple[dict[str, Any], dict[str, Any]]] = {}


def load_vdzp_basis_and_ecp(nwchem_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse Grimme vDZP spherical orbital basis and large-core ECPs for PySCF/GPU4PySCF."""
    resolved = nwchem_path.resolve()
    if resolved in _VDZP_CACHE:
        return _VDZP_CACHE[resolved]

    import re
    from pyscf import gto

    raw = resolved.read_text(encoding="utf-8")
    basis_part = raw.split('BASIS "ao basis" SPHERICAL PRINT')[1].split("\nEND")[0]
    ecp_part = raw.split("\nECP\n")[1].split("\nEND")[0]
    basis_elems = sorted(set(re.findall(r"(?m)^([A-Z][a-z]?)\s+[SPDFGHspdfgh]\b", basis_part)))
    ecp_elems = sorted(set(re.findall(r"(?m)^([A-Z][a-z]?)\s+nelec\b", ecp_part)))
    basis_dict = {el: gto.basis.parse(basis_part, el) for el in basis_elems}
    ecp_dict = {el: gto.basis.parse_ecp(ecp_part, el) for el in ecp_elems}
    _VDZP_CACHE[resolved] = (basis_dict, ecp_dict)
    return basis_dict, ecp_dict


def run_gpu4pyscf_wb97x3c_baseline(
    bundle: dict[str, Any],
    *,
    vdzp_nwchem: Path,
    checkpoint_path: Path,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    shard_index: int = 0,
    shard_count: int = 1,
    use_gpu: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run exact Grimme ωB97X-3c (ωB97X-V[no VV10]/vDZP + ECP + D4) across all species."""
    from pyscf import dft, gto
    from pyscf.dispersion import dftd4

    if use_gpu:
        from gpu4pyscf.dft import rks as gpu_rks
        from gpu4pyscf.dft import uks as gpu_uks

    basis_dict, ecp_dict = load_vdzp_basis_and_ecp(vdzp_nwchem)
    results = load_checkpoint(checkpoint_path)
    all_ids = sorted(bundle["species"].keys(), key=lambda s: (len(bundle["species"][s]["symbols"]), s))
    shard_ids = [sid for idx, sid in enumerate(all_ids) if idx % shard_count == shard_index]
    done_since_save = 0

    for sid in shard_ids:
        if sid in results and results[sid].get("converged"):
            continue
        sp = bundle["species"][sid]
        mult = int(sp["multiplicity"])
        charge = int(sp["charge"])
        spin_pol = "rks" if mult == 1 else "uks"
        atoms = [
            (sym, (float(x), float(y), float(z)))
            for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
        ]
        t0 = time.perf_counter()
        try:
            present = sorted(set(sp["symbols"]))
            mol = gto.M(
                atom=atoms,
                basis={el: basis_dict[el] for el in present},
                ecp={el: ecp_dict[el] for el in present if el in ecp_dict},
                charge=charge,
                spin=mult - 1,
                unit="Angstrom",
                verbose=0,
            )
            if use_gpu:
                mf = (gpu_rks.RKS if spin_pol == "rks" else gpu_uks.UKS)(mol).density_fit(
                    auxbasis=auxbasis
                )
            else:
                mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
                    auxbasis=auxbasis
                )
            mf.xc = "HYB_GGA_XC_WB97X_V"
            mf.do_nlc = lambda: False
            mf.grids.level = grid_level
            mf.conv_tol = 1.0e-9
            mf.max_cycle = 120
            e_elec = float(mf.kernel())
            if not mf.converged:
                mf_cpu = (mf.to_cpu() if use_gpu else mf).newton()
                e_elec = float(mf_cpu.kernel())
                ok = bool(mf_cpu.converged) and bool(np.isfinite(e_elec))
            else:
                ok = bool(np.isfinite(e_elec))
            d4 = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True)
            e_d4 = float(d4.get_dispersion()["energy"])
            energy = e_elec + e_d4
            elapsed = time.perf_counter() - t0
            rec = SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=energy if ok else None,
                converged=ok,
                wall_seconds=elapsed,
                spin_policy=spin_pol,
                error=None if ok else "scf_not_converged",
            )
        except Exception as exc:
            rec = SpeciesEvalRecord(
                species_id=sid,
                energy_hartree=None,
                converged=False,
                wall_seconds=time.perf_counter() - t0,
                spin_policy=spin_pol,
                error=f"{type(exc).__name__}: {exc}",
            )
        results[sid] = asdict(rec)
        done_since_save += 1
        if done_since_save >= 25:
            save_checkpoint(
                checkpoint_path,
                method="wB97X-3c",
                bundle_version=bundle["version"],
                species_results=results,
                metadata={
                    "engine": "gpu4pyscf-df" if use_gpu else "pyscf-df",
                    "basis": "vDZP",
                    "auxbasis": auxbasis,
                    "shard_index": shard_index,
                    "shard_count": shard_count,
                },
            )
            ok_cnt = sum(1 for v in results.values() if v.get("converged"))
            print(
                f"[wb97x-3c] shard={shard_index}/{shard_count} "
                f"{len(results)}/{len(shard_ids)} ({ok_cnt} conv)",
                flush=True,
            )
            done_since_save = 0

    save_checkpoint(
        checkpoint_path,
        method="wB97X-3c",
        bundle_version=bundle["version"],
        species_results=results,
        metadata={
            "engine": "gpu4pyscf-df" if use_gpu else "pyscf-df",
            "basis": "vDZP",
            "auxbasis": auxbasis,
            "shard_index": shard_index,
            "shard_count": shard_count,
        },
    )
    return results


def summarize_baseline_results(
    bundle: dict[str, Any],
    species_results: dict[str, dict[str, Any]],
    *,
    method_name: str,
) -> dict[str, Any]:
    """Compute blind-safe aggregate reaction accuracy and separate RKS/UKS SCF stats.

    Never emits per-reaction error lists for ``blind_test`` partitions, preserving
    the RFC blind-test lock while supplying M0 baseline tables.
    """
    # 1. Species-level convergence stats split strictly by RKS vs UKS.
    sp_stats: dict[str, dict[str, int]] = {
        "rks": {"converged": 0, "total": 0},
        "uks": {"converged": 0, "total": 0},
    }
    total_wall = 0.0
    for sid, sp in bundle["species"].items():
        pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
        sp_stats[pol]["total"] += 1
        rec = species_results.get(sid)
        if rec is not None:
            total_wall += float(rec.get("wall_seconds", 0.0))
            if rec.get("converged"):
                sp_stats[pol]["converged"] += 1

    # 2. Reaction-level error metrics grouped by (dataset, split, spin_policy) and overall.
    buckets: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    bucket_totals: dict[tuple[str, str, str], int] = defaultdict(int)
    # Track BH9 barriers (fwd+rev) separately from BH9 reaction energies (RE).
    bh9_obs_buckets: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    bh9_obs_totals: dict[tuple[str, str, str], int] = defaultdict(int)

    for rxn in bundle["reactions"]:
        ds = rxn["dataset"]
        split = rxn["split"]
        spin_pol = rxn["spin_policy"]
        obs = rxn["observable"]
        key = (ds, split, spin_pol)
        bucket_totals[key] += 1
        if ds == "BH9":
            obs_grp = "barrier" if obs in ("barrier_fwd", "barrier_rev") else "reaction_energy"
            bh9_obs_totals[(obs_grp, split, spin_pol)] += 1

        e_sum = 0.0
        ok = True
        for sid, coeff in rxn["stoichiometry"]:
            rec = species_results.get(sid)
            if rec is None or not rec.get("converged") or rec.get("energy_hartree") is None:
                ok = False
                break
            e_sum += float(coeff) * float(rec["energy_hartree"])
        if not ok:
            continue
        pred_kcal = e_sum * HARTREE_TO_KCAL_MOL
        err = pred_kcal - float(rxn["reference_kcal_mol"])
        buckets[key].append(err)
        if ds == "BH9":
            bh9_obs_buckets[(obs_grp, split, spin_pol)].append(err)

    def _stats_from_errs(errs: list[float], n_total: int) -> dict[str, Any]:
        if not errs:
            return {
                "n_eval": 0,
                "n_total": n_total,
                "coverage": 0.0,
                "mae_kcal_mol": None,
                "rmse_kcal_mol": None,
                "md_kcal_mol": None,
                "max_abs_kcal_mol": None,
            }
        arr = np.asarray(errs, dtype=np.float64)
        return {
            "n_eval": int(arr.size),
            "n_total": int(n_total),
            "coverage": float(arr.size / n_total) if n_total else 0.0,
            "mae_kcal_mol": float(np.mean(np.abs(arr))),
            "rmse_kcal_mol": float(np.sqrt(np.mean(arr * arr))),
            "md_kcal_mol": float(np.mean(arr)),
            "max_abs_kcal_mol": float(np.max(np.abs(arr))),
        }

    by_dataset_split_spin: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for (ds, split, spin_pol), n_tot in sorted(bucket_totals.items()):
        by_dataset_split_spin[ds][split][spin_pol] = _stats_from_errs(
            buckets[(ds, split, spin_pol)], n_tot
        )
    # Add combined all-spin rollup per (dataset, split).
    for ds, splits_dict in by_dataset_split_spin.items():
        for split in list(splits_dict):
            all_errs = buckets[(ds, split, "rks")] + buckets[(ds, split, "uks")]
            all_tot = bucket_totals[(ds, split, "rks")] + bucket_totals[(ds, split, "uks")]
            splits_dict[split]["all"] = _stats_from_errs(all_errs, all_tot)

    bh9_breakdown: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for (obs_grp, split, spin_pol), n_tot in sorted(bh9_obs_totals.items()):
        bh9_breakdown[obs_grp][split][spin_pol] = _stats_from_errs(
            bh9_obs_buckets[(obs_grp, split, spin_pol)], n_tot
        )
    for obs_grp, splits_dict in bh9_breakdown.items():
        for split in list(splits_dict):
            all_errs = (
                bh9_obs_buckets[(obs_grp, split, "rks")] + bh9_obs_buckets[(obs_grp, split, "uks")]
            )
            all_tot = (
                bh9_obs_totals[(obs_grp, split, "rks")] + bh9_obs_totals[(obs_grp, split, "uks")]
            )
            splits_dict[split]["all"] = _stats_from_errs(all_errs, all_tot)

    return {
        "schema": "gqc-rxn.baseline-summary.v1",
        "method": method_name,
        "bundle_version": bundle["version"],
        "total_species_wall_seconds": total_wall,
        "species_scf_convergence": {
            pol: {
                "converged": vals["converged"],
                "total": vals["total"],
                "rate": (vals["converged"] / vals["total"]) if vals["total"] else 0.0,
            }
            for pol, vals in sp_stats.items()
        },
        "bh9_observable_breakdown": {k: dict(v) for k, v in bh9_breakdown.items()},
        "metrics_by_dataset": {ds: dict(v) for ds, v in by_dataset_split_spin.items()},
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run M0-2 baseline evaluations.")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--runner",
        choices=(
            "gxtb",
            "xtbloom",
            "gqc-r2scan3c",
            "gqc-wb97mv-tzvpd",
            "gpu4pyscf-wb97mv-tzvpd",
            "gpu4pyscf-wb97x-3c",
            "summarize",
        ),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path)
    parser.add_argument("--gxtb-bin", default="/data/jzzeng/gqc-rxn/tools/gxtb/xtb-6.7.1/bin/xtb")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--basis", default=None)
    parser.add_argument("--vdzp-nwchem", type=Path, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--merge-shards", type=Path, nargs="*")
    args = parser.parse_args()

    bundle = load_bundle(args.bundle)
    if args.runner == "gxtb":
        res = run_gxtb_baseline(
            bundle,
            gxtb_bin=args.gxtb_bin,
            checkpoint_path=args.checkpoint,
            workers=args.workers,
        )
        method_name = "g-xTB"
    elif args.runner == "xtbloom":
        res = run_xtbloom_baseline(bundle, checkpoint_path=args.checkpoint, backend=args.device)
        method_name = "xTBloom-GFN2-xTB"
    elif args.runner == "gqc-r2scan3c":
        res = run_generativeqc_baseline(
            bundle,
            method_rks="r2scan-3c",
            method_uks="r2scan-3c-uks",
            basis=None,
            checkpoint_path=args.checkpoint,
            device=args.device,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )
        method_name = "GenerativeQC-r2scan-3c"
    elif args.runner == "gqc-wb97mv-tzvpd":
        res = run_generativeqc_baseline(
            bundle,
            method_rks="wb97m-v",
            method_uks="wb97m-v-uks",
            basis=args.basis or "def2-tzvpd",
            checkpoint_path=args.checkpoint,
            device=args.device,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )
        method_name = "GenerativeQC-wB97M-V/def2-TZVPD"
    elif args.runner == "gpu4pyscf-wb97mv-tzvpd":
        res = run_gpu4pyscf_wb97mv_baseline(
            bundle,
            basis=args.basis or "def2-tzvpd",
            checkpoint_path=args.checkpoint,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )
        method_name = "wB97M-V/def2-TZVPD"
    elif args.runner == "gpu4pyscf-wb97x-3c":
        if args.vdzp_nwchem is None:
            raise ValueError("--vdzp-nwchem is required for gpu4pyscf-wb97x-3c")
        res = run_gpu4pyscf_wb97x3c_baseline(
            bundle,
            vdzp_nwchem=args.vdzp_nwchem,
            checkpoint_path=args.checkpoint,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            use_gpu=(args.device == "cuda"),
        )
        method_name = "wB97X-3c"
    else:
        res = {}
        sources = args.merge_shards or [args.checkpoint]
        method_name = args.checkpoint.stem
        for src in sources:
            data = json.loads(src.read_text(encoding="utf-8"))
            method_name = data.get("method", method_name)
            res.update(data.get("species_results", {}))

    if args.summary_out is not None:
        summary = summarize_baseline_results(bundle, res, method_name=method_name)
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
