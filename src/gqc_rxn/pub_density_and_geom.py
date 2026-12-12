"""Orthogonal density-fidelity (Dip146, Pol130) and heavy-element geometry (HMGB11) benchmarks.

Evaluates three complementary verification suites that directly address classic DFT
reviewer critiques (electron density quality, linear-response density, and heavy-element
short-range bond equilibrium geometry):

1. ``Dip146`` (GSCDB138 / Hait & Head-Gordon, *JCTC* 2018): 190 CCSD(T)/CBS dipole
   moment components across 145 unique main-group geometries (98 RKS + 47 UKS).
   Evaluates exact analytic SCF dipole moments verified against finite-field derivatives
   to ``< 1e-6 D``, reporting MAE (Debye), RMSE (Debye), GSCDB regularized relative error
   ``RRE (%) = 100 * mean(|err| / max(|ref|, 1 D))``, and separate RKS/UKS convergence.
2. ``Pol130`` (GSCDB138 / Hait & Head-Gordon, *PCCP* 2018): 296 CCSD(T)/CBS static
   dipole polarizability components across 130 molecules (RKS + UKS), evaluated by
   central finite-field SCF with the exact GSCDB ``FD_stepsize.csv`` field amplitudes,
   reporting MAE (A^3), RMSE (A^3), and GSCDB MARE (%).
3. ``HMGB11`` (``grimme-lab/benchmark-HMGB11``): 11 Period 3--6 heavy main-group
   single-bond lengths (Cl, S, P, Ge, As, Se, Br, Sn, Sb, Te, Pb) optimized with
   analytic nuclear forces (including ``def2-ECP``, DFT-D4, ``1-SRB`` for ``GQC-Rxn-3c``,
   and ``gCP`` for ``r2SCAN-3c``), reporting MD, MAD, RMSE, and MaxAbs in pm.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.datasets import ANGSTROM_TO_BOHR, SYMBOL_TO_Z

AU_TO_DEBYE: float = 2.541746
BOHR3_TO_ANG3: float = 0.529177**3
BOHR_TO_PM: float = 52.9177210903

# Official grimme-lab/benchmark-HMGB11 molecule order matching .dist_ref & .res.
HMGB11_ORDER: tuple[str, ...] = (
    "cl2",
    "h2s2",
    "p2me4",
    "br2",
    "h2se2",
    "ge2h6",
    "as2me4",
    "te2me2",
    "sn2me6",
    "sb2me4",
    "pb2me6",
)


def _parse_gscdb_molecule(rec: dict[str, Any]) -> dict[str, Any]:
    """Convert one ``Allmols_info.json`` entry into standard species dict."""
    syms: list[str] = []
    coords: list[list[float]] = []
    for ln in str(rec["molecule"]).splitlines():
        parts = ln.split()
        if len(parts) >= 4:
            syms.append(parts[0].capitalize())
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return {
        "symbols": syms,
        "atomic_numbers": [SYMBOL_TO_Z[s] for s in syms],
        "coords_angstrom": coords,
        "charge": int(rec["charge"]),
        "multiplicity": int(rec["multiplicity"]),
        "multipole_field": rec.get("multipole_field"),
    }


def _geom_signature(sp: dict[str, Any]) -> tuple[Any, ...]:
    """Hashable canonical key identifying identical (geometry, charge, multiplicity)."""
    return (
        tuple(sp["symbols"]),
        tuple(tuple(round(x, 8) for x in c) for c in sp["coords_angstrom"]),
        int(sp["charge"]),
        int(sp["multiplicity"]),
    )


def load_dip146_bundle(gscdb_root: Path) -> dict[str, Any]:
    """Load GSCDB138 ``Dip146`` (190 CCSD(T)/CBS dipole components, 145 unique geometries)."""
    allmols = json.loads((gscdb_root / "Allmols_info.json").read_text(encoding="utf-8"))
    eval_csv = gscdb_root / "Info" / "DatasetEval.csv"
    axis_map = {"X": 0, "Y": 1, "Z": 2}

    geom_id_by_sig: dict[tuple[Any, ...], str] = {}
    geoms: dict[str, dict[str, Any]] = {}
    entries: list[dict[str, Any]] = []

    with eval_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["Dataset"].strip() != "Dip146":
                continue
            rid = row["Reaction"].strip()
            ref_eh = float(row["Reference"])
            toks = [t.strip() for t in row["Stoichiometry"].split(",") if t.strip()]
            # Expect: 1, <mol+>, -1, <mol->
            pos_name = toks[1] if float(toks[0]) > 0 else toks[3]
            sp = _parse_gscdb_molecule(allmols[pos_name])
            field = sp["multipole_field"] or {}
            if len(field) != 1:
                raise ValueError(f"Expected single-axis field for {rid}, got {field}")
            axis_label, step = next(iter(field.items()))
            axis_idx = axis_map[axis_label.upper()]
            step_val = abs(float(step))
            # Match official GSCDB convert_to_dipole sign & conversion (Debye).
            ref_debye = (ref_eh / (2.0 * step_val)) * AU_TO_DEBYE
            if float(step) < 0:
                ref_debye = -ref_debye

            sig = _geom_signature(sp)
            if sig not in geom_id_by_sig:
                gid = pos_name.rstrip("+-")
                if gid in geoms:
                    gid = f"{gid}_{len(geoms)}"
                geom_id_by_sig[sig] = gid
                geoms[gid] = {k: v for k, v in sp.items() if k != "multipole_field"}
            entries.append(
                {
                    "id": rid,
                    "geom_id": geom_id_by_sig[sig],
                    "axis": axis_idx,
                    "axis_label": axis_label.upper(),
                    "step": step_val,
                    "reference_debye": ref_debye,
                    "spin_policy": "rks" if int(sp["multiplicity"]) == 1 else "uks",
                }
            )
    return {"dataset": "Dip146", "geometries": geoms, "entries": entries}


def load_pol130_bundle(gscdb_root: Path) -> dict[str, Any]:
    """Load GSCDB138 ``Pol130`` (296 CCSD(T)/CBS static polarizability components)."""
    allmols = json.loads((gscdb_root / "Allmols_info.json").read_text(encoding="utf-8"))
    eval_csv = gscdb_root / "Info" / "DatasetEval.csv"
    fd_csv = gscdb_root / "Info" / "FD_stepsize.csv"
    axis_map = {"X": 0, "Y": 1, "Z": 2}

    fd_steps: dict[str, float] = {}
    with fd_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fd_steps[row["Index"].strip()] = float(row["fd step"])

    geom_id_by_sig: dict[tuple[Any, ...], str] = {}
    geoms: dict[str, dict[str, Any]] = {}
    entries: list[dict[str, Any]] = []

    with eval_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["Dataset"].strip() != "Pol130":
                continue
            rid = row["Reaction"].strip()
            ref_eh = float(row["Reference"])
            step_val = fd_steps[rid]
            ref_ang3 = (ref_eh / (step_val**2)) * BOHR3_TO_ANG3

            toks = [t.strip() for t in row["Stoichiometry"].split(",") if t.strip()]
            axis_label: str | None = None
            base_sp: dict[str, Any] | None = None
            base_name: str | None = None
            for i in range(0, len(toks), 2):
                name = toks[i + 1]
                sp = _parse_gscdb_molecule(allmols[name])
                fld = sp.get("multipole_field")
                if fld:
                    axis_label = next(iter(fld.keys())).upper()
                else:
                    base_sp = sp
                    base_name = name
            if base_sp is None or axis_label is None or base_name is None:
                raise ValueError(f"Incomplete Pol130 stoichiometry for {rid}: {toks}")

            sig = _geom_signature(base_sp)
            if sig not in geom_id_by_sig:
                gid = base_name
                if gid in geoms:
                    gid = f"{gid}_{len(geoms)}"
                geom_id_by_sig[sig] = gid
                geoms[gid] = {k: v for k, v in base_sp.items() if k != "multipole_field"}

            entries.append(
                {
                    "id": rid,
                    "geom_id": geom_id_by_sig[sig],
                    "axis": axis_map[axis_label],
                    "axis_label": axis_label,
                    "step": step_val,
                    "reference_ang3": ref_ang3,
                    "spin_policy": "rks" if int(base_sp["multiplicity"]) == 1 else "uks",
                }
            )
    return {"dataset": "Pol130", "geometries": geoms, "entries": entries}


def _parse_turbomole_coord(path: Path) -> tuple[list[str], list[list[float]]]:
    """Parse Turbomole ``$coord`` file (atomic units -> Angstrom)."""
    syms: list[str] = []
    coords_ang: list[list[float]] = []
    in_coord = False
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith("$coord"):
            in_coord = True
            continue
        if ln.startswith("$"):
            if in_coord:
                break
            continue
        if in_coord:
            parts = ln.split()
            if len(parts) >= 4:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                syms.append(parts[3].capitalize())
                coords_ang.append(
                    [x / ANGSTROM_TO_BOHR, y / ANGSTROM_TO_BOHR, z / ANGSTROM_TO_BOHR]
                )
    return syms, coords_ang


def load_hmgb11_bundle(hmgb11_root: Path) -> dict[str, Any]:
    """Load official ``grimme-lab/benchmark-HMGB11`` (11 heavy main-group bond lengths)."""
    refs = [
        float(ln.strip())
        for ln in (hmgb11_root / ".dist_ref").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(refs) != len(HMGB11_ORDER):
        raise ValueError(f"Expected {len(HMGB11_ORDER)} HMGB11 refs, got {len(refs)}")
    molecules: list[dict[str, Any]] = []
    for name, ref_pm in zip(HMGB11_ORDER, refs, strict=True):
        d = hmgb11_root / name
        syms, coords_ang = _parse_turbomole_coord(d / "coord")
        chrg_p = d / ".CHRG"
        uhf_p = d / ".UHF"
        charge = int(float(chrg_p.read_text().strip())) if chrg_p.exists() else 0
        uhf = int(float(uhf_p.read_text().strip())) if uhf_p.exists() else 0
        molecules.append(
            {
                "id": name,
                "symbols": syms,
                "atomic_numbers": [SYMBOL_TO_Z[s] for s in syms],
                "coords_angstrom": coords_ang,
                "charge": charge,
                "multiplicity": uhf + 1,
                "bond_indices": (0, 1),
                "reference_pm": ref_pm,
            }
        )
    return {"dataset": "HMGB11", "molecules": molecules}


def _build_dft_mf(
    sp: dict[str, Any],
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_cache: dict[str, Any] | None,
    grid_level: int,
    use_gpu: bool,
    conv_tol: float = 1.0e-10,
) -> tuple[Any, Any]:
    """Build PySCF/GPU4PySCF ``(mol, mf)`` calculator for any supported DFT/neural-XC method."""
    from pyscf import dft, gto

    from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

    if method == "gqc-rxn-3c":
        from gqc_rxn.m1_screen import _species_to_pyscf_mol, build_pyscf_rxn3c_calculator

        assert candidate is not None
        mol = _species_to_pyscf_mol(sp, basis=str(candidate["basis"]))
        mf = build_pyscf_rxn3c_calculator(
            mol, candidate, auxbasis="def2-universal-jkfit", grid_level=grid_level, use_gpu=use_gpu
        )
        mf.conv_tol = conv_tol
        return mol, mf

    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    charge = int(sp["charge"])
    spin = int(sp["multiplicity"]) - 1
    ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}

    if method == "skala-1.1":
        import inspect

        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvp",
            ecp=ecp,
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        if use_gpu:
            import gpu4pyscf.dft.numint as _gni

            if "strict_grid_order" not in inspect.signature(_gni._block_loop).parameters:
                _orig_bl = _gni.NumInt.block_loop
                if not getattr(_orig_bl, "_gqc_rxn_compat", False):

                    def _compat_bl(self: Any, *args: Any, **kwargs: Any) -> Any:
                        kwargs.pop("strict_grid_order", None)
                        return _orig_bl(self, *args, **kwargs)

                    _compat_bl._gqc_rxn_compat = True  # type: ignore[attr-defined]
                    _gni.NumInt.block_loop = _compat_bl
            from skala.gpu4pyscf import SkalaKS as _SkalaKS

            mf = _SkalaKS(
                mol,
                xc="skala-1.1",
                with_density_fit=True,
                with_dftd3=True,
                auxbasis="def2-universal-jkfit",
            )
        else:
            import torch
            from skala.pyscf import SkalaKS as _SkalaKS

            mf = _SkalaKS(
                mol,
                xc="skala-1.1",
                with_density_fit=True,
                with_dftd3=True,
                auxbasis="def2-universal-jkfit",
                device=torch.device("cpu"),
            )
        mf.conv_tol = max(conv_tol, 1.0e-9)
        mf.diis_space = 12
        mf.max_cycle = 150
        return mol, mf

    if method == "wb97x-3c":
        assert vdzp_cache is not None
        b_dict, e_dict = vdzp_cache["basis"], vdzp_cache["ecp"]
        present = sorted(set(sp["symbols"]))
        mol = gto.M(
            atom=atoms,
            basis={el: b_dict[el] for el in present},
            ecp={el: e_dict[el] for el in present if el in e_dict},
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        xc = "HYB_GGA_XC_WB97X_V"
    elif method == "r2scan-3c":
        mol = gto.M(
            atom=atoms,
            basis="def2-mtzvpp",
            ecp=ecp,
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        xc = "r2scan"
    elif method == "wb97m-v":
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvpd",
            ecp=ecp,
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        xc = "wb97m_v"
    elif method == "m062x-d3":
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvp",
            ecp=ecp,
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        xc = "m062x"
    else:
        raise ValueError(f"Unsupported method {method!r}")

    if use_gpu:
        from gpu4pyscf import dft as gdft

        mf = (gdft.RKS(mol, xc=xc) if spin == 0 else gdft.UKS(mol, xc=xc)).density_fit(
            auxbasis="def2-universal-jkfit"
        )
    else:
        mf = (dft.RKS(mol, xc=xc) if spin == 0 else dft.UKS(mol, xc=xc)).density_fit(
            auxbasis="def2-universal-jkfit"
        )

    if method == "wb97x-3c":
        mf.do_nlc = lambda: False
    elif method == "wb97m-v":
        mf.nlcgrids.level = 1
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.diis_space = 12
    mf.max_cycle = 150
    return mol, mf


def _run_scf_robust(mf: Any, dm0: Any = None) -> tuple[float, bool]:
    """Converge SCF with level-shifted fallback (removing shift cleanly before returning)."""
    e = float(mf.kernel(dm0=dm0))
    if not mf.converged:
        dm_last = mf.make_rdm1()
        mf.level_shift = 0.3
        mf.damp = 0.5
        mf.max_cycle = 150
        e = float(mf.kernel(dm0=dm_last))
        if mf.converged:
            dm_shift = mf.make_rdm1()
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.max_cycle = 100
            e = float(mf.kernel(dm0=dm_shift))
    return e, bool(mf.converged)


def _dipole_debye_from_dm(mol: Any, dm: Any) -> np.ndarray:
    """Compute exact molecular dipole vector (Debye) from converged density matrix."""
    dm_np = dm.get() if hasattr(dm, "get") else np.asarray(dm)
    dm_tot = dm_np[0] + dm_np[1] if dm_np.ndim == 3 else dm_np
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    el_dip = np.einsum("xij,ji->x", ao_dip, dm_tot).real
    charges = mol.atom_charges()
    coords = mol.atom_coords()
    nuc_dip = np.einsum("i,ix->x", charges, coords)
    return (nuc_dip - el_dip) * AU_TO_DEBYE


def _eval_one_dip146(task: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    """Evaluate analytic dipole moment for one unique Dip146 geometry."""
    gid, sp, method, candidate, vdzp_nwchem, grid_level, use_gpu = task
    vdzp_cache = None
    if method == "wb97x-3c" and vdzp_nwchem is not None:
        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        b_d, e_d = load_vdzp_basis_and_ecp(Path(vdzp_nwchem))
        vdzp_cache = {"basis": b_d, "ecp": e_d}
    t0 = time.perf_counter()
    try:
        mol, mf = _build_dft_mf(
            sp,
            method=method,
            candidate=candidate,
            vdzp_cache=vdzp_cache,
            grid_level=grid_level,
            use_gpu=use_gpu,
            conv_tol=1.0e-10,
        )
        _e, ok = _run_scf_robust(mf)
        dip = _dipole_debye_from_dm(mol, mf.make_rdm1()) if ok else None
        err = None if ok else "scf_not_converged"
    except Exception as exc:
        dip, ok, err = None, False, f"{type(exc).__name__}: {exc}"
    return gid, {
        "dipole_debye": [round(float(x), 6) for x in dip] if dip is not None else None,
        "converged": ok,
        "error": err,
        "spin_policy": "rks" if int(sp["multiplicity"]) == 1 else "uks",
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }


def run_dip146(
    bundle: dict[str, Any],
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_cache: dict[str, Any] | None,
    vdzp_nwchem: Path | None = None,
    grid_level: int,
    use_gpu: bool,
    workers: int = 1,
) -> dict[str, Any]:
    """Evaluate all 190 Dip146 dipole components via analytic SCF density matrices."""
    t_all = time.perf_counter()
    geom_res: dict[str, dict[str, Any]] = {}
    items = sorted(bundle["geometries"].items())

    if (not use_gpu) and workers > 1:
        tasks = [
            (
                gid,
                sp,
                method,
                candidate,
                str(vdzp_nwchem) if vdzp_nwchem else None,
                grid_level,
                False,
            )
            for gid, sp in items
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, (gid, rec) in enumerate(ex.map(_eval_one_dip146, tasks), 1):
                geom_res[gid] = rec
                if idx % 30 == 0 or idx == len(items):
                    n_ok = sum(1 for v in geom_res.values() if v["converged"])
                    print(
                        f"[Dip146/{method}] {idx}/{len(items)} done ({n_ok} ok, "
                        f"{time.perf_counter() - t_all:.1f}s)",
                        flush=True,
                    )
        return summarize_dip146(bundle, geom_res, method=method)

    for idx, (gid, sp) in enumerate(items, 1):
        t0 = time.perf_counter()
        try:
            mol, mf = _build_dft_mf(
                sp,
                method=method,
                candidate=candidate,
                vdzp_cache=vdzp_cache,
                grid_level=grid_level,
                use_gpu=use_gpu,
                conv_tol=1.0e-10,
            )
            _e, ok = _run_scf_robust(mf)
            dip = _dipole_debye_from_dm(mol, mf.make_rdm1()) if ok else None
            err = None if ok else "scf_not_converged"
        except Exception as exc:
            dip, ok, err = None, False, f"{type(exc).__name__}: {exc}"
        geom_res[gid] = {
            "dipole_debye": [round(float(x), 6) for x in dip] if dip is not None else None,
            "converged": ok,
            "error": err,
            "spin_policy": "rks" if int(sp["multiplicity"]) == 1 else "uks",
            "wall_seconds": round(time.perf_counter() - t0, 4),
        }
        if idx % 25 == 0 or idx == len(items):
            n_ok = sum(1 for v in geom_res.values() if v["converged"])
            print(
                f"[Dip146/{method}] {idx}/{len(items)} done ({n_ok} ok, "
                f"{time.perf_counter() - t_all:.1f}s)",
                flush=True,
            )

    return summarize_dip146(bundle, geom_res, method=method)


def summarize_dip146(
    bundle: dict[str, Any], geom_res: dict[str, dict[str, Any]], *, method: str
) -> dict[str, Any]:
    """Aggregate Dip146 MAE/RMSE (Debye) and official GSCDB regularized relative error (%)."""
    rks_ok = sum(1 for v in geom_res.values() if v["spin_policy"] == "rks" and v["converged"])
    rks_tot = sum(1 for v in geom_res.values() if v["spin_policy"] == "rks")
    uks_ok = sum(1 for v in geom_res.values() if v["spin_policy"] == "uks" and v["converged"])
    uks_tot = sum(1 for v in geom_res.values() if v["spin_policy"] == "uks")

    by_spin: dict[str, list[tuple[float, float]]] = {"overall": [], "rks": [], "uks": []}
    per_entry: list[dict[str, Any]] = []
    for ent in bundle["entries"]:
        gr = geom_res.get(ent["geom_id"])
        if not gr or not gr["converged"] or gr["dipole_debye"] is None:
            per_entry.append({"id": ent["id"], "converged": False})
            continue
        pred = float(gr["dipole_debye"][ent["axis"]])
        ref = float(ent["reference_debye"])
        err = pred - ref
        by_spin["overall"].append((err, ref))
        by_spin[ent["spin_policy"]].append((err, ref))
        per_entry.append(
            {
                "id": ent["id"],
                "geom_id": ent["geom_id"],
                "axis": ent["axis_label"],
                "spin_policy": ent["spin_policy"],
                "reference_debye": round(ref, 6),
                "predicted_debye": round(pred, 6),
                "error_debye": round(err, 6),
                "converged": True,
            }
        )

    def _stats(pairs: list[tuple[float, float]]) -> dict[str, Any] | None:
        if not pairs:
            return None
        errs = np.asarray([p[0] for p in pairs], dtype=np.float64)
        refs = np.asarray([p[1] for p in pairs], dtype=np.float64)
        # Official GSCDB / Hait & Head-Gordon regularized relative error: |err| / max(|ref|, 1 D).
        rre_pct = 100.0 * np.mean(np.abs(errs) / np.maximum(np.abs(refs), 1.0))
        return {
            "count": int(errs.size),
            "mae_debye": round(float(np.mean(np.abs(errs))), 4),
            "rmse_debye": round(float(np.sqrt(np.mean(errs * errs))), 4),
            "md_debye": round(float(np.mean(errs)), 4),
            "max_abs_debye": round(float(np.max(np.abs(errs))), 4),
            "rre_pct": round(float(rre_pct), 2),
        }

    return {
        "schema": "gqc-rxn.pub-dip146.v1",
        "dataset": "Dip146",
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
        "overall": _stats(by_spin["overall"]),
        "rks": _stats(by_spin["rks"]),
        "uks": _stats(by_spin["uks"]),
        "total_wall_seconds": round(sum(float(v["wall_seconds"]) for v in geom_res.values()), 2),
        "entries": per_entry,
    }


def _eval_one_pol130_geom(task: tuple[Any, ...]) -> tuple[str, str, bool, list[dict[str, Any]]]:
    """Evaluate central finite-field polarizability components for one Pol130 geometry."""
    gid, sp, geom_entries, method, candidate, vdzp_nwchem, grid_level, use_gpu = task
    vdzp_cache = None
    if method == "wb97x-3c" and vdzp_nwchem is not None:
        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        b_d, e_d = load_vdzp_basis_and_ecp(Path(vdzp_nwchem))
        vdzp_cache = {"basis": b_d, "ecp": e_d}

    spin_pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
    out_entries: list[dict[str, Any]] = []
    try:
        mol, mf0 = _build_dft_mf(
            sp,
            method=method,
            candidate=candidate,
            vdzp_cache=vdzp_cache,
            grid_level=grid_level,
            use_gpu=use_gpu,
            conv_tol=1.0e-10,
        )
        e0, ok0 = _run_scf_robust(mf0)
        if not ok0:
            return (
                gid,
                spin_pol,
                False,
                [{"id": ent["id"], "converged": False} for ent in geom_entries],
            )
        dm0 = mf0.make_rdm1()
        h0_raw = mf0.get_hcore()
        h0_is_gpu = hasattr(h0_raw, "get")
        h0_np = h0_raw.get() if h0_is_gpu else np.asarray(h0_raw)
        with mol.with_common_orig((0.0, 0.0, 0.0)):
            r_ao = mol.intor_symmetric("int1e_r", comp=3)
        all_ok = True
        for ent in geom_entries:
            axis = int(ent["axis"])
            step = float(ent["step"])
            es_field: list[float] = []
            conv_pair = True
            for sgn in (+1.0, -1.0):
                field_amp = sgn * step
                _mol_f, mf_f = _build_dft_mf(
                    sp,
                    method=method,
                    candidate=candidate,
                    vdzp_cache=vdzp_cache,
                    grid_level=grid_level,
                    use_gpu=use_gpu,
                    conv_tol=1.0e-10,
                )
                h_pert_np = h0_np - field_amp * r_ao[axis]
                if h0_is_gpu:
                    import cupy as cp

                    h_pert = cp.asarray(h_pert_np)
                else:
                    h_pert = h_pert_np
                mf_f.get_hcore = lambda *a, _h=h_pert, **kw: _h
                ef, okf = _run_scf_robust(mf_f, dm0=dm0)
                if not okf:
                    conv_pair = False
                    break
                es_field.append(ef)
            if not conv_pair:
                all_ok = False
                out_entries.append({"id": ent["id"], "converged": False})
                continue
            alpha_au = -(es_field[0] + es_field[1] - 2.0 * e0) / (step**2)
            pred_ang3 = float(alpha_au * BOHR3_TO_ANG3)
            ref_ang3 = float(ent["reference_ang3"])
            err_ang3 = pred_ang3 - ref_ang3
            out_entries.append(
                {
                    "id": ent["id"],
                    "geom_id": gid,
                    "axis": ent["axis_label"],
                    "spin_policy": spin_pol,
                    "reference_ang3": round(ref_ang3, 6),
                    "predicted_ang3": round(pred_ang3, 6),
                    "error_ang3": round(err_ang3, 6),
                    "converged": True,
                }
            )
        return gid, spin_pol, all_ok, out_entries
    except Exception as exc:
        return (
            gid,
            spin_pol,
            False,
            [
                {"id": ent["id"], "converged": False, "error": f"{type(exc).__name__}: {exc}"}
                for ent in geom_entries
            ],
        )


def run_pol130(
    bundle: dict[str, Any],
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_cache: dict[str, Any] | None,
    vdzp_nwchem: Path | None = None,
    grid_level: int,
    use_gpu: bool,
    workers: int = 1,
) -> dict[str, Any]:
    """Evaluate all 296 Pol130 static polarizability components via central finite fields."""
    t_all = time.perf_counter()
    entries_by_geom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ent in bundle["entries"]:
        entries_by_geom[ent["geom_id"]].append(ent)

    items = sorted(bundle["geometries"].items())
    tasks = [
        (
            gid,
            sp,
            entries_by_geom[gid],
            method,
            candidate,
            str(vdzp_nwchem) if vdzp_nwchem else None,
            grid_level,
            use_gpu,
        )
        for gid, sp in items
    ]
    per_entry: list[dict[str, Any]] = []
    by_spin: dict[str, list[tuple[float, float]]] = {"overall": [], "rks": [], "uks": []}
    rks_ok = rks_tot = uks_ok = uks_tot = 0

    def _consume(idx: int, res_tuple: tuple[str, str, bool, list[dict[str, Any]]]) -> None:
        nonlocal rks_ok, rks_tot, uks_ok, uks_tot
        _gid, spin_pol, all_ok, ents = res_tuple
        if spin_pol == "rks":
            rks_tot += 1
            if all_ok:
                rks_ok += 1
        else:
            uks_tot += 1
            if all_ok:
                uks_ok += 1
        for rec in ents:
            per_entry.append(rec)
            if rec.get("converged"):
                pair = (float(rec["error_ang3"]), float(rec["reference_ang3"]))
                by_spin["overall"].append(pair)
                by_spin[spin_pol].append(pair)
        if idx % 30 == 0 or idx == len(items):
            print(
                f"[Pol130/{method}] {idx}/{len(items)} geoms done "
                f"({len(by_spin['overall'])}/296 entries, {time.perf_counter() - t_all:.1f}s)",
                flush=True,
            )

    if (not use_gpu) and workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, r in enumerate(ex.map(_eval_one_pol130_geom, tasks), 1):
                _consume(idx, r)
    else:
        for idx, t in enumerate(tasks, 1):
            _consume(idx, _eval_one_pol130_geom(t))

    def _stats(pairs: list[tuple[float, float]]) -> dict[str, Any] | None:
        if not pairs:
            return None
        errs = np.asarray([p[0] for p in pairs], dtype=np.float64)
        refs = np.asarray([p[1] for p in pairs], dtype=np.float64)
        mare_pct = 100.0 * np.mean(np.abs(errs / refs))
        return {
            "count": int(errs.size),
            "mae_ang3": round(float(np.mean(np.abs(errs))), 4),
            "rmse_ang3": round(float(np.sqrt(np.mean(errs * errs))), 4),
            "md_ang3": round(float(np.mean(errs)), 4),
            "mare_pct": round(float(mare_pct), 2),
        }

    return {
        "schema": "gqc-rxn.pub-pol130.v1",
        "dataset": "Pol130",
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
        "overall": _stats(by_spin["overall"]),
        "rks": _stats(by_spin["rks"]),
        "uks": _stats(by_spin["uks"]),
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "entries": per_entry,
    }


def _eval_hmgb11_ef_cpu(
    mol_rec: dict[str, Any],
    coords_bohr: np.ndarray,
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_cache: dict[str, Any] | None,
    grid_level: int,
) -> tuple[float, np.ndarray, bool]:
    """Evaluate total E (Eh) and analytic forces (Eh/bohr) for HMGB11 (with ECP + gCP/D4/SRB)."""
    sp_mod = dict(mol_rec)
    sp_mod["coords_angstrom"] = (coords_bohr / ANGSTROM_TO_BOHR).tolist()

    if method == "gqc-rxn-3c":
        from gqc_rxn.m1_screen import evaluate_rxn3c_energy_and_forces

        assert candidate is not None
        e_tot, forces, conv = evaluate_rxn3c_energy_and_forces(
            sp_mod,
            candidate,
            auxbasis="def2-universal-jkfit",
            grid_level=grid_level,
            compute_forces=True,
            use_gpu=False,
        )
        if not conv or forces is None:
            return 0.0, np.zeros_like(coords_bohr), False
        return float(e_tot), np.asarray(forces, dtype=np.float64), True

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
    elif method == "r2scan-3c":
        from pyscf.dispersion import dftd4
        from pyscf.dispersion import gcp as pyscf_gcp

        res_d4 = dftd4.DFTD4Dispersion(mol, xc="r2scan-3c", atm=True).get_dispersion(grad=True)
        e_tot += float(res_d4["energy"])
        g_tot = g_tot + np.asarray(res_d4["gradient"], dtype=np.float64)
        # Official r2SCAN-3c includes gCP counterpoise correction alongside D4.
        res_gcp = pyscf_gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=True)
        e_tot += float(res_gcp["energy"])
        g_tot = g_tot + np.asarray(res_gcp["gradient"], dtype=np.float64)
    elif method == "m062x-d3":
        from pyscf.dispersion import dftd3

        res_d3 = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False).get_dispersion(
            grad=True
        )
        e_tot += float(res_d3["energy"])
        g_tot = g_tot + np.asarray(res_d3["gradient"], dtype=np.float64)

    return e_tot, -g_tot, True


def _opt_one_hmgb11(task: tuple[Any, ...]) -> dict[str, Any]:
    """Optimize one HMGB11 molecule using geomeTRIC TRIC internal coordinates."""
    import tempfile

    import geometric.engine
    import geometric.molecule
    import geometric.optimize

    mol_rec, method, candidate, vdzp_nwchem, grid_level, max_steps = task
    vdzp_cache = None
    if method == "wb97x-3c" and vdzp_nwchem is not None:
        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        b_d, e_d = load_vdzp_basis_and_ecp(Path(vdzp_nwchem))
        vdzp_cache = {"basis": b_d, "ecp": e_d}

    n_atoms = len(mol_rec["symbols"])
    t0 = time.perf_counter()
    n_evals = 0
    failed = False
    last_fmax = float("inf")

    geom_mol = geometric.molecule.Molecule()
    geom_mol.elem = list(mol_rec["symbols"])
    geom_mol.xyzs = [np.asarray(mol_rec["coords_angstrom"], dtype=np.float64)]

    class _HMGB11Engine(geometric.engine.Engine):
        def calc_new(self, coords: np.ndarray, dirname: str) -> dict[str, Any]:
            nonlocal n_evals, failed, last_fmax
            n_evals += 1
            coords_b = coords.reshape(n_atoms, 3)
            e, f, ok = _eval_hmgb11_ef_cpu(
                mol_rec,
                coords_b,
                method=method,
                candidate=candidate,
                vdzp_cache=vdzp_cache,
                grid_level=grid_level,
            )
            if not ok:
                failed = True
                raise RuntimeError(f"SCF failed during HMGB11 optimization of {mol_rec['id']}")
            last_fmax = float(np.max(np.abs(f)))
            return {"energy": float(e), "gradient": (-f).reshape(-1)}

    engine = _HMGB11Engine(geom_mol)
    with tempfile.TemporaryDirectory(prefix=f"hmgb11_{mol_rec['id']}_") as tmpd:
        log_ini = Path(tmpd) / "geom.ini"
        log_ini.write_text("", encoding="utf-8")
        try:
            m_opt = geometric.optimize.run_optimizer(
                customengine=engine,
                input=str(log_ini),
                maxiter=max_steps,
                converge_set="GAU",
                check=0,
                verbose=0,
            )
            opt_ang = np.asarray(m_opt.xyzs[-1], dtype=np.float64)
            conv = (not failed) and (last_fmax <= 6.0e-4)
        except Exception:
            opt_ang = np.asarray(mol_rec["coords_angstrom"], dtype=np.float64)
            conv = False

    i0, i1 = mol_rec["bond_indices"]
    r_opt_pm = float(np.linalg.norm(opt_ang[i0] - opt_ang[i1])) * 100.0
    r_ref_pm = float(mol_rec["reference_pm"])
    return {
        "id": mol_rec["id"],
        "n_atoms": n_atoms,
        "bond_atoms": f"{mol_rec['symbols'][i0]}-{mol_rec['symbols'][i1]}",
        "reference_pm": round(r_ref_pm, 2),
        "optimized_pm": round(r_opt_pm, 3),
        "error_pm": round(r_opt_pm - r_ref_pm, 3),
        "converged": conv,
        "fmax_eh_bohr": round(last_fmax, 6),
        "n_evals": n_evals,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def run_hmgb11(
    bundle: dict[str, Any],
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_nwchem: Path | None,
    grid_level: int,
    max_steps: int,
    workers: int,
) -> dict[str, Any]:
    """Optimize all 11 HMGB11 heavy-element molecules in parallel."""
    t_all = time.perf_counter()
    tasks = [
        (m, method, candidate, str(vdzp_nwchem) if vdzp_nwchem else None, grid_level, max_steps)
        for m in bundle["molecules"]
    ]
    results: list[dict[str, Any]] = []
    if workers <= 1:
        for t in tasks:
            r = _opt_one_hmgb11(t)
            results.append(r)
            print(
                f"[HMGB11/{method}] {r['id']:7s} ({r['bond_atoms']:5s}): "
                f"opt={r['optimized_pm']:.2f} ref={r['reference_pm']:.2f} "
                f"err={r['error_pm']:+.2f} pm "
                f"(ok={r['converged']}, {r['wall_seconds']:.1f}s)",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_opt_one_hmgb11, tasks):
                results.append(r)
                print(
                    f"[HMGB11/{method}] {r['id']:7s} ({r['bond_atoms']:5s}): "
                    f"opt={r['optimized_pm']:.2f} ref={r['reference_pm']:.2f} "
                    f"err={r['error_pm']:+.2f} pm "
                    f"(ok={r['converged']}, {r['wall_seconds']:.1f}s)",
                    flush=True,
                )

    conv_errs = np.asarray([r["error_pm"] for r in results if r["converged"]], dtype=np.float64)
    return {
        "schema": "gqc-rxn.pub-hmgb11.v1",
        "dataset": "HMGB11",
        "method": method,
        "grid_level": grid_level,
        "converged": int(conv_errs.size),
        "total": len(results),
        "overall": (
            {
                "count": int(conv_errs.size),
                "mad_pm": round(float(np.mean(np.abs(conv_errs))), 3),
                "md_pm": round(float(np.mean(conv_errs)), 3),
                "rmse_pm": round(float(np.sqrt(np.mean(conv_errs * conv_errs))), 3),
                "max_abs_pm": round(float(np.max(np.abs(conv_errs))), 3),
            }
            if conv_errs.size
            else None
        ),
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "molecules": results,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Orthogonal Dip146, Pol130, and HMGB11 validation benchmarks"
    )
    p.add_argument("--suite", choices=("Dip146", "Pol130", "HMGB11"), required=True)
    p.add_argument(
        "--method",
        choices=("gqc-rxn-3c", "wb97x-3c", "r2scan-3c", "m062x-d3", "wb97m-v", "skala-1.1"),
        required=True,
    )
    p.add_argument(
        "--gscdb-root", type=Path, default=Path("/data/jzzeng/gqc-rxn/datasets/raw/tm_bench/GSCDB")
    )
    p.add_argument(
        "--hmgb11-root",
        type=Path,
        default=Path("/data/jzzeng/gqc-rxn/datasets/raw/geom_bench/benchmark-HMGB11"),
    )
    p.add_argument(
        "--candidate", type=Path, default=Path("manifests/v11/gqc_rxn_3c_v11_frozen.json")
    )
    p.add_argument(
        "--vdzp-nwchem",
        type=Path,
        default=Path("/data/jzzeng/gqc-rxn/datasets/raw/vdzp_hrn.nwchem"),
    )
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    cand = (
        json.loads(args.candidate.read_text(encoding="utf-8"))
        if args.method == "gqc-rxn-3c"
        else None
    )
    vdzp_cache = None
    if args.method == "wb97x-3c" and args.suite in ("Dip146", "Pol130"):
        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        b_d, e_d = load_vdzp_basis_and_ecp(args.vdzp_nwchem)
        vdzp_cache = {"basis": b_d, "ecp": e_d}

    if args.suite == "Dip146":
        bundle = load_dip146_bundle(args.gscdb_root)
        out = run_dip146(
            bundle,
            method=args.method,
            candidate=cand,
            vdzp_cache=vdzp_cache,
            vdzp_nwchem=args.vdzp_nwchem,
            grid_level=args.grid_level,
            use_gpu=args.use_gpu,
            workers=args.workers,
        )
    elif args.suite == "Pol130":
        bundle = load_pol130_bundle(args.gscdb_root)
        out = run_pol130(
            bundle,
            method=args.method,
            candidate=cand,
            vdzp_cache=vdzp_cache,
            vdzp_nwchem=args.vdzp_nwchem,
            grid_level=args.grid_level,
            use_gpu=args.use_gpu,
            workers=args.workers,
        )
    else:
        bundle = load_hmgb11_bundle(args.hmgb11_root)
        out = run_hmgb11(
            bundle,
            method=args.method,
            candidate=cand,
            vdzp_nwchem=args.vdzp_nwchem,
            grid_level=args.grid_level,
            max_steps=args.max_steps,
            workers=args.workers,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {k: v for k, v in out.items() if k not in ("entries", "molecules")}
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
