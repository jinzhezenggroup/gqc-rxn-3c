"""Publication-grade expanded GMTKN55 WTMAD-2 benchmark suite (P0-1).

Evaluates the frozen winning ``GQC-Rxn-3c`` method (zero retuning) and matched
reference baselines across all Phase-1 11-element-compatible subsets of the full
GMTKN55 database (40 complete subsets spanning all 5 GMTKN55 categories plus
Phase-1 subsets of the remaining sets), computing exact official WTMAD-2 metrics
using the canonical Goerigk-Grimme weights (``AVG = 57.8167``).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL, PHASE1_ELEMENTS
from gqc_rxn.datasets import parse_gmtkn55_res, parse_xyz_file

WTMAD2_AVG_KCAL_MOL: float = 57.8167

# Canonical 5-category GMTKN55 partition matching `.calc_WTMAD-2`.
GMTKN55_CATEGORIES: dict[str, tuple[str, ...]] = {
    "basic_small": (
        "W4-11",
        "G21EA",
        "G21IP",
        "DIPCS10",
        "PA26",
        "SIE4x4",
        "ALKBDE10",
        "YBDE18",
        "AL2X6",
        "HEAVYSB11",
        "NBPRC",
        "ALK8",
        "RC21",
        "G2RC",
        "BH76RC",
        "FH51",
        "TAUT15",
        "DC13",
    ),
    "large_isom": (
        "MB16-43",
        "DARC",
        "RSE43",
        "BSR36",
        "CDIE20",
        "ISO34",
        "ISOL24",
        "C60ISO",
        "PArel",
    ),
    "barriers": (
        "BH76",
        "BHPERI",
        "BHDIV10",
        "INV24",
        "BHROT27",
        "PX13",
        "WCPT18",
    ),
    "nci_inter": (
        "RG18",
        "ADIM6",
        "S22",
        "S66",
        "HEAVY28",
        "WATER27",
        "CARBHB12",
        "PNICO23",
        "HAL59",
        "AHB21",
        "CHB6",
        "IL16",
    ),
    "nci_intra": (
        "IDISP",
        "ICONF",
        "ACONF",
        "Amino20x4",
        "PCONF21",
        "MCONF",
        "SCONF",
        "UPU23",
        "BUT14DIOL",
    ),
}

SUBSET_TO_CATEGORY: dict[str, str] = {
    subset: cat for cat, subsets in GMTKN55_CATEGORIES.items() for subset in subsets
}


def _read_int_file(path: Path, default: int = 0) -> int:
    if not path.exists():
        return default
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    return int(raw.split()[0]) if raw else default


def load_gmtkn55_phase1_bundle(
    gmtkn55_root: Path,
    *,
    full_subsets_only: bool = True,
    subsets_filter: list[str] | None = None,
    all_elements: bool = False,
) -> dict[str, Any]:
    """Load Phase-1 11-element (or full H-Rn when ``all_elements=True``) GMTKN55 subsets."""
    from gqc_rxn.datasets import SYMBOL_TO_Z

    allowed_elements = set(SYMBOL_TO_Z.keys()) if all_elements else set(PHASE1_ELEMENTS)
    wanted = set(subsets_filter) if subsets_filter else None
    species: dict[str, dict[str, Any]] = {}
    reactions: list[dict[str, Any]] = []
    subset_meta: dict[str, dict[str, Any]] = {}

    for cat, sub_list in GMTKN55_CATEGORIES.items():
        for subset in sub_list:
            if wanted is not None and subset not in wanted:
                continue
            folder_name = "BH76" if subset == "BH76RC" else subset
            sub_dir = gmtkn55_root / folder_name
            res_file = sub_dir / (".resRC" if subset == "BH76RC" else ".res")
            avg_file = sub_dir / (".averageRC" if subset == "BH76RC" else ".average")
            if not res_file.exists() or not avg_file.exists():
                continue

            avg_val = float(avg_file.read_text(encoding="utf-8").strip().split()[0])
            entries = parse_gmtkn55_res(res_file)
            parsed_rxns: list[dict[str, Any]] = []
            local_sp: dict[str, dict[str, Any]] = {}

            for label, stoich, ref_kcal in entries:
                sp_objs: list[tuple[str, float, dict[str, Any]]] = []
                all_p1 = True
                for mol_name, coeff in stoich:
                    sp_dir = sub_dir / mol_name
                    xyz_path = sp_dir / "struc.xyz"
                    if not xyz_path.exists():
                        all_p1 = False
                        break
                    sid = f"{folder_name}::{mol_name}"
                    if sid not in local_sp:
                        chg = _read_int_file(sp_dir / ".CHRG", default=0)
                        uhf = _read_int_file(sp_dir / ".UHF", default=0)
                        try:
                            geom = parse_xyz_file(
                                xyz_path,
                                species_id=sid,
                                dataset=folder_name,
                                charge_override=chg,
                                multiplicity_override=uhf + 1,
                            )
                        except ValueError:
                            all_p1 = False
                            break
                        if not all(sym in allowed_elements for sym in geom.symbols):
                            all_p1 = False
                            break
                        local_sp[sid] = {
                            "species_id": sid,
                            "dataset": folder_name,
                            "symbols": list(geom.symbols),
                            "atomic_numbers": list(geom.atomic_numbers),
                            "coords_angstrom": [list(c) for c in geom.coords_angstrom],
                            "charge": int(geom.charge),
                            "multiplicity": int(geom.multiplicity),
                        }
                    sp_objs.append((sid, float(coeff), local_sp[sid]))
                if not all_p1:
                    continue
                pol = "uks" if any(int(sp["multiplicity"]) != 1 for _, _, sp in sp_objs) else "rks"
                parsed_rxns.append(
                    {
                        "reaction_id": f"{subset}::{label}",
                        "subset": subset,
                        "category": cat,
                        "spin_policy": pol,
                        "stoichiometry": [[sid, coeff] for sid, coeff, _ in sp_objs],
                        "reference_kcal_mol": float(ref_kcal),
                    }
                )

            is_complete = len(parsed_rxns) == len(entries) and len(entries) > 0
            if full_subsets_only and not is_complete:
                continue
            if not parsed_rxns:
                continue

            subset_meta[subset] = {
                "category": cat,
                "n_reactions_phase1": len(parsed_rxns),
                "n_reactions_total": len(entries),
                "complete_phase1": is_complete,
                "official_avg_abs_kcal_mol": avg_val,
                "wtmad2_weight": round(WTMAD2_AVG_KCAL_MOL / avg_val, 6),
            }
            reactions.extend(parsed_rxns)
            for rxn in parsed_rxns:
                for sid, _c in rxn["stoichiometry"]:
                    if sid not in species:
                        species[sid] = local_sp[sid]

    return {
        "schema": "gqc-rxn.pub-gmtkn55-bundle.v1",
        "full_subsets_only": full_subsets_only,
        "n_subsets": len(subset_meta),
        "n_reactions": len(reactions),
        "n_species": len(species),
        "subset_meta": subset_meta,
        "species": species,
        "reactions": reactions,
    }


def compute_gmtkn55_wtmad2(
    bundle: dict[str, Any],
    energies_eh: dict[str, float],
    conv_counts: dict[str, list[int]] | None = None,
    *,
    method_name: str = "GQC-Rxn-3c",
    total_wall_seconds: float = 0.0,
) -> dict[str, Any]:
    """Compute per-subset MAE/RMSE/MD and official category + overall WTMAD-2."""
    by_subset: dict[str, list[float]] = defaultdict(list)
    by_subset_spin: dict[str, list[float]] = defaultdict(list)

    for rxn in bundle["reactions"]:
        if any(str(sid) not in energies_eh for sid, _c in rxn["stoichiometry"]):
            continue
        pred = (
            sum(float(c) * energies_eh[str(sid)] for sid, c in rxn["stoichiometry"])
            * HARTREE_TO_KCAL_MOL
        )
        err = pred - float(rxn["reference_kcal_mol"])
        sub = str(rxn["subset"])
        by_subset[sub].append(err)
        by_subset_spin[f"{sub}::{rxn['spin_policy']}"].append(err)

    subset_metrics: dict[str, dict[str, Any]] = {}
    cat_num: dict[str, float] = defaultdict(float)
    cat_den: dict[str, int] = defaultdict(int)
    comp_cat_num: dict[str, float] = defaultdict(float)
    comp_cat_den: dict[str, int] = defaultdict(int)

    for subset, meta in sorted(bundle["subset_meta"].items()):
        errs = by_subset.get(subset, [])
        if not errs:
            continue
        arr = np.asarray(errs, dtype=np.float64)
        mae = float(np.mean(np.abs(arr)))
        avg_val = float(meta["official_avg_abs_kcal_mol"])
        w = WTMAD2_AVG_KCAL_MOL / avg_val
        n_eval = int(len(arr))
        cat = str(meta["category"])
        cat_num[cat] += n_eval * w * mae
        cat_den[cat] += n_eval
        if bool(meta["complete_phase1"]):
            comp_cat_num[cat] += n_eval * w * mae
            comp_cat_den[cat] += n_eval
        subset_metrics[subset] = {
            "category": cat,
            "complete_phase1": bool(meta["complete_phase1"]),
            "n_eval": n_eval,
            "n_total": int(meta["n_reactions_phase1"]),
            "mae_kcal_mol": round(mae, 4),
            "rmse_kcal_mol": round(float(np.sqrt(np.mean(arr * arr))), 4),
            "md_kcal_mol": round(float(np.mean(arr)), 4),
            "wtmad2_contribution": round(w * mae, 4),
        }

    def _summarize_wtmad2(
        c_num: dict[str, float], c_den: dict[str, int]
    ) -> tuple[float | None, dict[str, float | None]]:
        by_cat: dict[str, float | None] = {}
        for cat in GMTKN55_CATEGORIES:
            by_cat[cat] = round(c_num[cat] / c_den[cat], 2) if c_den[cat] > 0 else None
        nci_n = c_num["nci_inter"] + c_num["nci_intra"]
        nci_d = c_den["nci_inter"] + c_den["nci_intra"]
        by_cat["nci_all"] = round(nci_n / nci_d, 2) if nci_d > 0 else None
        tn = sum(c_num.values())
        td = sum(c_den.values())
        return (round(tn / td, 2) if td > 0 else None), by_cat

    wtmad2_overall, wtmad2_by_cat = _summarize_wtmad2(cat_num, cat_den)
    wtmad2_complete_overall, wtmad2_complete_by_cat = _summarize_wtmad2(comp_cat_num, comp_cat_den)
    tot_den = sum(cat_den.values())

    if conv_counts is None:
        conv_counts = {"rks": [0, 0], "uks": [0, 0]}
        for sid, sp in bundle["species"].items():
            pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
            conv_counts[pol][1] += 1
            if sid in energies_eh:
                conv_counts[pol][0] += 1

    return {
        "schema": "gqc-rxn.pub-gmtkn55-eval.v1",
        "method": method_name,
        "full_subsets_only": bool(bundle["full_subsets_only"]),
        "n_subsets_evaluated": len(subset_metrics),
        "n_complete_subsets_evaluated": sum(
            1 for m in subset_metrics.values() if m["complete_phase1"]
        ),
        "n_reactions_evaluated": tot_den,
        "n_species_total": len(bundle["species"]),
        "scf_convergence": {
            pol: {
                "converged": c[0],
                "total": c[1],
                "rate": round(c[0] / c[1], 6) if c[1] else 1.0,
            }
            for pol, c in conv_counts.items()
        },
        "wtmad2_overall": wtmad2_overall,
        "wtmad2_by_category": wtmad2_by_cat,
        "wtmad2_complete_subsets_overall": wtmad2_complete_overall,
        "wtmad2_complete_subsets_by_category": wtmad2_complete_by_cat,
        "by_subset": subset_metrics,
        "total_species_wall_seconds": round(total_wall_seconds, 2),
    }


def _evaluate_species_energy(
    sp: dict[str, Any],
    *,
    method: str,
    candidate: dict[str, Any] | None,
    grid_level: int,
    use_gpu: bool,
    vdzp_cache: dict[str, Any] | None = None,
) -> tuple[float | None, bool]:
    """Evaluate single-point energy for one species under the chosen method."""
    if method == "gqc-rxn-3c":
        from gqc_rxn.m1_screen import evaluate_rxn3c_energy_and_forces

        assert candidate is not None
        e_tot, _, conv = evaluate_rxn3c_energy_and_forces(
            sp,
            candidate,
            auxbasis="def2-universal-jkfit",
            grid_level=grid_level,
            compute_forces=False,
            use_gpu=use_gpu,
        )
        return (float(e_tot) if conv else None), bool(conv)

    from pyscf import dft, gto

    mult = int(sp["multiplicity"])
    charge = int(sp["charge"])
    spin_pol = "rks" if mult == 1 else "uks"
    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]

    if method == "wb97x-3c":
        from pyscf.dispersion import dftd4

        assert vdzp_cache is not None
        basis_dict, ecp_dict = vdzp_cache["basis"], vdzp_cache["ecp"]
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
            from gpu4pyscf.dft import rks as gpu_rks
            from gpu4pyscf.dft import uks as gpu_uks

            mf = (gpu_rks.RKS if spin_pol == "rks" else gpu_uks.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
        else:
            mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
        mf.xc = "HYB_GGA_XC_WB97X_V"
        mf.do_nlc = lambda: False
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-9
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged and not (use_gpu and len(atoms) >= 70):
            mf_cpu = (mf.to_cpu() if use_gpu else mf).newton()
            e_elec = float(mf_cpu.kernel())
            ok = bool(mf_cpu.converged) and bool(np.isfinite(e_elec))
        else:
            ok = bool(mf.converged) and bool(np.isfinite(e_elec))
        d4 = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True)
        e_d4 = float(d4.get_dispersion()["energy"])
        return (e_elec + e_d4 if ok else None), ok

    if method == "wb97m-v":
        from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

        ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvpd",
            ecp=ecp,
            charge=charge,
            spin=mult - 1,
            unit="Angstrom",
            verbose=0,
        )
        if use_gpu:
            from gpu4pyscf.dft import rks as gpu_rks
            from gpu4pyscf.dft import uks as gpu_uks

            mf = (gpu_rks.RKS if spin_pol == "rks" else gpu_uks.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
        else:
            mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
        mf.xc = "wb97m_v"
        mf.grids.level = grid_level
        mf.nlcgrids.level = 1
        mf.conv_tol = 1.0e-9
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged and not (use_gpu and len(atoms) >= 70):
            mf_cpu = (mf.to_cpu() if use_gpu else mf).newton()
            e_elec = float(mf_cpu.kernel())
            ok = bool(mf_cpu.converged) and bool(np.isfinite(e_elec))
        else:
            ok = bool(mf.converged) and bool(np.isfinite(e_elec))
        return (e_elec if ok else None), ok

    if method == "r2scan-3c":
        from pyscf.dispersion import dftd4

        from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

        ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
        mol = gto.M(
            atom=atoms,
            basis="def2-mtzvpp",
            ecp=ecp,
            charge=charge,
            spin=mult - 1,
            unit="Angstrom",
            verbose=0,
        )
        if use_gpu:
            from gpu4pyscf.dft import rks as gpu_rks
            from gpu4pyscf.dft import uks as gpu_uks

            mf = (gpu_rks.RKS if spin_pol == "rks" else gpu_uks.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
        else:
            mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
        mf.xc = "r2scan"
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-9
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged and not (use_gpu and len(atoms) >= 70):
            mf_cpu = (mf.to_cpu() if use_gpu else mf).newton()
            e_elec = float(mf_cpu.kernel())
            ok = bool(mf_cpu.converged) and bool(np.isfinite(e_elec))
        else:
            ok = bool(mf.converged) and bool(np.isfinite(e_elec))
        from pyscf.dispersion import gcp as pyscf_gcp

        d4 = dftd4.DFTD4Dispersion(mol, xc="r2scan-3c", atm=True)
        e_d4 = float(d4.get_dispersion()["energy"])
        # Official r2SCAN-3c includes gCP counterpoise correction alongside D4.
        e_gcp = float(pyscf_gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=False)["energy"])
        return (e_elec + e_d4 + e_gcp if ok else None), ok

    if method == "m062x-d3":
        from pyscf.dispersion import dftd3

        from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

        ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvp",
            ecp=ecp,
            charge=charge,
            spin=mult - 1,
            unit="Angstrom",
            verbose=0,
        )
        if use_gpu:
            from gpu4pyscf.dft import rks as gpu_rks
            from gpu4pyscf.dft import uks as gpu_uks

            mf = (gpu_rks.RKS if spin_pol == "rks" else gpu_uks.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
        else:
            mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
        mf.xc = "m062x"
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-9
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged and not (use_gpu and len(atoms) >= 70):
            mf_cpu = (mf.to_cpu() if use_gpu else mf).newton()
            e_elec = float(mf_cpu.kernel())
            ok = bool(mf_cpu.converged) and bool(np.isfinite(e_elec))
        else:
            ok = bool(mf.converged) and bool(np.isfinite(e_elec))
        d3 = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False)
        e_d3 = float(d3.get_dispersion()["energy"])
        return (e_elec + e_d3 if ok else None), ok

    if method == "skala-1.1":
        import inspect
        import os

        from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvp",
            ecp=ecp,
            charge=charge,
            spin=mult - 1,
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
        mf.conv_tol = 1.0e-8
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged:
            dm0 = mf.make_rdm1()
            mf.level_shift = 0.2
            mf.max_cycle = 100
            mf.kernel(dm0=dm0)
            if mf.converged:
                dm_shift = mf.make_rdm1()
                mf.level_shift = 0.0
                mf.max_cycle = 120
                e_elec = float(mf.kernel(dm0=dm_shift))
        ok = bool(mf.converged) and bool(np.isfinite(e_elec))
        return (e_elec if ok else None), ok

    raise ValueError(f"Unsupported pub_gmtkn55 method: {method!r}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Expanded Phase-1 GMTKN55 WTMAD-2 evaluation")
    p.add_argument("--gmtkn55-root", type=Path, required=True)
    p.add_argument("--method", type=str, default="gqc-rxn-3c")
    p.add_argument("--candidate", type=Path, default=None)
    p.add_argument("--vdzp-nwchem", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include-partial", action="store_true")
    p.add_argument("--all-elements", action="store_true")
    p.add_argument("--subsets", type=str, nargs="*", default=[])
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--merge-shards", type=Path, nargs="*", default=[])
    p.add_argument("--skip-from-shards", type=Path, nargs="*", default=[])
    p.add_argument("--export-bundle", type=Path, default=None)
    p.add_argument("--from-baseline-checkpoints", type=Path, nargs="*", default=[])
    p.add_argument("--sp-out", type=Path, default=None)
    args = p.parse_args(argv)

    bundle = load_gmtkn55_phase1_bundle(
        args.gmtkn55_root,
        full_subsets_only=not args.include_partial,
        subsets_filter=args.subsets or None,
        all_elements=args.all_elements,
    )
    bundle["version"] = "gmtkn55-phase1-v1"

    if args.export_bundle is not None:
        args.export_bundle.parent.mkdir(parents=True, exist_ok=True)
        args.export_bundle.write_text(json.dumps(bundle) + "\n")
        print(
            f"[pub_gmtkn55] exported {bundle['n_subsets']} subsets, "
            f"{bundle['n_reactions']} rxns, {bundle['n_species']} species -> {args.export_bundle}",
            flush=True,
        )
        return 0

    if args.from_baseline_checkpoints:
        energies_ckpt: dict[str, float] = {}
        total_wall_ckpt = 0.0
        for cp in args.from_baseline_checkpoints:
            raw = json.loads(cp.read_text(encoding="utf-8"))
            for sid, rec in raw.get("species", {}).items():
                if rec.get("converged") and rec.get("energy_hartree") is not None:
                    energies_ckpt[str(sid)] = float(rec["energy_hartree"])
                total_wall_ckpt += float(rec.get("wall_seconds", 0.0))
        out = compute_gmtkn55_wtmad2(
            bundle,
            energies_ckpt,
            method_name=args.method,
            total_wall_seconds=total_wall_ckpt,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(
            f"[pub_gmtkn55] {args.method}: WTMAD-2(all)={out['wtmad2_overall']} "
            f"WTMAD-2(complete39)={out['wtmad2_complete_subsets_overall']} "
            f"cats={out['wtmad2_complete_subsets_by_category']}",
            flush=True,
        )
        return 0

    if args.merge_shards:
        energies: dict[str, float] = {}
        total_wall = 0.0
        for sp_path in args.merge_shards:
            sh = json.loads(sp_path.read_text(encoding="utf-8"))
            energies.update({k: float(v) for k, v in sh["energies"].items()})
            total_wall += float(sh.get("wall_seconds", 0.0))
        out = compute_gmtkn55_wtmad2(
            bundle,
            energies,
            method_name=args.method,
            total_wall_seconds=total_wall,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(
            f"[pub_gmtkn55] {args.method}: WTMAD-2(all)={out['wtmad2_overall']} "
            f"WTMAD-2(complete39)={out['wtmad2_complete_subsets_overall']} "
            f"cats={out['wtmad2_complete_subsets_by_category']}",
            flush=True,
        )
        return 0

    cand = None
    if args.candidate is not None:
        raw_c = json.loads(args.candidate.read_text(encoding="utf-8"))
        cand = raw_c.get("final_candidate", raw_c)

    vdzp_cache = None
    if args.method == "wb97x-3c":
        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        assert args.vdzp_nwchem is not None, "--vdzp-nwchem required for wb97x-3c"
        b_dict, e_dict = load_vdzp_basis_and_ecp(args.vdzp_nwchem)
        vdzp_cache = {"basis": b_dict, "ecp": e_dict}

    skip_sids: set[str] = set()
    if args.skip_from_shards:
        for sp_path in args.skip_from_shards:
            sh = json.loads(sp_path.read_text(encoding="utf-8"))
            skip_sids.update(sh.get("energies", {}).keys())

    all_sids = sorted(
        (s for s in bundle["species"] if s not in skip_sids),
        key=lambda s: (-len(bundle["species"][s]["symbols"]), s),
    )
    target_sids = (
        all_sids[args.shard_index :: args.shard_count] if args.shard_count > 1 else all_sids
    )

    energies: dict[str, float] = {}
    conv_counts = {"rks": [0, 0], "uks": [0, 0]}
    if args.sp_out is not None and args.sp_out.exists():
        try:
            cached = json.loads(args.sp_out.read_text(encoding="utf-8"))
            energies = {str(k): float(v) for k, v in cached.get("energies", {}).items()}
            print(f"[pub_gmtkn55 {args.method}] Resumed {len(energies)} cached species", flush=True)
        except Exception:
            energies = {}
    t_start = time.perf_counter()
    for idx, sid in enumerate(target_sids, 1):
        sp = bundle["species"][sid]
        pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
        conv_counts[pol][1] += 1
        if sid in energies:
            conv_counts[pol][0] += 1
            continue
        try:
            e_val, ok = _evaluate_species_energy(
                sp,
                method=args.method,
                candidate=cand,
                grid_level=args.grid_level,
                use_gpu=args.use_gpu,
                vdzp_cache=vdzp_cache,
            )
        except Exception:
            e_val, ok = None, False
        if ok and e_val is not None:
            energies[sid] = e_val
            conv_counts[pol][0] += 1
        if args.sp_out is not None and (idx % 20 == 0 or idx == len(target_sids)):
            args.sp_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = args.sp_out.with_suffix(".tmp")
            tmp_p.write_text(
                json.dumps({"energies": energies, "conv_counts": conv_counts}) + "\n",
                encoding="utf-8",
            )
            tmp_p.replace(args.sp_out)
        if idx % 40 == 0 or idx == len(target_sids):
            print(
                f"[pub_gmtkn55 {args.method} s{args.shard_index}/{args.shard_count}] "
                f"{idx}/{len(target_sids)} "
                f"(rks={conv_counts['rks'][0]}/{conv_counts['rks'][1]}, "
                f"uks={conv_counts['uks'][0]}/{conv_counts['uks'][1]})",
                flush=True,
            )
    wall = time.perf_counter() - t_start

    if args.shard_count > 1:
        payload: dict[str, Any] = {
            "schema": "gqc-rxn.pub-gmtkn55-shard.v1",
            "method": args.method,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "n_species_shard": len(target_sids),
            "conv_counts": conv_counts,
            "energies": energies,
            "wall_seconds": round(wall, 2),
        }
    else:
        payload = compute_gmtkn55_wtmad2(
            bundle,
            energies,
            conv_counts=conv_counts,
            method_name=args.method,
            total_wall_seconds=wall,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
