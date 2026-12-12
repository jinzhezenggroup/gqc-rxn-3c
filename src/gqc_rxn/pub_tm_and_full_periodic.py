"""Zero-shot organometallic transition-metal benchmarks (MOR41, MOBH28, ROST61) for H-Rn GQC-Rxn-3c.

Loads official ``grimme-lab/benchmark-MOR41`` (41 closed-shell organometallic reaction
energies, DLPNO-CCSD(T)/CBS) and ``JiashuLiang/GSCDB`` (``MOBH28`` 56 catalytic
organometallic barriers and ``ROST61`` 61 open-shell transition-metal reaction energies)
and evaluates ``GQC-Rxn-3c`` (H-Rn ``Z_eff = Z - n_ecp`` + ``def2-ECP``), ``ωB97X-3c``,
``r2SCAN-3c``, or ``MACE-OMOL-0`` under matched geometries, charges, and spin states.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import SYMBOL_TO_Z

EV_TO_HARTREE: float = 1.0 / 27.211386245988


def _parse_xyz_file(path: Path) -> tuple[list[str], list[list[float]]]:
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    n_atoms = int(lines[0].split()[0])
    syms: list[str] = []
    coords: list[list[float]] = []
    for ln in lines[2 : 2 + n_atoms]:
        toks = ln.split()
        sym = toks[0].capitalize()
        syms.append(sym)
        coords.append([float(toks[1]), float(toks[2]), float(toks[3])])
    return syms, coords


def load_mor41_bundle(mor41_root: Path) -> dict[str, Any]:
    """Parse ``grimme-lab/benchmark-MOR41`` (ref.csv + MOR41/<mol>/mol.xyz)."""
    mol_dir = mor41_root / "MOR41"
    ref_csv = mor41_root / "ref.csv"
    species: dict[str, dict[str, Any]] = {}
    reactions: list[dict[str, Any]] = []

    with ref_csv.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rid = f"MOR41_{int(row['reaction_id']):02d}"
            eq = row["equation"].strip()
            ref_kcal = float(row["reference"])
            lhs_s, rhs_s = [part.strip() for part in eq.split("->")]
            stoich: list[tuple[str, float]] = []
            for sign, side in ((-1.0, lhs_s), (1.0, rhs_s)):
                for term in side.split("+"):
                    toks = term.strip().split()
                    if len(toks) == 2 and toks[0].replace(".", "", 1).isdigit():
                        coeff = sign * float(toks[0])
                        name = toks[1]
                    else:
                        coeff = sign
                        name = toks[0]
                    stoich.append((name, coeff))
                    if name not in species:
                        d = mol_dir / name
                        xyz_p = d / "mol.xyz"
                        syms, coords = _parse_xyz_file(xyz_p)
                        chrg_p = d / ".CHRG"
                        uhf_p = d / ".UHF"
                        charge = int(float(chrg_p.read_text().strip())) if chrg_p.exists() else 0
                        uhf = int(float(uhf_p.read_text().strip())) if uhf_p.exists() else 0
                        species[name] = {
                            "symbols": syms,
                            "atomic_numbers": [SYMBOL_TO_Z[s] for s in syms],
                            "coords_angstrom": coords,
                            "charge": charge,
                            "multiplicity": uhf + 1,
                        }
            reactions.append(
                {
                    "id": rid,
                    "equation": eq,
                    "stoichiometry": stoich,
                    "reference_kcal_mol": ref_kcal,
                }
            )
    return {"dataset": "MOR41", "species": species, "reactions": reactions}


def load_gscdb_subset_bundle(gscdb_root: Path, dataset_name: str) -> dict[str, Any]:
    """Parse a subset (e.g. ``MOBH28``, ``ROST61``, ``MME52``) from ``JiashuLiang/GSCDB``."""
    allmols = json.loads((gscdb_root / "Allmols_info.json").read_text(encoding="utf-8"))
    eval_csv = gscdb_root / "Info" / "DatasetEval.csv"
    species: dict[str, dict[str, Any]] = {}
    reactions: list[dict[str, Any]] = []

    with eval_csv.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["Dataset"].strip() != dataset_name:
                continue
            rid = row["Reaction"].strip()
            ref_kcal = float(row["Reference"]) * HARTREE_TO_KCAL_MOL
            toks = [t.strip() for t in row["Stoichiometry"].split(",") if t.strip()]
            stoich: list[tuple[str, float]] = []
            for i in range(0, len(toks), 2):
                coeff = float(toks[i])
                name = toks[i + 1]
                stoich.append((name, coeff))
                if name not in species:
                    rec = allmols[name]
                    syms: list[str] = []
                    coords: list[list[float]] = []
                    for ln in str(rec["molecule"]).splitlines():
                        parts = ln.split()
                        if len(parts) >= 4:
                            sym = parts[0].capitalize()
                            syms.append(sym)
                            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    species[name] = {
                        "symbols": syms,
                        "atomic_numbers": [SYMBOL_TO_Z[s] for s in syms],
                        "coords_angstrom": coords,
                        "charge": int(rec["charge"]),
                        "multiplicity": int(rec["multiplicity"]),
                    }
            reactions.append(
                {
                    "id": rid,
                    "stoichiometry": stoich,
                    "reference_kcal_mol": ref_kcal,
                }
            )
    return {"dataset": dataset_name, "species": species, "reactions": reactions}


def _eval_species_dft(
    sp: dict[str, Any],
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_nwchem: Path | None,
    use_gpu: bool,
    grid_level: int,
    init_guess: str = "minao",
) -> tuple[float | None, bool, str | None]:
    """Evaluate single-point DFT/neural-XC energy on H-Rn (with automatic def2-ECP for Z >= 37)."""
    if method == "gqc-rxn-3c":
        from gqc_rxn.m1_screen import evaluate_rxn3c_energy_and_forces

        assert candidate is not None
        e, _f, ok = evaluate_rxn3c_energy_and_forces(
            sp, candidate, compute_forces=False, grid_level=grid_level, use_gpu=use_gpu
        )
        return (float(e) if ok else None), bool(ok), (None if ok else "scf_failed")

    from pyscf import dft, gto
    from pyscf.dispersion import dftd4

    from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
    ]
    charge = int(sp["charge"])
    spin = int(sp["multiplicity"]) - 1
    ecp = resolve_pyscf_ecp("def2-svp", sp["symbols"]) or {}

    if method == "skala-1.1":
        import inspect
        import os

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
        mf.conv_tol = 1.0e-8
        mf.diis_space = 12
        mf.init_guess = init_guess
        mf.max_cycle = 150
        e_scf = float(mf.kernel())
        if not mf.converged:
            # Stabilize open-shell / 5d transition-metal SCF via staged level-shift removal.
            dm0 = mf.make_rdm1()
            mf.level_shift = 0.25
            mf.max_cycle = 120
            mf.kernel(dm0=dm0)
            if mf.converged:
                dm_shift = mf.make_rdm1()
                mf.level_shift = 0.0
                mf.max_cycle = 150
                e_scf = float(mf.kernel(dm0=dm_shift))
        if not mf.converged:
            return None, False, "scf_not_converged"
        return e_scf, True, None
    if method == "wb97x-3c":
        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        assert vdzp_nwchem is not None
        b_dict, e_dict = load_vdzp_basis_and_ecp(vdzp_nwchem)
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
    elif method in ("m062x", "m062x-d3"):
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
        raise ValueError(f"Unsupported DFT method {method!r}")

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
        # wB97X-3c uses the wB97X-V exchange-correlation kernel WITHOUT VV10 NLC (replaced by D4).
        mf.do_nlc = lambda: False
    elif method == "wb97m-v":
        # Standard SG-1 NLC grid (matching pub_gmtkn55.py & Head-Gordon 2016; avoids 16x blowup).
        mf.nlcgrids.level = 1
    mf.grids.level = grid_level
    mf.conv_tol = 1.0e-8
    mf.diis_space = 12
    mf.init_guess = init_guess
    if use_gpu and spin != 0 and len(atoms) >= 70:
        # Large open-shell organometallic UKS on GPU: staged level-shifted DIIS avoids
        # slow 2nd-order newton() stalls on 80-135 atom triple-zeta systems.
        mf.level_shift = 0.25
        mf.max_cycle = 80
        mf.kernel()
        dm_shift = mf.make_rdm1()
        mf.level_shift = 0.0
        mf.max_cycle = 100
        e_scf = float(mf.kernel(dm0=dm_shift))
    else:
        mf.max_cycle = 150
        e_scf = float(mf.kernel())
        if not mf.converged and spin != 0:
            # Open-shell TM UKS stabilization: level shift then remove shift from converged DM.
            dm0 = mf.make_rdm1()
            mf.level_shift = 0.2
            mf.kernel(dm0=dm0)
            if mf.converged:
                dm_shift = mf.make_rdm1()
                mf.level_shift = 0.0
                e_scf = float(mf.kernel(dm0=dm_shift))
        if not mf.converged and not (use_gpu and len(atoms) >= 70):
            mf = mf.newton()
            e_scf = float(mf.kernel())
    if not mf.converged:
        return None, False, "scf_not_converged"
    if method == "wb97x-3c":
        d4 = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True)
        e_tot = e_scf + float(d4.get_dispersion(grad=False)["energy"])
    elif method == "r2scan-3c":
        from pyscf.dispersion import gcp as pyscf_gcp

        d4 = dftd4.DFTD4Dispersion(mol, xc="r2scan-3c", atm=True)
        # Official r2SCAN-3c includes gCP counterpoise correction alongside D4.
        e_gcp = float(pyscf_gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=False)["energy"])
        e_tot = e_scf + float(d4.get_dispersion(grad=False)["energy"]) + e_gcp
    elif method == "m062x-d3":
        from pyscf.dispersion import dftd3

        d3 = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False)
        e_tot = e_scf + float(d3.get_dispersion(grad=False)["energy"])
    else:
        e_tot = e_scf
    return e_tot, True, None


def summarize_tm_bundle(
    bundle: dict[str, Any],
    sp_res: dict[str, dict[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    """Summarize reaction errors and SCF convergence rates for a TM benchmark bundle."""
    rks_tot = sum(1 for v in sp_res.values() if v["spin_policy"] == "rks")
    rks_ok = sum(1 for v in sp_res.values() if v["spin_policy"] == "rks" and v["converged"])
    uks_tot = sum(1 for v in sp_res.values() if v["spin_policy"] == "uks")
    uks_ok = sum(1 for v in sp_res.values() if v["spin_policy"] == "uks" and v["converged"])

    errs: list[float] = []
    per_rxn: list[dict[str, Any]] = []
    for r in bundle["reactions"]:
        if all(
            str(sid) in sp_res and sp_res[str(sid)]["converged"] for sid, _c in r["stoichiometry"]
        ):
            pred = (
                sum(
                    float(c) * float(sp_res[str(sid)]["energy_eh"]) for sid, c in r["stoichiometry"]
                )
                * HARTREE_TO_KCAL_MOL
            )
            err = pred - float(r["reference_kcal_mol"])
            errs.append(err)
            per_rxn.append(
                {
                    "id": r["id"],
                    "ref_kcal_mol": round(float(r["reference_kcal_mol"]), 4),
                    "pred_kcal_mol": round(pred, 4),
                    "err_kcal_mol": round(err, 4),
                }
            )
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "schema": "gqc-rxn.pub-tm-zeroshot.v1",
        "dataset": bundle["dataset"],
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
        "n_reactions_evaluated": len(errs),
        "n_reactions_total": len(bundle["reactions"]),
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
        "total_species_wall_seconds": round(
            sum(float(v["wall_seconds"]) for v in sp_res.values()), 2
        ),
        "reactions": per_rxn,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Zero-shot transition-metal benchmarks (MOR41, MOBH28, ROST61)"
    )
    p.add_argument("--dataset", choices=("MOR41", "MOBH28", "ROST61", "MME52"), required=True)
    p.add_argument("--mor41-root", type=Path, default=None)
    p.add_argument("--gscdb-root", type=Path, default=None)
    p.add_argument(
        "--method",
        choices=(
            "gqc-rxn-3c",
            "mace-omol",
            "gxtb",
            "wb97x-3c",
            "r2scan-3c",
            "wb97m-v",
            "m062x",
            "m062x-d3",
            "skala-1.1",
        ),
        required=True,
    )
    p.add_argument("--init-guess", type=str, default="minao")
    p.add_argument("--add-d3-zero", action="store_true")
    p.add_argument(
        "--gxtb-bin", type=Path, default=Path("/data/jzzeng/gqc-rxn/tools/gxtb/xtb-6.7.1/bin/xtb")
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--candidate", type=Path, default=None)
    p.add_argument("--mace-model", type=str, default=None)
    p.add_argument("--vdzp-nwchem", type=Path, default=None)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--sp-out", type=Path, default=None)
    p.add_argument("--merge-sp-shards", type=Path, nargs="*", default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    if args.dataset == "MOR41":
        assert args.mor41_root is not None
        bundle = load_mor41_bundle(args.mor41_root)
    else:
        assert args.gscdb_root is not None
        bundle = load_gscdb_subset_bundle(args.gscdb_root, args.dataset)

    if args.merge_sp_shards:
        sp_res: dict[str, dict[str, Any]] = {}
        for sh in args.merge_sp_shards:
            sp_res.update(json.loads(sh.read_text(encoding="utf-8")))
        if args.add_d3_zero:
            from gqc_rxn.pub_ai_tb_baselines import apply_m062x_d3_zero_to_sp_results

            sp_res = apply_m062x_d3_zero_to_sp_results(
                bundle["species"], sp_res, include_forces=False
            )
    elif args.method in ("mace-omol", "gxtb"):
        from gqc_rxn.pub_ai_tb_baselines import evaluate_species_map

        sp_res = evaluate_species_map(
            bundle["species"],
            method=args.method,
            compute_forces=False,
            mace_model=args.mace_model,
            gxtb_bin=args.gxtb_bin,
            device="cuda" if args.use_gpu else "cpu",
            workers=args.workers,
        )
    else:
        cand = json.loads(args.candidate.read_text(encoding="utf-8")) if args.candidate else None
        ordered = sorted(
            bundle["species"].keys(),
            key=lambda s: (-len(bundle["species"][s]["symbols"]), s),
        )
        mine = [s for i, s in enumerate(ordered) if i % args.n_shards == args.shard_idx]
        sp_res = {}
        if args.sp_out is not None and args.sp_out.exists():
            try:
                sp_res = json.loads(args.sp_out.read_text(encoding="utf-8"))
                print(
                    f"[{args.dataset}/{args.method} s{args.shard_idx}] "
                    f"Resumed {len(sp_res)} cached species",
                    flush=True,
                )
            except Exception:
                sp_res = {}
        t_start = time.perf_counter()
        for idx, sid in enumerate(mine, 1):
            if sid in sp_res and sp_res[sid].get("converged"):
                continue
            sp = bundle["species"][sid]
            t0 = time.perf_counter()
            try:
                e, ok, err = _eval_species_dft(
                    sp,
                    method=args.method,
                    candidate=cand,
                    vdzp_nwchem=args.vdzp_nwchem,
                    use_gpu=args.use_gpu,
                    grid_level=args.grid_level,
                    init_guess=args.init_guess,
                )
            except Exception as exc:
                e, ok, err = None, False, f"{type(exc).__name__}: {exc}"
            wall = time.perf_counter() - t0
            sp_res[sid] = {
                "energy_eh": e,
                "converged": ok,
                "error": err,
                "wall_seconds": round(wall, 4),
                "spin_policy": "rks" if int(sp["multiplicity"]) == 1 else "uks",
            }
            if args.sp_out is not None:
                args.sp_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = args.sp_out.with_suffix(".tmp")
                tmp_p.write_text(json.dumps(sp_res) + "\n", encoding="utf-8")
                tmp_p.replace(args.sp_out)
            n_ok = sum(1 for v in sp_res.values() if v["converged"])
            print(
                f"[{args.dataset}/{args.method} s{args.shard_idx}] "
                f"{idx}/{len(mine)} {sid} ({len(sp['symbols'])}a): "
                f"ok={ok} ({wall:.1f}s, total={time.perf_counter() - t_start:.1f}s, {n_ok} ok)",
                flush=True,
            )
        if args.sp_out is not None:
            args.sp_out.parent.mkdir(parents=True, exist_ok=True)
            args.sp_out.write_text(json.dumps(sp_res) + "\n", encoding="utf-8")
            if args.n_shards > 1:
                return 0

    out = summarize_tm_bundle(bundle, sp_res, method=args.method)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "reactions"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
