"""Killer Mechanistic Case A: 78-132 atom Asymmetric Ni(III) Cross-Coupling Enantioselectivity.

Evaluates all 9 real JACS / Nature Communications / ACS Catalysis stereodetermining
Ni(III) reductive-elimination transition-state pairs (``TSRE_R`` vs ``TSRE_S``) and
diastereomeric intermediates (``IntC_R`` vs ``IntC_S``) from Sigman Group's *Nature* 2026
``HT_TSs_Opt`` benchmark (78 to 132 atoms, open-shell UKS doublet, ``charge=0, mult=2``)
across ``GQC-Rxn-3c`` (H-Rn), ``ωB97X-3c``, ``ωB97M-V/def2-TZVPD``, ``MACE-OMOL-0``,
and ``aTB``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
from gqc_rxn.datasets import SYMBOL_TO_Z


def _parse_xyz(path: Path) -> tuple[list[str], list[list[float]]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = int(lines[0].split()[0])
    syms: list[str] = []
    coords: list[list[float]] = []
    for ln in lines[2 : 2 + n]:
        toks = ln.split()
        syms.append(toks[0].capitalize())
        coords.append([float(toks[1]), float(toks[2]), float(toks[3])])
    return syms, coords


def load_ht_tss_ni_bundle(templates_root: Path, *, ts_only: bool = False) -> dict[str, Any]:
    """Load all 9 asymmetric Ni(III) reductive-elimination systems (18 TS or 36 UKS structures)."""
    species: dict[str, dict[str, Any]] = {}
    systems: list[dict[str, Any]] = []
    req = (
        ("TSRE_R.xyz", "TSRE_S.xyz")
        if ts_only
        else ("IntC_R.xyz", "IntC_S.xyz", "TSRE_R.xyz", "TSRE_S.xyz")
    )
    for sys_dir in sorted(p for p in templates_root.iterdir() if p.is_dir()):
        if not all((sys_dir / fn).exists() for fn in req):
            continue
        sys_name = sys_dir.name
        sids: dict[str, str] = {}
        n_atoms = 0
        for fn in req:
            tag = fn.replace(".xyz", "")
            sid = f"{sys_name}::{tag}"
            syms, coords = _parse_xyz(sys_dir / fn)
            n_atoms = len(syms)
            species[sid] = {
                "symbols": syms,
                "atomic_numbers": [SYMBOL_TO_Z[s] for s in syms],
                "coords_angstrom": coords,
                "charge": 0,
                "multiplicity": 2,  # Open-shell Ni(III) doublet (uhf=1)
            }
            sids[tag] = sid
        systems.append({"system": sys_name, "n_atoms": n_atoms, "sids": sids})
    return {"schema": "gqc-rxn.case-a-ni-enantio.v1", "systems": systems, "species": species}


def summarize_ni_enantio(
    bundle: dict[str, Any],
    sp_res: dict[str, dict[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    """Compute per-system ddE_TS(R-S) enantioselectivity and dE_bar(R/S) activation barriers."""
    rows: list[dict[str, Any]] = []
    n_conv = sum(1 for v in sp_res.values() if v["converged"])
    for sys_rec in bundle["systems"]:
        sids = sys_rec["sids"]
        row: dict[str, Any] = {
            "system": sys_rec["system"],
            "n_atoms": sys_rec["n_atoms"],
            "all_converged": all(s in sp_res and sp_res[s]["converged"] for s in sids.values()),
            "wall_seconds_ts_r": (
                sp_res[sids["TSRE_R"]]["wall_seconds"] if sids["TSRE_R"] in sp_res else None
            ),
        }
        if (
            sids["TSRE_R"] in sp_res
            and sids["TSRE_S"] in sp_res
            and sp_res[sids["TSRE_R"]]["converged"]
            and sp_res[sids["TSRE_S"]]["converged"]
        ):
            e_tr = float(sp_res[sids["TSRE_R"]]["energy_eh"])
            e_ts = float(sp_res[sids["TSRE_S"]]["energy_eh"])
            row["ddE_ts_R_minus_S_kcal_mol"] = round((e_tr - e_ts) * HARTREE_TO_KCAL_MOL, 4)
            row["favored_enantiomer"] = "R" if e_tr < e_ts else "S"
        if row["all_converged"] and "IntC_R" in sids and "IntC_S" in sids:
            e_ir = float(sp_res[sids["IntC_R"]]["energy_eh"])
            e_is = float(sp_res[sids["IntC_S"]]["energy_eh"])
            e_tr = float(sp_res[sids["TSRE_R"]]["energy_eh"])
            e_ts = float(sp_res[sids["TSRE_S"]]["energy_eh"])
            row["dE_bar_R_kcal_mol"] = round((e_tr - e_ir) * HARTREE_TO_KCAL_MOL, 4)
            row["dE_bar_S_kcal_mol"] = round((e_ts - e_is) * HARTREE_TO_KCAL_MOL, 4)
            row["ddE_int_R_minus_S_kcal_mol"] = round((e_ir - e_is) * HARTREE_TO_KCAL_MOL, 4)
        rows.append(row)
    return {
        "schema": "gqc-rxn.case-a-ni-enantio-result.v1",
        "method": method,
        "species_converged": n_conv,
        "species_total": len(bundle["species"]),
        "total_wall_seconds": round(sum(float(v["wall_seconds"]) for v in sp_res.values()), 2),
        "systems": rows,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Case A: 78-132 atom Asymmetric Ni(III) Enantioselectivity"
    )
    p.add_argument("--templates-root", type=Path, required=True)
    p.add_argument(
        "--method",
        choices=(
            "gqc-rxn-3c",
            "wb97x-3c",
            "r2scan-3c",
            "wb97m-v",
            "m062x",
            "m062x-d3",
            "mace-omol",
            "atb",
            "gxtb",
        ),
        required=True,
    )
    p.add_argument("--candidate", type=Path, default=None)
    p.add_argument("--vdzp-nwchem", type=Path, default=None)
    p.add_argument("--mace-model", type=str, default=None)
    p.add_argument("--amesp-bin-dir", type=Path, default=None)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument(
        "--ts-only",
        action="store_true",
        help="Evaluate only diastereomeric TSRE_R/S pairs (18 species)",
    )
    p.add_argument("--grid-level", type=int, default=2)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--sp-out", type=Path, default=None)
    p.add_argument("--merge-sp-shards", type=Path, nargs="*", default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    bundle = load_ht_tss_ni_bundle(args.templates_root, ts_only=args.ts_only)
    if args.merge_sp_shards:
        sp_res: dict[str, dict[str, Any]] = {}
        for sh in args.merge_sp_shards:
            sp_res.update(json.loads(sh.read_text(encoding="utf-8")))
    elif args.method in ("mace-omol", "atb", "gxtb"):
        from gqc_rxn.pub_ai_tb_baselines import evaluate_species_map

        sp_res = evaluate_species_map(
            bundle["species"],
            method=args.method,
            compute_forces=False,
            mace_model=args.mace_model,
            amesp_bin_dir=args.amesp_bin_dir,
            device="cuda" if args.use_gpu else "cpu",
            workers=18,
        )
    else:
        from gqc_rxn.pub_tm_and_full_periodic import _eval_species_dft

        cand = json.loads(args.candidate.read_text(encoding="utf-8")) if args.candidate else None
        ordered = sorted(
            bundle["species"].keys(),
            key=lambda s: (len(bundle["species"][s]["symbols"]), s),
        )
        mine = [s for i, s in enumerate(ordered) if i % args.n_shards == args.shard_idx]
        sp_res = {}
        if args.sp_out is not None and args.sp_out.exists():
            try:
                sp_res = json.loads(args.sp_out.read_text(encoding="utf-8"))
                print(
                    f"[case_a/{args.method} s{args.shard_idx}] "
                    f"Resumed {len(sp_res)} cached species",
                    flush=True,
                )
            except Exception:
                sp_res = {}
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
                )
            except Exception as exc:
                e, ok, err = None, False, f"{type(exc).__name__}: {exc}"
            wall = time.perf_counter() - t0
            sp_res[sid] = {
                "energy_eh": e,
                "converged": ok,
                "error": err,
                "wall_seconds": round(wall, 3),
                "spin_policy": "uks",
            }
            if args.sp_out is not None:
                args.sp_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = args.sp_out.with_suffix(".tmp")
                tmp_p.write_text(json.dumps(sp_res) + "\n", encoding="utf-8")
                tmp_p.replace(args.sp_out)
            print(
                f"[case_a/{args.method} s{args.shard_idx}] {idx}/{len(mine)} {sid} "
                f"({len(sp['symbols'])}a): ok={ok} ({wall:.1f}s)",
                flush=True,
            )
        if args.sp_out is not None:
            args.sp_out.parent.mkdir(parents=True, exist_ok=True)
            args.sp_out.write_text(json.dumps(sp_res) + "\n", encoding="utf-8")
            if args.n_shards > 1:
                return 0

    out = summarize_ni_enantio(bundle, sp_res, method=args.method)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
