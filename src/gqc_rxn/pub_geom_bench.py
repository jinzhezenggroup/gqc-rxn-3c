"""Publication-grade equilibrium geometry & covalent bond-length benchmark (P0-2, #15).

Optimizes the 58 Karton W4-17 validation-split CCSD(T)/cc-pV(Q+d)Z equilibrium
reference molecules (spanning H, B, C, N, O, F, Si, P, S, Cl) using analytic
nuclear forces and reports:
- Covalent bond-length MAD, RMSE, MD (in pm): overall, X-H, 2nd-row, and 3rd-row
- Bond-angle MAD (in degrees)
- Kabsch-aligned all-atom RMSD (in Angstrom)
- Explicit RKS vs UKS optimization convergence rates
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from gqc_rxn.datasets import ANGSTROM_TO_BOHR, COVALENT_RADIUS_ANG
from gqc_rxn.m2_ts_bench import kabsch_rmsd_angstrom

SECOND_ROW: frozenset[str] = frozenset({"B", "C", "N", "O", "F"})
THIRD_ROW: frozenset[str] = frozenset({"Si", "P", "S", "Cl", "Br"})


def detect_covalent_bonds(
    symbols: list[str], coords_ang: np.ndarray, scale: float = 1.25
) -> list[tuple[int, int]]:
    """Detect covalent bonds (i < j) from reference geometry via Pyykko covalent radii."""
    n = len(symbols)
    bonds: list[tuple[int, int]] = []
    for i in range(n):
        ri = COVALENT_RADIUS_ANG.get(symbols[i], 1.0)
        for j in range(i + 1, n):
            rj = COVALENT_RADIUS_ANG.get(symbols[j], 1.0)
            dist = float(np.linalg.norm(coords_ang[i] - coords_ang[j]))
            if 0.4 <= dist <= scale * (ri + rj):
                bonds.append((i, j))
    return bonds


def detect_bond_angles(bonds: list[tuple[int, int]], n_atoms: int) -> list[tuple[int, int, int]]:
    """Return all unique bonded angle triples (i, center, k) with i < k."""
    adj: dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
    angles: list[tuple[int, int, int]] = []
    for center in range(n_atoms):
        nbrs = sorted(adj[center])
        for a_idx in range(len(nbrs)):
            for b_idx in range(a_idx + 1, len(nbrs)):
                angles.append((nbrs[a_idx], center, nbrs[b_idx]))
    return angles


def _bond_angle_deg(coords: np.ndarray, i: int, center: int, k: int) -> float:
    v1 = coords[i] - coords[center]
    v2 = coords[k] - coords[center]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def geometry_error_metrics(
    symbols: list[str],
    ref_coords_ang: np.ndarray,
    opt_coords_ang: np.ndarray,
) -> dict[str, Any]:
    """Compute bond-length (pm), bond-angle (deg), and RMSD (Angstrom) errors."""
    bonds = detect_covalent_bonds(symbols, ref_coords_ang)
    angles = detect_bond_angles(bonds, len(symbols))

    bond_errs_pm: list[tuple[str, float]] = []
    for i, j in bonds:
        d_ref = float(np.linalg.norm(ref_coords_ang[i] - ref_coords_ang[j]))
        d_opt = float(np.linalg.norm(opt_coords_ang[i] - opt_coords_ang[j]))
        err_pm = (d_opt - d_ref) * 100.0  # 1 Angstrom = 100 pm
        si, sj = symbols[i], symbols[j]
        if si == "H" or sj == "H":
            cls = "X-H"
        elif si in THIRD_ROW or sj in THIRD_ROW:
            cls = "heavy_3rd_row"
        else:
            cls = "heavy_2nd_row"
        bond_errs_pm.append((cls, err_pm))

    angle_errs_deg: list[float] = []
    for i, c, k in angles:
        a_ref = _bond_angle_deg(ref_coords_ang, i, c, k)
        a_opt = _bond_angle_deg(opt_coords_ang, i, c, k)
        angle_errs_deg.append(a_opt - a_ref)

    rmsd_all = kabsch_rmsd_angstrom(opt_coords_ang, ref_coords_ang, heavy_only=False)
    return {
        "n_bonds": len(bonds),
        "n_angles": len(angles),
        "bond_errors_pm": bond_errs_pm,
        "angle_errors_deg": angle_errs_deg,
        "rmsd_all_angstrom": round(rmsd_all, 5),
    }


def _eval_method_ef_cpu(
    sp: dict[str, Any],
    coords_bohr: np.ndarray,
    *,
    method: str,
    candidate: dict[str, Any] | None,
    vdzp_nwchem: Path | None,
    grid_level: int,
    include_gcp: bool = True,
) -> tuple[float, np.ndarray, bool]:
    """Evaluate energy (Eh) and analytic forces (Eh/bohr) on CPU PySCF."""
    sp_mod = dict(sp)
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

    from pyscf import dft, gto

    mult = int(sp_mod["multiplicity"])
    charge = int(sp_mod["charge"])
    spin_pol = "rks" if mult == 1 else "uks"
    atoms = [
        (sym, (float(x), float(y), float(z)))
        for sym, (x, y, z) in zip(sp_mod["symbols"], sp_mod["coords_angstrom"], strict=True)
    ]

    if method == "wb97x-3c":
        from pyscf.dispersion import dftd4

        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        assert vdzp_nwchem is not None
        b_dict, e_dict = load_vdzp_basis_and_ecp(vdzp_nwchem)
        present = sorted(set(sp_mod["symbols"]))
        mol = gto.M(
            atom=atoms,
            basis={el: b_dict[el] for el in present},
            ecp={el: e_dict[el] for el in present if el in e_dict},
            charge=charge,
            spin=mult - 1,
            unit="Angstrom",
            verbose=0,
        )
        mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
            auxbasis="def2-universal-jkfit"
        )
        mf.xc = "HYB_GGA_XC_WB97X_V"
        mf.do_nlc = lambda: False
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-10
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged:
            mf = mf.newton()
            e_elec = float(mf.kernel())
        if not mf.converged:
            return 0.0, np.zeros_like(coords_bohr), False
        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        g_elec = np.asarray(g_obj.kernel(), dtype=np.float64)
        d4 = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True)
        res_d4 = d4.get_dispersion(grad=True)
        e_tot = e_elec + float(res_d4["energy"])
        forces = -(g_elec + np.asarray(res_d4["gradient"], dtype=np.float64))
        return e_tot, forces, True

    if method == "wb97m-v":
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvpd",
            charge=charge,
            spin=mult - 1,
            unit="Angstrom",
            verbose=0,
        )
        mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
            auxbasis="def2-universal-jkfit"
        )
        mf.xc = "wb97m_v"
        mf.grids.level = grid_level
        mf.nlcgrids.level = 1
        mf.conv_tol = 1.0e-10
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged:
            mf = mf.newton()
            e_elec = float(mf.kernel())
        if not mf.converged:
            return 0.0, np.zeros_like(coords_bohr), False
        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        g_elec = np.asarray(g_obj.kernel(), dtype=np.float64)
        return e_elec, -g_elec, True

    if method == "r2scan-3c":
        from pyscf.dispersion import dftd4

        from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

        ecp = resolve_pyscf_ecp("def2-svp", sp_mod["symbols"]) or {}
        mol = gto.M(
            atom=atoms,
            basis="def2-mtzvpp",
            ecp=ecp,
            charge=charge,
            spin=mult - 1,
            unit="Angstrom",
            verbose=0,
        )
        mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
            auxbasis="def2-universal-jkfit"
        )
        mf.xc = "r2scan"
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-10
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged:
            mf = mf.newton()
            e_elec = float(mf.kernel())
        if not mf.converged:
            return 0.0, np.zeros_like(coords_bohr), False
        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        g_elec = np.asarray(g_obj.kernel(), dtype=np.float64)
        d4 = dftd4.DFTD4Dispersion(mol, xc="r2scan-3c", atm=True)
        res_d4 = d4.get_dispersion(grad=True)
        e_tot = e_elec + float(res_d4["energy"])
        g_tot = g_elec + np.asarray(res_d4["gradient"], dtype=np.float64)
        if include_gcp:
            from pyscf.dispersion import gcp as pyscf_gcp

            # Official r2SCAN-3c includes analytical gCP counterpoise energy & gradient.
            res_gcp = pyscf_gcp.GCP(mol, method="r2scan3c").get_counterpoise(grad=True)
            e_tot += float(res_gcp["energy"])
            g_tot = g_tot + np.asarray(res_gcp["gradient"], dtype=np.float64)
        forces = -g_tot
        return e_tot, forces, True

    if method == "m062x-d3":
        from pyscf.dispersion import dftd3

        from gqc_rxn.rxn3c_model import resolve_pyscf_ecp

        ecp = resolve_pyscf_ecp("def2-svp", sp_mod["symbols"]) or {}
        mol = gto.M(
            atom=atoms,
            basis="def2-tzvp",
            ecp=ecp,
            charge=charge,
            spin=mult - 1,
            unit="Angstrom",
            verbose=0,
        )
        mf = (dft.RKS if spin_pol == "rks" else dft.UKS)(mol).density_fit(
            auxbasis="def2-universal-jkfit"
        )
        mf.xc = "m062x"
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-10
        mf.max_cycle = 120
        e_elec = float(mf.kernel())
        if not mf.converged:
            mf = mf.newton()
            e_elec = float(mf.kernel())
        if not mf.converged:
            return 0.0, np.zeros_like(coords_bohr), False
        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        g_elec = np.asarray(g_obj.kernel(), dtype=np.float64)
        d3 = dftd3.DFTD3Dispersion(mol, xc="m062x", version="d3zero", atm=False)
        res_d3 = d3.get_dispersion(grad=True)
        e_tot = e_elec + float(res_d3["energy"])
        forces = -(g_elec + np.asarray(res_d3["gradient"], dtype=np.float64))
        return e_tot, forces, True

    if method == "gxtb":
        from gqc_rxn.pub_ai_tb_baselines import eval_gxtb_species

        e_tot, forces, ok, _err = eval_gxtb_species(
            sp_mod,
            gxtb_bin=Path("/data/jzzeng/gqc-rxn/tools/gxtb/xtb-6.7.1/bin/xtb"),
            compute_forces=True,
        )
        if not ok or e_tot is None or forces is None:
            return 0.0, np.zeros_like(coords_bohr), False
        return float(e_tot), np.asarray(forces, dtype=np.float64), True

    raise ValueError(f"Unsupported method for pub_geom_bench: {method!r}")


def _opt_worker(
    task: tuple[Any, ...],
) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        from pyscf import lib as pyscf_lib

        pyscf_lib.num_threads(1)
    except Exception:
        pass
    if len(task) == 8:
        sid, sp, method, candidate, vdzp_nwchem, grid_level, max_steps, optimizer = task
    else:
        sid, sp, method, candidate, vdzp_nwchem, grid_level, max_steps = task
        optimizer = "bfgs"
    pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
    ref_ang = np.asarray(sp["coords_angstrom"], dtype=np.float64)
    x0 = (ref_ang * ANGSTROM_TO_BOHR).reshape(-1)
    n = len(sp["symbols"])
    t0 = time.perf_counter()

    eval_cache: dict[str, Any] = {"ok": True, "n_eval": 0, "last_g": None}

    def _fun_and_jac(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        e, f, ok = _eval_method_ef_cpu(
            sp,
            x_flat.reshape(n, 3),
            method=method,
            candidate=candidate,
            vdzp_nwchem=vdzp_nwchem,
            grid_level=grid_level,
        )
        eval_cache["n_eval"] += 1
        if not ok:
            eval_cache["ok"] = False
            raise RuntimeError("SCF failed during geometry optimization")
        g = -f.reshape(-1)
        eval_cache["last_g"] = g
        return e, g

    try:
        if optimizer == "geometric":
            import tempfile

            import geometric.engine
            import geometric.molecule
            import geometric.optimize

            geom_mol = geometric.molecule.Molecule()
            geom_mol.elem = list(sp["symbols"])
            geom_mol.xyzs = [ref_ang.copy()]

            class _W417Engine(geometric.engine.Engine):
                def calc_new(self, coords: np.ndarray, dirname: str) -> dict[str, Any]:
                    e_val, g_val = _fun_and_jac(np.asarray(coords, dtype=np.float64).reshape(-1))
                    return {"energy": float(e_val), "gradient": g_val}

            engine = _W417Engine(geom_mol)
            safe_sid = sid.replace("::", "_").replace("/", "_")
            with tempfile.TemporaryDirectory(prefix=f"w417_{safe_sid}_") as tmpd:
                log_ini = Path(tmpd) / "geom.ini"
                log_ini.write_text("", encoding="utf-8")
                m_opt = geometric.optimize.run_optimizer(
                    customengine=engine,
                    input=str(log_ini),
                    maxiter=max_steps,
                    converge=[
                        "energy",
                        "1.0e-6",
                        "grms",
                        "1.5e-4",
                        "gmax",
                        "2.5e-4",
                        "drms",
                        "1.2e-3",
                        "dmax",
                        "1.8e-3",
                    ],
                    check=0,
                    verbose=0,
                )
                opt_ang = np.asarray(m_opt.xyzs[-1], dtype=np.float64)
            max_f = (
                float(np.max(np.abs(eval_cache["last_g"])))
                if eval_cache["last_g"] is not None
                else 999.0
            )
            conv = bool(max_f <= 3.0e-4 and eval_cache["ok"])
        else:
            res = minimize(
                _fun_and_jac,
                x0,
                method="BFGS",
                jac=True,
                options={"gtol": 1.0e-4, "maxiter": max_steps},
            )
            opt_ang = res.x.reshape(n, 3) / ANGSTROM_TO_BOHR
            max_f = float(np.max(np.abs(res.jac))) if res.jac is not None else 999.0
            conv = bool(max_f <= 3.0e-4 and eval_cache["ok"])
        metrics = geometry_error_metrics(list(sp["symbols"]), ref_ang, opt_ang)
        return {
            "species_id": sid,
            "spin_policy": pol,
            "n_atoms": n,
            "converged": conv,
            "n_evals": int(eval_cache["n_eval"]),
            "max_force_eh_bohr": round(max_f, 6),
            "wall_seconds": round(time.perf_counter() - t0, 2),
            **metrics,
        }
    except Exception as exc:
        return {
            "species_id": sid,
            "spin_policy": pol,
            "n_atoms": n,
            "converged": False,
            "n_evals": int(eval_cache["n_eval"]),
            "max_force_eh_bohr": 999.0,
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def select_w417_val_molecules(bundle: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Select all polyatomic W4-17 validation-split CCSD(T)/cc-pV(Q+d)Z equilibrium molecules."""
    sids: set[str] = set()
    for rxn in bundle["reactions"]:
        if rxn["dataset"] == "W4-17" and rxn["split"] == "val":
            for sid, coef in rxn["stoichiometry"]:
                if float(coef) < 0 and len(bundle["species"][str(sid)]["symbols"]) >= 2:
                    sids.add(str(sid))
    return [(sid, bundle["species"][sid]) for sid in sorted(sids)]


def aggregate_geometry_benchmark(records: list[dict[str, Any]], *, method: str) -> dict[str, Any]:
    """Aggregate equilibrium bond-length (pm), angle (deg), and RMSD metrics."""
    ok_recs = [r for r in records if r.get("converged")]
    all_b: list[float] = []
    by_cls: dict[str, list[float]] = {"X-H": [], "heavy_2nd_row": [], "heavy_3rd_row": []}
    all_ang: list[float] = []
    rmsds: list[float] = []

    for r in ok_recs:
        for cls, err in r.get("bond_errors_pm", []):
            all_b.append(float(err))
            by_cls.setdefault(cls, []).append(float(err))
        all_ang.extend(float(a) for a in r.get("angle_errors_deg", []))
        rmsds.append(float(r["rmsd_all_angstrom"]))

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mad": None, "rmse": None, "md": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(a)),
            "mad": round(float(np.mean(np.abs(a))), 4),
            "rmse": round(float(np.sqrt(np.mean(a * a))), 4),
            "md": round(float(np.mean(a)), 4),
        }

    conv_by_spin = {}
    for pol in ("rks", "uks"):
        sub = [r for r in records if r["spin_policy"] == pol]
        c = sum(1 for r in sub if r.get("converged"))
        conv_by_spin[pol] = {
            "converged": c,
            "total": len(sub),
            "rate": round(c / len(sub), 6) if sub else 1.0,
        }

    return {
        "schema": "gqc-rxn.pub-geom-bench.v1",
        "method": method,
        "dataset": "W4-17-val (Karton CCSD(T)/cc-pV(Q+d)Z equilibrium reference)",
        "n_molecules_total": len(records),
        "n_molecules_converged": len(ok_recs),
        "convergence_by_spin": conv_by_spin,
        "bond_lengths_pm_all": _stats(all_b),
        "bond_lengths_pm_by_class": {k: _stats(v) for k, v in sorted(by_cls.items())},
        "bond_angles_deg": _stats(all_ang),
        "median_rmsd_all_angstrom": round(float(np.median(rmsds)), 5) if rmsds else None,
        "mean_rmsd_all_angstrom": round(float(np.mean(rmsds)), 5) if rmsds else None,
        "molecules": [
            {k: v for k, v in r.items() if k not in ("bond_errors_pm", "angle_errors_deg")}
            for r in sorted(records, key=lambda x: x["species_id"])
        ],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P0-2 W4-17-val equilibrium geometry benchmark")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument(
        "--method",
        choices=("gqc-rxn-3c", "wb97x-3c", "wb97m-v", "r2scan-3c", "m062x-d3", "gxtb"),
        required=True,
    )
    p.add_argument("--candidate", type=Path, default=None)
    p.add_argument("--vdzp-nwchem", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=58)
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--optimizer", choices=("bfgs", "geometric"), default="bfgs")
    args = p.parse_args(argv)

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    cand = None
    if args.candidate is not None:
        raw_c = json.loads(args.candidate.read_text(encoding="utf-8"))
        cand = raw_c.get("final_candidate", raw_c)

    mols = select_w417_val_molecules(bundle)
    tasks = [
        (
            sid,
            sp,
            args.method,
            cand,
            args.vdzp_nwchem,
            args.grid_level,
            args.max_steps,
            args.optimizer,
        )
        for sid, sp in mols
    ]
    records: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_opt_worker, t) for t in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            records.append(r)
            if idx % 15 == 0 or idx == len(tasks):
                n_ok = sum(1 for x in records if x.get("converged"))
                print(
                    f"[pub_geom {args.method}] {idx}/{len(tasks)} (conv={n_ok}/{idx})",
                    flush=True,
                )

    out = aggregate_geometry_benchmark(records, method=args.method)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(
        f"[pub_geom {args.method}] DONE: "
        f"conv={out['n_molecules_converged']}/{out['n_molecules_total']} "
        f"bonds_all_pm={out['bond_lengths_pm_all']} angles_deg={out['bond_angles_deg']} "
        f"med_rmsd={out['median_rmsd_all_angstrom']}A",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
