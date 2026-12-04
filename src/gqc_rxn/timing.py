"""RTX 5090 single-point E+F timing curve benchmark across 30-100 atom systems (M0-2, M2).

Selects deterministic representative closed-shell molecules from the frozen
benchmark bundle (30-71 atoms) plus an optional ~96-atom linear alkane (C31H64,
95 atoms) so all methods (xTBloom GFN2, g-xTB, GenerativeQC r2scan-3c,
GenerativeQC ωB97M-V/def2-TZVPD, and GQC-Rxn-3c) are timed on identical geometries.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.datasets import ANGSTROM_TO_BOHR


def _build_linear_alkane(n_carbons: int) -> dict[str, Any]:
    """Generate an idealized all-trans linear alkane C_n H_{2n+2} in Angstrom."""
    # Standard C-C 1.54 A (109.5 deg tetrahedral zigzag) and C-H 1.09 A.
    dx = 1.54 * np.sin(np.deg2rad(54.7356))
    dy = 1.54 * np.cos(np.deg2rad(54.7356))
    symbols: list[str] = []
    nums: list[int] = []
    coords: list[list[float]] = []

    for i in range(n_carbons):
        x = i * dx
        y = 0.0 if (i % 2 == 0) else dy
        z = 0.0
        symbols.append("C")
        nums.append(6)
        coords.append([float(x), float(y), float(z)])

        # Two methylene hydrogens perpendicular to backbone plane.
        sign = -1.0 if (i % 2 == 0) else 1.0
        hy = y + sign * 1.09 * np.cos(np.deg2rad(54.7356))
        hz = 1.09 * np.sin(np.deg2rad(54.7356))
        for z_dir in (-1.0, 1.0):
            symbols.append("H")
            nums.append(1)
            coords.append([float(x), float(hy), float(z_dir * hz)])

        # Terminal hydrogens on first and last carbons.
        if i == 0:
            symbols.append("H")
            nums.append(1)
            coords.append([float(x - 0.89), float(y + 0.63), 0.0])
        if i == n_carbons - 1:
            symbols.append("H")
            nums.append(1)
            coords.append([float(x + 0.89), float(y + (0.63 if i % 2 == 0 else -0.63)), 0.0])

    return {
        "species_id": f"SYNTH::C{n_carbons}H{2 * n_carbons + 2}",
        "symbols": symbols,
        "atomic_numbers": nums,
        "coords_angstrom": coords,
        "charge": 0,
        "multiplicity": 1,
    }


def select_timing_panel(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Pick 5 representative closed-shell geometries spanning ~30, 45, 60, 71, and 95 atoms."""
    species = bundle["species"]
    closed_bh9 = [
        (len(sp["atomic_numbers"]), sid, sp)
        for sid, sp in sorted(species.items())
        if sp["dataset"] == "BH9" and int(sp["multiplicity"]) == 1 and int(sp["charge"]) == 0
    ]
    panel: list[dict[str, Any]] = []
    for target in (30, 45, 60, 71):
        best = min(closed_bh9, key=lambda item: (abs(item[0] - target), item[1]))
        sp = dict(best[2])
        sp["species_id"] = best[1]
        panel.append(sp)
    panel.append(_build_linear_alkane(31))  # C31H64 = 95 atoms
    return panel


def time_method_on_panel(
    panel: list[dict[str, Any]],
    *,
    method: str,
    repeats: int = 3,
    basis: str | None = None,
    candidate_path: Path | None = None,
    gxtb_bin: str = "/data/jzzeng/gqc-rxn/tools/gxtb/xtb-6.7.1/bin/xtb",
) -> list[dict[str, Any]]:
    """Measure cold and warm single-point E+F wall-clock times for one method."""
    rows: list[dict[str, Any]] = []
    if method in ("gqc-r2scan3c", "gqc-wb97mv-tzvpd"):
        from generativeqc import Calculator

        kw: dict[str, Any] = {"device": "cuda"}
        if method == "gqc-r2scan3c":
            kw["method"] = "r2scan-3c"
        else:
            kw["method"] = "wb97m-v"
            kw["basis"] = basis or "def2-tzvpd"
        calc = Calculator(**kw)
        for sp in panel:
            atoms = [
                (int(z), (x * ANGSTROM_TO_BOHR, y * ANGSTROM_TO_BOHR, zc * ANGSTROM_TO_BOHR))
                for z, (x, y, zc) in zip(sp["atomic_numbers"], sp["coords_angstrom"], strict=True)
            ]
            times: list[float] = []
            energy = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                res = calc.singlepoint(
                    atoms, charge=0, multiplicity=1, properties=("energy", "forces")
                )
                times.append(time.perf_counter() - t0)
                energy = float(res.energy)
            rows.append(
                {
                    "species_id": sp["species_id"],
                    "n_atoms": len(sp["atomic_numbers"]),
                    "method": method,
                    "cold_seconds": times[0],
                    "warm_median_seconds": float(np.median(times[1:]))
                    if len(times) > 1
                    else times[0],
                    "samples_seconds": times,
                    "energy_hartree": energy,
                }
            )
    elif method == "xtbloom-gfn2":
        import xtbloom

        for sp in panel:
            nums = np.asarray(sp["atomic_numbers"], dtype=np.int32)
            pos = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
            times = []
            energy = None
            calc = xtbloom.Calculator(
                method="GFN2-xTB", numbers=nums, positions=pos, charge=0.0, uhf=0, backend="cuda"
            )
            for _ in range(repeats):
                t0 = time.perf_counter()
                res = calc.singlepoint()
                times.append(time.perf_counter() - t0)
                energy = float(res.get("energy"))
            rows.append(
                {
                    "species_id": sp["species_id"],
                    "n_atoms": len(sp["atomic_numbers"]),
                    "method": method,
                    "cold_seconds": times[0],
                    "warm_median_seconds": float(np.median(times[1:]))
                    if len(times) > 1
                    else times[0],
                    "samples_seconds": times,
                    "energy_hartree": energy,
                }
            )
    elif method == "gxtb":
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        for sp in panel:
            lines = [str(len(sp["symbols"])), "0 1"]
            for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True):
                lines.append(f"{sym} {x:.10f} {y:.10f} {z:.10f}")
            xyz = "\n".join(lines) + "\n"
            times = []
            with tempfile.TemporaryDirectory(prefix="gqc_rxn_time_") as tmpdir:
                (Path(tmpdir) / "mol.xyz").write_text(xyz, encoding="utf-8")
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    subprocess.run(
                        [
                            gxtb_bin,
                            "mol.xyz",
                            "--gxtb",
                            "--grad",
                            "--chrg",
                            "0",
                            "--uhf",
                            "0",
                            "--etemp",
                            "300",
                            "--acc",
                            "0.1",
                        ],
                        cwd=tmpdir,
                        env=env,
                        check=True,
                        capture_output=True,
                    )
                    times.append(time.perf_counter() - t0)
            rows.append(
                {
                    "species_id": sp["species_id"],
                    "n_atoms": len(sp["atomic_numbers"]),
                    "method": method,
                    "cold_seconds": times[0],
                    "warm_median_seconds": float(np.median(times[1:]))
                    if len(times) > 1
                    else times[0],
                    "samples_seconds": times,
                }
            )
    elif method in ("gqc-rxn-3c-gpu4pyscf", "wb97mv-tzvpd-gpu4pyscf"):
        from gpu4pyscf.dft import rks as gpu_rks
        from pyscf import gto
        from pyscf.dispersion import dftd4

        from gqc_rxn.rxn3c_model import SRBParams, srb_energy_and_forces

        cand = None
        if method == "gqc-rxn-3c-gpu4pyscf":
            if candidate_path is None:
                raise ValueError("candidate_path is required for gqc-rxn-3c-gpu4pyscf")
            cand = json.loads(candidate_path.read_text(encoding="utf-8"))
            if "final_candidate" in cand:
                cand = cand["final_candidate"]
            elif "top_candidates" in cand:
                cand = cand["top_candidates"][0]

        for sp in panel:
            atoms = [
                (sym, (float(x), float(y), float(z)))
                for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
            ]
            orb_basis = str(cand["basis"]) if cand is not None else (basis or "def2-tzvpd")
            mol = gto.M(atom=atoms, basis=orb_basis, charge=0, spin=0, unit="Angstrom", verbose=0)
            z_arr = np.asarray(sp["atomic_numbers"], dtype=np.int64)
            coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR

            times = []
            energy = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                mf = gpu_rks.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
                mf.xc = "HYB_MGGA_XC_WB97M_V"
                if cand is not None:
                    # Native GPU B97M-RSH (no VV10) + D4 + SRB cost profile matches AOT GQC-Rxn-3c.
                    mf.do_nlc = lambda: False
                mf.grids.level = 3
                mf.conv_tol = 1.0e-9
                e_elec = float(mf.kernel())
                grad_obj = mf.nuc_grad_method()
                grad_obj.grid_response = True
                _g = grad_obj.kernel()
                if cand is not None:
                    from fractions import Fraction

                    d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
                    d4.set_param(
                        s6=1.0,
                        s8=float(Fraction(cand["d4_s8"])),
                        s9=1.0,
                        a1=float(cand["d4_a1"]),
                        a2=float(cand["d4_a2"]),
                    )
                    e_d4 = float(d4.get_dispersion(grad=True)["energy"])
                    e_srb = sum(
                        srb_energy_and_forces(
                            z_arr, coords_bohr, SRBParams(s_srb=float(Fraction(s)), eta=float(eta))
                        )[0]
                        for eta, s in cand["srb_weights"]
                        if float(Fraction(s)) != 0.0
                    )
                    energy = e_elec + e_d4 + e_srb
                else:
                    energy = e_elec
                times.append(time.perf_counter() - t0)
            rows.append(
                {
                    "species_id": sp["species_id"],
                    "n_atoms": len(sp["atomic_numbers"]),
                    "method": method,
                    "cold_seconds": times[0],
                    "warm_median_seconds": float(np.median(times[1:]))
                    if len(times) > 1
                    else times[0],
                    "samples_seconds": times,
                    "energy_hartree": energy,
                }
            )
    elif method == "wb97x-3c-gpu4pyscf":
        from gpu4pyscf.dft import rks as gpu_rks
        from pyscf import gto
        from pyscf.dispersion import dftd4

        from gqc_rxn.baselines import load_vdzp_basis_and_ecp

        if candidate_path is None:
            raise ValueError("Pass --candidate <path/to/vdzp_p11.nwchem> for wb97x-3c-gpu4pyscf")
        basis_dict, ecp_dict = load_vdzp_basis_and_ecp(candidate_path)
        for sp in panel:
            present = sorted(set(sp["symbols"]))
            atoms = [
                (sym, (float(x), float(y), float(z)))
                for sym, (x, y, z) in zip(sp["symbols"], sp["coords_angstrom"], strict=True)
            ]
            mol = gto.M(
                atom=atoms,
                basis={el: basis_dict[el] for el in present},
                ecp={el: ecp_dict[el] for el in present if el in ecp_dict},
                charge=0,
                spin=0,
                unit="Angstrom",
                verbose=0,
            )
            times = []
            energy = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                mf = gpu_rks.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
                mf.xc = "HYB_GGA_XC_WB97X_V"
                mf.do_nlc = lambda: False
                mf.grids.level = 3
                mf.conv_tol = 1.0e-9
                e_elec = float(mf.kernel())
                grad_obj = mf.nuc_grad_method()
                grad_obj.grid_response = True
                _g = grad_obj.kernel()
                d4 = dftd4.DFTD4Dispersion(mol, xc="wb97x-3c", atm=True)
                e_d4 = float(d4.get_dispersion(grad=True)["energy"])
                energy = e_elec + e_d4
                times.append(time.perf_counter() - t0)
            rows.append(
                {
                    "species_id": sp["species_id"],
                    "n_atoms": len(sp["atomic_numbers"]),
                    "method": method,
                    "cold_seconds": times[0],
                    "warm_median_seconds": float(np.median(times[1:]))
                    if len(times) > 1
                    else times[0],
                    "samples_seconds": times,
                    "energy_hartree": energy,
                }
            )
    else:
        raise ValueError(f"unknown timing method {method!r}")
    return rows


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 30-100 atom E+F timing curve.")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--method",
        choices=(
            "xtbloom-gfn2",
            "gxtb",
            "gqc-r2scan3c",
            "gqc-wb97mv-tzvpd",
            "gqc-rxn-3c-gpu4pyscf",
            "wb97mv-tzvpd-gpu4pyscf",
            "wb97x-3c-gpu4pyscf",
        ),
        required=True,
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--basis", default=None)
    parser.add_argument("--candidate", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    panel = select_timing_panel(bundle)
    rows = time_method_on_panel(
        panel,
        method=args.method,
        repeats=args.repeats,
        basis=args.basis,
        candidate_path=args.candidate,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"method": args.method, "rows": rows}, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    _cli()
