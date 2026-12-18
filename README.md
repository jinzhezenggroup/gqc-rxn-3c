# GQC-Rxn-3c (`gqc-rxn`)

Companion code, public PySCF/GPU4PySCF interface, unit tests, figure scripts, and archived benchmark manifests for **GQC-Rxn-3c (v1.3)**—a 16-parameter analytical range-separated hybrid composite density functional for chemical reactivity across the 72-element Karlsruhe `def2` periodic-table scope (`H–La`, `Z = 1–57`, and `Hf–Rn`, `Z = 72–86`; 4f lanthanides `Ce–Lu` are explicitly guarded against silent ECP omission).

## Quick Start (Drop-In PySCF / GPU4PySCF Evaluation)

```bash
pip install -e ".[pyscf,dev]"
```

```python
from gqc_rxn.pyscf_plugin import evaluate_gqc_rxn3c

# Closed-shell or open-shell single-point energy + analytic forces (CPU PySCF)
res = evaluate_gqc_rxn3c(
    symbols=["O", "H", "H"],
    coords_angstrom=[[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
    charge=0,
    spin=0,
    grid_level=3,          # production benchmark grid (grid_level=2 for fast screening)
    compute_forces=True,   # analytic nuclear forces on CPU PySCF; GPU energies via use_gpu=True
    solvent_eps=78.355,    # optional implicit solvent (ddCOSMO on CPU, C-PCM on GPU4PySCF)
)
print(res.energy_eh, res.converged, res.forces_eh_bohr.shape)
```

> **Note on GPU forces**: `evaluate_gqc_rxn3c(..., use_gpu=True)` accelerates SCF energies (including C-PCM) on GPU4PySCF, whereas `use_gpu=True, compute_forces=True` raises `NotImplementedError` because GPU4PySCF's `get_exc_full_response` instantiates a fresh `NumInt` that ignores instance-level custom XC hooks. Use `use_gpu=False` (CPU PySCF) or native CUDA kernels in [GenerativeQC](https://github.com/njzjz/GenerativeQC) for analytic forces.

## Frozen v1.3 Specification Summary

- **Orbital / auxiliary / ECP**: `ma-def2-svp-pol` (`def2-svp` on H, `ma-def2-svp` on `Z >= 2`) + `def2-universal-jkfit` + Karlsruhe `def2-ECP` (`Z >= 37`, 72 elements `H–La` and `Hf–Rn`).
- **Functional form**: Range-separated hybrid meta-GGA (`omega = 3/10 bohr^-1`, `c_x_sr = 1/10`, `c_x_lr = 1`, exact short-range exchange UEG `c_x,00 = 9/10`, exact opposite-spin UEG `c_os,00 = 1`, polynomial degree `i + j <= 2`, 14 fitted semilocal rationals) + DFT-D4 (`s6 = s9 = 1`, `a1 = 9/20`, `a2 = 9/2`, fitted `s8 = 217/771`) + monotonic `Z_val` single-scale 1-SRB (`eta = 9/2`, `z_exp = 1`, fitted `s1 = 5171/523000`).
- **Exact frozen manifest**: [`manifests/v13/gqc_rxn_3c_v13_frozen.json`](manifests/v13/gqc_rxn_3c_v13_frozen.json) (frozen 2026-12-11, commit `8fdb3d3`).

## Repository Layout

```text
gqc-rxn/
├── src/gqc_rxn/
│   ├── pyscf_plugin.py             # Public PySCF/GPU4PySCF calculator + 72-element & GPU-force guards
│   ├── rxn3c_model.py              # Exact rational XC, Gill–Toulouse erf, PW92 spin split, 1-SRB, def2 scope
│   ├── m1_screen.py                # Step-1 fixed-density bounded Ridge & PySCF calculator builder
│   ├── m2_adjoint.py               # Step-2 Cholesky-whitened directional finite-difference CPKS adjoint
│   ├── cc300_unified_audit.py      # Unified atom-pooled & frame-averaged CC300 force audit
│   ├── pub_hessian_bench.py        # 12-TS Eckart-projected (3N-5 / 3N-6) Hessian & smoothness audit
│   └── pub_*.py                    # Benchmark runners (GMTKN55, W4-17, HMGB11, Dip146/Pol130, TM, Ni(III))
├── manifests/
│   ├── v13/                        # All frozen v1.3 benchmark, bootstrap, prospective, ablation & parity JSONs
│   └── pub/                        # Baseline manifests & autonomous_discovery_ledger.json
├── paper/                          # Publication figure generation scripts and outputs
├── tests/                          # Automated pytest unit test suite
└── pyproject.toml
```

## Running Tests & Linting

```bash
ruff check src tests
ruff format --check src tests
PYTHONPATH=src pytest -q
```
