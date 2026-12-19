# GQC-Rxn-3c (`gqc-rxn`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

Official code, public PySCF/GPU4PySCF calculator interface, frozen datasets, benchmark manifests, discovery decision ledger, figure scripts, and unit tests for:

> **Human–AI analytical discovery of a 16-parameter periodic-table reaction density functional**  
> Longhan Shen, Tong Zhu\*, and Jinzhe Zeng\* (2026)  
> Preprint: `arXiv:submit/8555232` (announced Dec 2026)

---

## Overview

**GQC-Rxn-3c (v1.3)** is a deterministic, closed-form range-separated hybrid (RSH) composite meta-GGA density functional designed for chemical reactivity across the **72-element Karlsruhe `def2` periodic-table scope** (`H–La`, $Z = 1\text{--}57$, and `Hf–Rn`, $Z = 72\text{--}86$; $4f$ lanthanides `Ce–Lu` are explicitly guarded against silent ECP omission).

Key design properties:
- **Compact analytical form**: **16 continuously fitted exact rational parameters**, exact UEG/D4 limits ($c_{x,\mathrm{LR}}=c_{\mathrm{os},00}=s_6=s_9=1$, $c_{x,00}=9/10$), **5 fixed/grid-screened physical hyperparameters** ($\omega, c_{x,\mathrm{SR}}, a_1, a_2, \eta$), and **zero neural layers inside the SCF cycle**.
- **Coupled-cluster force supervision**: Jointly trained on main-group reaction energies, `DF-CCSD(T)/CBS(D,T)` reaction-path nuclear forces (`GQC-Rxn-CC300`), equilibrium zero-force anchors (`W4-17`), and a neutral H-atom energy norm via Cholesky-whitened implicit adjoint differentiation.
- **Parameter-reducing redesign**: Three physical failure-diagnosis cycles simplified rather than expanded the functional ($20 \to 17 \to 16$ free parameters), pairing selective heavy-atom diffuse shells (`ma-def2-svp-pol`), bounded periodic-group valence-count single-scale `1-SRB` ($Z_{\mathrm{val}}$), exact short-range exchange and opposite-spin UEG limits ($c_{x,00}=9/10$, $c_{\mathrm{os},00}=1$), and neutral H-atom gauge anchoring.
- **Physical boundedness & smoothness**: The degree $i+j \le 2$ short-range exchange enhancement factor satisfies $g_x(w, u) \in [0.881, 4.280]$ across the entire von Weizsäcker physically allowed domain $\tau_\sigma \ge \tau_{W,\sigma}$ ($[0.881, 7.170]$ on the formal coordinate rectangle), yielding $4.7\times$ lower quadrature-grid frequency jitter than M06-2X-D3(0)/def2-TZVP.

---

## Headline Benchmark Summary (Frozen v1.3)

All numbers below are reproducible directly from the archived JSON manifests in [`manifests/v13/`](manifests/v13/) and [`manifests/pub/`](manifests/pub/).

| Benchmark (Count / Metric) | r²SCAN-3c (+gCP) | ωB97X-3c | M06-2X-D3/TZVP | ωB97M-V/TZVPD | MACE-OMOL-0 | Skala-1.1/TZVP | **GQC-Rxn-3c (v1.3)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BH9 Held-Out Barriers** (518, MAE / RMSE, kcal/mol) | 7.62 / 8.92 | 2.61 / 3.63 | 1.83 / 2.49 | **1.55** / 2.07 | 2.18 / 5.46 | 2.56‡ / 4.04‡ | **1.82 / 2.37** |
| **GMTKN55-6 Barriers** (167, 6-set Mean MAE, kcal/mol) | 5.06 | 2.01 | 2.44 | 1.70 | 1.96 | **1.14** | **1.84** |
| **CYCLO70\_BH** (130, MAE / Max, kcal/mol) | 7.90 / 13.5 | 4.88 / 9.5 | 1.62 / 5.3 | **1.22** / 3.2 | 2.39 / 8.3 | 1.60 / 4.1 | **1.61 / 5.6** |
| **L7 Dispersion** (7, MAE / Max, kcal/mol) | 1.71 / 3.8 | 2.04 / 5.2 | 1.74 / 3.9 | 0.83 / 2.0 | 1.32 / 2.8 | 1.34 / 2.9 | **0.80 / 2.3** |
| **CC300 Forces** (415, Frame-Avg MAE / RMSE, mEh/bohr) | 3.37 / 4.61 | 3.55 / 5.37 | 3.42 / 5.37 | 2.92 / 4.64 | 2.88 / 4.31 | **2.23** / 3.43 | **2.52 / 3.94** |
| **W4-17-val Bonds** (211, All / 2nd-row MAD, pm) | 1.02 / 0.79 | 0.68‡ / 1.05‡ | 0.62‡ / 1.04‡ | 0.50 / 0.81 | 0.55 / 0.80 | **0.44‡** / 0.69‡ | **0.65 / 0.60** |
| **HMGB11 Heavy Bonds** (11, Period 3–6 MAD, pm) | 1.6† | 1.6† | — | — | — | — | **2.04** |
| **GMTKN55 55/55 WTMAD-2** (All / 7 Barriers, kcal/mol) | 7.50† / 15.34§ | 5.24¶ / 5.13¶ | 5.99 / 4.54 | **3.39 / 3.45** | 53.42¶ / 4.45¶ | 2.80† / 3.46† | **6.49 / 4.32** |
| **MOBH28 TM Barriers** (56, MAE / Max, kcal/mol) | 2.62 / 9.0 | 3.05 / 9.1 | 2.43 / 10.8 | 1.65 / 6.1 | 3.19 / 14.7 | 1.94‡ / 9.1 | **1.54 / 4.8** |
| **MOR41 Closed-Shell TM** (41, MAE / Max, kcal/mol) | 3.83 / 12.5 | 3.39 / 10.9 | 6.36 / 19.1 | **1.95** / 4.8 | 4.51 / 18.3 | 3.18‡ / 8.3 | **1.98 / 5.1** |
| **ROST61 Open-Shell TM** (61, MAE, kcal/mol) | **2.99** | 5.64 | 7.08 | 2.78† | 4.83 | 3.38† | **4.44** |
| **Prospective GSCDB137 Barriers** (Non-TRIP50 60 / Matched 158, kcal/mol) | 5.30 / 4.97 | 3.74 / 2.68 | 3.22 / 2.81 | **2.26 / 2.60** | 3.19 / 2.83 | — | **3.45 / 3.47** |
| **RTX 5090 E+F Wall Time** (45-atom, grid 2, s) | 16.59 | 18.23 | 44.46 | 118.71 | 0.072 | 173.75 | **23.21** |

> † Published reference values (`def2-QZVP` for Skala-1.1 GMTKN55/ROST59; `def2-QZVPP` for ωB97M-V ROST61; published r²SCAN-3c+gCP 55-set GMTKN55 & HMGB11 and ωB97X-3c HMGB11). ‡ Converged subset (Skala-1.1/def2-TZVP: 512/518 BH9 barriers, 56/58 W4-17, 46/56 MOBH28, 35/41 MOR41; ωB97X-3c and M06-2X-D3: 57/58 W4-17). § Official analytical gCP is included for r²SCAN-3c across every barrier, force, organic, W4-17 geometry, 12-TS Hessian, and transition-metal row; only the in-house GPU4PySCF GMTKN55 7-barrier WTMAD-2 (15.34) omits gCP (see Main Text Table 3 footnote b). ¶ Partial-coverage GMTKN55 subsets: ωB97X-3c covers 40 complete + 10 partial subsets (1,329 reactions; head-to-head 40-subset matched WTMAD-2 is 5.73 vs 7.08, 20–20 ties; see Main Text Table 3 footnote c), and MACE-OMOL-0 covers 54/55 subsets. All six DFT RTX 5090 E+F timings were measured inside the identical `GPU4PySCF 1.9.3 / PySCF 2.14.0` environment (`manifests/v13/rtx5090_timing_v13_unified_193.json`). Prospective GSCDB Matched 158 denotes the 158/160 barriers converged across all six methods (GQC-Rxn-3c skips one `TRIP50` UKS transition state, `13-TS`, excluding two barriers; all-160 baseline MAEs are in Table S10b). See Main Text Table 3 and Supplementary Tables S2–S13 for full statistics, paired bootstrap CIs, and subset-exclusion sensitivity audits.

---

## Quick Start (Zero-Compilation PySCF / GPU4PySCF Interface)

### Installation

```bash
git clone https://github.com/jinzhezenggroup/gqc-rxn-3c.git
cd gqc-rxn-3c
pip install -e ".[pyscf,dev]"
```

### Single-Point Energy, Analytic Forces, and Implicit Solvation

```python
from gqc_rxn.pyscf_plugin import evaluate_gqc_rxn3c

# Closed-shell (RKS) or open-shell (UKS) single-point energy + analytic forces (CPU PySCF)
res = evaluate_gqc_rxn3c(
    symbols=["O", "H", "H"],
    coords_angstrom=[
        [0.0, 0.0, 0.1173],
        [0.0, 0.7572, -0.4692],
        [0.0, -0.7572, -0.4692],
    ],
    charge=0,
    spin=0,
    grid_level=3,          # production benchmark grid (grid_level=2 for fast screening)
    compute_forces=True,   # analytic nuclear forces on CPU PySCF; GPU energies via use_gpu=True
    solvent_eps=78.355,    # optional implicit solvent (ddCOSMO on CPU, C-PCM on GPU4PySCF)
)
print(f"E = {res.energy_eh:.10f} Eh | converged = {res.converged} | F shape = {res.forces_eh_bohr.shape}")
```

> **Important notes on element scope & GPU forces**:
> 1. **72-element Karlsruhe `def2` guard**: `evaluate_gqc_rxn3c` supports `H–La` ($Z=1\text{--}57$) and `Hf–Rn` ($Z=72\text{--}86$) with `ma-def2-svp-pol` (`def2-svp` on H, `ma-def2-svp` on $Z \ge 2$), `def2-universal-jkfit`, and `def2-ECP` ($Z \ge 37$). Passing $4f$ lanthanides (`Ce–Lu`, $Z=58\text{--}71$) raises an explicit `ValueError` rather than silently running an unphysical all-electron calculation.
> 2. **GPU force guard**: `evaluate_gqc_rxn3c(..., use_gpu=True)` accelerates SCF energies (including `C-PCM` solvation) on `gpu4pyscf`, whereas `use_gpu=True, compute_forces=True` intentionally raises `NotImplementedError` because upstream `gpu4pyscf.grad` instantiates a fresh `NumInt()` inside `get_exc_full_response` (`grid_response=True`) that drops instance-level custom XC callbacks. Use `use_gpu=False` (CPU PySCF), the standalone class-scoped compiled FP64 CUDA/NVRTC benchmark script ([`scripts/benchmark_gpu4pyscf_v13_forces.py`](scripts/benchmark_gpu4pyscf_v13_forces.py) / [`manifests/v13/pyscf_parity_v13.json`](manifests/v13/pyscf_parity_v13.json)), or native CUDA kernels in [GenerativeQC](https://github.com/njzjz/GenerativeQC) for analytic forces.

---

## Frozen v1.3 Exact Rational Specification

Canonical frozen manifest: [`manifests/v13/gqc_rxn_3c_v13_frozen.json`](manifests/v13/gqc_rxn_3c_v13_frozen.json) (frozen 2026-12-11, commit `8fdb3d3`).

| Component | Parameter $(i, j) = (\mathrm{pow}_w, \mathrm{pow}_u)$ | Exact Rational Value | Decimal |
| :--- | :--- | :--- | :---: |
| **Fixed/screened hyperparameters (5)** | $\omega,\; c_{x,\mathrm{SR}},\; a_1,\; a_2,\; \eta$ | `3/10, 1/10, 9/20, 9/2, 9/2` | `0.30, 0.10, 0.45, 4.50, 4.50` |
| **Fixed UEG / D4 constraints** | $c_{x,\mathrm{LR}},\; c_{x,00},\; c_{\mathrm{os},00},\; s_6,\; s_9$ | `1, 9/10, 1, 1, 1` | `1.00, 0.90, 1.00, 1.00, 1.00` |
| **Inherited B97M coordinate scales (3)** | $\gamma_x,\; \gamma_{\mathrm{ss}},\; \gamma_{\mathrm{os}}$ | `1/250, 1/5, 3/500` | `0.004, 0.200, 0.006` |
| **Short-range exchange (5 fitted)** | $c_{x,01},\; c_{x,10},\; c_{x,11},\; c_{x,20},\; c_{x,02}$ | `1944/961, -3/19, 1114/695, 210/649, 57/23` | `+2.0229, -0.1579, +1.6029, +0.3236, +2.4783` |
| **Same-spin correlation (5 fitted)** | $c_{\mathrm{ss},00},\; c_{\mathrm{ss},01},\; c_{\mathrm{ss},10},\; c_{\mathrm{ss},20},\; c_{\mathrm{ss},02}$ | `57/839, 157/53, -1057/209, -4009/673, -1748/401` | `+0.0679, +2.9623, -5.0574, -5.9569, -4.3591` |
| **Opposite-spin correlation (4 fitted)** | $c_{\mathrm{os},01},\; c_{\mathrm{os},10},\; c_{\mathrm{os},20},\; c_{\mathrm{os},02}$ | `-1037/492, 2792/951, 491/132, 386/645` | `-2.1077, +2.9359, +3.7197, +0.5984` |
| **DFT-D4 dispersion (1 fitted)** | $s_8$ | `217/771` | `0.281453` |
| **Valence-count 1-SRB (1 fitted)** | $s_1$ (`z_mode="z_val"`, `z_exp=1.0`, $\eta=9/2$) | `5171/523000` | `0.00988719` |

---

## Repository Structure & Data Archive

```text
gqc-rxn-3c/
├── src/gqc_rxn/
│   ├── pyscf_plugin.py             # Public PySCF/GPU4PySCF calculator + 72-element & GPU-force guards
│   ├── rxn3c_model.py              # Exact rational XC, Gill–Toulouse erf, PW92 spin split, Z_val 1-SRB
│   ├── m1_screen.py                # Step-1 fixed-density bounded Ridge & PySCF builder
│   ├── m2_adjoint.py               # Step-2 Cholesky-whitened directional finite-difference CPKS adjoint
│   ├── cc300.py                    # DF-CCSD(T)/CBS(D,T) (cc-pVDZ/TZ-JKFIT) reference pipeline
│   ├── cc300_unified_audit.py      # Unified atom-pooled & frame-averaged CC300 force audit
│   ├── pub_hessian_bench.py        # 12-TS Eckart-projected (3N-5 / 3N-6) Hessian & smoothness audit
│   └── pub_*.py                    # Benchmark runners (GMTKN55, W4-17, HMGB11, Dip146/Pol130, TM, Ni(III))
├── datasets/frozen/
│   ├── benchmark_bundle_2026-12-04-v1.json    # Frozen 2,997-species / 2,291-reaction split bundle
│   ├── cc300_irc_geometries_2026-12-04-v1.json # Complete 300-path (1,500-frame) GQC-Rxn-CC300 geometries
│   └── cc300_cbs_labels_2026-12-05-v1.json     # Complete 1,500-frame DF-CCSD(T)/CBS(D,T) E & F labels
├── manifests/
│   ├── v13/                        # All frozen v1.3 benchmark, bootstrap, prospective, ablation & parity JSONs
│   └── pub/                        # External baseline manifests & autonomous_discovery_ledger.json
├── scripts/
│   ├── benchmark_gpu4pyscf_v13_forces.py        # GPU4PySCF CUDA/NVRTC force-parity & timing script
│   ├── benchmark_gpu4pyscf_193_all_baselines.py # Unified same-version GPU4PySCF 1.9.3 timing across all 6 DFT methods
│   └── run_trip50_gpu_audit_v13.py              # RTX 5090 TRIP50-BH electronic-state & Si 31-35 physical diagnosis audit
├── paper/
│   ├── generate_fig1_ncs_poetic.py # Main Text Figure 1 generator
│   ├── generate_nature_draft_figures.py # Main Text Figure 2 generator (von Weizsäcker physical domain)
│   └── generate_figures.py         # Main Text Figures 3–6 generator
├── docs/                           # Historical Stage-I Design RFC & v1.0 milestone archive
├── tests/                          # Automated pytest unit tests (72+ passing tests)
├── LICENSE                         # MIT License
└── pyproject.toml
```

### Key Reproducibility Manifests (`manifests/v13/` & `manifests/pub/`)

- **Discovery provenance & search budget**: [`manifests/pub/autonomous_discovery_ledger.json`](manifests/pub/autonomous_discovery_ledger.json)
- **Force-supervision 2×2 ablation**: [`manifests/v13/ablation_v13_factorial_2x2.json`](manifests/v13/ablation_v13_factorial_2x2.json) and [`manifests/v13/ablation_v13_model_a_locked_box.json`](manifests/v13/ablation_v13_model_a_locked_box.json)
- **Post-freeze prospective blind barriers (160 barriers)**: [`manifests/v13/prospective_blind_gscdb_barriers_v13.json`](manifests/v13/prospective_blind_gscdb_barriers_v13.json)
- **Paired cluster-bootstrap 95% CIs (100k resamples)**: [`manifests/v13/statistical_audit_bootstrap_v13.json`](manifests/v13/statistical_audit_bootstrap_v13.json)
- **Unified CC300 force aggregation**: [`manifests/v13/cc300_unified_aggregation_v13.json`](manifests/v13/cc300_unified_aggregation_v13.json)
- **BH9 3D-RMSD overlap, H-atom decomposition & r²SCAN-3c+gCP audits**: [`manifests/v13/review_remediation_audits_v13.json`](manifests/v13/review_remediation_audits_v13.json)
- **Unified GPU4PySCF 1.9.3 RTX 5090 timings & CPU/GPU parity**: [`manifests/v13/rtx5090_timing_v13_unified_193.json`](manifests/v13/rtx5090_timing_v13_unified_193.json) and [`manifests/v13/pyscf_parity_v13.json`](manifests/v13/pyscf_parity_v13.json)
- **Official r²SCAN-3c (+gCP) W4-17 & 12-TS Hessians**: [`manifests/v13/w417_r2scan3c_gcp_v13.json`](manifests/v13/w417_r2scan3c_gcp_v13.json) and [`manifests/v13/hessian_r2scan3c_gcp_v13.json`](manifests/v13/hessian_r2scan3c_gcp_v13.json)
- **TRIP50-BH electronic-state & Si 31–35 physical diagnosis**: [`manifests/v13/trip50_7rxn_stability_audit_v13.json`](manifests/v13/trip50_7rxn_stability_audit_v13.json) and [`manifests/v13/trip50_si31_35_diagnosis_v13.json`](manifests/v13/trip50_si31_35_diagnosis_v13.json)
- **Complete 55-subset GMTKN55 & 12-TS Hessians/optimizations**: [`manifests/v13/gmtkn55_hrn_55set_v13.json`](manifests/v13/gmtkn55_hrn_55set_v13.json), [`manifests/v13/hessian_v13_corrected.json`](manifests/v13/hessian_v13_corrected.json), and [`manifests/v13/ts12_opt_v13.json`](manifests/v13/ts12_opt_v13.json)

---

## Testing, Linting & Figure Reproduction

```bash
# Lint & format checks
ruff check src tests
ruff format --check src tests

# Run automated test suite
PYTHONPATH=src pytest -q

# Regenerate all 6 manuscript figures directly from archived JSON manifests
python paper/generate_fig1_ncs_poetic.py
python -c "import paper.generate_nature_draft_figures as nf; nf.make_nat_fig2()"
python paper/generate_figures.py
```

---

## Citation

If you use **GQC-Rxn-3c** or the **GQC-Rxn-CC300** dataset in your research, please cite:

```bibtex
@misc{shen2026gqcrxn3c,
  title  = {Human--AI analytical discovery of a 16-parameter periodic-table reaction density functional},
  author = {Shen, Longhan and Zhu, Tong and Zeng, Jinzhe},
  year   = {2026},
  note   = {Preprint (arXiv:submit/8555232); code and data at https://github.com/jinzhezenggroup/gqc-rxn-3c},
}
```

## License

This repository is released under the [MIT License](LICENSE). Native CUDA electronic-structure kernels live in [GenerativeQC](https://github.com/njzjz/GenerativeQC).
