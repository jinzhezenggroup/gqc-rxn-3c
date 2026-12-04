# gqc-rxn

Reaction-specialized compiled functionals and fast composite DFT built on **GenerativeQC** (`~/codes/qc`, `arXiv:2611.24744`) and benchmarked against **xTBloom** (`~/codes/xtbloom`), `g-xTB`, `r2SCAN-3c`, and `ωB97M-V/def2-TZVPD`.

> Full technical specification: [`docs/design-rfc.md`](docs/design-rfc.md) (synced from Design RFC v1.0, 2026-12-04).

## Architecture & Two-Stage Gated Strategy

`gqc-rxn` decouples reaction dataset pipelines, GPU `DF-CCSD(T)/CBS` label generation, parameter fitting, and benchmark evaluation from the `GenerativeQC` compiler/runtime repository (`~/codes/qc`):

1. **Stage 1 — `GQC-Rxn-3c`** (zero compiler-backend rewrite):
   Range-separated exact exchange (`COSX`/`DF-JK`) + compact reaction-polarized basis (`def2-mSVP` / `def2-mTZVPP`) + audited low-order mGGA/B97 expansion + `D4`/`rVV10` + `gCP`/`SRB`.
2. **Stage 2 — `GQC-Rxn-XC`** (conditional gate only):
   Triggered **only** if frozen `GQC-Rxn-3c` leaves irreducible open-shell / bond-stretching / SIE residuals (`> 2.0 kcal/mol` on `RSE43`/`SIE4x4`/`BH76`). Compiles a physically constrained rational Padé enhancement factor (`<= 12` free parameters) through `GenerativeQC`'s `integral.expr.Graph` into native CPU/CUDA kernels.

## Phase-1 Scope & Quantitative Targets

- **Elements (11 main-group core)**: `H, B, C, N, O, F, Si, P, S, Cl, Br`
- **Reaction barriers**: Held-out BH9 MAE `<= 1.8 kcal/mol`; GMTKN55 barrier subsets within `<= 0.4 kcal/mol` of triple-zeta RSH
- **Path forces & TS geometry**: Path nuclear force RMSE `<= 0.0025 Eh/bohr`; TS saddle optimization convergence with unique imaginary frequency `>= 95%`
- **Throughput & robustness**: `15x–50x` speedup over `ωB97M-V/def2-TZVPD` on RTX 5090 (`30–100` atoms, E+F); default SCF convergence `>= 99.5%` (RKS and UKS tracked separately)

## Repository Layout

```text
gqc-rxn/
├── AGENTS.md                  # Engineering disciplines & agent workflow rules
├── docs/
│   └── design-rfc.md          # Design RFC v1.0 specification & milestones M0–M4
├── src/gqc_rxn/
│   ├── constants.py           # Phase-1 elements, unit conversions, gate thresholds
│   ├── constraints.py         # Exact Fraction normalization & Stage-2 physical limits
│   ├── gates.py               # Machine-checkable M1/M2/Stage-2 gate evaluators
│   ├── spec.py                # Deterministic GQC-Rxn-3c method candidate schema
│   └── splits.py              # Zero-leakage reaction-family split manifest & verifier
├── tests/                     # Day-1 pytest suite for invariants and gates
└── pyproject.toml
```

## Quick Start

```bash
pip install -e ".[dev]"
ruff check src tests
pytest
```

## Milestones

| Milestone | Window | Core Deliverable |
| --- | --- | --- |
| **M0** | Week 1 | Repo & pytest setup, zero-leakage split freeze, 4 baselines on RTX 5090, `GQC-Rxn-CC300` GPU `DF-CCSD(T)/CBS` labeling |
| **M1** | Weeks 2–3 | `GQC-Rxn-3c` candidate plumbing + fixed-density bounded ridge pre-screening + Top-3 SCF replay |
| **M2** | Weeks 4–5 | Self-consistent CPKS adjoint force fine-tuning + 50-TS saddle optimization & Hessian validation |
| **M3** | Weeks 6–7 | Residual diagnostics & conditional `GQC-Rxn-XC` rational symbolic compilation |
| **M4** | Week 8 | AOT promotion into `GenerativeQC` + single-shot unsealing of 60% BH9 and 100% GMTKN55 blind sets |
