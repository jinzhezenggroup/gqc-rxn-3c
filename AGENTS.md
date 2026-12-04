# AGENTS.md — Engineering Rules for `gqc-rxn`

This repository implements the reaction dataset pipelines, GPU `DF-CCSD(T)/CBS` label generation, two-step parameter fitting, and benchmark evaluation defined in [`docs/design-rfc.md`](docs/design-rfc.md).

## 1. Repository Boundary & Ownership

- **Never reimplement electronic-structure kernels here.** All integrals, DFT grids, SCF solvers, `COSX`/`DF-JK`, `D4`/`gCP`, CPKS response (`implicit_response`), and AOT-compiled methods live in `GenerativeQC` (`~/codes/qc`) and are invoked via public `generativeqc` / `generativeqc.extensions` interfaces.
- Upstream compiler or `MethodIR` extensions (e.g., range-separated `MethodIR` support, built-in `gqc-rxn-3c-rks`/`gqc-rxn-3c-uks` registration, Stage 2 `integral.expr.Graph` lowering) must be landed in `~/codes/qc` following its Promotion Gates.

## 2. Four Non-Negotiable Engineering Disciplines

1. **Packaged & tested from Day 1**: Keep all logic in `src/gqc_rxn/` with `pytest` tests in `tests/`. Never rely on ad-hoc `audit_*.py` scripts or hardcoded SHA-256 locks to substitute for tests.
2. **Pragmatic numerical tolerances matched to model accuracy**: Use `GenerativeQC`'s validated production grid/SCF settings (cross-engine force agreement `~5e-5 Eh/bohr`). Do not introduce `1e-6 Eh/bohr` unpruned-grid gates that block valid reference trajectories.
3. **Compact versioned storage**: Store benchmark and trajectory datasets in single versioned Parquet/HDF5 bundles plus compact JSON metric summaries. Never generate hundreds of thousands of loose files.
4. **Chemistry metrics decide**: Keep or discard changes strictly by validation reaction-barrier MAE, TS/path force RMSE, SCF convergence rate, and end-to-end GPU runtime. Do not spend more than one workday chasing extreme high-order smoothness on an isolated pathological geometry.

## 3. Physical & Scientific Invariants

- **Exact rational identity**: Functional coefficients must use exact `Fraction` / rational strings—never approximate floats—so `MethodIR.identity` and compile caches remain deterministic.
- **Zero-leakage reaction-family splits**: Train/val/blind splits must be grouped by atom-mapped reaction-center bond-change topology and substrate scaffold. Reverse reactions, IRC frames, and spin-state variants of the same reaction must stay in the same split.
- **Blind-test lock**: The held-out 60% BH9 families and 100% GMTKN55 reaction-barrier subsets are single-shot evaluation sets. Never inspect their per-reaction errors during hyperparameter search or model selection.
- **Explicit RKS vs UKS reporting**: Use `rks` for closed-shell polar/concerted reactions and `uks` for radical or pre-flagged homolytic paths. Always report RKS and UKS metrics and SCF convergence rates separately.
- **No black-box NN in SCF**: Do not add PyTorch/MLP/GNN grid evaluation inside SCF iterations.

## 4. GPU Execution

- Run all real-GPU workloads (baselines, `DF-CCSD(T)/CBS` labeling, GPU batched SCF/CPKS training, RTX 5090 timing) via Slurm `srun` with an explicit finite `--time` and without modifying `CUDA_VISIBLE_DEVICES`.
