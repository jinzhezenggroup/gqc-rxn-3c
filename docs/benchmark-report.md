# GQC-Rxn-3c Benchmark Report (v1.0 Single-Shot Blind-Test Archive)

> **Historical Archive Notice**: This document preserves the original **Stage-I v1.0** milestone report (2026-12-06, 20 parameters, 11 elements). For the final frozen **GQC-Rxn-3c (v1.3)** 16-parameter periodic-table functional (72 elements `H–La, Hf–Rn`), see [`README.md`](../README.md) and [`manifests/v13/`](../manifests/v13/).

> **Date**: 2026-12-06  
> **Repository**: [`njzjz/gqc-rxn`](https://github.com/njzjz/gqc-rxn) (`main`) | Upstream AOT Engine: [`GenerativeQC`](https://github.com/njzjz/qc) (`feat/gqc-rxn-3c-rsh-method-ir @ 6a3b35d652`)  
> **Frozen Bundle**: `benchmark_bundle_2026-12-04-v1.json` (`2,997` unique Phase-1 main-group species; canonical blind-partition lock SHA-256 `7a83abe3def8c19daa57d58ff74594829b28f291d4534cd4be032706d626d947`)  
> **CC300 Reference Archive**: `gqc_rxn_cc300_cbs_2026-12-04-v1.json` (`300/300` paths, `1,500/1,500` frames, `DF-CCSD(T)/CBS(D,T)` energies + analytic Cartesian forces, SHA-256 `f7043cbf01456ba2d2d450da3f62307b4b5b726ed898f9738787bcf4f8884929`)

---

## 1. Executive Summary

`GQC-Rxn-3c` is a reaction-specialized, AOT-compiled range-separated hybrid composite meta-GGA method (`def2-SVP` + `DF-RSH` + `DFT-D4` + 4-scale pairwise `SRB`, 20 continuous free parameters stored as exact rational `Fraction` values) targeting the 11 Phase-1 main-group elements (`H, B, C, N, O, F, Si, P, S, Cl, Br`) inside `GenerativeQC`.

After freezing the method strictly on zero-leakage training/validation splits and completing all 6 upstream `GenerativeQC` native AOT Promotion Gates (`manifests/m4/m4_promotion_gates.json`), **one single-shot unsealed blind-test evaluation** (`manifests/m4/m4_blind_eval_final.json`) was executed across **944 sealed reactions (1,273 unique species)** and **415 sealed `DF-CCSD(T)/CBS` reaction-path frames**:

- **100.0% Blind SCF Convergence**: **RKS `870 / 870` (100.0%)**, **UKS `403 / 403` (100.0%)**, **CC300 blind `415 / 415` (100.0%)**.
- **Sealed 60% BH9 Reaction Barriers (`518` barriers)**: **`2.11 kcal/mol` MAE** (**RKS `2.10`**, **UKS `2.13`**) — reducing error by **`72.3%` vs `r2SCAN-3c` (`7.62`)**, **`46.5%` vs `g-xTB v2.0.1` (`3.95`)**, and **`19.2%` vs Grimme's `ωB97X-3c` (`2.61`; `-36.7%` on RKS `3.31 → 2.10`)**.
- **Zero-Shot 100% GMTKN55 Reaction-Barrier Subsets (`167` barriers across 6 subsets)**:
  - Beats `ωB97X-3c` on **`BHPERI` (`1.86` vs `2.57`, `-27.4%`)**, **`PX13` (`1.99` vs `2.33`, also beating `ωB97M-V/def2-TZVPD` `3.26`)**, and **`INV24` (`2.05` vs `2.25`)**.
  - Unweighted 6-subset mean MAE = **`2.28 kcal/mol`** (`-53.9%` vs `r2SCAN-3c` `4.94`, `-57.2%` vs `g-xTB` `5.32`, within `0.27 kcal/mol` of `ωB97X-3c` `2.01` despite `def2-SVP` lacking diffuse functions for the 20 anionic $\text{S}_\text{N}2$ barriers in `BH76::rks`).
- **Sealed 30% `GQC-Rxn-CC300` Path Forces (`415/415` frames)**: Force MAE = **`0.001716 Eh/bohr`**, RMSE = **`0.003204 Eh/bohr`** (`R: 0.00210`, `P: 0.00226`, `pre_TS: 0.00243`, `post_TS: 0.00243`, `TS: 0.00548 Eh/bohr`).
- **50-TS P-RFO Saddle-Point & Unique-Imaginary-Frequency Audit (`manifests/m2/m2_50ts_benchmark.json`)**: **`50 / 50` (100.0%) converged**, **`46 / 50` (92.0%) unique imaginary frequency** (**RKS `38/40` = 95.0%**, **UKS `8/10` = 80.0%**), median heavy-atom RMSD **`0.0302 Å`**.
- **Native Zero-Callback RTX 5090 Throughput (`manifests/m4/m4_promotion_gates.json`)**: `C10H22 (32a) 8.42 s`, `C15H32 (47a) 12.14 s` (**`4.16×` faster than `ωB97X-3c`**, **`20.3×` faster than `ωB97M-V/def2-TZVPD`**), `C20H42 (62a) 20.66 s`, `C31H64 (95a) 58.50 s`, `C33H68 (101a) 80.17 s`; CPU/CUDA parity `1.49e-11 Eh` / `4.37e-11 Eh/bohr` (RKS) and `3.10e-7 Eh` / `1.60e-6 Eh/bohr` (UKS).

---

## 2. Method Definition & Exact Rational Parameters

`GQC-Rxn-3c` combines `def2-SVP` (with `def2-universal-jkfit` density fitting), range-separated exact exchange ($\omega = 3/10\ \text{bohr}^{-1}$, $c_{x,\text{SR}} = 1/10$, $c_{x,\text{LR}} = 1$), a bounded low-order ($i+j \le 2$) B97M/ωB97M-style short-range mGGA exchange + Stoll spin-resolved PW92 mGGA correlation functional, charge-dependent `DFT-D4` ($s_6=1, s_9=1, a_1=0.45, a_2=4.5$), and a 4-scale pairwise short-range basis correction (`SRB`, $\eta \in \{2.0, 3.5, 4.5, 5.5\}$ with Pyykkö covalent radii):

$$E_{\text{Rxn-3c}} = E_{\text{nuc}} + \mathrm{Tr}(D h) + \frac{1}{2}\mathrm{Tr}(D J) + \frac{1}{10} E_x^{\text{HF,SR}}(\omega) + E_x^{\text{HF,LR}}(\omega) + E_{x,\text{SR}}^{\text{mGGA}} + E_c^{\text{mGGA}} + E_{\text{disp}}^{\text{D4}} + E_{\text{SRB}}$$

$$E_{\text{SRB}} = -\sum_{m=1}^{4} s_{\text{SRB},m} \sum_{A<B} (Z_A Z_B)^{3/2} \exp\!\left[-\eta_m \left(\frac{R_{AB}}{R_{0,A} + R_{0,B}}\right)^{3/2}\right]$$

**Frozen Exact Rational Parameters** (`manifests/m2/m2_step_b_balanced.json`):
- `omega = 3/10`, `c_x_sr = 1/10`, `c_x_lr = 1`, `d4_a1 = 0.45`, `d4_a2 = 4.5`, `d4_s8 = 1293/446`
- `c_x` ($\{(0,0),(0,1),(1,0),(1,1),(2,0),(0,2)\}$): `["9/10", "70/409", "-136/965", "-486/763", "151/296", "3/1"]` (exact UEG constraint $c_{x,00} = 1 - c_{x,\text{SR}} = 9/10$)
- `c_ss` ($\{(0,0),(0,1),(1,0),(2,0),(0,2)\}$): `["2116/739", "203/477", "-1887/316", "-2896/959", "259/967"]`
- `c_os` ($\{(0,0),(0,1),(1,0),(2,0),(0,2)\}$): `["584/399", "-996/353", "2994/743", "-191/533", "353/78"]`
- `srb_weights`: `[(2.0, "-23/452000"), (3.5, "27/26920"), (4.5, "-373/192250"), (5.5, "47/49150")]`
- `GenerativeQC` `MethodIR.identity` (exact match between extension and built-in AOT):
  - `gqc-rxn-3c-rks` (`unpolarized`): `27ee723c8e2f6223baab30107f7dc9745f0fe691ffa680b23b895896993a2f80`
  - `gqc-rxn-3c-uks` (`polarized`): `67b8456b6b460a06abcfcc7eb22e9aa35717aac1d788e3e218c0460054de3265`

---

## 3. Single-Shot Sealed Blind-Test Results (`manifests/m4/m4_blind_eval_final.json`)

All 6 methods were evaluated on the identical Phase-1 sealed blind partition (`blind_partition_sha256 = 7a83abe3def8c19daa57d58ff74594829b28f291d4534cd4be032706d626d947`, 944 reactions, 1,273 species; MAE in kcal/mol, MD in parentheses where noted):

| Sealed Blind Benchmark (Count) | `GFN2-xTB` | `g-xTB v2.0.1` | `r2SCAN-3c` | `ωB97X-3c` | **`GQC-Rxn-3c` (Ours)** | `ωB97M-V/def2-TZVPD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BH9 Blind Barriers — All (518)** | 11.14 | 3.95 | 7.62 | 2.61 | **2.11** (`MD -0.52`) | 1.55 |
| **BH9 Blind Barriers — RKS (278)** | 10.47 | 2.74 | 7.98 | 3.31 | **2.10** (`MD -0.05`) | 1.45 |
| **BH9 Blind Barriers — UKS (240)** | 11.92 | 5.34 | 7.20 | 1.80 | **2.13** (`MD -1.07`) | 1.66 |
| **BH9 Blind Reaction Energies (259)** | 9.14 | 3.90 | 2.64 | 2.56 | **2.68** (`MD -0.31`) | 1.43 |
| **GMTKN55 `BHPERI` (26, RKS)** | 10.24 | 4.34 | 4.97 | 2.57 | **1.86** (`MD +1.70`) | 1.06 |
| **GMTKN55 `PX13` (13, RKS)** | 2.74 | 4.54 | 6.60 | 2.33 | **1.99** (`MD -1.62`) | 3.26 |
| **GMTKN55 `INV24` (24, RKS)** | 3.32 | 3.06 | 1.34 | 2.25 | **2.05** (`MD -0.54`) | 1.26 |
| **GMTKN55 `BHDIV10` (10, RKS)** | 8.12 | 3.69 | 5.26 | 1.08 | **2.06** (`MD +0.79`) | 1.36 |
| **GMTKN55 `WCPT18` (18, RKS)** | 3.84 | 3.13 | 4.49 | 1.81 | **2.19** (`MD -0.62`) | 1.79 |
| **GMTKN55 `BH76` — All (76)** | 14.57 | 13.19 | 7.00 | 2.03 | **3.52** (`MD -2.17`) | 1.46 |
| &emsp;↳ `BH76::uks` (56, neutral H-transfer) | 16.77 | 16.99 | 6.57 | 1.90 | **2.38** (`MD -0.93`) | 1.75 |
| &emsp;↳ `BH76::rks` (20, mostly anionic $\text{S}_\text{N}2$) | 8.41 | 2.53 | 8.22 | 2.42 | **6.70** (`MD -5.63`) | 0.64 |
| **GMTKN55 6-Subset Unweighted Mean** | 7.14 | 5.32 | 4.94 | 2.01 | **2.28** | 1.70 |
| **Blind SCF Convergence (RKS / UKS)** | 100% / 100% | 100% / 100% | 99.96% / 99.60% | 100% / 100% | **100.0% (870/870) / 100.0% (403/403)** | 100% / 100% |

### Sealed 30% `GQC-Rxn-CC300` Blind Reaction-Path Forces (`83` Paths, `415/415` Frames Converged)

| Metric / IRC Frame Role | Count | `GQC-Rxn-3c` Value |
| :--- | :---: | :---: |
| **Overall Blind Force MAE** | 415 | **`0.001716 Eh/bohr`** |
| **Overall Blind Force RMSE** | 415 | **`0.003204 Eh/bohr`** |
| `R` (Reactant) Force RMSE | 83 | `0.002103 Eh/bohr` |
| `P` (Product) Force RMSE | 83 | `0.002255 Eh/bohr` |
| `pre_TS` Force RMSE | 83 | `0.002432 Eh/bohr` |
| `post_TS` Force RMSE | 83 | `0.002425 Eh/bohr` |
| `TS` (Transition State) Force RMSE | 83 | `0.005478 Eh/bohr` |
| **Blind CC300 Path Barriers (fwd + rev)** | 166 | MAE **`3.5366 kcal/mol`** (`RMSE 5.0447`, `MD +3.1118`) |

---

## 4. Validation Benchmarks, Ablations & Stage-2 Gate Verdict

### 4.1 Validation Non-Regression Anchors & Step-B Progression (MAE in kcal/mol)

| Method | RKS / UKS Conv | BH9 Val All | BH9 Val RKS | BH9 Val UKS | S66x8 Val | W4-17 Val | RSE43 Val | SIE4x4 Val | `CC300-Val` Force RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GFN2-xTB` | 100% / 100% | 12.16 | 12.93 | 11.10 | 0.662 | 51.24 | 3.73 | 30.55 | — |
| `g-xTB v2.0.1` | 100% / 100% | 4.16 | 3.38 | 5.24 | 0.337 | 110.62 | 1.43 | 15.08 | — |
| `r2SCAN-3c` | 99.96% / 99.60% | 9.03 | 9.59 | 8.20 | 0.226 | 5.39 | 0.75 | 22.29 | — |
| `ωB97X-3c` | 100% / 100% | 3.74 | 4.03 | 3.32 | 0.252 | 8.63 | 0.63 | 8.59 | — |
| `ωB97M-V/TZVPD` | 100% / 100% | 1.66 | 1.71 | 1.60 | 0.133 | 2.46 | 0.60 | 9.23 | — |
| `GQC-Rxn-3c` (M1 Step-A) | 100% / 100% | 1.77 | 1.45 | 2.21 | 0.660 | 5.11 | 0.68 | 17.37 | `0.005312 Eh/bohr` |
| **`GQC-Rxn-3c` (M2 Frozen)** | **100% / 100%** | **1.804** | **1.477** | **2.260** | **0.656** | **4.866** | **0.747** | **18.035** | **`0.002580 Eh/bohr` (-51.4%)** |

### 4.2 Controlled `gCP(dft/svp)` Ablation
Adding short-range damped `gCP(dft/svp)` reduced `S66x8` Val MAE by only **`-0.015 kcal/mol`** (`0.643 → 0.629`, fitted `c_gcp = 0.140`), while full undamped gCP (`c_gcp = 1.0`) degraded `W4-17` by `+1.68` and `RSE43` by `+0.34 kcal/mol`. The 4-scale `SRB` already absorbs the pairwise BSSE component; the remaining `~0.5–0.6 kcal/mol` on `S66x8` is the electrostatic/polarization basis floor of non-diffuse `def2-SVP`. `GQC-Rxn-3c` therefore retains its lean no-gCP architecture.

### 4.3 M3-2 Conditional Stage-2 `GQC-Rxn-XC` Keep/Discard Decision (`manifests/m3/m3_stage2_eval.json`)
Triggered by `SIE4x4 = 18.04 > 2.0 kcal/mol`, Stage-2 `GQC-Rxn-XC` (Padé exchange with $c_{x,\text{SR}} = 1/5$, 5 fitted spin-resolved correlation fractions on 307/307 converged compact train species) was evaluated self-consistently on all 252 Val species (100% RKS/UKS convergence). While it reduced `SIE4x4` by **`30.8%`** (`18.04 → 12.48 kcal/mol`), removing Stage-1's 6-parameter `(u_x, w_x)` exchange flexibility regressed `BH9-Val` barriers (`1.804 → 4.224 kcal/mol`) and the open-shell composite (`2.949 → 4.018 kcal/mol`, `-36.2%` vs `+15%` keep threshold). Automated verdict: **`FREEZE_STAGE1_GQC_RXN_3C_FOR_M4`**.

---

## 5. 50-TS P-RFO Saddle-Point & Unique-Imaginary-Frequency Audit (`manifests/m2/m2_50ts_benchmark.json`)

| Subset / Spin Policy | Total | Converged | Unique Imaginary Freq | Median Heavy-Atom RMSD (Å) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall (All 50 Val TSs, 6–37a)** | **50** | **50 / 50 (100.0%)** | **46 / 50 (92.0%)** | **0.0302** |
| **RKS (Closed-Shell)** | **40** | **40 / 40 (100.0%)** | **38 / 40 (95.0%)** | **0.0270** |
| **UKS (Open-Shell Radicals, 22–37a)** | **10** | **10 / 10 (100.0%)** | **8 / 10 (80.0%)** | **0.0627** |
| `BH9-val` (16–37a, native AOT CUDA) | 20 | 20 / 20 (100.0%) | 18 / 20 (90.0%) | 0.0586 |
| `CC300-val` (6–12a, PySCF central-FD) | 30 | 30 / 30 (100.0%) | 28 / 30 (93.3%) | 0.0135 |

---

## 6. Native AOT Promotion Gates & Single-RTX 5090 Timings (`manifests/m4/m4_promotion_gates.json`)

All **6 / 6 `GenerativeQC` Promotion Gates PASSED** on `feat/gqc-rxn-3c-rsh-method-ir @ 6a3b35d652`:
1. **Contract & `MethodIR.identity` Parity**: Built-in AOT == composed extension hashes for both RKS and UKS.
2. **CPU/CUDA & Analytic-vs-FD Force Parity (`<= 5e-6 Eh/bohr`)**:
   - RKS `H2O`: CPU/CUDA **`1.49e-11 Eh`** / **`4.37e-11 Eh/bohr`**, analytic vs central FD **`2.05e-7 Eh/bohr`**.
   - UKS `OH`: CPU/CUDA **`3.10e-7 Eh`** / **`1.60e-6 Eh/bohr`**, analytic vs central FD **`4.76e-8 Eh/bohr`**.
3. **Element Boundary**: `FeH` (`Z=26`) explicitly rejected outside the 11 Phase-1 elements.
4. **Bounded Large-System CUDA Memory**: `C31H64` (95a) and `C33H68` (101a) converged cleanly with bounded VRAM.
5. **End-to-End Single-RTX 5090 E+F Wall Times (Zero Python Callbacks, Full FP64 DF-RSH + D4 + SRB)**:

| System (Atoms) | Native `GenerativeQC GQC-Rxn-3c` (FP64) | GPU4PySCF `GQC-Rxn-3c` (SG-2) | `ωB97X-3c` (Matched Size) | `ωB97M-V/def2-TZVPD` (DF-CUDA) | Speedup vs `ωB97X-3c` / `ωB97M-V` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C10H22` (32) / `BH9_05_36R1` (30) | **8.42 s** | 6.12 s | 11.91 s | 82.69 s | **1.41×–1.95× / 9.8×–13.5×** |
| `C15H32` (47) / `BH9_02_68P` (45) | **12.14 s** | 20.81 s | 50.49 s | 246.23 s | **2.43×–4.16× / 11.8×–20.3×** |
| `C20H42` (62) / `BH9_02_7P` (63) | **20.66 s** | 29.04 s | 62.84 s | 364.86 s | **2.16×–3.04× / 12.6×–17.7×** |
| `C31H64` (95) | **58.50 s** | 32.01 s | 64.70 s | 457.15 s | **1.11×–2.02× / 7.8×–14.3×** |
| `C33H68` (101) | **80.17 s** | — | — | — | Bounded VRAM, converged |

6. **Public Selector Registration**: `gqc-rxn-3c`, `gqc-rxn-3c-rks`, and `gqc-rxn-3c-uks` registered and verified (`13/13` manifest tests passing).

---

## 7. Honest Physical Analysis & Publication Expansion Roadmap

1. **Root Cause of Remaining Blind Residuals**:
   - **`BH76::rks` (`6.70 kcal/mol` on 20 mostly anionic $\text{S}_\text{N}2$ barriers)** and **`S66x8` (`0.656 kcal/mol`)**: driven by the absence of diffuse functions in `def2-SVP` (anionic charge density and strong H-bond electrostatics). Neutral radical barriers in `BH76::uks` (`2.38 kcal/mol`) and neutral organic barriers (`BH9 2.11`, `BHPERI 1.86`, `PX13 1.99`, `INV24 2.05`, `BHDIV10 2.06`, `WCPT18 2.19`) all lie cleanly in the `1.86–2.38 kcal/mol` range.
   - **Future v1.1 Direction**: Augmenting `GQC-Rxn-CC300` with heavy main-group (`B, F, Si, P, S, Cl, Br`) and open-shell UKS `DF-CCSD(T)/CBS` path forces, plus optional diffuse-augmented anionic basis variant (`ma-def2-SVP`), can directly address anionic $\text{S}_\text{N}2$ and radical TS curvature without sacrificing neutral-reaction speed.
2. **Pure-Evaluation Publication Benchmarks (Zero Retuning of Frozen v1.0 — All 4 Completed & Archived in Section 8)**:
   - **P0-1 (`#14`)**: Full Phase-1 GMTKN55 WTMAD-2 evaluation (`49` covered / `39` complete subsets, `2,170` species, `manifests/pub/gmtkn55/`).
   - **P0-2 (`#15`)**: `W4-17-val` CCSD(T)/cc-pV(Q+d)Z equilibrium geometry & bond-length/angle benchmark (`58` species, `211` bonds, `253` angles, `manifests/pub/geom/`).
   - **P1-1 (`#16`)**: Matched `ωB97X-3c` & `ωB97M-V/def2-TZVPD` evaluation on all `415/415` sealed `GQC-Rxn-CC300` blind IRC frames & `166` path barriers (`manifests/pub/cc300/`).
   - **P1-2 (`#17`)**: Zero-shot large-system organic cycloaddition (`CYCLO70_BH` / `CYCLO70_RE`, *JCTC* 2025, up to 57 atoms), `L7` large dispersion complexes (48–112 atoms), and 71-atom `BH9::BH9_05_42TS` native AOT CUDA E+F benchmark (`manifests/pub/large/`).

---

## 8. Expanded Publication Benchmarks (Zero Retuning of Frozen v1.0, `#14`–`#17`)

All four publication-grade external benchmarks were executed strictly as **pure zero-shot evaluations** using the frozen v1.0 `GQC-Rxn-3c` parameter set (zero refitting, zero hyperparameter changes).

### 8.1 P0-1: Expanded Phase-1 GMTKN55 WTMAD-2 Benchmark (`#14`, `manifests/pub/gmtkn55/`)

Evaluated across **49 Phase-1-covered GMTKN55 subsets (`1,298–1,299` reactions, `2,170` unique species)** including **39 complete Phase-1 subsets** spanning all 5 GMTKN55 categories:

| GMTKN55 Metric / Category (WTMAD-2) | `GQC-Rxn-3c` (49 Covered / 39 Complete) | `ωB97X-3c` (49 Covered / 39 Complete) | Notes |
| :--- | :---: | :---: | :--- |
| **Overall WTMAD-2** | **11.59 / 12.26** | 5.24 / 5.74 | Non-diffuse `def2-SVP` drives charged/H-bond penalties |
| **Barrier Heights (`barriers`)** | **6.71 / 6.71** | 5.22 / 5.22 | Closest category to `ωB97X-3c`; beats on `BHPERI`, `PX13`, `INV24`, `BHROT27` |
| **Basic & Small (`basic_small`)** | 8.86 / 12.72 | 4.19 / 5.80 | Beats on `W4-11` (`4.01` vs `7.56`), `RSE43` (`0.83` vs `0.95`); charged IP/EA/PA dominate |
| **Large & Isomerizations (`large_isom`)** | 12.59 / 12.70 | 8.09 / 8.16 | Beats on `DARC` (`1.98` vs `4.74`, `2.4×`), `RC21` (`2.76` vs `4.38`), `C60ISO` (`10.62` vs `14.63`) |
| **Intermolecular NCIs (`nci_inter`)** | 12.90 / 10.16 | 3.85 / 3.68 | `WATER27` (`23.7`) & ionic H-bonds (`AHB21`/`IL16`) reflect non-diffuse `def2-SVP` |
| **Intramolecular NCIs (`nci_intra`)** | 16.79 / 16.79 | 5.76 / 5.76 | High-weight conformers (`PCONF21` `1.54`, `BUT14DIOL` `1.28`) |
| **SCF Convergence (RKS / UKS)** | **100.0% (1,905/1,905) / 99.62% (264/265)** | 100.0% (1,905/1,905) / 100.0% (265/265) | 1 UKS outlier in 2,170 species |

- **9 Zero-Shot GMTKN55 Subsets Where `GQC-Rxn-3c` Beats `ωB97X-3c` (MAE, kcal/mol)**:
  `DARC` (**`1.98`** vs `4.74`), `W4-11` (**`4.01`** vs `7.56`), `RC21` (**`2.76`** vs `4.38`), `C60ISO` (**`10.62`** vs `14.63`), `BHPERI` (**`1.86`** vs `2.57`), `PX13` (**`1.99`** vs `2.33`), `INV24` (**`2.05`** vs `2.25`), `BHROT27` (**`0.44`** vs `0.52`), and `RSE43` (**`0.83`** vs `0.95`).
- **Transparent Scope of Applicability**: The WTMAD-2 gap relative to `ωB97X-3c` (`vDZP+ECP`) is concentrated in charged/ionization sets (`G21IP`, `DIPCS10`, `G21EA`, `PA26`, `AHB21`, `IL16`, `BH76::rks`) and strongly H-bonded water/conformer benchmarks (`WATER27`, `PCONF21`, `BUT14DIOL`), confirming that non-diffuse `def2-SVP` should be positioned specifically for **neutral main-group reaction chemistry**, while anionic/water-cluster applications motivate a diffuse `ma-def2-SVP` v1.1 variant.

### 8.2 P0-2: `W4-17-val` Equilibrium Geometry & Bond-Length Benchmark (`#15`, `manifests/pub/geom/`)

Evaluated against Karton `W4-17-val` CCSD(T)/cc-pV(Q+d)Z equilibrium structures (**58 species: 45 RKS + 13 UKS**, `211` covalent bonds, `253` bond angles):

| Metric | **`GQC-Rxn-3c` (Ours)** | `ωB97X-3c` | `ωB97M-V/def2-TZVPD` |
| :--- | :---: | :---: | :---: |
| **Geometry Opt Convergence (RKS / UKS)** | **45/45 (100%) / 13/13 (100%)** | 45/45 (100%) / 12/13 (92.3%) | 45/45 (100%) / 13/13 (100%) |
| **All Covalent Bonds MAD / MD (pm, `n=211`)** | 1.12 / -0.54 | 0.68 / -0.36 | 0.50 / -0.29 |
| **Organic 2nd-Row Heavy Bonds MAD (pm, `n=82`)** | **0.66** (`MD -0.29`) | 1.05 (`MD -1.03`) | 0.81 (`MD -0.64`) |
| **`X–H` Bonds MAD (pm, `n=89`)** | 0.64 (`MD -0.63`) | 0.22 (`MD -0.04`) | 0.11 (`MD +0.06`) |
| **3rd-Row `Si/P/S/Cl` Bonds MAD (pm, `n=40`)** | 3.11 (`MD -0.83`) | 0.96 (`MD +0.27`) | 0.72 (`MD -0.36`) |
| **Bond Angles MAD (deg, `n=253`)** | **0.356°** (`MD +0.112°`) | 0.373° (`MD +0.258°`) | 0.302° (`MD +0.211°`) |
| **Median Heavy-Atom RMSD (Å)** | 0.0076 | 0.0066 | 0.0056 |

- `GQC-Rxn-3c` achieves **100% convergence** (vs `57/58` for `ωB97X-3c`), **beats both `ωB97X-3c` (`1.05 pm`) and `ωB97M-V/def2-TZVPD` (`0.81 pm`) on organic 2nd-row heavy-atom covalent bonds (`0.66 pm`)**, and beats `ωB97X-3c` on bond angles (`0.356°` vs `0.373°`). The `3.11 pm` residual on 3rd-row `Si/P/S/Cl` bonds directly reflects that `GQC-Rxn-CC300` force labels covered `H/C/N/O` paths only—providing concrete guidance for v1.1 heavy-element force augmentation.

### 8.3 P1-1: Matched `GQC-Rxn-CC300` Sealed Blind IRC Force & Barrier Comparison (`#16`, `manifests/pub/cc300/`)

Matched evaluations of `GQC-Rxn-3c`, `ωB97X-3c`, and `ωB97M-V/def2-TZVPD` against `DF-CCSD(T)/CBS(D,T)` analytic forces across all **415/415 (100%) sealed blind frames** (`83` unseen reaction paths, `166` forward+reverse barriers):

| Metric / IRC Role (Count) | **`GQC-Rxn-3c` (Ours)** | `ωB97X-3c` | `ωB97M-V/def2-TZVPD` | Improvement vs `ωB97X-3c` / `ωB97M-V` |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Blind Force MAE (415)** | **`0.001716 Eh/bohr`** | `0.003549` | `0.002923` | **`-51.6%` / `-41.3%`** |
| **Overall Blind Force RMSE (415)** | **`0.003204 Eh/bohr`** | `0.005368` | `0.004637` | **`-40.3%` / `-30.9%`** |
| `R` (Reactant) Force RMSE (83) | **`0.002103`** | `0.004475` | `0.003869` | **`-53.0%` / `-45.6%`** |
| `pre_TS` Force RMSE (83) | **`0.002432`** | `0.004894` | `0.004149` | **`-50.3%` / `-41.4%`** |
| `TS` (Transition State) Force RMSE (83) | **`0.005478`** | `0.007159` | `0.006385` | **`-23.5%` / `-14.2%`** |
| `post_TS` Force RMSE (83) | **`0.002425`** | `0.005084` | `0.004211` | **`-52.3%` / `-42.4%`** |
| `P` (Product) Force RMSE (83) | **`0.002255`** | `0.004798` | `0.004101` | **`-53.0%` / `-45.0%`** |
| **Blind Path Barriers MAE (166, kcal/mol)** | **3.54** (`MD +3.11`) | 4.55 (`MD +4.06`) | 2.58 (`MD +0.29`) | **`-22.2%` vs `ωB97X-3c`** |

- **`GQC-Rxn-3c` outperforms BOTH `ωB97X-3c` AND `ωB97M-V/def2-TZVPD` on unseen reaction-path nuclear forces across all 5 IRC roles**, demonstrating that Step-B adjoint force training delivers genuinely superior reaction-surface gradients rather than overfitting energies alone.

### 8.4 P1-2: Zero-Shot Large Organic Cycloadditions (`CYCLO70` *JCTC* 2025), `L7`, and 71-Atom Native AOT Timing (`#17`, `manifests/pub/large/`)

1. **`CYCLO70` (*JCTC* 21, 2025, 8907–8917 — 100% Zero-Shot Large Organic Cycloadditions, up to 57 atoms, DLPNO-CCSD(T)/CBS(TZ,QZ))**: Evaluated on all 250 valid closed-shell species (`130` barriers in `CYCLO70_BH` and `65` reaction energies in `CYCLO70_RE`; identical `250/265` and `185/195` valid closed-shell coverage across all 3 methods):

| Benchmark (Count, Max Atoms) | **`GQC-Rxn-3c` (Ours)** | `ωB97X-3c` | `ωB97M-V/def2-TZVPD` | Headline Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`CYCLO70_BH` Barriers (130, 57a)** | **MAE `1.52`** (`RMSE 1.89`, `MD +0.72`, `Max 4.94`) | MAE `4.88` (`RMSE 5.21`, `MD +4.82`, `Max 9.53`) | MAE `1.22` (`RMSE 1.45`, `MD +1.11`, `Max 3.21`) | **`3.22×` more accurate than `ωB97X-3c`**; within `0.30 kcal/mol` of `ωB97M-V/TZVPD` |
| **`CYCLO70_RE` Reaction Energies (65, 57a)** | **MAE `2.26`** (`RMSE 2.79`, `MD +0.49`, `Max 6.91`) | MAE `2.40` (`RMSE 2.86`, `MD -1.91`, `Max 7.15`) | MAE `1.06` (`RMSE 1.33`, `MD -0.53`, `Max 2.86`) | Beats `ωB97X-3c` with near-zero systematic bias (`MD +0.49` vs `-1.91`) |

2. **`L7` Large Dispersion Complexes (Sedlak et al., *JCTC* 2013; 7 complexes, 48–112 atoms, QCISD(T)/CBS; `21/21 = 100%` RKS SCF converged)**:
   - **`GQC-Rxn-3c`**: MAE **`2.77 kcal/mol`** (`RMSE 3.29`, `MD -2.60`, `MaxAbs 5.76` on `l7_5`).
   - **`ωB97X-3c`**: MAE **`2.04 kcal/mol`** (`RMSE 2.67`, `MD +1.75`, `MaxAbs 5.20` on `l7_1`).
   - Confirming that `GQC-Rxn-3c` retains chemically reasonable (`~2.8 kcal/mol`) non-covalent binding on 100-atom $\pi$-stacked dispersion complexes without catastrophic BSSE overbinding.
3. **Largest Sealed BH9 Transition State Native AOT Timing (`BH9::BH9_05_42TS`, 71 atoms)**:
   - Native zero-callback `GenerativeQC` CUDA `gqc-rxn-3c-rks` (FP64 DF-RSH + D4 + SRB) E+F wall time on a single RTX 5090: **`84.95 s`** (`E = -1455.739072 Eh`, `max|F| = 0.00816 Eh/bohr`, converged cleanly).
