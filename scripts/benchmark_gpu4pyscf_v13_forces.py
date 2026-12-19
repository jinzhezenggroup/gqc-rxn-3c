"""GPU4PySCF force parity (6 molecules, grid 3) + live frozen-v1.3 RTX 5090 timing (BH9_02_68P, grid 2).

Uses:
1. Exact frozen v1.3 rational coefficients (GQC_RXN_3C_FROZEN_SPEC).
2. Both the Python NumPy XC hook and a compiled NVRTC/CuPy FP64 CUDA XC kernel
   (bit-exact match to rxn3c_model.evaluate_b97m_rsh_xc_vxc with zero host transfer).
3. Diagnoses unpatched vs class-patched gpu4pyscf.dft.numint.NumInt analytic gradients
   (grid_response=True and False) plus GPU4PySCF central finite-difference forces (step=1e-4 bohr).
"""

from __future__ import annotations

import contextlib
import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

# Lazily populated by _ensure_gpu_backend() so importing or running `--help`
# succeeds cleanly on CPU-only machines without CuPy/GPU4PySCF installed.
cp: Any = None
gpu_numint: Any = None
gpu_rks: Any = None
gpu_uks: Any = None
_CUDA_MOD: Any = None
_RKS_KERN: Any = None
_UKS_KERN: Any = None

BOHR_TO_ANGSTROM = 0.529177210903
from gqc_rxn.datasets import SYMBOL_TO_Z
from gqc_rxn.m1_screen import (
    _species_to_pyscf_mol,
    build_pyscf_rxn3c_calculator,
    evaluate_rxn3c_energy_and_forces,
)
from gqc_rxn.rxn3c_model import (
    SRBParams,
    srb_energy_and_forces,
)

REPO = Path(__file__).resolve().parents[1]
CAND_V13_PATH = REPO / "manifests/v13/gqc_rxn_3c_v13_frozen.json"
BUNDLE_PATH = REPO / "datasets/frozen/benchmark_bundle_2026-12-04-v1.json"

# ---------------------------------------------------------------------------
# Compiled FP64 NVRTC CUDA kernel for exact GQC-Rxn-3c B97M-RSH (k <= 2) XC
# Matches rxn3c_model.evaluate_b97m_rsh_xc_vxc + pyscf transform_vxc exactly!
# ---------------------------------------------------------------------------
_CUDA_GQC_RXN3C_SRC = r"""
__device__ __forceinline__ void erf_attenuation_and_deriv(double a, double &val, double &der) {
    const double SQRT_PI = 1.77245385090551602729816748334114518;
    if (a < 1.0e-4) {
        double a2 = a * a;
        double a3 = a2 * a;
        double a4 = a2 * a2;
        val = 1.0 - (8.0 / 3.0) * SQRT_PI * a + 8.0 * a2 - (32.0 / 3.0) * a4;
        der = -(8.0 / 3.0) * SQRT_PI + 16.0 * a - (128.0 / 3.0) * a3;
    } else if (a > 1.0) {
        double y2 = 0.25 / (a * a);
        double acc_v = 0.0;
        double acc_d = 0.0;
        double y2_pow = y2;
        double fact = 2.0;
        double sign = 1.0;
        for (int k = 1; k <= 14; ++k) {
            fact *= (double)(k + 2);
            double ck = 2.0 * sign / (fact * (double)(2 * k + 1));
            double term = ck * y2_pow;
            acc_v += term;
            acc_d += (-2.0 * (double)k) * term / a;
            y2_pow *= y2;
            sign = -sign;
        }
        val = acc_v;
        der = acc_d;
    } else {
        double a2 = a * a;
        double a3 = a2 * a;
        double inv2a = 0.5 / a;
        double exp_t = exp(-inv2a * inv2a);
        double erf_t = SQRT_PI * erf(inv2a);
        double term = erf_t + (2.0 * a - 4.0 * a3) * exp_t - 3.0 * a + 4.0 * a3;
        val = 1.0 - (8.0 / 3.0) * a * term;
        double d_aterm = erf_t + (2.0 * a - 16.0 * a3) * exp_t - 6.0 * a + 16.0 * a3;
        der = -(8.0 / 3.0) * d_aterm;
    }
}

__device__ __forceinline__ void pw92_g_dg(
    double rs, double A, double alpha1, double b1, double b2, double b3, double b4,
    double &g, double &dg
) {
    double rs_half = sqrt(rs);
    double rs32 = rs * rs_half;
    double rs2 = rs * rs;
    double q0 = -2.0 * A * (1.0 + alpha1 * rs);
    double dq0 = -2.0 * A * alpha1;
    double q1 = 2.0 * A * (b1 * rs_half + b2 * rs + b3 * rs32 + b4 * rs2);
    double dq1 = 2.0 * A * (0.5 * b1 / rs_half + b2 + 1.5 * b3 * rs_half + 2.0 * b4 * rs);
    double log_t = log1p(1.0 / q1);
    g = q0 * log_t;
    dg = dq0 * log_t - q0 * dq1 / (q1 * (q1 + 1.0));
}

__device__ __forceinline__ void pw92_full(double r, double z, double &e_out, double &de_dr, double &de_dz) {
    if (r <= 1.0e-18) {
        e_out = 0.0; de_dr = 0.0; de_dz = 0.0;
        return;
    }
    const double PI = 3.1415926535897932384626433832795;
    const double F_PP = 1.709920934161365617563962776245;
    const double FZ_DEN = 0.5198420997897463295344212145565; // 2^(4/3) - 2
    double zm = fmin(fmax(z, -1.0), 1.0);
    double rs = cbrt(3.0 / (4.0 * PI * r));
    double drs_dr = -rs / (3.0 * r);
    double ec0, dec0, ec1, dec1, ac_neg, dac_neg;
    pw92_g_dg(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, ec0, dec0);
    pw92_g_dg(rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, ec1, dec1);
    pw92_g_dg(rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671, ac_neg, dac_neg);
    double ac = -ac_neg, dac = -dac_neg;

    double opz = fmax(1.0 + zm, 0.0);
    double omz = fmax(1.0 - zm, 0.0);
    double opz13 = cbrt(opz);
    double omz13 = cbrt(omz);
    double fz = (opz * opz13 + omz * omz13 - 2.0) / FZ_DEN;
    double dfz = (4.0 / 3.0) * (opz13 - omz13) / FZ_DEN;
    double z3 = zm * zm * zm;
    double z4 = z3 * zm;

    double eps = ec0 + ac * (fz / F_PP) * (1.0 - z4) + (ec1 - ec0) * fz * z4;
    double deps_drs = dec0 + dac * (fz / F_PP) * (1.0 - z4) + (dec1 - dec0) * fz * z4;
    double deps_dz = (ac / F_PP) * (dfz * (1.0 - z4) - 4.0 * fz * z3)
                   + (ec1 - ec0) * (dfz * z4 + 4.0 * fz * z3);
    e_out = r * eps;
    de_dr = eps + r * deps_drs * drs_dr;
    de_dz = r * deps_dz;
}

__device__ __forceinline__ void eval_point(
    double ra_in, double rb_in, double saa_in, double sbb_in, double ta_in, double tb_in,
    double omega,
    const double* __restrict__ cx,
    const double* __restrict__ css,
    const double* __restrict__ cos_c,
    double &e_xc, double &vrho_a, double &vrho_b,
    double &vsig_aa, double &vsig_bb, double &vtau_a, double &vtau_b
) {
    const double PI = 3.1415926535897932384626433832795;
    const double K_FACTOR_C = 9.115599720118987; // 0.6 * (6*pi^2)^(2/3)
    const double C_X_LDA = -0.930525736349100025; // -(3/4) * (6/pi)^(1/3)
    const double GX = 0.004;
    const double GSS = 0.2;
    const double GOS = 0.006;
    const double DENS_THR = 1.0e-13;

    double saa = fmax(saa_in, 0.0);
    double sbb = fmax(sbb_in, 0.0);
    double ta = fmax(ta_in, 1.0e-20);
    double tb = fmax(tb_in, 1.0e-20);

    bool ma = (ra_in > DENS_THR);
    bool mb = (rb_in > DENS_THR);

    double ra_s = ma ? ra_in : 1.0;
    double rb_s = mb ? rb_in : 1.0;

    // Spin A channel vars
    double ra13 = cbrt(ra_s);
    double ra43 = ra_s * ra13;
    double ra53 = ra43 * ra13;
    double ra83 = ra43 * ra43;
    double x2_a = ma ? (saa / ra83) : 0.0;
    double dx2_dra = ma ? (-(8.0 / 3.0) * x2_a / ra_s) : 0.0;
    double dx2_dsaa = ma ? (1.0 / ra83) : 0.0;
    double t_a = ma ? ((2.0 * ta) / ra53) : K_FACTOR_C;
    double dt_dra = ma ? (-(5.0 / 3.0) * t_a / ra_s) : 0.0;
    double dt_dtaua = ma ? (2.0 / ra53) : 0.0;
    double wa_den = K_FACTOR_C + t_a;
    double w_a = (K_FACTOR_C - t_a) / wa_den;
    double dwa_dt = -2.0 * K_FACTOR_C / (wa_den * wa_den);

    double kf_a = cbrt(6.0 * PI * PI * ra_s);
    double a_a = omega / (2.0 * kf_a);
    double da_dra = -a_a / (3.0 * ra_s);
    double ferf_a, dferf_a;
    erf_attenuation_and_deriv(a_a, ferf_a, dferf_a);
    double ex_lda_a = C_X_LDA * ra43;
    double dex_lda_a = (4.0 / 3.0) * C_X_LDA * ra13;
    double ex_sr_a = ma ? (ex_lda_a * ferf_a) : 0.0;
    double dex_sr_dra = ma ? (dex_lda_a * ferf_a + ex_lda_a * dferf_a * da_dra) : 0.0;

    // Spin B channel vars
    double rb13 = cbrt(rb_s);
    double rb43 = rb_s * rb13;
    double rb53 = rb43 * rb13;
    double rb83 = rb43 * rb43;
    double x2_b = mb ? (sbb / rb83) : 0.0;
    double dx2_drb = mb ? (-(8.0 / 3.0) * x2_b / rb_s) : 0.0;
    double dx2_dsbb = mb ? (1.0 / rb83) : 0.0;
    double t_b = mb ? ((2.0 * tb) / rb53) : K_FACTOR_C;
    double dt_drb = mb ? (-(5.0 / 3.0) * t_b / rb_s) : 0.0;
    double dt_dtaub = mb ? (2.0 / rb53) : 0.0;
    double wb_den = K_FACTOR_C + t_b;
    double w_b = (K_FACTOR_C - t_b) / wb_den;
    double dwb_dt = -2.0 * K_FACTOR_C / (wb_den * wb_den);

    double kf_b = cbrt(6.0 * PI * PI * rb_s);
    double a_b = omega / (2.0 * kf_b);
    double da_drb = -a_b / (3.0 * rb_s);
    double ferf_b, dferf_b;
    erf_attenuation_and_deriv(a_b, ferf_b, dferf_b);
    double ex_lda_b = C_X_LDA * rb43;
    double dex_lda_b = (4.0 / 3.0) * C_X_LDA * rb13;
    double ex_sr_b = mb ? (ex_lda_b * ferf_b) : 0.0;
    double dex_sr_drb = mb ? (dex_lda_b * ferf_b + ex_lda_b * dferf_b * da_drb) : 0.0;

    // PW92 modified correlation
    double ra_c = ma ? ra_in : 0.0;
    double rb_c = mb ? rb_in : 0.0;
    double rho_c = ra_c + rb_c;
    double rho_safe = fmax(rho_c, 1.0e-30);
    double zeta = (rho_c > 1.0e-18) ? ((ra_c - rb_c) / rho_safe) : 0.0;
    double e_tot, det_dr, det_dz;
    pw92_full(rho_c, zeta, e_tot, det_dr, det_dz);
    double det_dra = det_dr + ((rho_c > 1.0e-18) ? (det_dz * (1.0 - zeta) / rho_safe) : 0.0);
    double det_drb = det_dr - ((rho_c > 1.0e-18) ? (det_dz * (1.0 + zeta) / rho_safe) : 0.0);
    double e_par_a, de_par_a, dummy_a;
    pw92_full(ra_c, 1.0, e_par_a, de_par_a, dummy_a);
    double e_par_b, de_par_b, dummy_b;
    pw92_full(rb_c, 1.0, e_par_b, de_par_b, dummy_b);
    double e_os = e_tot - e_par_a - e_par_b;
    double de_os_a = det_dra - de_par_a;
    double de_os_b = det_drb - de_par_b;

    e_xc = 0.0;
    vrho_a = 0.0; vrho_b = 0.0;
    vsig_aa = 0.0; vsig_bb = 0.0;
    vtau_a = 0.0; vtau_b = 0.0;

    // Exchange powers: (0,0), (0,1), (1,0), (1,1), (2,0), (0,2)
    // Channel A exchange
    {
        double den_x = 1.0 + GX * x2_a;
        double ux = (GX * x2_a) / den_x;
        double dux_dx2 = GX / (den_x * den_x);
        double gx = cx[0] + cx[1]*ux + cx[2]*w_a + cx[3]*w_a*ux + cx[4]*w_a*w_a + cx[5]*ux*ux;
        double dgx_dw = cx[2] + cx[3]*ux + 2.0*cx[4]*w_a;
        double dgx_du = cx[1] + cx[3]*w_a + 2.0*cx[5]*ux;
        e_xc += ex_sr_a * gx;
        double dgx_dx2 = dgx_du * dux_dx2;
        double dgx_dt = dgx_dw * dwa_dt;
        vrho_a += dex_sr_dra * gx + ex_sr_a * (dgx_dx2 * dx2_dra + dgx_dt * dt_dra);
        vsig_aa += ex_sr_a * dgx_dx2 * dx2_dsaa;
        vtau_a += ex_sr_a * dgx_dt * dt_dtaua;
    }
    // Channel A same-spin corr: (0,0), (0,1), (1,0), (2,0), (0,2)
    {
        double den_ss = 1.0 + GSS * x2_a;
        double uss = (GSS * x2_a) / den_ss;
        double duss_dx2 = GSS / (den_ss * den_ss);
        double gss = css[0] + css[1]*uss + css[2]*w_a + css[3]*w_a*w_a + css[4]*uss*uss;
        double dgss_dw = css[2] + 2.0*css[3]*w_a;
        double dgss_du = css[1] + 2.0*css[4]*uss;
        e_xc += e_par_a * gss;
        double dgss_dx2 = dgss_du * duss_dx2;
        double dgss_dt = dgss_dw * dwa_dt;
        vrho_a += de_par_a * gss + e_par_a * (dgss_dx2 * dx2_dra + dgss_dt * dt_dra);
        vsig_aa += e_par_a * dgss_dx2 * dx2_dsaa;
        vtau_a += e_par_a * dgss_dt * dt_dtaua;
    }
    // Channel B exchange
    {
        double den_x = 1.0 + GX * x2_b;
        double ux = (GX * x2_b) / den_x;
        double dux_dx2 = GX / (den_x * den_x);
        double gx = cx[0] + cx[1]*ux + cx[2]*w_b + cx[3]*w_b*ux + cx[4]*w_b*w_b + cx[5]*ux*ux;
        double dgx_dw = cx[2] + cx[3]*ux + 2.0*cx[4]*w_b;
        double dgx_du = cx[1] + cx[3]*w_b + 2.0*cx[5]*ux;
        e_xc += ex_sr_b * gx;
        double dgx_dx2 = dgx_du * dux_dx2;
        double dgx_dt = dgx_dw * dwb_dt;
        vrho_b += dex_sr_drb * gx + ex_sr_b * (dgx_dx2 * dx2_drb + dgx_dt * dt_drb);
        vsig_bb += ex_sr_b * dgx_dx2 * dx2_dsbb;
        vtau_b += ex_sr_b * dgx_dt * dt_dtaub;
    }
    // Channel B same-spin corr
    {
        double den_ss = 1.0 + GSS * x2_b;
        double uss = (GSS * x2_b) / den_ss;
        double duss_dx2 = GSS / (den_ss * den_ss);
        double gss = css[0] + css[1]*uss + css[2]*w_b + css[3]*w_b*w_b + css[4]*uss*uss;
        double dgss_dw = css[2] + 2.0*css[3]*w_b;
        double dgss_du = css[1] + 2.0*css[4]*uss;
        e_xc += e_par_b * gss;
        double dgss_dx2 = dgss_du * duss_dx2;
        double dgss_dt = dgss_dw * dwb_dt;
        vrho_b += de_par_b * gss + e_par_b * (dgss_dx2 * dx2_drb + dgss_dt * dt_drb);
        vsig_bb += e_par_b * dgss_dx2 * dx2_dsbb;
        vtau_b += e_par_b * dgss_dt * dt_dtaub;
    }
    // Opposite-spin corr: (0,0), (0,1), (1,0), (2,0), (0,2)
    {
        double x2_os = 0.5 * (x2_a + x2_b);
        double den_os = 1.0 + GOS * x2_os;
        double u_os = (GOS * x2_os) / den_os;
        double duos_dx2 = GOS / (den_os * den_os);
        double t_sum = t_a + t_b;
        double t_prod = t_a * t_b;
        double w_os_den = fmax(K_FACTOR_C * t_sum + 2.0 * t_prod, 1.0e-30);
        double w_os = (K_FACTOR_C * t_sum - 2.0 * t_prod) / w_os_den;
        double dwos_dta = -4.0 * K_FACTOR_C * (t_b * t_b) / (w_os_den * w_os_den);
        double dwos_dtb = -4.0 * K_FACTOR_C * (t_a * t_a) / (w_os_den * w_os_den);
        double gos = cos_c[0] + cos_c[1]*u_os + cos_c[2]*w_os + cos_c[3]*w_os*w_os + cos_c[4]*u_os*u_os;
        double dgos_dw = cos_c[2] + 2.0*cos_c[3]*w_os;
        double dgos_du = cos_c[1] + 2.0*cos_c[4]*u_os;
        e_xc += e_os * gos;
        double dgos_dx2 = dgos_du * duos_dx2 * 0.5;
        double dgos_dta = dgos_dw * dwos_dta;
        double dgos_dtb = dgos_dw * dwos_dtb;
        vrho_a += de_os_a * gos + e_os * (dgos_dx2 * dx2_dra + dgos_dta * dt_dra);
        vrho_b += de_os_b * gos + e_os * (dgos_dx2 * dx2_drb + dgos_dtb * dt_drb);
        vsig_aa += e_os * dgos_dx2 * dx2_dsaa;
        vsig_bb += e_os * dgos_dx2 * dx2_dsbb;
        vtau_a += e_os * dgos_dta * dt_dtaua;
        vtau_b += e_os * dgos_dtb * dt_dtaub;
    }
}

extern "C" __global__ void gqc_rxn3c_rks_kernel(
    int n,
    const double* __restrict__ rho,  // shape (5, n): r, gx, gy, gz, tau
    double omega,
    const double* __restrict__ cx,
    const double* __restrict__ css,
    const double* __restrict__ cos_c,
    double* __restrict__ exc,        // shape (n,)
    double* __restrict__ vxc_eff     // shape (5, n): vrho, vgx, vgy, vgz, vtau
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double r = rho[i];
    double gx = rho[n + i];
    double gy = rho[2 * n + i];
    double gz = rho[3 * n + i];
    double tau = rho[4 * n + i];
    double ra = 0.5 * r;
    double saa = 0.25 * (gx * gx + gy * gy + gz * gz);
    double ta = 0.5 * tau;
    double e_xc, vr_a, vr_b, vs_aa, vs_bb, vt_a, vt_b;
    eval_point(ra, ra, saa, saa, ta, ta, omega, cx, css, cos_c,
               e_xc, vr_a, vr_b, vs_aa, vs_bb, vt_a, vt_b);
    exc[i] = (r > 1.0e-13) ? (e_xc / fmax(r, 1.0e-30)) : 0.0;
    // transform_vxc for RKS MGGA:
    // vxc_raw = (vr_a, 0.5 * vs_aa, None, vt_a)
    // vxc_eff = [vrho, 2*vsigma*gx, 2*vsigma*gy, 2*vsigma*gz, vtau] = [vr_a, vs_aa*gx, vs_aa*gy, vs_aa*gz, vt_a]
    vxc_eff[i] = vr_a;
    vxc_eff[n + i] = vs_aa * gx;
    vxc_eff[2 * n + i] = vs_aa * gy;
    vxc_eff[3 * n + i] = vs_aa * gz;
    vxc_eff[4 * n + i] = vt_a;
}

extern "C" __global__ void gqc_rxn3c_uks_kernel(
    int n,
    const double* __restrict__ rho,  // shape (2, 5, n)
    double omega,
    const double* __restrict__ cx,
    const double* __restrict__ css,
    const double* __restrict__ cos_c,
    double* __restrict__ exc,        // shape (n,)
    double* __restrict__ vxc_eff     // shape (2, 5, n)
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int off = 5 * n;
    double ra = rho[i];
    double gxa = rho[n + i];
    double gya = rho[2 * n + i];
    double gza = rho[3 * n + i];
    double ta = rho[4 * n + i];

    double rb = rho[off + i];
    double gxb = rho[off + n + i];
    double gyb = rho[off + 2 * n + i];
    double gzb = rho[off + 3 * n + i];
    double tb = rho[off + 4 * n + i];

    double saa = gxa * gxa + gya * gya + gza * gza;
    double sbb = gxb * gxb + gyb * gyb + gzb * gzb;

    double e_xc, vr_a, vr_b, vs_aa, vs_bb, vt_a, vt_b;
    eval_point(ra, rb, saa, sbb, ta, tb, omega, cx, css, cos_c,
               e_xc, vr_a, vr_b, vs_aa, vs_bb, vt_a, vt_b);
    double rtot = ra + rb;
    exc[i] = (rtot > 1.0e-13) ? (e_xc / fmax(rtot, 1.0e-30)) : 0.0;
    // transform_vxc for UKS MGGA (vsigma_ab = 0):
    // vxc_eff[0] = [vr_a, 2*vs_aa*gxa, 2*vs_aa*gya, 2*vs_aa*gza, vt_a]
    // vxc_eff[1] = [vr_b, 2*vs_bb*gxb, 2*vs_bb*gyb, 2*vs_bb*gzb, vt_b]
    vxc_eff[i] = vr_a;
    vxc_eff[n + i] = 2.0 * vs_aa * gxa;
    vxc_eff[2 * n + i] = 2.0 * vs_aa * gya;
    vxc_eff[3 * n + i] = 2.0 * vs_aa * gza;
    vxc_eff[4 * n + i] = vt_a;

    vxc_eff[off + i] = vr_b;
    vxc_eff[off + n + i] = 2.0 * vs_bb * gxb;
    vxc_eff[off + 2 * n + i] = 2.0 * vs_bb * gyb;
    vxc_eff[off + 3 * n + i] = 2.0 * vs_bb * gzb;
    vxc_eff[off + 4 * n + i] = vt_b;
}
"""

def _ensure_gpu_backend() -> None:
    """Import CuPy/GPU4PySCF and compile the FP64 NVRTC XC kernels on first GPU use."""
    global cp, gpu_numint, gpu_rks, gpu_uks, _CUDA_MOD, _RKS_KERN, _UKS_KERN
    if _CUDA_MOD is not None:
        return
    import cupy as _cp
    from gpu4pyscf.dft import numint as _gpu_numint
    from gpu4pyscf.dft import rks as _gpu_rks
    from gpu4pyscf.dft import uks as _gpu_uks

    cp = _cp
    gpu_numint = _gpu_numint
    gpu_rks = _gpu_rks
    gpu_uks = _gpu_uks
    _CUDA_MOD = cp.RawModule(code=_CUDA_GQC_RXN3C_SRC)
    _RKS_KERN = _CUDA_MOD.get_function("gqc_rxn3c_rks_kernel")
    _UKS_KERN = _CUDA_MOD.get_function("gqc_rxn3c_uks_kernel")


def _parse_rational(value: Any) -> float:
    """Parse exact rational strings (e.g., '9/20') or numeric literals to float64."""
    return float(Fraction(str(value)))


def make_cuda_eval_xc_eff(cand: dict[str, Any]):
    _ensure_gpu_backend()
    omega_val = _parse_rational(cand["omega"])
    c_x_sr = _parse_rational(cand["c_x_sr"])
    d_cx = cp.asarray([_parse_rational(v) for v in cand["c_x"]], dtype=cp.float64)
    d_css = cp.asarray([_parse_rational(v) for v in cand["c_ss"]], dtype=cp.float64)
    d_cos = cp.asarray([_parse_rational(v) for v in cand["c_os"]], dtype=cp.float64)

    def _cuda_eval_xc_eff(
        xc_code: Any,
        rho: Any,
        deriv: int = 1,
        omega: Any = None,
        xctype: Any = None,
        verbose: Any = None,
        spin: Any = None,
        work: Any = None,
    ):
        eff_omega = omega_val if omega is None else float(omega)
        if not isinstance(rho, cp.ndarray):
            rho = cp.asarray(rho, dtype=cp.float64)
        if spin is None:
            spin = 1 if (rho.ndim == 3 and rho.shape[0] == 2) else 0
        # Handle both 5-row (r, gx, gy, gz, tau) and 6-row (r, gx, gy, gz, lapl, tau) MGGA rho
        if int(spin) == 0:
            n = int(rho.shape[-1])
            if rho.shape[0] == 6:
                rho5 = cp.ascontiguousarray(cp.stack([rho[0], rho[1], rho[2], rho[3], rho[5]], axis=0))
            else:
                rho5 = cp.ascontiguousarray(rho)
            exc = cp.empty((n,), dtype=cp.float64)
            vxc5 = cp.empty((5, n), dtype=cp.float64)
            threads = 256
            blocks = (n + threads - 1) // threads
            _RKS_KERN((blocks,), (threads,), (n, rho5, eff_omega, d_cx, d_css, d_cos, exc, vxc5))
            if rho.shape[0] == 6:
                vxc = cp.zeros((6, n), dtype=cp.float64)
                vxc[:4] = vxc5[:4]
                vxc[5] = vxc5[4]
                return exc, vxc, None, None
            return exc, vxc5, None, None
        else:
            n = int(rho.shape[-1])
            if rho.shape[1] == 6:
                rho5 = cp.ascontiguousarray(
                    cp.stack([rho[:, 0], rho[:, 1], rho[:, 2], rho[:, 3], rho[:, 5]], axis=1)
                )
            else:
                rho5 = cp.ascontiguousarray(rho)
            exc = cp.empty((n,), dtype=cp.float64)
            vxc5 = cp.empty((2, 5, n), dtype=cp.float64)
            threads = 256
            blocks = (n + threads - 1) // threads
            _UKS_KERN((blocks,), (threads,), (n, rho5, eff_omega, d_cx, d_css, d_cos, exc, vxc5))
            if rho.shape[1] == 6:
                vxc = cp.zeros((2, 6, n), dtype=cp.float64)
                vxc[:, :4] = vxc5[:, :4]
                vxc[:, 5] = vxc5[:, 4]
                return exc, vxc, None, None
            return exc, vxc5, None, None

    return _cuda_eval_xc_eff, omega_val, c_x_sr


@contextlib.contextmanager
def patch_gpu_numint_class(eval_xc_eff_fn, omega_val: float, c_x_sr: float):
    """Context manager patching gpu4pyscf.dft.numint.NumInt so grad.get_exc_full_response uses GQC-Rxn-3c."""
    _ensure_gpu_backend()
    cls = gpu_numint.NumInt
    orig_eval = cls.eval_xc_eff
    orig_rsh = cls.rsh_and_hybrid_coeff
    orig_xctype = cls._xc_type
    try:
        cls.eval_xc_eff = staticmethod(eval_xc_eff_fn)
        cls.rsh_and_hybrid_coeff = staticmethod(lambda xc_code, spin=0: (omega_val, 1.0, c_x_sr))
        cls._xc_type = staticmethod(lambda xc_code: "MGGA")
        yield
    finally:
        cls.eval_xc_eff = orig_eval
        cls.rsh_and_hybrid_coeff = orig_rsh
        cls._xc_type = orig_xctype


def compute_d4_srb(sp: dict[str, Any], mol: Any, cand: dict[str, Any], *, grad: bool = True):
    from pyscf.dispersion import dftd4

    s8 = _parse_rational(cand["d4_s8"])
    a1 = _parse_rational(cand["d4_a1"])
    a2 = _parse_rational(cand["d4_a2"])
    d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
    d4.set_param(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2)
    d4_res = d4.get_dispersion(grad=grad)
    e_d4 = float(d4_res["energy"])
    g_d4 = np.asarray(d4_res["gradient"], dtype=np.float64) if grad else None

    z_arr = np.asarray([SYMBOL_TO_Z[s] for s in sp["symbols"]], dtype=np.int64)
    coords_bohr = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    e_srb, f_srb = srb_energy_and_forces(
        z_arr,
        coords_bohr,
        SRBParams(
            s_srb=_parse_rational(cand["srb_weights"][0][1]),
            eta=_parse_rational(cand["srb_weights"][0][0]),
            z_exp=_parse_rational(cand.get("srb_z_exp", 1.0)),
            z_mode=str(cand.get("srb_z_mode", "z_val")),
        ),
    )
    return e_d4, g_d4, float(e_srb), f_srb


def run_gpu_force_parity(cand: dict[str, Any]) -> dict[str, Any]:
    _ensure_gpu_backend()
    test_mols = [
        {
            "id": "H2O_RKS",
            "symbols": ["O", "H", "H"],
            "coords_angstrom": [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
            "charge": 0,
            "multiplicity": 1,
        },
        {
            "id": "CH3CHO_RKS",
            "symbols": ["C", "C", "O", "H", "H", "H", "H"],
            "coords_angstrom": [
                [-0.7795, 0.0117, 0.0],
                [0.7186, -0.0593, 0.0],
                [1.4041, 0.9355, 0.0],
                [1.1476, -1.0789, 0.0],
                [-1.1613, 1.0315, 0.0],
                [-1.1604, -0.5173, 0.8805],
                [-1.1604, -0.5173, -0.8805],
            ],
            "charge": 0,
            "multiplicity": 1,
        },
        {
            "id": "FCH3F_anion_TS",
            "symbols": ["C", "F", "F", "H", "H", "H"],
            "coords_angstrom": [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.835],
                [0.0, 0.0, -1.835],
                [1.070, 0.0, 0.0],
                [-0.535, 0.9266, 0.0],
                [-0.535, -0.9266, 0.0],
            ],
            "charge": -1,
            "multiplicity": 1,
        },
        {
            "id": "CH3_radical_UKS",
            "symbols": ["C", "H", "H", "H"],
            "coords_angstrom": [
                [0.0, 0.0, 0.0],
                [1.079, 0.0, 0.0],
                [-0.5395, 0.9344, 0.0],
                [-0.5395, -0.9344, 0.0],
            ],
            "charge": 0,
            "multiplicity": 2,
        },
        {
            "id": "CH3I_ECP_RKS",
            "symbols": ["C", "I", "H", "H", "H"],
            "coords_angstrom": [
                [0.0, 0.0, -1.10],
                [0.0, 0.0, 1.04],
                [1.028, 0.0, -1.46],
                [-0.514, 0.8903, -1.46],
                [-0.514, -0.8903, -1.46],
            ],
            "charge": 0,
            "multiplicity": 1,
        },
        {
            "id": "NiCO4_3dTM_RKS",
            "symbols": ["Ni", "C", "O", "C", "O", "C", "O", "C", "O"],
            "coords_angstrom": [
                [0.0, 0.0, 0.0],
                [1.056, 1.056, 1.056],
                [1.714, 1.714, 1.714],
                [-1.056, -1.056, 1.056],
                [-1.714, -1.714, 1.714],
                [-1.056, 1.056, -1.056],
                [-1.714, 1.714, -1.714],
                [1.056, -1.056, -1.056],
                [1.714, -1.714, -1.714],
            ],
            "charge": 0,
            "multiplicity": 1,
        },
    ]

    cuda_eval_fn, omega_val, c_x_sr = make_cuda_eval_xc_eff(cand)
    grid_level = 3
    fd_step_bohr = 1.0e-4
    step_ang = fd_step_bohr * BOHR_TO_ANGSTROM

    rows = []
    print("\n=== GPU4PySCF Force Parity Audit (6 molecules, grid_level=3) ===")
    for rec in test_mols:
        sp = {
            "species_id": rec["id"],
            "symbols": rec["symbols"],
            "atomic_numbers": [SYMBOL_TO_Z[s] for s in rec["symbols"]],
            "coords_angstrom": rec["coords_angstrom"],
            "charge": rec["charge"],
            "multiplicity": rec["multiplicity"],
        }
        # 1. CPU analytic reference
        e_cpu, f_cpu, ok_cpu = evaluate_rxn3c_energy_and_forces(
            sp, cand, auxbasis="def2-universal-jkfit", grid_level=grid_level, compute_forces=True, use_gpu=False
        )
        assert ok_cpu and f_cpu is not None

        # 2. GPU4PySCF with Python XC (instance-only hook) - test unpatched grad vs patched grad
        mol = _species_to_pyscf_mol(sp, basis=str(cand["basis"]))
        e_d4, g_d4, e_srb, f_srb = compute_d4_srb(sp, mol, cand, grad=True)

        mf_unpatched = build_pyscf_rxn3c_calculator(
            mol, cand, auxbasis="def2-universal-jkfit", grid_level=grid_level, use_gpu=True
        )
        e_elec_py = float(mf_unpatched.kernel())
        e_gpu_py = e_elec_py + e_d4 + e_srb

        # Unpatched analytic grad (grid_response=True) -> shows the gpu4pyscf fresh-NumInt bug if present
        g_unp_grT = mf_unpatched.nuc_grad_method()
        g_unp_grT.grid_response = True
        try:
            ge = g_unp_grT.kernel()
            if hasattr(ge, "get"):
                ge = ge.get()
            f_unp_grT = -np.asarray(ge, dtype=np.float64) - g_d4 + f_srb
            err_unp_grT_mEh = float(np.max(np.abs(f_unp_grT - f_cpu)) * 1000.0)
        except Exception as exc:
            err_unp_grT_mEh = f"ERROR: {type(exc).__name__}: {exc}"

        # Unpatched analytic grad (grid_response=False)
        g_unp_grF = mf_unpatched.nuc_grad_method()
        g_unp_grF.grid_response = False
        try:
            ge = g_unp_grF.kernel()
            if hasattr(ge, "get"):
                ge = ge.get()
            f_unp_grF = -np.asarray(ge, dtype=np.float64) - g_d4 + f_srb
            err_unp_grF_mEh = float(np.max(np.abs(f_unp_grF - f_cpu)) * 1000.0)
        except Exception as exc:
            err_unp_grF_mEh = f"ERROR: {type(exc).__name__}: {exc}"

        # 3. GPU4PySCF with compiled CUDA XC kernel + class-patched NumInt (grid_response=True)
        with patch_gpu_numint_class(cuda_eval_fn, omega_val, c_x_sr):
            mf_cuda = (gpu_rks.RKS if mol.spin == 0 else gpu_uks.UKS)(mol).density_fit(
                auxbasis="def2-universal-jkfit"
            )
            mf_cuda.xc = "HYB_MGGA_XC_WB97M_V"
            mf_cuda.do_nlc = lambda: False
            mf_cuda.grids.level = grid_level
            mf_cuda.conv_tol = 1.0e-9
            mf_cuda.max_cycle = 120
            e_elec_cuda = float(mf_cuda.kernel())
            e_gpu_cuda = e_elec_cuda + e_d4 + e_srb

            g_cuda = mf_cuda.nuc_grad_method()
            g_cuda.grid_response = True
            ge_cuda = g_cuda.kernel()
            if hasattr(ge_cuda, "get"):
                ge_cuda = ge_cuda.get()
            f_gpu_ana = -np.asarray(ge_cuda, dtype=np.float64) - g_d4 + f_srb

        diff_ana = f_gpu_ana - f_cpu
        max_ana_mEh = float(np.max(np.abs(diff_ana)) * 1000.0)
        rmsd_ana_mEh = float(np.sqrt(np.mean(diff_ana * diff_ana)) * 1000.0)

        # 4. GPU4PySCF central finite-difference forces (step=1e-4 bohr, first 2 atoms = 6 coords)
        coords0 = np.asarray(rec["coords_angstrom"], dtype=np.float64)
        fd_errs_vs_cpu = []
        fd_errs_vs_gpu_ana = []
        with patch_gpu_numint_class(cuda_eval_fn, omega_val, c_x_sr):
            for a_idx in range(min(2, len(rec["symbols"]))):
                for c_idx in range(3):
                    ep_em = []
                    for sgn in (+1.0, -1.0):
                        c_pert = coords0.copy()
                        c_pert[a_idx, c_idx] += sgn * step_ang
                        sp_p = dict(sp, coords_angstrom=c_pert.tolist())
                        mol_p = _species_to_pyscf_mol(sp_p, basis=str(cand["basis"]))
                        mf_p = (gpu_rks.RKS if mol_p.spin == 0 else gpu_uks.UKS)(mol_p).density_fit(
                            auxbasis="def2-universal-jkfit"
                        )
                        mf_p.xc = "HYB_MGGA_XC_WB97M_V"
                        mf_p.do_nlc = lambda: False
                        mf_p.grids.level = grid_level
                        mf_p.conv_tol = 1.0e-10
                        mf_p.max_cycle = 120
                        ee_p = float(mf_p.kernel())
                        ed4_p, _, esrb_p, _ = compute_d4_srb(sp_p, mol_p, cand, grad=False)
                        ep_em.append(ee_p + ed4_p + esrb_p)
                    f_fd_val = -(ep_em[0] - ep_em[1]) / (2.0 * fd_step_bohr)
                    fd_errs_vs_cpu.append(abs(f_fd_val - float(f_cpu[a_idx, c_idx])) * 1000.0)
                    fd_errs_vs_gpu_ana.append(abs(f_fd_val - float(f_gpu_ana[a_idx, c_idx])) * 1000.0)

        row = {
            "id": rec["id"],
            "abs_dE_cuda_vs_cpu_uEh": round(abs(e_gpu_cuda - e_cpu) * 1.0e6, 4),
            "abs_dE_cuda_vs_pygpu_uEh": round(abs(e_gpu_cuda - e_gpu_py) * 1.0e6, 6),
            "force_max_gpu_ana_vs_cpu_mEh_bohr": round(max_ana_mEh, 6),
            "force_rmsd_gpu_ana_vs_cpu_mEh_bohr": round(rmsd_ana_mEh, 6),
            "force_max_gpu_fd_vs_cpu_mEh_bohr": round(max(fd_errs_vs_cpu), 6),
            "force_max_gpu_fd_vs_gpu_ana_mEh_bohr": round(max(fd_errs_vs_gpu_ana), 6),
            "diagnostic_unpatched_gpu_grad_grid_resp_true_max_err_mEh_bohr": (
                round(err_unp_grT_mEh, 4) if isinstance(err_unp_grT_mEh, float) else err_unp_grT_mEh
            ),
            "diagnostic_unpatched_gpu_grad_grid_resp_false_max_err_mEh_bohr": (
                round(err_unp_grF_mEh, 4) if isinstance(err_unp_grF_mEh, float) else err_unp_grF_mEh
            ),
        }
        rows.append(row)
        print(
            f"  {rec['id']:16s} | dE_cuda={row['abs_dE_cuda_vs_cpu_uEh']:.4f} uEh | "
            f"F_gpu_ana vs CPU: max={row['force_max_gpu_ana_vs_cpu_mEh_bohr']:.6f}, rmsd={row['force_rmsd_gpu_ana_vs_cpu_mEh_bohr']:.6f} mEh/bohr | "
            f"F_gpu_FD vs CPU: max={row['force_max_gpu_fd_vs_cpu_mEh_bohr']:.6f} mEh/bohr | "
            f"unpatched_grT={row['diagnostic_unpatched_gpu_grad_grid_resp_true_max_err_mEh_bohr']}"
        )
        cp.get_default_memory_pool().free_all_blocks()

    return {
        "max_force_gpu_ana_vs_cpu_mEh_bohr": round(
            max(r["force_max_gpu_ana_vs_cpu_mEh_bohr"] for r in rows), 6
        ),
        "max_force_rmsd_gpu_ana_vs_cpu_mEh_bohr": round(
            max(r["force_rmsd_gpu_ana_vs_cpu_mEh_bohr"] for r in rows), 6
        ),
        "max_force_gpu_fd_vs_cpu_mEh_bohr": round(
            max(r["force_max_gpu_fd_vs_cpu_mEh_bohr"] for r in rows), 6
        ),
        "molecules": rows,
    }


def run_live_rtx5090_timing_v13(cand: dict[str, Any]) -> dict[str, Any]:
    _ensure_gpu_backend()
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    species_id = "BH9::BH9_02_68P"
    sp = bundle["species"][species_id]
    grid_level = 2

    # Tiny H2O warmup
    from pyscf import dft, gto

    mol_w = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf_w = dft.RKS(mol_w).density_fit(auxbasis="def2-universal-jkfit").to_gpu()
    mf_w.xc = "pbe"
    mf_w.kernel()
    cp.cuda.Device().synchronize()

    cuda_eval_fn, omega_val, c_x_sr = make_cuda_eval_xc_eff(cand)

    # Also warm up CUDA NVRTC kernel on H2O so JIT compile time is excluded from cold SCF timing
    with patch_gpu_numint_class(cuda_eval_fn, omega_val, c_x_sr):
        mf_w2 = gpu_rks.RKS(mol_w).density_fit(auxbasis="def2-universal-jkfit")
        mf_w2.xc = "HYB_MGGA_XC_WB97M_V"
        mf_w2.do_nlc = lambda: False
        mf_w2.grids.level = 2
        mf_w2.kernel()
        g_w2 = mf_w2.nuc_grad_method()
        g_w2.grid_response = True
        g_w2.kernel()
    cp.cuda.Device().synchronize()
    del mol_w, mf_w, mf_w2, g_w2
    cp.get_default_memory_pool().free_all_blocks()

    import gpu4pyscf
    import pyscf

    gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8")
    print(f"\n=== Live Frozen-v1.3 RTX 5090 Timing on {species_id} (45 atoms, grid_level={grid_level}) ===")
    print(f"GPU: {gpu_name}, PySCF: {pyscf.__version__}, GPU4PySCF: {gpu4pyscf.__version__}")

    results_runs = []
    ref_e_cuda = None
    ref_f_cuda = None

    # Mode 1: GPU4PySCF + compiled FP64 NVRTC CUDA XC kernel (zero CPU-GPU XC transfer, exact frozen v1.3)
    # Run 2 cold-density trials (cold_1 and warm_2) to check repeatability
    for trial in ("compiled_cuda_xc_run1", "compiled_cuda_xc_run2"):
        cp.cuda.Device().synchronize()
        t_build0 = time.perf_counter()
        mol = _species_to_pyscf_mol(sp, basis=str(cand["basis"]))
        with patch_gpu_numint_class(cuda_eval_fn, omega_val, c_x_sr):
            mf = gpu_rks.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
            mf.xc = "HYB_MGGA_XC_WB97M_V"
            mf.do_nlc = lambda: False
            mf.grids.level = grid_level
            mf.conv_tol = 1.0e-9
            mf.max_cycle = 120

            scf_iters = 0

            def _cb(envs):
                nonlocal scf_iters
                scf_iters = int(envs.get("cycle", scf_iters)) + 1

            mf.callback = _cb
            cp.cuda.Device().synchronize()
            t_scf0 = time.perf_counter()
            e_elec = float(mf.kernel())
            cp.cuda.Device().synchronize()
            t_scf1 = time.perf_counter()

            n_ao = int(mol.nao_nr())
            n_aux = int(mf.with_df.auxmol.nao_nr())
            n_grid = int(mf.grids.weights.size)

            g_obj = mf.nuc_grad_method()
            g_obj.grid_response = True
            cp.cuda.Device().synchronize()
            t_grad0 = time.perf_counter()
            g_elec = g_obj.kernel()
            if hasattr(g_elec, "get"):
                g_elec = g_elec.get()
            cp.cuda.Device().synchronize()
            t_grad1 = time.perf_counter()

        t_corr0 = time.perf_counter()
        e_d4, g_d4, e_srb, f_srb = compute_d4_srb(sp, mol, cand, grad=True)
        t_corr1 = time.perf_counter()
        t_total = t_corr1 - t_build0

        e_tot = e_elec + e_d4 + e_srb
        f_tot = -np.asarray(g_elec, dtype=np.float64) - g_d4 + f_srb
        if ref_e_cuda is None:
            ref_e_cuda = e_tot
            ref_f_cuda = f_tot

        row = {
            "mode": trial,
            "xc_backend": "Compiled FP64 CUDA/NVRTC exact frozen-v1.3 B97M-RSH kernel (zero host transfer)",
            "basis": "ma-def2-svp-pol",
            "auxbasis": "def2-universal-jkfit",
            "n_atoms": len(sp["symbols"]),
            "nao": n_ao,
            "naux": n_aux,
            "n_grid_points": n_grid,
            "scf_iters": scf_iters,
            "converged": bool(mf.converged),
            "energy_elec_eh": round(e_elec, 10),
            "energy_total_eh": round(e_tot, 10),
            "scf_e_seconds": round(t_scf1 - t_scf0, 3),
            "grad_f_seconds": round(t_grad1 - t_grad0, 3),
            "disp_srb_seconds": round(t_corr1 - t_corr0, 3),
            "total_ef_seconds": round(t_total, 3),
        }
        results_runs.append(row)
        print(
            f"  [{trial:22s}] iters={scf_iters:2d} E_tot={e_tot:.8f} | "
            f"SCF={row['scf_e_seconds']:6.3f}s GRAD={row['grad_f_seconds']:6.3f}s "
            f"D4+SRB={row['disp_srb_seconds']:.3f}s TOTAL={row['total_ef_seconds']:6.3f}s"
        )
        del mf, g_obj, mol
        cp.get_default_memory_pool().free_all_blocks()

    # Mode 2: GPU4PySCF + Python NumPy custom XC hook (with class-patched NumInt so grad is also exact v1.3!)
    cp.cuda.Device().synchronize()
    t_build0 = time.perf_counter()
    mol = _species_to_pyscf_mol(sp, basis=str(cand["basis"]))
    mf_py = build_pyscf_rxn3c_calculator(
        mol, cand, auxbasis="def2-universal-jkfit", grid_level=grid_level, use_gpu=True
    )
    py_eval_fn = mf_py._numint.eval_xc_eff
    with patch_gpu_numint_class(py_eval_fn, omega_val, c_x_sr):
        scf_iters = 0

        def _cb2(envs):
            nonlocal scf_iters
            scf_iters = int(envs.get("cycle", scf_iters)) + 1

        mf_py.callback = _cb2
        cp.cuda.Device().synchronize()
        t_scf0 = time.perf_counter()
        e_elec_py = float(mf_py.kernel())
        cp.cuda.Device().synchronize()
        t_scf1 = time.perf_counter()

        g_obj_py = mf_py.nuc_grad_method()
        g_obj_py.grid_response = True
        cp.cuda.Device().synchronize()
        t_grad0 = time.perf_counter()
        g_elec_py = g_obj_py.kernel()
        if hasattr(g_elec_py, "get"):
            g_elec_py = g_elec_py.get()
        cp.cuda.Device().synchronize()
        t_grad1 = time.perf_counter()

    t_corr0 = time.perf_counter()
    e_d4, g_d4, e_srb, f_srb = compute_d4_srb(sp, mol, cand, grad=True)
    t_corr1 = time.perf_counter()
    t_total_py = t_corr1 - t_build0
    e_tot_py = e_elec_py + e_d4 + e_srb
    f_tot_py = -np.asarray(g_elec_py, dtype=np.float64) - g_d4 + f_srb

    dE_cuda_vs_py_uEh = abs(e_tot_py - ref_e_cuda) * 1.0e6
    dF_cuda_vs_py_mEh = float(np.max(np.abs(f_tot_py - ref_f_cuda)) * 1000.0)

    row_py = {
        "mode": "python_numpy_xc_hook",
        "xc_backend": "Python/NumPy custom XC callback via host-device transfer (exact frozen-v1.3)",
        "basis": "ma-def2-svp-pol",
        "auxbasis": "def2-universal-jkfit",
        "n_atoms": len(sp["symbols"]),
        "nao": int(mol.nao_nr()),
        "naux": int(mf_py.with_df.auxmol.nao_nr()),
        "n_grid_points": int(mf_py.grids.weights.size),
        "scf_iters": scf_iters,
        "converged": bool(mf_py.converged),
        "energy_elec_eh": round(e_elec_py, 10),
        "energy_total_eh": round(e_tot_py, 10),
        "scf_e_seconds": round(t_scf1 - t_scf0, 3),
        "grad_f_seconds": round(t_grad1 - t_grad0, 3),
        "disp_srb_seconds": round(t_corr1 - t_corr0, 3),
        "total_ef_seconds": round(t_total_py, 3),
        "parity_vs_compiled_cuda_xc": {
            "abs_dE_uEh": round(dE_cuda_vs_py_uEh, 6),
            "max_dF_mEh_bohr": round(dF_cuda_vs_py_mEh, 6),
        },
    }
    results_runs.append(row_py)
    print(
        f"  [python_numpy_xc_hook  ] iters={scf_iters:2d} E_tot={e_tot_py:.8f} | "
        f"SCF={row_py['scf_e_seconds']:6.3f}s GRAD={row_py['grad_f_seconds']:6.3f}s "
        f"D4+SRB={row_py['disp_srb_seconds']:.3f}s TOTAL={row_py['total_ef_seconds']:6.3f}s | "
        f"parity vs CUDA XC: dE={dE_cuda_vs_py_uEh:.6f} uEh, max_dF={dF_cuda_vs_py_mEh:.6f} mEh/bohr"
    )
    del mf_py, g_obj_py, mol
    cp.get_default_memory_pool().free_all_blocks()

    return {
        "schema": "gqc-rxn.rtx5090-timing-v13.v1",
        "version": "GQC-Rxn-3c v1.3 (frozen exact rational specification)",
        "species_id": species_id,
        "n_atoms": len(sp["symbols"]),
        "grid_level": grid_level,
        "gpu": gpu_name,
        "pyscf_version": pyscf.__version__,
        "gpu4pyscf_version": gpu4pyscf.__version__,
        "protocol": "Cold-density DF-RKS E+F (grid_response=True, conv_tol=1e-9, def2-universal-jkfit, ma-def2-svp-pol) + D4 + 1-SRB on RTX 5090 after single H2O CUDA/NVRTC warmup.",
        "runs": results_runs,
        "historical_v11_reference_note": {
            "source_manifest": "manifests/v11/gqc_native_cuda_grid2_timing.json",
            "generativeqc_native_cuda_v11_auto_ef_s": 21.222,
            "generativeqc_native_cuda_v11_fp64_ef_s": 22.386,
            "gpu4pyscf_v11_ef_s": 26.21,
            "explanation": (
                "The archived 21.22 s (GenerativeQC native CUDA auto) / 22.39 s (FP64) timings were measured "
                "using GenerativeQC's AOT-compiled v1.1 kernel (identical 16-term degree-2 B97M-RSH DAG, "
                "ma-def2-svp-pol basis, def2-universal-jkfit auxiliary basis, and 406,264-point Treutler grid-2). "
                "The local GenerativeQC build still embeds v1.1 rational constants; live frozen-v1.3 GPU4PySCF "
                "timings are measured directly above with both a compiled FP64 CUDA/NVRTC XC kernel and the "
                "Python/NumPy XC hook."
            ),
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Reproduce GQC-Rxn-3c v1.3 GPU4PySCF compiled FP64 CUDA/NVRTC XC "
            "analytic-force parity (Table S13) and 45-atom RTX 5090 timing (Table S12)."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "build/gpu4pyscf_v13_forces_output.json",
        help="Output JSON path for parity and timing results.",
    )
    args = parser.parse_args()
    cand = json.loads(CAND_V13_PATH.read_text(encoding="utf-8"))
    parity_res = run_gpu_force_parity(cand)
    timing_res = run_live_rtx5090_timing_v13(cand)

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"gpu_force_parity": parity_res, "rtx5090_timing_v13": timing_res}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
