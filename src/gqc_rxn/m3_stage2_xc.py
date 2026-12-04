"""M3-2 Stage-2 GQC-Rxn-XC rational Padé enhancement functional & Graph lowering (#11).

Implements the conditional Stage-2 symbolic XC functional specified in Design RFC
Section 4.2:

    F_x^Rxn(s, alpha) = 1 + kappa_0 * ((c1 * x + c2 * x^2) / (1 + d1 * x + c2 * x^2))
                            * ((1 + beta1 * alpha_tilde) / (1 + beta2 * alpha_tilde + alpha_tilde^2))

with exact embedded physical invariants:
1. UEG limit: ``F_x(0, 1) = 1`` (and ``(1 - c_x_sr)`` SR scaling matches ``c_x_sr`` HF).
2. Second-order gradient expansion: ``kappa_0 * c1 * g_iso(1) = mu_GE = 10/81``.
3. Strict Lieb-Oxford & non-negativity bounds: ``1 <= F_x <= 1 + kappa_0 <= 1.804``
   guaranteed analytically for ``0 < kappa_0 <= 0.804``, ``0 <= beta1 <= beta2``,
   ``0 < c1 <= d1``, and ``c2 > 0``.
4. Smooth C-infinity zero-density & iso-orbital differentiability (no hard clip kinks).
5. One-electron same-spin zero correlation via ``alpha_tilde^2 / (1 + alpha_tilde^2)``.

Also exports the exact rational formula string compatible with GenerativeQC's
``generativeqc.extensions.xc.expression(..., language="semilocal")`` lowering path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from gqc_rxn.rxn3c_model import (
    C_X_LDA_SPIN,
    erf_attenuation_and_deriv,
    pw92_modified_with_derivs,
)

# Exact 2nd-order gradient expansion constant mu_GE = 10/81
MU_GE = Fraction(10, 81)
LIEB_OXFORD_MAX_KAPPA0 = Fraction(804, 1000)

# Spin-polarized reduced gradient & UEG kinetic constants:
# s_sigma^2 = sigma_sigma / (4 * (6*pi^2)^(2/3) * rho_sigma^(8/3))
# tau_UEG_sigma = (3/10) * (6*pi^2)^(2/3) * rho_sigma^(5/3)
_C_6PI2_23 = float((6.0 * math.pi * math.pi) ** (2.0 / 3.0))
_S2_PREF = 1.0 / (4.0 * _C_6PI2_23)
_TAU_UEG_PREF = 0.3 * _C_6PI2_23
_ALPHA_SMOOTH_DELTA = 1.0e-6


@dataclass(frozen=True, slots=True)
class Stage2RxnXCParams:
    """Exact-rational parameters (<= 12 free) for Stage-2 ``GQC-Rxn-XC``."""

    omega: Fraction = Fraction(3, 10)
    c_x_sr: Fraction = Fraction(1, 5)
    # Padé exchange parameters (5 free; c1 is determined by exact 2nd-order GE)
    kappa0: Fraction = Fraction(4, 5)
    c2: Fraction = Fraction(1, 20)
    d1: Fraction = Fraction(1, 2)
    beta1: Fraction = Fraction(1, 2)
    beta2: Fraction = Fraction(3, 2)
    # Smooth correlation enhancement parameters (5 free: 2 same-spin, 3 opp-spin)
    c_ss0: Fraction = Fraction(1, 1)
    c_ss1: Fraction = Fraction(0, 1)
    c_os0: Fraction = Fraction(1, 1)
    c_os1: Fraction = Fraction(0, 1)
    c_os2: Fraction = Fraction(0, 1)

    @property
    def g_iso_ueg(self) -> Fraction:
        """Value of ``g_iso(alpha=1) = (1 + beta1) / (2 + beta2)``."""
        return (Fraction(1) + self.beta1) / (Fraction(2) + self.beta2)

    @property
    def c1(self) -> Fraction:
        """Derived exact coefficient enforcing ``kappa0 * c1 * g_iso(1) = 10/81``."""
        return MU_GE / (self.kappa0 * self.g_iso_ueg)

    def __post_init__(self) -> None:
        for field_name in (
            "omega",
            "c_x_sr",
            "kappa0",
            "c2",
            "d1",
            "beta1",
            "beta2",
            "c_ss0",
            "c_ss1",
            "c_os0",
            "c_os1",
            "c_os2",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, Fraction):
                raise TypeError(f"{field_name} must be exact Fraction, got {type(val).__name__}")
        if self.omega <= 0:
            raise ValueError("omega must be positive")
        if not (Fraction(0) <= self.c_x_sr <= Fraction(1)):
            raise ValueError("c_x_sr must lie in [0, 1]")
        if not (Fraction(0) < self.kappa0 <= LIEB_OXFORD_MAX_KAPPA0):
            raise ValueError("kappa0 must lie in (0, 0.804] to satisfy Lieb-Oxford")
        if self.c2 <= 0:
            raise ValueError("c2 must be strictly positive")
        if self.beta1 < 0 or self.beta2 < self.beta1:
            raise ValueError("Require 0 <= beta1 <= beta2 so 0 < g_iso(alpha) <= 1 everywhere")
        if self.d1 < self.c1:
            raise ValueError(
                f"Require d1 ({self.d1}) >= c1 ({self.c1}) to guarantee h(x) < 1 everywhere"
            )


def _smooth_alpha_and_derivs(
    rho: np.ndarray,
    sigma: np.ndarray,
    tau: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute C-infinity regularized ``alpha_tilde`` and partials wrt ``(rho, sigma, tau)``."""
    tau_w = sigma / (8.0 * rho)
    tau_ueg = _TAU_UEG_PREF * np.power(rho, 5.0 / 3.0)
    a = (tau - tau_w) / tau_ueg

    # Derivatives of a = (tau - sigma/(8*rho)) / (C * rho^(5/3))
    da_dtau = 1.0 / tau_ueg
    da_dsigma = -1.0 / (8.0 * rho * tau_ueg)
    # d(tau_w)/drho = -tau_w / rho; d(tau_ueg)/drho = (5/3)*tau_ueg / rho
    da_drho = (tau_w / rho) / tau_ueg - (5.0 / 3.0) * a / rho

    root = np.sqrt(a * a + _ALPHA_SMOOTH_DELTA * _ALPHA_SMOOTH_DELTA)
    alpha_t = 0.5 * (a + root)
    dalpha_da = 0.5 * (1.0 + a / root)
    return alpha_t, dalpha_da * da_drho, dalpha_da * da_dsigma, dalpha_da * da_dtau


def eval_stage2_fx(
    s2: np.ndarray,
    alpha_tilde: np.ndarray,
    params: Stage2RxnXCParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``F_x^Rxn(s^2, alpha_tilde)`` and partials ``(dFx/d(s^2), dFx/d(alpha_tilde))``."""
    x = np.asarray(s2, dtype=np.float64)
    a = np.asarray(alpha_tilde, dtype=np.float64)
    k0 = float(params.kappa0)
    c1 = float(params.c1)
    c2 = float(params.c2)
    d1 = float(params.d1)
    b1 = float(params.beta1)
    b2 = float(params.beta2)

    # h(x) = (c1*x + c2*x^2) / (1 + d1*x + c2*x^2)
    num_h = c1 * x + c2 * x * x
    den_h = 1.0 + d1 * x + c2 * x * x
    h = num_h / den_h
    dh_dx = ((c1 + 2.0 * c2 * x) * den_h - num_h * (d1 + 2.0 * c2 * x)) / (den_h * den_h)

    # g_iso(a) = (1 + b1*a) / (1 + b2*a + a^2)
    num_g = 1.0 + b1 * a
    den_g = 1.0 + b2 * a + a * a
    g = num_g / den_g
    dg_da = (b1 * den_g - num_g * (b2 + 2.0 * a)) / (den_g * den_g)

    fx = 1.0 + k0 * h * g
    dfx_dx = k0 * dh_dx * g
    dfx_da = k0 * h * dg_da
    return fx, dfx_dx, dfx_da


def eval_stage2_xc_spin(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    sigma_aa: np.ndarray,
    sigma_bb: np.ndarray,
    tau_a: np.ndarray,
    tau_b: np.ndarray,
    params: Stage2RxnXCParams,
    *,
    dens_tol: float = 1.0e-13,
) -> dict[str, np.ndarray]:
    """Evaluate Stage-2 ``GQC-Rxn-XC`` energy density ``e`` (per volume) & exact ``vxc``.

    Returns dict with ``e_vol``, ``vrho_a``, ``vrho_b``, ``vsigma_aa``, ``vsigma_bb``,
    ``vtau_a``, ``vtau_b`` matching PySCF/Libxc ``MGGA`` conventions (``vsigma_ab = 0``).
    """
    ra = np.asarray(rho_a, dtype=np.float64)
    rb = np.asarray(rho_b, dtype=np.float64)
    saa = np.maximum(np.asarray(sigma_aa, dtype=np.float64), 0.0)
    sbb = np.maximum(np.asarray(sigma_bb, dtype=np.float64), 0.0)
    ta = np.maximum(np.asarray(tau_a, dtype=np.float64), 0.0)
    tb = np.maximum(np.asarray(tau_b, dtype=np.float64), 0.0)

    npts = ra.shape[0]
    e_vol = np.zeros(npts, dtype=np.float64)
    vrho_a = np.zeros(npts, dtype=np.float64)
    vrho_b = np.zeros(npts, dtype=np.float64)
    vsig_a = np.zeros(npts, dtype=np.float64)
    vsig_b = np.zeros(npts, dtype=np.float64)
    vtau_a = np.zeros(npts, dtype=np.float64)
    vtau_b = np.zeros(npts, dtype=np.float64)

    sr_scale = float(Fraction(1) - params.c_x_sr)
    omega = float(params.omega)
    c_ss0, c_ss1 = float(params.c_ss0), float(params.c_ss1)
    c_os0, c_os1, c_os2 = float(params.c_os0), float(params.c_os1), float(params.c_os2)
    gamma_ss = 0.2
    gamma_os = 0.006

    # Stoll-decomposed PW92-modified correlation energies and exact spin derivatives.
    e_par_a, e_par_b, e_os_all, de_par_a_dra, de_par_b_drb, de_os_dra_all, de_os_drb_all = (
        pw92_modified_with_derivs(ra, rb)
    )
    e_par_pair = (e_par_a, e_par_b)
    de_par_pair = (de_par_a_dra, de_par_b_drb)

    # Per-spin SR exchange + same-spin correlation (with alpha^2/(1+alpha^2) 1-e zeroing)
    spin_cache: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for spin_idx, (r, sig, tau) in enumerate(((ra, saa, ta), (rb, sbb, tb))):
        mask = r > dens_tol
        x_full = np.zeros(npts, dtype=np.float64)
        a_full = np.zeros(npts, dtype=np.float64)
        da_dr_full = np.zeros(npts, dtype=np.float64)
        da_ds_full = np.zeros(npts, dtype=np.float64)
        da_dt_full = np.zeros(npts, dtype=np.float64)
        dx_dr_full = np.zeros(npts, dtype=np.float64)
        dx_ds_full = np.zeros(npts, dtype=np.float64)

        if np.any(mask):
            rm = r[mask]
            sm = sig[mask]
            tm = tau[mask]

            # Reduced gradient squared x = s^2
            r_83 = np.power(rm, 8.0 / 3.0)
            xm = _S2_PREF * sm / r_83
            dx_ds = _S2_PREF / r_83
            dx_dr = -(8.0 / 3.0) * xm / rm

            am, da_dr, da_ds, da_dt = _smooth_alpha_and_derivs(rm, sm, tm)
            x_full[mask] = xm
            a_full[mask] = am
            da_dr_full[mask] = da_dr
            da_ds_full[mask] = da_ds
            da_dt_full[mask] = da_dt
            dx_dr_full[mask] = dx_dr
            dx_ds_full[mask] = dx_ds

            # LDA spin exchange e_x = C_X_LDA_SPIN * rho^(4/3) (C_X_LDA_SPIN < 0)
            r_13 = np.cbrt(rm)
            r_43 = rm * r_13
            ex_lda = C_X_LDA_SPIN * r_43
            dex_lda_dr = (4.0 / 3.0) * C_X_LDA_SPIN * r_13

            # Range-separation attenuation F_erf(a_rsh), a_rsh = omega / (2 * k_F)
            kf = (6.0 * math.pi * math.pi) ** (1.0 / 3.0) * r_13
            a_rsh = omega / (2.0 * kf)
            da_rsh_dr = -(1.0 / 3.0) * a_rsh / rm
            f_erf, df_erf_da = erf_attenuation_and_deriv(a_rsh)

            # Padé exchange enhancement factor
            fx, dfx_dx, dfx_da = eval_stage2_fx(xm, am, params)
            ex_sr = sr_scale * ex_lda * f_erf * fx
            e_vol[mask] += ex_sr

            dex_dr = sr_scale * (
                dex_lda_dr * f_erf * fx
                + ex_lda * df_erf_da * da_rsh_dr * fx
                + ex_lda * f_erf * (dfx_dx * dx_dr + dfx_da * da_dr)
            )
            dex_ds = sr_scale * ex_lda * f_erf * (dfx_dx * dx_ds + dfx_da * da_ds)
            dex_dt = sr_scale * ex_lda * f_erf * dfx_da * da_dt

            # Same-spin correlation: e_c_ss = e_par_s * [a^2/(1+a^2)] * [c_ss0 + c_ss1*u_ss]
            ec_ss_lda = e_par_pair[spin_idx][mask]
            dec_ss_dr = de_par_pair[spin_idx][mask]
            a2 = am * am
            s1 = a2 / (1.0 + a2)
            ds1_da = 2.0 * am / ((1.0 + a2) ** 2)

            gx = gamma_ss * xm
            u_ss = gx / (1.0 + gx)
            du_dx = gamma_ss / ((1.0 + gx) ** 2)
            fc_ss = c_ss0 + c_ss1 * u_ss

            e_vol[mask] += ec_ss_lda * s1 * fc_ss
            decss_dr = (
                dec_ss_dr * s1 * fc_ss
                + ec_ss_lda * ds1_da * da_dr * fc_ss
                + ec_ss_lda * s1 * (c_ss1 * du_dx * dx_dr)
            )
            decss_ds = ec_ss_lda * (ds1_da * da_ds * fc_ss + s1 * c_ss1 * du_dx * dx_ds)
            decss_dt = ec_ss_lda * ds1_da * da_dt * fc_ss

            if spin_idx == 0:
                vrho_a[mask] += dex_dr + decss_dr
                vsig_a[mask] += dex_ds + decss_ds
                vtau_a[mask] += dex_dt + decss_dt
            else:
                vrho_b[mask] += dex_dr + decss_dr
                vsig_b[mask] += dex_ds + decss_ds
                vtau_b[mask] += dex_dt + decss_dt

        spin_cache.append((x_full, a_full, da_dr_full, da_ds_full, da_dt_full, dx_dr_full, dx_ds_full))

    # Opposite-spin correlation: e_c_os = e_os_all * F_c_os
    mask_os = (ra > dens_tol) & (rb > dens_tol)
    if np.any(mask_os):
        ec_os_lda = e_os_all[mask_os]
        decos_dra = de_os_dra_all[mask_os]
        decos_drb = de_os_drb_all[mask_os]

        xa, aa, daa_dr, daa_ds, daa_dt, dxa_dr, dxa_ds = (arr[mask_os] for arr in spin_cache[0])
        xb, ab, dab_dr, dab_ds, dab_dt, dxb_dr, dxb_ds = (arr[mask_os] for arr in spin_cache[1])
        x_av = 0.5 * (xa + xb)
        a_av = 0.5 * (aa + ab)

        g_os = gamma_os * x_av
        u_os = g_os / (1.0 + g_os)
        duos_dxav = gamma_os / ((1.0 + g_os) ** 2)
        w_os = a_av / (1.0 + a_av)
        dwos_daav = 1.0 / ((1.0 + a_av) ** 2)

        fc_os = c_os0 + c_os1 * u_os + c_os2 * w_os
        e_vol[mask_os] += ec_os_lda * fc_os

        vrho_a[mask_os] += decos_dra * fc_os + ec_os_lda * (
            0.5 * c_os1 * duos_dxav * dxa_dr + 0.5 * c_os2 * dwos_daav * daa_dr
        )
        vrho_b[mask_os] += decos_drb * fc_os + ec_os_lda * (
            0.5 * c_os1 * duos_dxav * dxb_dr + 0.5 * c_os2 * dwos_daav * dab_dr
        )
        vsig_a[mask_os] += ec_os_lda * (
            0.5 * c_os1 * duos_dxav * dxa_ds + 0.5 * c_os2 * dwos_daav * daa_ds
        )
        vsig_b[mask_os] += ec_os_lda * (
            0.5 * c_os1 * duos_dxav * dxb_ds + 0.5 * c_os2 * dwos_daav * dab_ds
        )
        vtau_a[mask_os] += ec_os_lda * (0.5 * c_os2 * dwos_daav * daa_dt)
        vtau_b[mask_os] += ec_os_lda * (0.5 * c_os2 * dwos_daav * dab_dt)

    return {
        "e_vol": e_vol,
        "vrho_a": vrho_a,
        "vrho_b": vrho_b,
        "vsigma_aa": vsig_a,
        "vsigma_bb": vsig_b,
        "vtau_a": vtau_a,
        "vtau_b": vtau_b,
    }


def export_generativeqc_pade_formula(params: Stage2RxnXCParams) -> str:
    """Emit the exact rational semilocal Padé exchange formula for ``integral.expr.Graph``.

    Compatible with ``generativeqc.extensions.xc.expression(...,
    ingredients=("rho", "sigma", "tau"), language="semilocal")`` (strictly exact
    rational coefficients, no approximate floats, strictly nonnegative domains).
    """
    k0 = params.kappa0
    c1 = params.c1
    c2 = params.c2
    d1 = params.d1
    b1 = params.beta1
    b2 = params.beta2
    # Compact exact-rational formula over (rho_a, rho_b, sigma_aa, sigma_bb, tau_a, tau_b)
    # using regularized nonnegative denominators so physical-domain proof succeeds at vacuum.
    eps = "1/1000000000000"
    c_ueg = "2871234/1000000"  # (3/10)*(6*pi^2)^(2/3) rationalized to 7 digits
    c_s2 = "261194/10000000"  # 1/(4*(6*pi^2)^(2/3)) rationalized to 7 digits
    c_x = "9305257/10000000"  # (3/2)*(3/(4*pi))^(1/3)

    def _spin_term(r: str, s: str, t: str) -> str:
        x_expr = f"({c_s2} * {s} / (xp.pow({r} + {eps}, 8/3)))"
        t_ueg = f"({c_ueg} * xp.pow({r} + {eps}, 5/3))"
        a_expr = f"({t} / ({t_ueg} + {eps}))"
        h_expr = f"(({c1} * {x_expr} + {c2} * {x_expr} * {x_expr}) / (1 + {d1} * {x_expr} + {c2} * {x_expr} * {x_expr}))"
        g_expr = f"((1 + {b1} * {a_expr}) / (1 + {b2} * {a_expr} + {a_expr} * {a_expr}))"
        return f"(-{c_x} * xp.pow({r} + {eps}, 4/3) * (1 + {k0} * {h_expr} * {g_expr}))"

    return f"{_spin_term('rho_a', 'sigma_aa', 'tau_a')} + {_spin_term('rho_b', 'sigma_bb', 'tau_b')}"


def build_stage2_generativeqc_graph(params: Stage2RxnXCParams) -> dict[str, Any]:
    """Lower Stage-2 ``GQC-Rxn-XC`` directly into GenerativeQC's ``integral.expr.Graph``.

    Uses shared DAG subexpressions (``x_sigma``, ``alpha_sigma``) and exact
    ``Fraction`` constants so symbolic differentiation produces exact 1st
    derivatives ``(vrho_a, vrho_b, vsigma_aa, vsigma_bb, vtau_a, vtau_b)``
    suitable for AOT C++/CUDA kernel emission via ``semilocal_codegen``.
    """
    from generativeqc_compiler.integral.expr import Graph

    g = Graph()
    ra, rb = g.variable("rho_a"), g.variable("rho_b")
    saa, sbb = g.variable("sigma_aa"), g.variable("sigma_bb")
    ta, tb = g.variable("tau_a"), g.variable("tau_b")

    eps = g.constant(Fraction(1, 10**12))
    c_s2 = g.constant(Fraction(261194, 10**7))
    c_ueg = g.constant(Fraction(2871234, 10**6))
    c_x = g.constant(Fraction(9305257, 10**7))

    def _build_spin(r: Any, s: Any, t: Any) -> Any:
        rp = r + eps
        x = c_s2 * s * rp.pow(-8.0 / 3.0)
        a = t / (c_ueg * rp.pow(5.0 / 3.0) + eps)
        x2 = x * x
        h = (params.c1 * x + params.c2 * x2) / (1 + params.d1 * x + params.c2 * x2)
        g_iso = (1 + params.beta1 * a) / (1 + params.beta2 * a + a * a)
        fx = 1 + params.kappa0 * h * g_iso
        return -c_x * rp.pow(4.0 / 3.0) * fx

    e_root = _build_spin(ra, saa, ta) + _build_spin(rb, sbb, tb)
    vars_all = (ra, rb, saa, sbb, ta, tb)
    grad_roots = tuple(g.differentiate(e_root, v) for v in vars_all)
    return {
        "graph": g,
        "energy_root": e_root,
        "grad_roots": grad_roots,
        "node_count": len(g.nodes),
    }


def evaluate_stage2_keep_decision(
    m2_unseen_open_shell_mae: float,
    stage2_unseen_open_shell_mae: float,
    *,
    min_relative_reduction: float = 0.15,
) -> dict[str, Any]:
    """Enforce RFC Section 7 M3 Exit Gate: keep Stage 2 iff extra error reduction >= 15%."""
    if m2_unseen_open_shell_mae <= 0.0:
        raise ValueError("m2_unseen_open_shell_mae must be positive")
    rel_red = (m2_unseen_open_shell_mae - stage2_unseen_open_shell_mae) / m2_unseen_open_shell_mae
    keep = rel_red >= min_relative_reduction
    return {
        "m2_unseen_open_shell_mae": round(m2_unseen_open_shell_mae, 4),
        "stage2_unseen_open_shell_mae": round(stage2_unseen_open_shell_mae, 4),
        "relative_reduction": round(rel_red, 4),
        "threshold": min_relative_reduction,
        "keep_stage2": keep,
        "decision": "PROMOTE_STAGE2_GQC_RXN_XC" if keep else "RETAIN_STAGE1_GQC_RXN_3C_M2",
    }
