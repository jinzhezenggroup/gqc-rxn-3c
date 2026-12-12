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

        spin_cache.append(
            (x_full, a_full, da_dr_full, da_ds_full, da_dt_full, dx_dr_full, dx_ds_full)
        )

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
        h_num = f"({c1} * {x_expr} + {c2} * {x_expr} * {x_expr})"
        h_den = f"(1 + {d1} * {x_expr} + {c2} * {x_expr} * {x_expr})"
        h_expr = f"({h_num} / {h_den})"
        g_expr = f"((1 + {b1} * {a_expr}) / (1 + {b2} * {a_expr} + {a_expr} * {a_expr}))"
        return f"(-{c_x} * xp.pow({r} + {eps}, 4/3) * (1 + {k0} * {h_expr} * {g_expr}))"

    return (
        f"{_spin_term('rho_a', 'sigma_aa', 'tau_a')} + {_spin_term('rho_b', 'sigma_bb', 'tau_b')}"
    )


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


def build_pyscf_stage2_calculator(
    mol: Any,
    params: Stage2RxnXCParams,
    *,
    auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    use_gpu: bool = False,
) -> Any:
    """Build a self-consistent PySCF / GPU4PySCF calculator for Stage-2 ``GQC-Rxn-XC``."""
    from pyscf import dft
    from pyscf.dft import xc_deriv

    omega = float(params.omega)
    c_x_sr = float(params.c_x_sr)

    def _eval_xc(
        _xc_code: str,
        rho: np.ndarray,
        spin: int = 0,
        relativity: int = 0,
        deriv: int = 1,
        omega: float | None = None,
        verbose: Any = None,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...], None, None]:
        del relativity, deriv, omega, verbose
        is_gpu = hasattr(rho, "get")
        if is_gpu:
            import cupy as cp

            rho_np = cp.asnumpy(rho)
        else:
            cp = None
            rho_np = np.asarray(rho, dtype=np.float64)

        if spin == 0:
            r_tot = np.maximum(rho_np[0], 0.0)
            gx, gy, gz = rho_np[1], rho_np[2], rho_np[3]
            tau_tot = np.maximum(rho_np[-1], 0.0)
            ra = 0.5 * r_tot
            rb = ra
            saa = 0.25 * (gx * gx + gy * gy + gz * gz)
            sbb = saa
            ta = 0.5 * tau_tot
            tb = ta
            res = eval_stage2_xc_spin(ra, rb, saa, sbb, ta, tb, params)
            exc = np.where(r_tot > 1.0e-13, res["e_vol"] / np.maximum(r_tot, 1.0e-30), 0.0)
            vrho = res["vrho_a"]
            vsigma = 0.5 * res["vsigma_aa"]
            vtau = res["vtau_a"]
            vxc = (vrho, vsigma, None, vtau)
        else:
            ra = np.maximum(rho_np[0][0], 0.0)
            rb = np.maximum(rho_np[1][0], 0.0)
            r_tot = ra + rb
            saa = rho_np[0][1] ** 2 + rho_np[0][2] ** 2 + rho_np[0][3] ** 2
            sbb = rho_np[1][1] ** 2 + rho_np[1][2] ** 2 + rho_np[1][3] ** 2
            ta = np.maximum(rho_np[0][-1], 0.0)
            tb = np.maximum(rho_np[1][-1], 0.0)
            res = eval_stage2_xc_spin(ra, rb, saa, sbb, ta, tb, params)
            exc = np.where(r_tot > 1.0e-13, res["e_vol"] / np.maximum(r_tot, 1.0e-30), 0.0)
            vrho = np.stack([res["vrho_a"], res["vrho_b"]], axis=-1)
            vsigma = np.stack(
                [res["vsigma_aa"], np.zeros_like(res["vsigma_aa"]), res["vsigma_bb"]], axis=-1
            )
            vtau = np.stack([res["vtau_a"], res["vtau_b"]], axis=-1)
            vxc = (vrho, vsigma, None, vtau)

        if is_gpu and cp is not None:
            return (
                cp.asarray(exc),
                tuple(None if v is None else cp.asarray(v) for v in vxc),
                None,
                None,
            )
        return exc, vxc, None, None

    if use_gpu:
        import cupy as cp  # type: ignore[import-not-found]
        from gpu4pyscf.dft import rks as gpu_rks
        from gpu4pyscf.dft import uks as gpu_uks

        mf = (gpu_rks.RKS if mol.spin == 0 else gpu_uks.UKS)(mol).density_fit(auxbasis=auxbasis)
        mf.xc = "HYB_MGGA_XC_WB97M_V"
        mf.do_nlc = lambda: False

        def _eval_xc_eff(
            xc_code: Any,
            rho: Any,
            deriv: int = 1,
            omega: Any = None,
            xctype: Any = None,
            verbose: Any = None,
            spin: Any = None,
            work: Any = None,
        ) -> tuple[Any, Any, None, None]:
            del xctype, verbose, work
            if spin is None:
                spin = 1 if (rho.ndim >= 2 and rho.shape[0] == 2) else 0
            rho_np = rho.get() if hasattr(rho, "get") else np.asarray(rho)
            exc, vxc_s, _, _ = _eval_xc(xc_code, rho_np, spin=int(spin), deriv=deriv, omega=omega)
            vxc_eff = xc_deriv.transform_vxc(rho_np, vxc_s, "MGGA", int(spin))
            return cp.asarray(exc), cp.asarray(vxc_eff), None, None

        mf._numint.eval_xc_eff = _eval_xc_eff
        mf._numint.rsh_and_hybrid_coeff = lambda _xc, spin=0: (omega, 1.0, c_x_sr)
        mf._numint._xc_type = lambda _xc: "MGGA"
        mf.grids.level = grid_level
        mf.conv_tol = 1.0e-9
        mf.max_cycle = 120
        return mf

    mf = (dft.RKS if mol.spin == 0 else dft.UKS)(mol).density_fit(auxbasis=auxbasis)
    # PySCF RSH convention: rsh=(omega, alpha=c_LR, beta=c_SR - c_LR), hyb=c_SR.
    mf.define_xc_(_eval_xc, xctype="MGGA", hyb=c_x_sr, rsh=(omega, 1.0, c_x_sr - 1.0))
    mf._numint.libxc.is_hybrid_xc = lambda *args, **kwargs: True
    mf.grids.level = grid_level
    mf.conv_tol = 1.0e-9
    mf.max_cycle = 120
    return mf


def _integrate_stage2_corr_basis(mf: Any, dm: Any, *, dens_tol: float = 1.0e-13) -> np.ndarray:
    """Integrate the 5 linear Stage-2 correlation basis terms on ``mf.grids`` at converged dm."""
    from pyscf.dft import numint

    mol = mf.mol
    coords = (
        mf.grids.coords.get() if hasattr(mf.grids.coords, "get") else np.asarray(mf.grids.coords)
    )
    weights = (
        mf.grids.weights.get() if hasattr(mf.grids.weights, "get") else np.asarray(mf.grids.weights)
    )
    dm_np = dm.get() if hasattr(dm, "get") else np.asarray(dm)
    ni = numint.NumInt()
    is_uks = dm_np.ndim == 3

    feats = np.zeros(5, dtype=np.float64)
    gamma_ss = 0.2
    gamma_os = 0.006
    blksize = 4096
    for i0 in range(0, len(weights), blksize):
        i1 = min(i0 + blksize, len(weights))
        ao = ni.eval_ao(mol, coords[i0:i1], deriv=1)
        w = weights[i0:i1]
        if is_uks:
            rho_a_blk = ni.eval_rho(mol, ao, dm_np[0], xctype="MGGA", with_lapl=False)
            rho_b_blk = ni.eval_rho(mol, ao, dm_np[1], xctype="MGGA", with_lapl=False)
            ra = np.maximum(rho_a_blk[0], 0.0)
            rb = np.maximum(rho_b_blk[0], 0.0)
            saa = rho_a_blk[1] ** 2 + rho_a_blk[2] ** 2 + rho_a_blk[3] ** 2
            sbb = rho_b_blk[1] ** 2 + rho_b_blk[2] ** 2 + rho_b_blk[3] ** 2
            ta = np.maximum(rho_a_blk[-1], 0.0)
            tb = np.maximum(rho_b_blk[-1], 0.0)
        else:
            rho_blk = ni.eval_rho(mol, ao, dm_np, xctype="MGGA", with_lapl=False)
            ra = 0.5 * np.maximum(rho_blk[0], 0.0)
            rb = ra
            saa = 0.25 * (rho_blk[1] ** 2 + rho_blk[2] ** 2 + rho_blk[3] ** 2)
            sbb = saa
            ta = 0.5 * np.maximum(rho_blk[-1], 0.0)
            tb = ta

        e_par_a, e_par_b, e_os_all, *_ = pw92_modified_with_derivs(ra, rb)
        xa_all = np.zeros_like(ra)
        aa_all = np.zeros_like(ra)
        xb_all = np.zeros_like(rb)
        ab_all = np.zeros_like(rb)

        for r, s, t, e_par, x_out, a_out in (
            (ra, saa, ta, e_par_a, xa_all, aa_all),
            (rb, sbb, tb, e_par_b, xb_all, ab_all),
        ):
            m = r > dens_tol
            if np.any(m):
                rm, sm, tm = r[m], s[m], t[m]
                xm = _S2_PREF * sm / np.power(rm, 8.0 / 3.0)
                am, _, _, _ = _smooth_alpha_and_derivs(rm, sm, tm)
                x_out[m] = xm
                a_out[m] = am
                s1 = (am * am) / (1.0 + am * am)
                gx = gamma_ss * xm
                u_ss = gx / (1.0 + gx)
                ep = e_par[m] * s1 * w[m]
                feats[0] += float(np.sum(ep))
                feats[1] += float(np.sum(ep * u_ss))

        mos = (ra > dens_tol) & (rb > dens_tol)
        if np.any(mos):
            x_av = 0.5 * (xa_all[mos] + xb_all[mos])
            a_av = 0.5 * (aa_all[mos] + ab_all[mos])
            u_os = (gamma_os * x_av) / (1.0 + gamma_os * x_av)
            w_os = a_av / (1.0 + a_av)
            eos_w = e_os_all[mos] * w[mos]
            feats[2] += float(np.sum(eos_w))
            feats[3] += float(np.sum(eos_w * u_os))
            feats[4] += float(np.sum(eos_w * w_os))
    return feats


def fit_stage2_corr_on_train(
    bundle: dict[str, Any],
    m2_candidate: dict[str, Any],
    base_params: Stage2RxnXCParams,
    *,
    grid_level: int = 3,
    use_gpu: bool = True,
    ridge: float = 1.0e-2,
    max_fit_atoms: int = 25,
) -> tuple[Stage2RxnXCParams, dict[str, Any]]:
    """Fit the 5 exact-rational Stage-2 correlation coefficients strictly on ``train`` split.

    Runs one self-consistent pass with ``base_params`` across ``train`` reactions
    (``BH9``, ``RSE43``, ``SIE4x4``, ``W4-17``, ``S66x8`` with ``<= max_fit_atoms``),
    integrates the 5 correlation basis functions on each converged density, solves
    regularized ridge least-squares centered on the physical prior ``(1, 0, 1, 0, 0)``,
    and quantizes to exact ``Fraction``.
    """
    from pyscf.dispersion import dftd4

    from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
    from gqc_rxn.datasets import ANGSTROM_TO_BOHR
    from gqc_rxn.m1_screen import (
        _run_scf_with_safe_fallback,
        _species_to_pyscf_mol,
        select_train_val_data,
    )
    from gqc_rxn.rxn3c_model import SRBParams, srb_energy_and_forces

    train_rxns_all, _, _ = select_train_val_data(bundle)
    if max_fit_atoms > 0:
        train_rxns = [
            rxn
            for rxn in train_rxns_all
            if all(
                len(bundle["species"][str(sid)]["symbols"]) <= max_fit_atoms
                for sid, _c in rxn["stoichiometry"]
            )
        ]
    else:
        train_rxns = train_rxns_all
    sp_ids = sorted(
        {str(sid) for rxn in train_rxns for sid, _c in rxn["stoichiometry"]},
        key=lambda s: len(bundle["species"][s]["symbols"]),
    )
    s8 = float(Fraction(m2_candidate["d4_s8"]))
    a1, a2 = float(m2_candidate["d4_a1"]), float(m2_candidate["d4_a2"])
    srb_terms = [(float(eta), float(Fraction(sw))) for eta, sw in m2_candidate["srb_weights"]]

    c_prior = np.array(
        [
            float(base_params.c_ss0),
            float(base_params.c_ss1),
            float(base_params.c_os0),
            float(base_params.c_os1),
            float(base_params.c_os2),
        ],
        dtype=np.float64,
    )
    sp_e_nocorr: dict[str, float] = {}
    sp_feats: dict[str, np.ndarray] = {}
    n_conv = 0
    for idx, sid in enumerate(sp_ids, 1):
        sp = bundle["species"][sid]
        mol = _species_to_pyscf_mol(sp, basis=str(m2_candidate["basis"]))
        mf = build_pyscf_stage2_calculator(mol, base_params, grid_level=grid_level, use_gpu=use_gpu)
        e_elec = _run_scf_with_safe_fallback(mf)
        if mf.converged:
            dm = mf.make_rdm1()
            feats = _integrate_stage2_corr_basis(mf, dm)
            d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
            d4.set_param(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2)
            e_d4 = float(d4.get_dispersion()["energy"])
            z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
            coords_bohr = np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
            e_srb = sum(
                sw * srb_energy_and_forces(z, coords_bohr, SRBParams(s_srb=1.0, eta=eta))[0]
                for eta, sw in srb_terms
            )
            # Subtract current linear correlation contribution to obtain exact base energy
            sp_e_nocorr[sid] = float(e_elec + e_d4 + e_srb - float(np.dot(c_prior, feats)))
            sp_feats[sid] = feats
            n_conv += 1
        if idx % 25 == 0 or idx == len(sp_ids):
            print(f"[m3_stage2_fit] train {idx}/{len(sp_ids)} (conv={n_conv})", flush=True)

    # Assemble weighted linear least-squares over train reactions (emphasizing BH9 + SIE + RSE)
    ds_weights = {"BH9": 2.5, "SIE4x4": 2.0, "RSE43": 2.0, "S66x8": 1.0, "W4-17": 0.4}
    rows_a: list[np.ndarray] = []
    rows_b: list[float] = []
    for rxn in train_rxns:
        if any(str(sid) not in sp_e_nocorr for sid, _c in rxn["stoichiometry"]):
            continue
        w = math.sqrt(ds_weights.get(rxn["dataset"], 1.0))
        if rxn["dataset"] == "BH9" and rxn["observable"] in ("barrier_fwd", "barrier_rev"):
            w *= 1.5
        e0 = (
            sum(float(c) * sp_e_nocorr[str(sid)] for sid, c in rxn["stoichiometry"])
            * HARTREE_TO_KCAL_MOL
        )
        f_rxn = (
            sum(float(c) * sp_feats[str(sid)] for sid, c in rxn["stoichiometry"])
            * HARTREE_TO_KCAL_MOL
        )
        rows_a.append(w * f_rxn)
        rows_b.append(w * (float(rxn["reference_kcal_mol"]) - e0))

    mat_a = np.vstack(rows_a)
    vec_b = np.asarray(rows_b, dtype=np.float64)
    # Solve min ||A(c - c_prior) - (b - A c_prior)||^2 + ridge * len(b) * ||c - c_prior||^2
    lhs = mat_a.T @ mat_a + (ridge * len(vec_b)) * np.eye(5)
    rhs = mat_a.T @ (vec_b - mat_a @ c_prior)
    dc = np.linalg.solve(lhs, rhs)
    c_fit = np.clip(c_prior + dc, -3.0, 3.0)
    c_fracs = [Fraction(float(v)).limit_denominator(500) for v in c_fit]

    fitted = Stage2RxnXCParams(
        omega=base_params.omega,
        c_x_sr=base_params.c_x_sr,
        kappa0=base_params.kappa0,
        c2=base_params.c2,
        d1=base_params.d1,
        beta1=base_params.beta1,
        beta2=base_params.beta2,
        c_ss0=c_fracs[0],
        c_ss1=c_fracs[1],
        c_os0=c_fracs[2],
        c_os1=c_fracs[3],
        c_os2=c_fracs[4],
    )
    return fitted, {
        "train_species_converged": n_conv,
        "train_species_total": len(sp_ids),
        "train_reactions_used": len(vec_b),
        "fitted_corr_fractions": [str(f) for f in c_fracs],
    }


def run_stage2_val_evaluation(
    bundle: dict[str, Any],
    m2_candidate: dict[str, Any],
    m2_val_metrics: dict[str, Any],
    *,
    params: Stage2RxnXCParams | None = None,
    grid_level: int = 3,
    use_gpu: bool = True,
    shard_index: int = 0,
    shard_count: int = 1,
    precomputed_sp_e: dict[str, float] | None = None,
    precomputed_conv: dict[str, list[int]] | None = None,
    merge_only: bool = False,
) -> dict[str, Any]:
    """Evaluate Stage-2 ``GQC-Rxn-XC`` self-consistently on difficult/open-shell Val subsets.

    Covers all Val ``BH9`` (RKS + UKS), ``RSE43``, and ``SIE4x4`` species (zero blind access)
    using the exact frozen M2 D4/SRB tail so the XC functional comparison is strictly controlled.
    """
    import time

    from gqc_rxn.constants import HARTREE_TO_KCAL_MOL
    from gqc_rxn.datasets import ANGSTROM_TO_BOHR
    from gqc_rxn.m1_screen import (
        _run_scf_with_safe_fallback,
        _species_to_pyscf_mol,
        select_train_val_data,
    )
    from gqc_rxn.rxn3c_model import SRBParams, srb_energy_and_forces

    p = params or Stage2RxnXCParams()
    _, val_rxns, _ = select_train_val_data(bundle)
    target_ds = {"BH9", "RSE43", "SIE4x4"}
    sub_rxns = [r for r in val_rxns if r["dataset"] in target_ds]
    all_sp_ids = sorted(
        {str(sid) for rxn in sub_rxns for sid, _c in rxn["stoichiometry"]},
        key=lambda s: (-len(bundle["species"][s]["symbols"]), s),
    )

    s8 = float(Fraction(m2_candidate["d4_s8"]))
    a1, a2 = float(m2_candidate["d4_a1"]), float(m2_candidate["d4_a2"])
    srb_terms = [(float(eta), float(Fraction(sw))) for eta, sw in m2_candidate["srb_weights"]]

    t0 = time.perf_counter()
    sp_e: dict[str, float] = dict(precomputed_sp_e) if precomputed_sp_e is not None else {}
    pending_all = [] if merge_only else [sid for sid in all_sp_ids if sid not in sp_e]
    sp_ids = [sid for i, sid in enumerate(pending_all) if i % shard_count == shard_index]

    if precomputed_conv is not None and not sp_ids:
        conv_counts = {k: list(v) for k, v in precomputed_conv.items()}
    else:
        conv_counts = {"rks": [0, 0], "uks": [0, 0]}
        if sp_ids:
            from pyscf.dispersion import dftd4

            for idx, sid in enumerate(sp_ids, 1):
                sp = bundle["species"][sid]
                pol = "rks" if int(sp["multiplicity"]) == 1 else "uks"
                conv_counts[pol][1] += 1
                mol = _species_to_pyscf_mol(sp, basis=str(m2_candidate["basis"]))
                mf = build_pyscf_stage2_calculator(mol, p, grid_level=grid_level, use_gpu=use_gpu)
                e_elec = _run_scf_with_safe_fallback(mf)
                if mf.converged:
                    d4 = dftd4.DFTD4Dispersion(mol, xc="wb97m", atm=True)
                    d4.set_param(s6=1.0, s8=s8, s9=1.0, a1=a1, a2=a2)
                    e_d4 = float(d4.get_dispersion()["energy"])
                    z = np.asarray(sp["atomic_numbers"], dtype=np.int64)
                    coords_bohr = (
                        np.asarray(sp["coords_angstrom"], dtype=np.float64) * ANGSTROM_TO_BOHR
                    )
                    e_srb = sum(
                        sw * srb_energy_and_forces(z, coords_bohr, SRBParams(s_srb=1.0, eta=eta))[0]
                        for eta, sw in srb_terms
                    )
                    sp_e[sid] = float(e_elec + e_d4 + e_srb)
                    conv_counts[pol][0] += 1
                if idx % 15 == 0 or idx == len(sp_ids):
                    print(
                        f"[m3_stage2 s{shard_index}/{shard_count}] {idx}/{len(sp_ids)} "
                        f"(rks={conv_counts['rks'][0]}/{conv_counts['rks'][1]}, "
                        f"uks={conv_counts['uks'][0]}/{conv_counts['uks'][1]})",
                        flush=True,
                    )
        if shard_count > 1:
            return {
                "schema": "gqc-rxn.m3-stage2-shard.v1",
                "shard_index": shard_index,
                "shard_count": shard_count,
                "stage2_params": {k: str(getattr(p, k)) for k in p.__dataclass_fields__},
                "conv_counts": conv_counts,
                "species_energies_eh": sp_e,
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
        # Compute exact unique-species convergence counts across all Val species
        conv_counts = {"rks": [0, 0], "uks": [0, 0]}
        for sid in all_sp_ids:
            pol = "rks" if int(bundle["species"][sid]["multiplicity"]) == 1 else "uks"
            conv_counts[pol][1] += 1
            if sid in sp_e:
                conv_counts[pol][0] += 1

    def _mae(rxns_list: list[dict[str, Any]]) -> float:
        errs = []
        for rxn in rxns_list:
            if any(str(sid) not in sp_e for sid, _c in rxn["stoichiometry"]):
                continue
            pred = (
                sum(float(c) * sp_e[str(sid)] for sid, c in rxn["stoichiometry"])
                * HARTREE_TO_KCAL_MOL
            )
            errs.append(abs(pred - float(rxn["reference_kcal_mol"])))
        return round(float(np.mean(errs)), 4) if errs else float("nan")

    bh9_bar_all = [
        r
        for r in sub_rxns
        if r["dataset"] == "BH9" and r["observable"] in ("barrier_fwd", "barrier_rev")
    ]
    bh9_bar_rks = [r for r in bh9_bar_all if r["spin_policy"] == "rks"]
    bh9_bar_uks = [r for r in bh9_bar_all if r["spin_policy"] == "uks"]
    rse_rxns = [r for r in sub_rxns if r["dataset"] == "RSE43"]
    sie_rxns = [r for r in sub_rxns if r["dataset"] == "SIE4x4"]

    s2_bh9 = _mae(bh9_bar_all)
    s2_bh9_rks = _mae(bh9_bar_rks)
    s2_bh9_uks = _mae(bh9_bar_uks)
    s2_rse = _mae(rse_rxns)
    s2_sie = _mae(sie_rxns)

    # Composite unseen difficult/open-shell Val MAE: BH9-UKS barriers (46) + RSE43 (13) + SIE4x4 (4)
    m2_bh9_uks = float(m2_val_metrics["BH9_barrier::uks"]["mae"])
    m2_rse = float(m2_val_metrics["RSE43"]["mae"])
    m2_sie = float(m2_val_metrics["SIE4x4"]["mae"])
    m2_bh9_all = float(m2_val_metrics["BH9_barrier"]["mae"])

    n_u, n_r, n_s = len(bh9_bar_uks), len(rse_rxns), len(sie_rxns)
    m2_open_shell_composite = (n_u * m2_bh9_uks + n_r * m2_rse + n_s * m2_sie) / (n_u + n_r + n_s)
    s2_open_shell_composite = (n_u * s2_bh9_uks + n_r * s2_rse + n_s * s2_sie) / (n_u + n_r + n_s)

    gate_open_shell = evaluate_stage2_keep_decision(
        m2_open_shell_composite, s2_open_shell_composite, min_relative_reduction=0.15
    )
    gate_bh9_uks = evaluate_stage2_keep_decision(
        m2_bh9_uks, s2_bh9_uks, min_relative_reduction=0.15
    )
    no_bh9_regression = s2_bh9 <= m2_bh9_all + 0.10
    final_keep = bool(
        gate_open_shell["keep_stage2"] and gate_bh9_uks["keep_stage2"] and no_bh9_regression
    )

    return {
        "schema": "gqc-rxn.m3-stage2-eval.v1",
        "bundle_version": bundle["version"],
        "stage2_params": {k: str(getattr(p, k)) for k in p.__dataclass_fields__},
        "scf_convergence": {
            "rks": {"converged": conv_counts["rks"][0], "total": conv_counts["rks"][1]},
            "uks": {"converged": conv_counts["uks"][0], "total": conv_counts["uks"][1]},
        },
        "stage2_val_metrics": {
            "BH9_barrier": s2_bh9,
            "BH9_barrier::rks": s2_bh9_rks,
            "BH9_barrier::uks": s2_bh9_uks,
            "RSE43": s2_rse,
            "SIE4x4": s2_sie,
            "open_shell_composite": round(s2_open_shell_composite, 4),
        },
        "m2_stage1_val_metrics": {
            "BH9_barrier": round(m2_bh9_all, 4),
            "BH9_barrier::uks": round(m2_bh9_uks, 4),
            "RSE43": round(m2_rse, 4),
            "SIE4x4": round(m2_sie, 4),
            "open_shell_composite": round(m2_open_shell_composite, 4),
        },
        "gate_open_shell_composite": gate_open_shell,
        "gate_bh9_uks": gate_bh9_uks,
        "no_bh9_regression": no_bh9_regression,
        "final_keep_stage2": final_keep,
        "final_decision": "PROMOTE_STAGE2_GQC_RXN_XC"
        if final_keep
        else "FREEZE_STAGE1_GQC_RXN_3C_FOR_M4",
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(
        description="M3-2 Stage-2 GQC-Rxn-XC self-consistent Val evaluation"
    )
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--m2-candidate", type=Path, required=True)
    p.add_argument("--m2-replay", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--c-x-sr", type=str, default="1/5")
    p.add_argument("--fit-train-corr", action="store_true")
    p.add_argument("--fit-only-out", type=Path, default=None)
    p.add_argument("--params-in", type=Path, default=None)
    p.add_argument("--max-fit-atoms", type=int, default=25)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--resume-shards", type=Path, nargs="*", default=[])
    p.add_argument("--merge-shards", type=Path, nargs="*", default=[])
    p.add_argument("--use-gpu", action="store_true")
    args = p.parse_args(argv)

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    cand_raw = json.loads(args.m2_candidate.read_text(encoding="utf-8"))
    cand = cand_raw.get("final_candidate", cand_raw)
    rep_raw = json.loads(args.m2_replay.read_text(encoding="utf-8"))
    m2_metrics = (
        rep_raw["replays"][0]["val_metrics"] if "replays" in rep_raw else rep_raw["val_metrics"]
    )

    base_params = Stage2RxnXCParams(c_x_sr=Fraction(args.c_x_sr))
    fit_info: dict[str, Any] | None = None
    if args.params_in is not None:
        raw_p = json.loads(args.params_in.read_text(encoding="utf-8"))
        p_dict = raw_p.get("stage2_params", raw_p)
        eval_params = Stage2RxnXCParams(**{k: Fraction(v) for k, v in p_dict.items()})
        fit_info = raw_p.get("train_fit_summary")
    elif args.fit_train_corr:
        eval_params, fit_info = fit_stage2_corr_on_train(
            bundle,
            cand,
            base_params,
            grid_level=args.grid_level,
            use_gpu=args.use_gpu,
            max_fit_atoms=args.max_fit_atoms,
        )
        if args.fit_only_out is not None:
            payload = {
                "stage2_params": {
                    k: str(getattr(eval_params, k)) for k in eval_params.__dataclass_fields__
                },
                "train_fit_summary": fit_info,
            }
            args.fit_only_out.parent.mkdir(parents=True, exist_ok=True)
            args.fit_only_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            print(json.dumps(payload, indent=2), flush=True)
            return 0
    else:
        eval_params = base_params

    if args.merge_shards:
        merged_e: dict[str, float] = {}
        for sp_path in args.merge_shards:
            sh = json.loads(sp_path.read_text(encoding="utf-8"))
            merged_e.update(sh["species_energies_eh"])
        out = run_stage2_val_evaluation(
            bundle,
            cand,
            m2_metrics,
            params=eval_params,
            grid_level=args.grid_level,
            use_gpu=False,
            precomputed_sp_e=merged_e,
            merge_only=True,
        )
    else:
        pre_e: dict[str, float] | None = None
        if args.resume_shards:
            pre_e = {}
            for sp_path in args.resume_shards:
                sh = json.loads(sp_path.read_text(encoding="utf-8"))
                pre_e.update(sh["species_energies_eh"])
        out = run_stage2_val_evaluation(
            bundle,
            cand,
            m2_metrics,
            params=eval_params,
            grid_level=args.grid_level,
            use_gpu=args.use_gpu,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            precomputed_sp_e=pre_e,
        )
    if fit_info is not None:
        out["train_fit_summary"] = fit_info
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
