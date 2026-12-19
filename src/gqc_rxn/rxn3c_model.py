"""Exact B97M-RSH low-order semilocal XC basis and analytic SRB correction for GQC-Rxn-3c.

Matches GenerativeQC's Libxc-7.0 ``hyb_mgga_xc_wb97mv.mpl`` / ``b97mv.mpl`` /
``lda_x_erf.mpl`` conventions bit-for-bit so Step-A fixed-density basis
integrals, Step-B self-consistent SCF/CPKS fine-tuning, and promoted AOT
``MethodIR`` kernels share identical physics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.special import erf

from gqc_rxn.datasets import COVALENT_RADIUS_ANG, SYMBOL_TO_Z

# Exact physical constants matching Libxc 7.0.0 (util.mpl / lda_c_pw.mpl).
K_FACTOR_C: float = 0.6 * (6.0 * math.pi * math.pi) ** (2.0 / 3.0)
X_FACTOR_C: float = (3.0 / 8.0) * (3.0 / math.pi) ** (1.0 / 3.0) * 4.0 ** (2.0 / 3.0)
C_X_LDA_SPIN: float = -(3.0 / 4.0) * (6.0 / math.pi) ** (1.0 / 3.0)  # e_x = C * rho_s^(4/3)

GAMMA_X: float = 0.004
GAMMA_SS: float = 0.2
GAMMA_OS: float = 0.006

# Low-order (i + j <= 2) polynomial basis term index pairs (pow_w, pow_u).
# Strictly capped at degree 2 (RFC Section 4.1.1) to prevent Runge grid oscillations.
RXN3C_X_POWERS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (0, 2))
RXN3C_SS_POWERS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (2, 0), (0, 2))
RXN3C_OS_POWERS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (2, 0), (0, 2))

# Official ωB97M-V powers and coefficients for bit-exact Libxc parity verification.
WB97MV_X_POWERS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0))
WB97MV_SS_POWERS: tuple[tuple[int, int], ...] = ((0, 0), (0, 4), (1, 0), (2, 0), (4, 3))
WB97MV_OS_POWERS: tuple[tuple[int, int], ...] = ((0, 0), (1, 0), (2, 0), (2, 1), (6, 0), (6, 1))

WB97MV_REF_CX: tuple[float, ...] = (0.85, 1.007, 0.259)
WB97MV_REF_CSS: tuple[float, ...] = (0.443, -1.437, -4.535, -3.39, 4.278)
WB97MV_REF_COS: tuple[float, ...] = (1.0, 1.358, 2.924, -8.812, -1.39, 9.142)

# Covalent radii in Bohr by atomic number (Z = 1..86, H-Rn) for SRB pairwise correction.
_Z_TO_SYM = {z: sym for sym, z in SYMBOL_TO_Z.items()}
_ANG_TO_BOHR = 1.8897261246257702
COVALENT_RADIUS_BOHR: dict[int, float] = {
    z: COVALENT_RADIUS_ANG[sym] * _ANG_TO_BOHR for z, sym in _Z_TO_SYM.items()
}


# Karlsruhe def2-ECP / ma-def2-svp-pol element support:
# 72 elements covering H-La (Z=1..57) and Hf-Rn (Z=72..86).
# 4f lanthanides Ce-Lu (Z=58..71) are NOT covered by Karlsruhe def2-ECP and would
# silently fall back to unphysical all-electron 58-71e calculations in PySCF.
LANTHANIDE_4F_Z_MIN: int = 58
LANTHANIDE_4F_Z_MAX: int = 71
SUPPORTED_DEF2_ELEMENT_Z: frozenset[int] = frozenset(range(1, 58)) | frozenset(range(72, 87))


def validate_def2_elements(symbols: Sequence[str]) -> None:
    """Validate that all element symbols belong to the 72 Karlsruhe ``def2-ECP`` elements.

    Covers H-La (``Z = 1..57``) and Hf-Rn (``Z = 72..86``). Explicitly rejects 4f
    lanthanides Ce-Lu (``58 <= Z <= 71``) so PySCF never silently falls back to
    unphysical all-electron 58-71e calculations when ``def2-ECP`` is absent.
    """
    unsupported_lanthanides: list[str] = []
    unsupported_other: list[str] = []
    for sym in sorted({str(s) for s in symbols}):
        z = SYMBOL_TO_Z.get(sym)
        if z is None or z < 1 or z > 86:
            unsupported_other.append(sym)
        elif LANTHANIDE_4F_Z_MIN <= z <= LANTHANIDE_4F_Z_MAX:
            unsupported_lanthanides.append(f"{sym}(Z={z})")
    if unsupported_lanthanides:
        bad = ", ".join(unsupported_lanthanides)
        raise ValueError(
            f"Unsupported 4f lanthanide element(s) {bad}: GQC-Rxn-3c's Karlsruhe "
            "ma-def2-svp-pol / def2-ECP basis covers the 72 elements H-La (Z=1-57) "
            "and Hf-Rn (Z=72-86) and does not support 4f lanthanides Ce-Lu (Z=58-71) "
            "without dedicated lanthanide ECP/basis sets (preventing silent fallback "
            "to unphysical all-electron 58-71e calculations)."
        )
    if unsupported_other:
        bad = ", ".join(unsupported_other)
        raise ValueError(
            f"Unsupported element(s) {bad}: GQC-Rxn-3c covers only the 72 elements "
            "H-La (Z=1-57) and Hf-Rn (Z=72-86)."
        )


def def2_ecp_core_electrons(z: int) -> int:
    """Return number of core electrons replaced by Karlsruhe ``def2-ECP`` (0 for Z <= 36).

    Matches PySCF's Karlsruhe ``def2-svp`` / ``def2-ECP`` definitions across the 72
    supported elements: 0 for H-Kr (Z=1-36), 28 for Rb-Xe (Z=37-54), 46 for Cs-La
    (Z=55-57), and 60 for Hf-Rn (Z=72-86). Raises ``ValueError`` for 4f lanthanides
    Ce-Lu (Z=58-71) and elements outside Z=1..86.
    """
    if z < 1 or z > 86:
        raise ValueError(f"Unsupported atomic number Z={z} outside H-Rn (1..86)")
    if z <= 36:
        return 0
    if z <= 54:
        return 28  # Rb-Xe: [Ar] 3d10 core
    if z <= 57:
        return 46  # Cs-La: [Kr] 4d10 core (46e Karlsruhe def2-ECP)
    if z <= 71:
        sym = _Z_TO_SYM.get(z, f"Z={z}")
        raise ValueError(
            f"Unsupported 4f lanthanide {sym} (Z={z}): Karlsruhe def2-ECP covers the "
            "72 elements H-La (Z=1-57) and Hf-Rn (Z=72-86) and does not provide "
            "def2-ECP definitions for Ce-Lu (Z=58-71)."
        )
    return 60  # Hf-Rn: [Kr] 4d10 4f14 core


def effective_srb_nuclear_charge(z: int) -> float:
    """Return legacy ECP-reduced nuclear charge ``Z_eff = Z - n_ecp`` (v1.1)."""
    return float(z - def2_ecp_core_electrons(z))


def valence_electron_count(z: int) -> float:
    """Return monotonic periodic-table valence electron count ``Z_val`` for H-Rn (Z = 1..86).

    Eliminates the non-monotonic Karlsruhe def2-ECP boundary kink
    (Cl: 17 -> Br: 35 -> I: 25) and unscreened 3d/semi-core charge in 1-SRB:
    main-group elements take group valence 1..8 (e.g. C/Si/Ge/Sn/Pb = 4,
    F/Cl/Br/I = 7), d-block transition metals take 3..12 (e.g. V/Nb/Ta = 5,
    Ni/Pd/Pt = 10), and lanthanides take 3 (core-like 4f shells).
    """
    if z <= 2:
        return float(z)
    if z <= 10:
        return float(z - 2)
    if z <= 18:
        return float(z - 10)
    if z <= 30:
        return float(z - 18)
    if z <= 36:
        return float(z - 28)
    if z <= 48:
        return float(z - 36)
    if z <= 54:
        return float(z - 46)
    if z <= 56:
        return float(z - 54)
    if z <= 71:
        return 3.0
    if z <= 80:
        return float(z - 68)
    if z <= 86:
        return float(z - 78)
    raise ValueError(f"Unsupported atomic number Z={z} outside H-Rn (1..86)")


def erf_attenuation(a: np.ndarray) -> np.ndarray:
    """Evaluate Gill-Toulouse short-range LDA exchange attenuation ``F_erf(a)``.

    Matches Libxc 7.0.0 ``attenuation_erf`` (cutoff ``a = 1.35``, order 16+ in
    ``y = 1 / (2a)``) to machine precision with zero catastrophic cancellation.
    """
    a = np.asarray(a, dtype=np.float64)
    out = np.empty_like(a)
    small = a < 1.0e-4
    large = a > 1.0
    mid = ~(small | large)

    if np.any(small):
        as_ = a[small]
        out[small] = (
            1.0 - (8.0 / 3.0) * math.sqrt(math.pi) * as_ + 8.0 * as_ * as_ - (32.0 / 3.0) * as_**4
        )
    if np.any(large):
        # Exact Taylor series in y = 1 / (2a):
        # F_erf(a) = sum_{k=1}^{14} 2 * (-1)^(k-1) / ((k+2)! * (2k+1)) * y^(2k)
        y2 = 0.25 / (a[large] * a[large])
        acc = np.zeros_like(y2)
        y2_pow = y2.copy()
        fact = 2.0
        sign = 1.0
        for k in range(1, 15):
            fact *= k + 2
            acc += (2.0 * sign / (fact * (2 * k + 1))) * y2_pow
            y2_pow *= y2
            sign = -sign
        out[large] = acc
    if np.any(mid):
        am = a[mid]
        a2 = am * am
        a3 = a2 * am
        inv2a = 0.5 / am
        term = (
            math.sqrt(math.pi) * erf(inv2a)
            + (2.0 * am - 4.0 * a3) * np.exp(-inv2a * inv2a)
            - 3.0 * am
            + 4.0 * a3
        )
        out[mid] = 1.0 - (8.0 / 3.0) * am * term
    return out


def _pw92_g(
    rs: np.ndarray, a: float, alpha1: float, b1: float, b2: float, b3: float, b4: float
) -> np.ndarray:
    """Perdew-Wang 1992 modified correlation auxiliary function ``G(rs)``."""
    rs_half = np.sqrt(rs)
    rs32 = rs * rs_half
    rs2 = rs * rs
    q0 = -2.0 * a * (1.0 + alpha1 * rs)
    q1 = 2.0 * a * (b1 * rs_half + b2 * rs + b3 * rs32 + b4 * rs2)
    return q0 * np.log1p(1.0 / q1)


def pw92_modified_eps_c(
    rho_a: np.ndarray, rho_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Stoll-decomposed PW92-modified correlation energy densities.

    Returns ``(e_par_a, e_par_b, e_os)`` where each term is an energy density
    ``e = rho * eps_c`` (Hartree / bohr^3) matching Libxc ``LDA_C_PW_MOD``.
    """
    rho_a = np.maximum(np.asarray(rho_a, dtype=np.float64), 0.0)
    rho_b = np.maximum(np.asarray(rho_b, dtype=np.float64), 0.0)
    rho = rho_a + rho_b

    # Modified PW92 constants (Libxc lda_c_pw.mpl: lda_c_pw_modified_params).
    f_pp = 1.709920934161365617563962776245
    fz_den = 2.0 ** (4.0 / 3.0) - 2.0

    def _eval_pw_total(r: np.ndarray, z: np.ndarray) -> np.ndarray:
        out = np.zeros_like(r)
        mask = r > 1.0e-18
        if not np.any(mask):
            return out
        rm = r[mask]
        zm = np.clip(z[mask], -1.0, 1.0)
        rs = (3.0 / (4.0 * math.pi * rm)) ** (1.0 / 3.0)
        ec0 = _pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
        ec1 = _pw92_g(rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
        ac = -_pw92_g(rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
        fz = ((1.0 + zm) ** (4.0 / 3.0) + (1.0 - zm) ** (4.0 / 3.0) - 2.0) / fz_den
        z4 = zm**4
        eps = ec0 + ac * (fz / f_pp) * (1.0 - z4) + (ec1 - ec0) * fz * z4
        out[mask] = rm * eps
        return out

    ones = np.ones_like(rho)
    zeta = np.where(rho > 1.0e-18, (rho_a - rho_b) / np.maximum(rho, 1.0e-30), 0.0)
    e_tot = _eval_pw_total(rho, zeta)
    e_par_a = _eval_pw_total(rho_a, ones)
    e_par_b = _eval_pw_total(rho_b, ones)
    e_os = e_tot - e_par_a - e_par_b
    return e_par_a, e_par_b, e_os


def evaluate_b97m_rsh_basis_integrals(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    sigma_aa: np.ndarray,
    sigma_bb: np.ndarray,
    tau_a: np.ndarray,
    tau_b: np.ndarray,
    weights: np.ndarray,
    *,
    omega: float,
    x_powers: tuple[tuple[int, int], ...] = RXN3C_X_POWERS,
    ss_powers: tuple[tuple[int, int], ...] = RXN3C_SS_POWERS,
    os_powers: tuple[tuple[int, int], ...] = RXN3C_OS_POWERS,
    dens_threshold: float = 1.0e-13,
) -> dict[str, np.ndarray]:
    """Integrate every linear B97M-RSH mGGA basis function on a quadrature grid.

    Uses the standard PySCF/Libxc kinetic-energy convention ``tau_s = 0.5 * sum |grad phi_i|^2``,
    converting to Libxc's Maple internal ``t_s = 2 * tau_s / rho_s^(5/3)``.
    Returns dict with keys ``'x'``, ``'ss'``, ``'os'`` containing integrated basis
    energies (Hartree) for each ``(pow_w, pow_u)`` term.
    """
    w = np.asarray(weights, dtype=np.float64)
    ra = np.asarray(rho_a, dtype=np.float64)
    rb = np.asarray(rho_b, dtype=np.float64)
    saa = np.maximum(np.asarray(sigma_aa, dtype=np.float64), 0.0)
    sbb = np.maximum(np.asarray(sigma_bb, dtype=np.float64), 0.0)
    ta = np.maximum(np.asarray(tau_a, dtype=np.float64), 1.0e-20)
    tb = np.maximum(np.asarray(tau_b, dtype=np.float64), 1.0e-20)

    def _spin_vars(
        r: np.ndarray, sig: np.ndarray, tau: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mask = r > dens_threshold
        rs_safe = np.where(mask, r, 1.0)
        xs = np.where(mask, np.sqrt(sig) / (rs_safe ** (4.0 / 3.0)), 0.0)
        # Convert PySCF/Libxc tau (1/2 sum |grad phi|^2) -> Maple t = 2*tau / rho^(5/3).
        ts = np.where(mask, (2.0 * tau) / (rs_safe ** (5.0 / 3.0)), K_FACTOR_C)
        # Short-range LDA exchange energy density e_x^{SR} = C_x * rho^(4/3) * F_erf(a)
        kf = (6.0 * math.pi * math.pi * rs_safe) ** (1.0 / 3.0)
        a_arg = omega / (2.0 * kf)
        ex_sr = np.where(
            mask, C_X_LDA_SPIN * (rs_safe ** (4.0 / 3.0)) * erf_attenuation(a_arg), 0.0
        )
        return mask, xs, ts, ex_sr

    mask_a, xa, ta_s, ex_a = _spin_vars(ra, saa, ta)
    mask_b, xb, tb_s, ex_b = _spin_vars(rb, sbb, tb)

    # Reduced gradient u and kinetic-energy indicator w for exchange, ss, and os.
    ux_a = (GAMMA_X * xa * xa) / (1.0 + GAMMA_X * xa * xa)
    ux_b = (GAMMA_X * xb * xb) / (1.0 + GAMMA_X * xb * xb)
    uss_a = (GAMMA_SS * xa * xa) / (1.0 + GAMMA_SS * xa * xa)
    uss_b = (GAMMA_SS * xb * xb) / (1.0 + GAMMA_SS * xb * xb)
    x_os_sq = 0.5 * (xa * xa + xb * xb)
    u_os = (GAMMA_OS * x_os_sq) / (1.0 + GAMMA_OS * x_os_sq)

    w_a = (K_FACTOR_C - ta_s) / (K_FACTOR_C + ta_s)
    w_b = (K_FACTOR_C - tb_s) / (K_FACTOR_C + tb_s)
    w_os_den = K_FACTOR_C * (ta_s + tb_s) + 2.0 * ta_s * tb_s
    w_os = np.where(
        w_os_den > 1.0e-30,
        (K_FACTOR_C * (ta_s + tb_s) - 2.0 * ta_s * tb_s) / np.maximum(w_os_den, 1.0e-30),
        0.0,
    )

    # Stoll-decomposed PW92-modified correlation energy densities.
    e_par_a, e_par_b, e_os = pw92_modified_eps_c(
        np.where(mask_a, ra, 0.0), np.where(mask_b, rb, 0.0)
    )

    x_int = np.array(
        [
            float(np.dot(w, ex_a * (w_a**pw) * (ux_a**pu) + ex_b * (w_b**pw) * (ux_b**pu)))
            for pw, pu in x_powers
        ],
        dtype=np.float64,
    )
    ss_int = np.array(
        [
            float(np.dot(w, e_par_a * (w_a**pw) * (uss_a**pu) + e_par_b * (w_b**pw) * (uss_b**pu)))
            for pw, pu in ss_powers
        ],
        dtype=np.float64,
    )
    os_int = np.array(
        [float(np.dot(w, e_os * (w_os**pw) * (u_os**pu))) for pw, pu in os_powers],
        dtype=np.float64,
    )
    return {"x": x_int, "ss": ss_int, "os": os_int}


def erf_attenuation_and_deriv(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Gill-Toulouse ``F_erf(a)`` and exact analytical ``dF_erf/da``.

    Matches Libxc 7.0.0 ``attenuation_erf`` to machine precision across all ``a >= 0``.
    """
    a = np.asarray(a, dtype=np.float64)
    val = np.empty_like(a)
    der = np.empty_like(a)
    small = a < 1.0e-4
    large = a > 1.0
    mid = ~(small | large)

    if np.any(small):
        as_ = a[small]
        val[small] = (
            1.0 - (8.0 / 3.0) * math.sqrt(math.pi) * as_ + 8.0 * as_ * as_ - (32.0 / 3.0) * as_**4
        )
        der[small] = -(8.0 / 3.0) * math.sqrt(math.pi) + 16.0 * as_ - (128.0 / 3.0) * as_**3
    if np.any(large):
        al = a[large]
        y2 = 0.25 / (al * al)
        acc_v = np.zeros_like(y2)
        acc_d = np.zeros_like(y2)
        y2_pow = y2.copy()
        fact = 2.0
        sign = 1.0
        for k in range(1, 15):
            fact *= k + 2
            ck = 2.0 * sign / (fact * (2 * k + 1))
            term = ck * y2_pow
            acc_v += term
            # d/da [a^(-2k)] = -2k / a * a^(-2k)
            acc_d += (-2.0 * k) * term / al
            y2_pow *= y2
            sign = -sign
        val[large] = acc_v
        der[large] = acc_d
    if np.any(mid):
        am = a[mid]
        a2 = am * am
        a3 = a2 * am
        inv2a = 0.5 / am
        exp_t = np.exp(-inv2a * inv2a)
        erf_t = math.sqrt(math.pi) * erf(inv2a)
        term = erf_t + (2.0 * am - 4.0 * a3) * exp_t - 3.0 * am + 4.0 * a3
        val[mid] = 1.0 - (8.0 / 3.0) * am * term
        # Exact derivative: d/da [a * term] = erf_t + (2a - 16a^3)*exp_t - 6a + 16a^3
        # because d/da[(2a^2 - 4a^4)*exp(-1/(4a^2))] gives (4a - 16a^3 + 1/a - 2a)*exp_t,
        # whose +1/a*exp_t cancels -1/a*exp_t from d/da[a*sqrt(pi)*erf(1/(2a))].
        d_aterm = erf_t + (2.0 * am - 16.0 * a3) * exp_t - 6.0 * am + 16.0 * a3
        der[mid] = -(8.0 / 3.0) * d_aterm
    return val, der


def _pw92_g_and_dg(
    rs: np.ndarray, a: float, alpha1: float, b1: float, b2: float, b3: float, b4: float
) -> tuple[np.ndarray, np.ndarray]:
    """Perdew-Wang 1992 modified ``G(rs)`` and exact ``dG/drs``."""
    rs_half = np.sqrt(rs)
    rs32 = rs * rs_half
    rs2 = rs * rs
    q0 = -2.0 * a * (1.0 + alpha1 * rs)
    dq0 = -2.0 * a * alpha1
    q1 = 2.0 * a * (b1 * rs_half + b2 * rs + b3 * rs32 + b4 * rs2)
    dq1 = 2.0 * a * (0.5 * b1 / rs_half + b2 + 1.5 * b3 * rs_half + 2.0 * b4 * rs)
    log_t = np.log1p(1.0 / q1)
    g = q0 * log_t
    dg = dq0 * log_t - q0 * dq1 / (q1 * (q1 + 1.0))
    return g, dg


def pw92_modified_with_derivs(
    rho_a: np.ndarray, rho_b: np.ndarray
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute Stoll-decomposed PW92-modified energy densities and spin derivatives.

    Returns ``(e_par_a, e_par_b, e_os, de_par_a_dra, de_par_b_drb, de_os_dra, de_os_drb)``.
    """
    ra = np.maximum(np.asarray(rho_a, dtype=np.float64), 0.0)
    rb = np.maximum(np.asarray(rho_b, dtype=np.float64), 0.0)
    rho = ra + rb

    f_pp = 1.709920934161365617563962776245
    fz_den = 2.0 ** (4.0 / 3.0) - 2.0

    def _eval_pw_full(r: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e_out = np.zeros_like(r)
        de_dr = np.zeros_like(r)
        de_dz = np.zeros_like(r)
        mask = r > 1.0e-18
        if not np.any(mask):
            return e_out, de_dr, de_dz
        rm = r[mask]
        zm = np.clip(z[mask], -1.0, 1.0)
        rs = (3.0 / (4.0 * math.pi * rm)) ** (1.0 / 3.0)
        drs_dr = -rs / (3.0 * rm)
        ec0, dec0 = _pw92_g_and_dg(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
        ec1, dec1 = _pw92_g_and_dg(rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
        ac_neg, dac_neg = _pw92_g_and_dg(rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
        ac, dac = -ac_neg, -dac_neg

        opz = np.maximum(1.0 + zm, 0.0)
        omz = np.maximum(1.0 - zm, 0.0)
        fz = (opz ** (4.0 / 3.0) + omz ** (4.0 / 3.0) - 2.0) / fz_den
        dfz = (4.0 / 3.0) * (opz ** (1.0 / 3.0) - omz ** (1.0 / 3.0)) / fz_den
        z3 = zm * zm * zm
        z4 = z3 * zm

        eps = ec0 + ac * (fz / f_pp) * (1.0 - z4) + (ec1 - ec0) * fz * z4
        deps_drs = dec0 + dac * (fz / f_pp) * (1.0 - z4) + (dec1 - dec0) * fz * z4
        deps_dz = (ac / f_pp) * (dfz * (1.0 - z4) - 4.0 * fz * z3) + (ec1 - ec0) * (
            dfz * z4 + 4.0 * fz * z3
        )
        e_out[mask] = rm * eps
        de_dr[mask] = eps + rm * deps_drs * drs_dr
        de_dz[mask] = rm * deps_dz
        return e_out, de_dr, de_dz

    ones = np.ones_like(rho)
    rho_safe = np.maximum(rho, 1.0e-30)
    zeta = np.where(rho > 1.0e-18, (ra - rb) / rho_safe, 0.0)
    e_tot, det_dr, det_dz = _eval_pw_full(rho, zeta)
    # Chain rule: d(zeta)/dra = (1 - zeta)/rho, d(zeta)/drb = -(1 + zeta)/rho
    det_dra = det_dr + np.where(rho > 1.0e-18, det_dz * (1.0 - zeta) / rho_safe, 0.0)
    det_drb = det_dr - np.where(rho > 1.0e-18, det_dz * (1.0 + zeta) / rho_safe, 0.0)

    e_par_a, de_par_a_dra, _ = _eval_pw_full(ra, ones)
    e_par_b, de_par_b_drb, _ = _eval_pw_full(rb, ones)

    e_os = e_tot - e_par_a - e_par_b
    de_os_dra = det_dra - de_par_a_dra
    de_os_drb = det_drb - de_par_b_drb
    return e_par_a, e_par_b, e_os, de_par_a_dra, de_par_b_drb, de_os_dra, de_os_drb


def evaluate_b97m_rsh_xc_vxc(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    sigma_aa: np.ndarray,
    sigma_bb: np.ndarray,
    tau_a: np.ndarray,
    tau_b: np.ndarray,
    *,
    omega: float,
    c_x: np.ndarray,
    c_ss: np.ndarray,
    c_os: np.ndarray,
    x_powers: tuple[tuple[int, int], ...] = RXN3C_X_POWERS,
    ss_powers: tuple[tuple[int, int], ...] = RXN3C_SS_POWERS,
    os_powers: tuple[tuple[int, int], ...] = RXN3C_OS_POWERS,
    dens_threshold: float = 1.0e-13,
) -> dict[str, np.ndarray]:
    """Evaluate total semilocal XC energy density ``e_xc = rho * eps_xc`` and exact 1st derivatives.

    Returns dict with keys:
    ``e_xc``, ``vrho_a``, ``vrho_b``, ``vsigma_aa``, ``vsigma_bb``, ``vtau_a``, ``vtau_b``
    (in PySCF/Libxc convention where ``tau = 0.5 * sum |grad phi|^2``).
    """
    ra = np.asarray(rho_a, dtype=np.float64)
    rb = np.asarray(rho_b, dtype=np.float64)
    saa = np.maximum(np.asarray(sigma_aa, dtype=np.float64), 0.0)
    sbb = np.maximum(np.asarray(sigma_bb, dtype=np.float64), 0.0)
    ta = np.maximum(np.asarray(tau_a, dtype=np.float64), 1.0e-20)
    tb = np.maximum(np.asarray(tau_b, dtype=np.float64), 1.0e-20)

    def _poly_val_deriv(
        w_var: np.ndarray,
        u_var: np.ndarray,
        coeffs: np.ndarray,
        powers: tuple[tuple[int, int], ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        val = np.zeros_like(w_var)
        dw = np.zeros_like(w_var)
        du = np.zeros_like(w_var)
        for c, (pw, pu) in zip(coeffs, powers, strict=True):
            cf = float(c)
            if cf == 0.0:
                continue
            wp = w_var**pw if pw > 0 else np.ones_like(w_var)
            up = u_var**pu if pu > 0 else np.ones_like(u_var)
            val += cf * wp * up
            if pw > 0:
                dw += cf * pw * (w_var ** (pw - 1)) * up
            if pu > 0:
                du += cf * pu * wp * (u_var ** (pu - 1))
        return val, dw, du

    def _spin_channel(r: np.ndarray, sig: np.ndarray, tau: np.ndarray) -> dict[str, np.ndarray]:
        mask = r > dens_threshold
        rs = np.where(mask, r, 1.0)
        r43 = rs ** (4.0 / 3.0)
        r53 = rs ** (5.0 / 3.0)
        r83 = r43 * r43
        x2 = np.where(mask, sig / r83, 0.0)
        dx2_dr = np.where(mask, -(8.0 / 3.0) * x2 / rs, 0.0)
        dx2_dsig = np.where(mask, 1.0 / r83, 0.0)

        t_val = np.where(mask, (2.0 * tau) / r53, K_FACTOR_C)
        dt_dr = np.where(mask, -(5.0 / 3.0) * t_val / rs, 0.0)
        dt_dtau = np.where(mask, 2.0 / r53, 0.0)

        w_den = K_FACTOR_C + t_val
        w_val = (K_FACTOR_C - t_val) / w_den
        dw_dt = -2.0 * K_FACTOR_C / (w_den * w_den)

        # Short-range LDA exchange and exact d(ex_sr)/dr
        kf = (6.0 * math.pi * math.pi * rs) ** (1.0 / 3.0)
        a_arg = omega / (2.0 * kf)
        da_dr = -a_arg / (3.0 * rs)
        f_erf, df_erf = erf_attenuation_and_deriv(a_arg)
        ex_lda = C_X_LDA_SPIN * r43
        dex_lda = (4.0 / 3.0) * C_X_LDA_SPIN * (rs ** (1.0 / 3.0))
        ex_sr = np.where(mask, ex_lda * f_erf, 0.0)
        dex_sr_dr = np.where(mask, dex_lda * f_erf + ex_lda * df_erf * da_dr, 0.0)

        return {
            "mask": mask,
            "x2": x2,
            "dx2_dr": dx2_dr,
            "dx2_dsig": dx2_dsig,
            "t": t_val,
            "dt_dr": dt_dr,
            "dt_dtau": dt_dtau,
            "w": w_val,
            "dw_dt": dw_dt,
            "ex_sr": ex_sr,
            "dex_sr_dr": dex_sr_dr,
        }

    ca = _spin_channel(ra, saa, ta)
    cb = _spin_channel(rb, sbb, tb)

    # 1. Short-range exchange + same-spin correlation per spin channel
    e_xc = np.zeros_like(ra)
    vrho_a = np.zeros_like(ra)
    vrho_b = np.zeros_like(rb)
    vsig_aa = np.zeros_like(saa)
    vsig_bb = np.zeros_like(sbb)
    vtau_a = np.zeros_like(ta)
    vtau_b = np.zeros_like(tb)

    e_par_a, e_par_b, e_os, de_par_a, de_par_b, de_os_a, de_os_b = pw92_modified_with_derivs(
        np.where(ca["mask"], ra, 0.0), np.where(cb["mask"], rb, 0.0)
    )

    for ch, e_par, de_par, vr, vs, vt in (
        (ca, e_par_a, de_par_a, vrho_a, vsig_aa, vtau_a),
        (cb, e_par_b, de_par_b, vrho_b, vsig_bb, vtau_b),
    ):
        # Exchange u_x = gx * x2 / (1 + gx * x2)
        den_x = 1.0 + GAMMA_X * ch["x2"]
        ux = (GAMMA_X * ch["x2"]) / den_x
        dux_dx2 = GAMMA_X / (den_x * den_x)
        gx, dgx_dw, dgx_du = _poly_val_deriv(ch["w"], ux, c_x, x_powers)
        e_xc += ch["ex_sr"] * gx
        dgx_dx2 = dgx_du * dux_dx2
        dgx_dt = dgx_dw * ch["dw_dt"]
        vr += ch["dex_sr_dr"] * gx + ch["ex_sr"] * (dgx_dx2 * ch["dx2_dr"] + dgx_dt * ch["dt_dr"])
        vs += ch["ex_sr"] * dgx_dx2 * ch["dx2_dsig"]
        vt += ch["ex_sr"] * dgx_dt * ch["dt_dtau"]

        # Same-spin correlation u_ss = gss * x2 / (1 + gss * x2)
        den_ss = 1.0 + GAMMA_SS * ch["x2"]
        uss = (GAMMA_SS * ch["x2"]) / den_ss
        duss_dx2 = GAMMA_SS / (den_ss * den_ss)
        gss, dgss_dw, dgss_du = _poly_val_deriv(ch["w"], uss, c_ss, ss_powers)
        e_xc += e_par * gss
        dgss_dx2 = dgss_du * duss_dx2
        dgss_dt = dgss_dw * ch["dw_dt"]
        vr += de_par * gss + e_par * (dgss_dx2 * ch["dx2_dr"] + dgss_dt * ch["dt_dr"])
        vs += e_par * dgss_dx2 * ch["dx2_dsig"]
        vt += e_par * dgss_dt * ch["dt_dtau"]

    # 2. Opposite-spin correlation
    x2_os = 0.5 * (ca["x2"] + cb["x2"])
    den_os = 1.0 + GAMMA_OS * x2_os
    u_os = (GAMMA_OS * x2_os) / den_os
    duos_dx2 = GAMMA_OS / (den_os * den_os)

    ta_t, tb_t = ca["t"], cb["t"]
    t_sum = ta_t + tb_t
    t_prod = ta_t * tb_t
    w_os_den = np.maximum(K_FACTOR_C * t_sum + 2.0 * t_prod, 1.0e-30)
    w_os = (K_FACTOR_C * t_sum - 2.0 * t_prod) / w_os_den
    # Exact partial derivatives of w_os = (K*(ta+tb) - 2*ta*tb)/(K*(ta+tb) + 2*ta*tb):
    # d(w_os)/d(ta) = -4 * K * tb^2 / (K*(ta+tb) + 2*ta*tb)^2
    dwos_dta = -4.0 * K_FACTOR_C * (tb_t * tb_t) / (w_os_den * w_os_den)
    dwos_dtb = -4.0 * K_FACTOR_C * (ta_t * ta_t) / (w_os_den * w_os_den)

    gos, dgos_dw, dgos_du = _poly_val_deriv(w_os, u_os, c_os, os_powers)
    e_xc += e_os * gos
    dgos_dx2 = dgos_du * duos_dx2 * 0.5
    dgos_dta = dgos_dw * dwos_dta
    dgos_dtb = dgos_dw * dwos_dtb

    vrho_a += de_os_a * gos + e_os * (dgos_dx2 * ca["dx2_dr"] + dgos_dta * ca["dt_dr"])
    vrho_b += de_os_b * gos + e_os * (dgos_dx2 * cb["dx2_dr"] + dgos_dtb * cb["dt_dr"])
    vsig_aa += e_os * dgos_dx2 * ca["dx2_dsig"]
    vsig_bb += e_os * dgos_dx2 * cb["dx2_dsig"]
    vtau_a += e_os * dgos_dta * ca["dt_dtau"]
    vtau_b += e_os * dgos_dtb * cb["dt_dtau"]

    return {
        "e_xc": e_xc,
        "vrho_a": vrho_a,
        "vrho_b": vrho_b,
        "vsigma_aa": vsig_aa,
        "vsigma_bb": vsig_bb,
        "vtau_a": vtau_a,
        "vtau_b": vtau_b,
    }


def resolve_pyscf_basis(basis: str, symbols: Sequence[str]) -> str | dict[str, str]:
    """Resolve logical GQC-Rxn basis aliases into a PySCF ``basis`` argument.

    In PySCF, ``"ma-def2-svp"`` matches Truhlar's ``ma-def2-SV(P)``, which drops
    hydrogen p-polarization (2 AOs/H instead of 5), adds diffuse s/p shells (+4 AOs)
    on all supported ``Z >= 2`` elements, and omits the ``def2-SVP`` f-polarization
    shell (-7 AOs, net -3 AOs/atom) on d-block transition metals.  The
    ``"ma-def2-svp-pol"`` alias restores ``def2-svp`` on hydrogen while applying
    PySCF ``ma-def2-svp`` to all supported non-hydrogen elements across the
    72-element Karlsruhe domain H-La (Z=1-57) and Hf-Rn (Z=72-86).

    Raises ``ValueError`` for 4f lanthanides Ce-Lu (``58 <= Z <= 71``) on
    ``ma-def2-svp-pol`` / Karlsruhe ``def2`` bases to prevent silent fallback to
    unphysical all-electron calculations without lanthanide ECPs.
    """
    basis_low = basis.lower()
    if basis_low == "ma-def2-svp-pol" or "def2" in basis_low:
        validate_def2_elements(symbols)
    if basis_low == "ma-def2-svp-pol":
        return {
            el: ("def2-svp" if el == "H" else "ma-def2-svp")
            for el in sorted({str(sym) for sym in symbols})
        }
    return basis


def resolve_pyscf_ecp(basis: str, symbols: Sequence[str]) -> dict[str, str] | None:
    """Return Karlsruhe ``def2-ECP`` dict for supported ``Z >= 37`` (``None`` if all ``Z <= 36``).

    Explicitly rejects 4f lanthanides Ce-Lu (``58 <= Z <= 71``) with ``ValueError``
    because Karlsruhe ``def2-ECP`` covers only the 72 elements H-La (Z=1-57) and
    Hf-Rn (Z=72-86); without this guard, PySCF silently omits the ECP and runs an
    unphysical all-electron 58-71e calculation.
    """
    del basis
    validate_def2_elements(symbols)
    heavy = sorted({str(sym) for sym in symbols if SYMBOL_TO_Z.get(str(sym), 0) >= 37})
    if not heavy:
        return None
    return {el: "def2-svp" for el in heavy}


@dataclass(frozen=True, slots=True)
class SRBParams:
    """Short-Range Basis (SRB) pairwise correction parameters (exact rationalizable)."""

    s_srb: float
    eta: float = 4.5
    gamma: float = 1.5
    z_exp: float = 1.5
    z_mode: str = "z_eff"  # "z_eff" (legacy v1.1) or "z_val" (monotonic valence count, v1.2)


def srb_energy_and_forces(
    atomic_numbers: np.ndarray,
    coords_bohr: np.ndarray,
    params: SRBParams,
) -> tuple[float, np.ndarray]:
    """Compute smooth pairwise SRB energy (Hartree) and analytical forces (Eh/bohr).

    Formula:
        ``E_SRB = -s_srb * sum_{A < B} (Q_A * Q_B)^z_exp * exp(-eta * (R_AB / R0_AB)^gamma)``
    where ``Q_A`` is ``valence_electron_count(Z_A)`` when ``params.z_mode == "z_val"``
    or ``effective_srb_nuclear_charge(Z_A)`` when ``params.z_mode == "z_eff"``.
    Forces are ``F_A = -dE_SRB / dR_A`` (exact analytical derivative).
    """
    z = np.asarray(atomic_numbers, dtype=np.int64)
    pos = np.asarray(coords_bohr, dtype=np.float64)
    n = len(z)
    forces = np.zeros((n, 3), dtype=np.float64)
    if n < 2 or params.s_srb == 0.0:
        return 0.0, forces

    rad = np.array([COVALENT_RADIUS_BOHR[int(zi)] for zi in z], dtype=np.float64)
    z_fn = valence_electron_count if params.z_mode == "z_val" else effective_srb_nuclear_charge
    z_eff = np.array([z_fn(int(zi)) for zi in z], dtype=np.float64)
    energy = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            rij = pos[i] - pos[j]
            r = float(np.linalg.norm(rij))
            if r < 1.0e-12:
                continue
            r0 = rad[i] + rad[j]
            u = r / r0
            pref = (float(z_eff[i] * z_eff[j])) ** params.z_exp
            exp_val = math.exp(-params.eta * (u**params.gamma))
            e_pair = -params.s_srb * pref * exp_val
            energy += e_pair
            # d(e_pair)/dr = -e_pair * eta * gamma * u^(gamma - 1) / r0
            de_dr = -e_pair * params.eta * params.gamma * (u ** (params.gamma - 1.0)) / r0
            # Force F_i = -dE/dR_i = -(de_dr / r) * (R_i - R_j)
            f_ij = -(de_dr / r) * rij
            forces[i] += f_ij
            forces[j] -= f_ij
    return energy, forces


@dataclass(frozen=True, slots=True)
class Rxn3cExactParams:
    """Exact rational parameter vector for one fitted GQC-Rxn-3c candidate."""

    basis: str
    range_omega: Fraction
    exact_exchange_sr: Fraction
    exact_exchange_lr: Fraction
    c_x: tuple[Fraction, ...]
    c_ss: tuple[Fraction, ...]
    c_os: tuple[Fraction, ...]
    srb_weights: tuple[tuple[Fraction, Fraction], ...]  # ((eta, s_srb), ...)
    d4_scale: Fraction = Fraction(1)
    gcp_scale: Fraction = Fraction(0)
