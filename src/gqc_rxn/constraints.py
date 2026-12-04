"""Exact rational normalization and Stage-2 physical boundary constraints.

Implements Design RFC Invariant 1 (exact rational coefficients for deterministic
MethodIR identity) and Invariant 3 (UEG limit, Lieb-Oxford bound, smooth zero-density
tail without hard clipping, and exact vanishing of one-electron same-spin correlation).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from gqc_rxn.constants import LIEB_OXFORD_BOUND, MU_GE, PHASE1_ELEMENTS

ExactCoefficient = int | str | Fraction


def canonicalize_fraction(value: ExactCoefficient, label: str = "coefficient") -> Fraction:
    """Convert an exact integer, decimal/rational string, or Fraction to Fraction.

    Floats are rejected explicitly to prevent binary-floating-point drift from
    breaking deterministic ``MethodIR.identity`` and compile-cache keys.
    """
    if isinstance(value, bool) or type(value) not in (int, str, Fraction):
        raise TypeError(
            f"{label} requires an exact int, rational/decimal str, or Fraction; "
            f"got {type(value).__name__}"
        )
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid exact coefficient for {label}: {value!r}") from exc


def validate_phase1_elements(symbols: Iterable[str]) -> tuple[str, ...]:
    """Validate that all atomic symbols belong to the Phase-1 11-element scope.

    Returns the sorted unique element set on success; raises ValueError listing
    unsupported elements otherwise.
    """
    unique = sorted(set(symbols))
    unsupported = [sym for sym in unique if sym not in PHASE1_ELEMENTS]
    if unsupported:
        raise ValueError(f"elements outside Phase-1 scope {sorted(PHASE1_ELEMENTS)}: {unsupported}")
    return tuple(unique)


@dataclass(frozen=True, slots=True)
class RationalPadeParams:
    """Parameters for the Stage-2 physically constrained Padé exchange enhancement factor.

    Functional form (Design RFC Section 4.2.2):
        F_x(s, alpha) = 1 + kappa0 * ((c1 * x + c2 * x^2) / (1 + d1 * x + c2 * x^2))
                        * g_iso(alpha)
        x = s^2
        g_iso(alpha) = (1 + beta1 * alpha_tilde) / (1 + beta2 * alpha_tilde + alpha_tilde^2)

    where ``alpha_tilde`` is smoothly regularized at small kinetic-energy density
    without hard clipping.
    """

    kappa0: float
    c1: float
    c2: float
    d1: float
    beta1: float
    beta2: float
    alpha_reg: float = 1.0e-4

    def validate(self, *, enforce_ge2: bool = True, ge2_tol: float = 1.0e-9) -> None:
        """Verify analytical physical constraints on the parameter tuple.

        Checks:
        - Strictly positive Padé coefficients (``c1, c2, d1 > 0``) and ``kappa0 > 0``
        - Lieb-Oxford bound across all ``s >= 0`` and ``alpha >= 0``:
          ``1 + kappa0 * max_{alpha >= 0} g_iso(alpha) <= 1.804``
        - Non-negativity of ``g_iso(alpha)`` for all ``alpha >= 0`` (``beta1 >= 0``,
          ``beta2 > -2`` so the quadratic denominator never hits zero on ``[0, inf)``)
        - Smooth regularization parameter ``alpha_reg > 0``
        - Optional UEG second-order gradient expansion recovery:
          ``kappa0 * c1 * g_iso(1) == mu_GE`` (or ``c1 * g_iso(1) == mu_GE`` when
          ``kappa0`` is absorbed—here checked via the effective small-x slope
          ``kappa0 * c1 * g_iso(1)``).
        """
        if self.kappa0 <= 0.0:
            raise ValueError(f"kappa0 must be > 0, got {self.kappa0}")
        if self.c1 <= 0.0 or self.c2 <= 0.0 or self.d1 <= 0.0:
            raise ValueError(
                f"Padé coefficients c1, c2, d1 must be > 0; got ({self.c1}, {self.c2}, {self.d1})"
            )
        if self.beta1 < 0.0:
            raise ValueError(f"beta1 must be >= 0 for non-negative g_iso, got {self.beta1}")
        if self.beta2 <= -2.0:
            raise ValueError(f"beta2 must be > -2 to avoid poles for alpha >= 0, got {self.beta2}")
        if self.alpha_reg <= 0.0:
            raise ValueError(f"alpha_reg must be > 0, got {self.alpha_reg}")

        # Verify g_iso(1) == 1 when alpha_tilde -> 1 (standard UEG reference point)
        # requires beta1 == beta2 + 1 for exact g_iso(1) = (1 + beta1) / (2 + beta2) = 1.
        g_at_one = (1.0 + self.beta1) / (2.0 + self.beta2)
        if abs(g_at_one - 1.0) > 1.0e-9:
            raise ValueError(
                f"UEG normalization requires g_iso(1) == 1 (beta1 == beta2 + 1); "
                f"got g_iso(1)={g_at_one:.12g}"
            )

        # Conservative upper bound on the rational s-factor is max(c1 / d1, 1.0).
        s_factor_sup = max(self.c1 / self.d1, 1.0)
        # Maximum of g_iso(a) on [0, inf): evaluate boundary a=0 and positive stationary point.
        g_candidates = [1.0]
        if self.beta1 > 0.0:
            # Derivative of (1 + b1*a)/(1 + b2*a + a^2) vanishes when
            # b1*a^2 + 2*a + (b2 - b1) = 0 -> since b1 = b2 + 1, b2 - b1 = -1.
            disc = 1.0 + self.beta1 * (self.beta1 - self.beta2)
            if disc >= 0.0:
                a_star = (-1.0 + float(np.sqrt(disc))) / self.beta1
                if a_star > 0.0:
                    g_candidates.append(
                        (1.0 + self.beta1 * a_star) / (1.0 + self.beta2 * a_star + a_star * a_star)
                    )
        fx_sup = 1.0 + self.kappa0 * s_factor_sup * max(g_candidates)
        if fx_sup > LIEB_OXFORD_BOUND + 1.0e-12:
            raise ValueError(
                f"Supremum of F_x ({fx_sup:.6f}) exceeds Lieb-Oxford bound {LIEB_OXFORD_BOUND}"
            )

        if enforce_ge2:
            ge2_slope = self.kappa0 * self.c1 * g_at_one
            if abs(ge2_slope - MU_GE) > ge2_tol:
                raise ValueError(
                    f"Second-order gradient expansion slope kappa0*c1*g_iso(1)={ge2_slope:.12g} "
                    f"deviates from mu_GE={MU_GE:.12g}"
                )


def _regularize_alpha(alpha: np.ndarray, reg: float) -> np.ndarray:
    """Smoothly regularize iso-orbital indicator alpha >= 0 without hard clipping.

    Uses ``0.5 * (alpha + sqrt(alpha^2 + reg^2))`` so the mapping is C^inf everywhere
    and asymptotically identical to ``alpha`` for ``alpha >> reg``.
    """
    return 0.5 * (alpha + np.sqrt(alpha * alpha + reg * reg))


def evaluate_pade_enhancement(
    s: np.ndarray | float,
    alpha: np.ndarray | float,
    params: RationalPadeParams,
    *,
    return_derivatives: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the Stage-2 rational Padé enhancement factor ``F_x(s, alpha)``.

    Optionally returns exact analytical partial derivatives ``(F_x, dF_ds, dF_dalpha)``
    for finite-difference verification against compiled symbolic kernels.
    """
    s_arr = np.asarray(s, dtype=np.float64)
    a_arr = np.asarray(alpha, dtype=np.float64)

    x = s_arr * s_arr
    num = params.c1 * x + params.c2 * x * x
    den = 1.0 + params.d1 * x + params.c2 * x * x
    r_x = num / den

    reg = params.alpha_reg
    root = np.sqrt(a_arr * a_arr + reg * reg)
    a_tilde = 0.5 * (a_arr + root)
    g_num = 1.0 + params.beta1 * a_tilde
    g_den = 1.0 + params.beta2 * a_tilde + a_tilde * a_tilde
    g_iso = g_num / g_den

    fx = 1.0 + params.kappa0 * r_x * g_iso
    if not return_derivatives:
        return fx

    # Analytical d(r_x)/dx = (num' * den - num * den') / den^2
    num_dx = params.c1 + 2.0 * params.c2 * x
    den_dx = params.d1 + 2.0 * params.c2 * x
    dr_dx = (num_dx * den - num * den_dx) / (den * den)
    df_ds = params.kappa0 * dr_dx * (2.0 * s_arr) * g_iso

    # Analytical d(g_iso)/d(alpha) via chain rule through smooth alpha_tilde
    da_tilde_da = 0.5 * (1.0 + a_arr / root)
    dg_da_tilde = (params.beta1 * g_den - g_num * (params.beta2 + 2.0 * a_tilde)) / (g_den * g_den)
    df_dalpha = params.kappa0 * r_x * dg_da_tilde * da_tilde_da

    return fx, df_ds, df_dalpha


def same_spin_correlation_factor(alpha: np.ndarray | float) -> np.ndarray:
    """Evaluate the one-electron same-spin suppression factor ``alpha^2 / (1 + alpha^2)``.

    Vanishes identically at ``alpha = 0`` (single-orbital / one-electron regions) and
    smoothly approaches 1 in multi-orbital covalent/metallic regions.
    """
    a_arr = np.asarray(alpha, dtype=np.float64)
    a_sq = a_arr * a_arr
    return a_sq / (1.0 + a_sq)
