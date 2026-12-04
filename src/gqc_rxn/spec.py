"""Deterministic specification for Stage-1 GQC-Rxn-3c composite DFT candidates."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from gqc_rxn.constants import STAGE1_OMEGA_GRID, STAGE1_SR_EXACT_EXCHANGE_BOUNDS
from gqc_rxn.constraints import ExactCoefficient, canonicalize_fraction

SpinPolicy = Literal["rks", "uks"]
BasisTier = Literal["def2-mSVP", "def2-mTZVPP"]
DispersionModel = Literal["d4", "rvv10", "vv10"]
ExchangeProvider = Literal["cuda_cosx", "df_jk"]


@dataclass(frozen=True, slots=True)
class Rxn3cCandidate:
    """Canonical specification for one Stage-1 ``GQC-Rxn-3c`` candidate method.

    All numerical coefficients are stored as exact ``Fraction`` values so the
    canonical identity hash is bit-reproducible across Python runs and matches
    GenerativeQC's exact-rational ``MethodIR.identity`` contract.
    """

    identifier: str
    basis: BasisTier
    spin_policy: SpinPolicy
    range_omega: Fraction
    exact_exchange_sr: Fraction
    exact_exchange_lr: Fraction
    semilocal_components: tuple[tuple[str, Fraction], ...]
    dispersion: DispersionModel = "d4"
    use_gcp: bool = True
    use_srb: bool = True
    exchange_provider: ExchangeProvider = "cuda_cosx"

    @classmethod
    def from_exact(
        cls,
        identifier: str,
        *,
        basis: BasisTier,
        spin_policy: SpinPolicy,
        range_omega: ExactCoefficient,
        exact_exchange_sr: ExactCoefficient,
        exact_exchange_lr: ExactCoefficient = 1,
        semilocal_components: Mapping[str, ExactCoefficient],
        dispersion: DispersionModel = "d4",
        use_gcp: bool = True,
        use_srb: bool = True,
        exchange_provider: ExchangeProvider = "cuda_cosx",
    ) -> Rxn3cCandidate:
        """Construct a validated candidate from exact integers, strings, or Fractions."""
        omega = canonicalize_fraction(range_omega, "range_omega")
        cx_sr = canonicalize_fraction(exact_exchange_sr, "exact_exchange_sr")
        cx_lr = canonicalize_fraction(exact_exchange_lr, "exact_exchange_lr")

        normalized_components: list[tuple[str, Fraction]] = []
        for name in sorted(semilocal_components):
            coeff = canonicalize_fraction(semilocal_components[name], f"component {name}")
            if coeff != 0:
                normalized_components.append((name, coeff))

        candidate = cls(
            identifier=identifier,
            basis=basis,
            spin_policy=spin_policy,
            range_omega=omega,
            exact_exchange_sr=cx_sr,
            exact_exchange_lr=cx_lr,
            semilocal_components=tuple(normalized_components),
            dispersion=dispersion,
            use_gcp=use_gcp,
            use_srb=use_srb,
            exchange_provider=exchange_provider,
        )
        candidate.validate()
        return candidate

    def validate(self) -> None:
        """Enforce Stage-1 RFC design bounds and physical invariants."""
        if not self.identifier.strip():
            raise ValueError("identifier must be non-empty")
        if self.range_omega not in STAGE1_OMEGA_GRID:
            raise ValueError(
                f"range_omega={self.range_omega} outside Stage-1 grid {STAGE1_OMEGA_GRID}"
            )
        lo, hi = STAGE1_SR_EXACT_EXCHANGE_BOUNDS
        if not (lo <= self.exact_exchange_sr <= hi):
            raise ValueError(f"exact_exchange_sr={self.exact_exchange_sr} outside [{lo}, {hi}]")
        if not (Fraction(0) <= self.exact_exchange_lr <= Fraction(1)):
            raise ValueError(f"exact_exchange_lr={self.exact_exchange_lr} must be in [0, 1]")
        if not self.semilocal_components:
            raise ValueError("semilocal_components cannot be empty")

    def to_canonical_payload(self) -> dict[str, object]:
        """Serialize the candidate into a deterministic JSON-compatible dict."""
        return {
            "identifier": self.identifier,
            "basis": self.basis,
            "spin_policy": self.spin_policy,
            "range_omega": f"{self.range_omega.numerator}/{self.range_omega.denominator}",
            "exact_exchange_sr": (
                f"{self.exact_exchange_sr.numerator}/{self.exact_exchange_sr.denominator}"
            ),
            "exact_exchange_lr": (
                f"{self.exact_exchange_lr.numerator}/{self.exact_exchange_lr.denominator}"
            ),
            "semilocal_components": [
                [name, f"{coeff.numerator}/{coeff.denominator}"]
                for name, coeff in self.semilocal_components
            ],
            "dispersion": self.dispersion,
            "use_gcp": self.use_gcp,
            "use_srb": self.use_srb,
            "exchange_provider": self.exchange_provider,
        }

    @property
    def identity(self) -> str:
        """Deterministic SHA-256 identity hash over the exact canonical specification."""
        encoded = json.dumps(
            self.to_canonical_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
