"""Unit tests for M4-1 Promotion Gate helpers (#6, #12)."""

from __future__ import annotations

import sys
from pathlib import Path

from gqc_rxn.m4_promotion import PHASE1_ELEMENTS, _alkane_geometry


def test_alkane_geometry_and_phase1_scope() -> None:
    syms, coords = _alkane_geometry(31)
    assert len(syms) == 95
    assert coords.shape == (95, 3)
    assert syms.count("C") == 31 and syms.count("H") == 64
    assert len(PHASE1_ELEMENTS) == 11
    assert 26 not in PHASE1_ELEMENTS


def test_gate1_and_gate6_against_local_qc_compiler() -> None:
    qc_py = Path("/home/jzzeng/codes/qc/python")
    if not qc_py.exists():
        return
    if str(qc_py) not in sys.path:
        sys.path.insert(0, str(qc_py))
    from gqc_rxn.m4_promotion import (
        verify_gate1_contract_and_identity,
        verify_gate6_public_capabilities,
    )

    g1 = verify_gate1_contract_and_identity()
    assert g1["passed"] is True
    assert (
        g1["identities"]["unpolarized"]["builtin_identity"]
        == g1["identities"]["unpolarized"]["composed_identity"]
    )
    assert (
        g1["identities"]["polarized"]["builtin_identity"]
        == g1["identities"]["polarized"]["composed_identity"]
    )
    g6 = verify_gate6_public_capabilities()
    assert g6["passed"] is True
