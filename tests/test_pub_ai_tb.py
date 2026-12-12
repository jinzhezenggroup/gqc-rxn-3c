"""Unit tests for Amesp aTB parsing and AI/TB baseline summary logic."""

from __future__ import annotations

import numpy as np

from gqc_rxn.pub_ai_tb_baselines import parse_amesp_aop

SAMPLE_AOP = """
 Cartesian Force (Hartrees/Bohr):
                    x                y                z
  O          -0.0000000000     0.0049343293     0.0049343293
  H           0.0000000000    -0.0243884412     0.0194541119
  H          -0.0000000000     0.0194541119    -0.0243884412

 Final Energy:      -79.4624637420
 Normal termination of Amesp!
"""


def test_parse_amesp_aop_energy_and_forces() -> None:
    e, f, ok = parse_amesp_aop(SAMPLE_AOP, n_atoms=3, expect_forces=True)
    assert ok is True
    assert e is not None and np.isclose(e, -79.4624637420)
    assert f is not None and f.shape == (3, 3)
    assert np.isclose(f[1, 1], -0.0243884412)
    assert np.allclose(np.sum(f, axis=0), 0.0, atol=1e-9)


def test_parse_amesp_aop_handles_failure() -> None:
    e, f, ok = parse_amesp_aop("Error: SCF failed\n", n_atoms=3, expect_forces=False)
    assert ok is False
    assert e is None and f is None
