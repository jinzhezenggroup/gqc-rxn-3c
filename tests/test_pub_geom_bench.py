"""Unit tests for P0-2 equilibrium geometry & bond-length benchmark module."""

from __future__ import annotations

import numpy as np

from gqc_rxn.pub_geom_bench import aggregate_geometry_benchmark, geometry_error_metrics


def test_geometry_error_metrics_and_aggregation() -> None:
    # Water molecule stretched by +0.02 A (+2.0 pm) on both O-H bonds
    syms = ["O", "H", "H"]
    theta = np.radians(104.5 / 2.0)
    r0 = 0.958
    r1 = 0.978
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [r0 * np.sin(theta), r0 * np.cos(theta), 0.0],
            [-r0 * np.sin(theta), r0 * np.cos(theta), 0.0],
        ]
    )
    opt = np.array(
        [
            [0.0, 0.0, 0.0],
            [r1 * np.sin(theta), r1 * np.cos(theta), 0.0],
            [-r1 * np.sin(theta), r1 * np.cos(theta), 0.0],
        ]
    )
    m = geometry_error_metrics(syms, ref, opt)
    assert m["n_bonds"] == 2
    assert m["n_angles"] == 1
    assert np.allclose([e for _, e in m["bond_errors_pm"]], [2.0, 2.0], atol=1e-6)
    assert abs(m["angle_errors_deg"][0]) < 1e-6

    agg = aggregate_geometry_benchmark(
        [{"species_id": "H2O", "spin_policy": "rks", "n_atoms": 3, "converged": True, **m}],
        method="gqc-rxn-3c",
    )
    assert agg["bond_lengths_pm_all"]["mad"] == 2.0
    assert agg["bond_lengths_pm_by_class"]["X-H"]["md"] == 2.0
    assert agg["bond_angles_deg"]["mad"] == 0.0
