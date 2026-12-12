"""Unit tests for Dip146, Pol130, and HMGB11 loaders and metric aggregators."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from gqc_rxn.pub_density_and_geom import (
    load_dip146_bundle,
    load_hmgb11_bundle,
    load_pol130_bundle,
    summarize_dip146,
)

GSCDB_ROOT = Path("/data/jzzeng/gqc-rxn/datasets/raw/tm_bench/GSCDB")
HMGB11_ROOT = Path("/data/jzzeng/gqc-rxn/datasets/raw/geom_bench/benchmark-HMGB11")


@pytest.mark.skipif(not GSCDB_ROOT.exists(), reason="Local GSCDB dataset not present")
def test_load_dip146_matches_gscdb_reference() -> None:
    bundle = load_dip146_bundle(GSCDB_ROOT)
    assert len(bundle["entries"]) == 190
    assert len(bundle["geometries"]) == 145

    # Cross-check against official GSCDB Results_values.csv (Reference column in Debye).
    ref_map: dict[str, float] = {}
    with (GSCDB_ROOT / "Analysis" / "Results_values.csv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        ds_i, ref_i = header.index("Dataset"), header.index("Reference")
        for row in reader:
            if row[ds_i] == "Dip146":
                ref_map[row[0]] = float(row[ref_i])

    for ent in bundle["entries"]:
        assert ent["reference_debye"] == pytest.approx(ref_map[ent["id"]], abs=1.0e-4)


@pytest.mark.skipif(not GSCDB_ROOT.exists(), reason="Local GSCDB dataset not present")
def test_load_pol130_matches_gscdb_reference() -> None:
    bundle = load_pol130_bundle(GSCDB_ROOT)
    assert len(bundle["entries"]) == 296
    assert len(bundle["geometries"]) == 130

    ref_map: dict[str, float] = {}
    with (GSCDB_ROOT / "Analysis" / "Results_values.csv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        ds_i, ref_i = header.index("Dataset"), header.index("Reference")
        for row in reader:
            if row[ds_i] == "Pol130":
                ref_map[row[0]] = float(row[ref_i])

    for ent in bundle["entries"]:
        assert ent["reference_ang3"] == pytest.approx(ref_map[ent["id"]], abs=1.0e-4)


@pytest.mark.skipif(not HMGB11_ROOT.exists(), reason="Local HMGB11 dataset not present")
def test_load_hmgb11_bundle() -> None:
    bundle = load_hmgb11_bundle(HMGB11_ROOT)
    assert len(bundle["molecules"]) == 11
    m_pb = bundle["molecules"][-1]
    assert m_pb["id"] == "pb2me6"
    assert m_pb["symbols"][0] == "Pb"
    assert m_pb["symbols"][1] == "Pb"
    assert m_pb["reference_pm"] == pytest.approx(288.0)


def test_summarize_dip146_rre_and_spin_split() -> None:
    bundle = {
        "entries": [
            {
                "id": "d1",
                "geom_id": "g1",
                "axis": 2,
                "axis_label": "Z",
                "reference_debye": -2.0,
                "spin_policy": "rks",
            },
            {
                "id": "d2",
                "geom_id": "g2",
                "axis": 0,
                "axis_label": "X",
                "reference_debye": 0.5,
                "spin_policy": "uks",
            },
        ]
    }
    geom_res = {
        "g1": {
            "dipole_debye": [0.0, 0.0, -2.2],
            "converged": True,
            "spin_policy": "rks",
            "wall_seconds": 0.5,
        },
        "g2": {
            "dipole_debye": [0.6, 0.0, 0.0],
            "converged": True,
            "spin_policy": "uks",
            "wall_seconds": 0.4,
        },
    }
    out = summarize_dip146(bundle, geom_res, method="test")
    # Errors: -0.2 (denom 2.0 -> 10%), +0.1 (denom max(0.5,1.0)=1.0 -> 10%) => RRE = 10.0%
    assert out["overall"]["mae_debye"] == pytest.approx(0.15)
    assert out["overall"]["rre_pct"] == pytest.approx(10.0)
    assert out["rks"]["count"] == 1
    assert out["uks"]["count"] == 1
