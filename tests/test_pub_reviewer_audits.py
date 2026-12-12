"""Unit and contract tests for v1.2 valence 1-SRB and peer-review hardening audits."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from gqc_rxn.datasets import parse_gmtkn55_res
from gqc_rxn.pyscf_plugin import GQC_RXN_3C_FROZEN_SPEC
from gqc_rxn.rxn3c_model import (
    SRBParams,
    effective_srb_nuclear_charge,
    srb_energy_and_forces,
    valence_electron_count,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_valence_electron_count_group_invariance_and_no_ecp_kink() -> None:
    """Periodic-table groups must share identical valence counts with no ECP boundary jump."""
    # Tetrels (Group 14): C, Si, Ge, Sn, Pb
    for z in (6, 14, 32, 50, 82):
        assert valence_electron_count(z) == 4.0
    # Pnictogens (Group 15): N, P, As, Sb, Bi
    for z in (7, 15, 33, 51, 83):
        assert valence_electron_count(z) == 5.0
    # Chalcogens (Group 16): O, S, Se, Te, Po
    for z in (8, 16, 34, 52, 84):
        assert valence_electron_count(z) == 6.0
    # Halogens (Group 17): F, Cl, Br, I, At — eliminates v1.1 kink (Cl=17 -> Br=35 -> I=25)
    for z in (9, 17, 35, 53, 85):
        assert valence_electron_count(z) == 7.0
    assert effective_srb_nuclear_charge(35) == 35.0 and effective_srb_nuclear_charge(53) == 25.0
    # Transition metals: Group 5 (V, Nb, Ta) = 5; Group 10 (Ni, Pd, Pt) = 10
    for z in (23, 41, 73):
        assert valence_electron_count(z) == 5.0
    for z in (28, 46, 78):
        assert valence_electron_count(z) == 10.0
    # Full H-Rn coverage without error
    for z in range(1, 87):
        val = valence_electron_count(z)
        assert 1.0 <= val <= 12.0


def test_srb_z_val_analytic_forces_match_finite_difference() -> None:
    """Analytic 1-SRB forces under z_mode='z_val' must match central FD to < 1e-8 Eh/bohr."""
    z = np.array([23, 35, 6, 82], dtype=np.int64)  # V, Br, C, Pb
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 4.35],
            [3.1, 1.2, 0.5],
            [2.4, -3.5, 1.8],
        ],
        dtype=np.float64,
    )
    params = SRBParams(
        s_srb=float(Fraction(1377, 151454)),
        eta=4.5,
        z_exp=1.0,
        z_mode="z_val",
    )
    _, f_an = srb_energy_and_forces(z, coords, params)
    step = 1.0e-5
    f_fd = np.zeros_like(f_an)
    for i in range(len(z)):
        for c in range(3):
            cp = coords.copy()
            cm = coords.copy()
            cp[i, c] += step
            cm[i, c] -= step
            ep, _ = srb_energy_and_forces(z, cp, params)
            em, _ = srb_energy_and_forces(z, cm, params)
            f_fd[i, c] = -(ep - em) / (2.0 * step)
    assert float(np.max(np.abs(f_an - f_fd))) < 1.0e-8


def test_frozen_spec_v13_exact_rational_contract() -> None:
    """Frozen GQC-Rxn-3c v1.3 spec must enforce UEG c_x[0]=9/10, c_os[0]=1, and 16 fitted params."""
    assert GQC_RXN_3C_FROZEN_SPEC["srb_z_mode"] == "z_val"
    assert GQC_RXN_3C_FROZEN_SPEC["srb_z_exp"] == 1.0
    assert Fraction(GQC_RXN_3C_FROZEN_SPEC["c_x"][0]) + Fraction(
        GQC_RXN_3C_FROZEN_SPEC["c_x_sr"]
    ) == Fraction(1, 1)
    assert Fraction(GQC_RXN_3C_FROZEN_SPEC["c_os"][0]) == Fraction(1, 1)
    # 5 free exchange (c_x[0]=9/10 UEG) + 5 ss + 4 os (c_os[0]=1 UEG) + 1 D4 s8 + 1 SRB s1 = 16
    n_free = (
        (len(GQC_RXN_3C_FROZEN_SPEC["c_x"]) - 1)
        + len(GQC_RXN_3C_FROZEN_SPEC["c_ss"])
        + (len(GQC_RXN_3C_FROZEN_SPEC["c_os"]) - 1)
        + 1
        + len(GQC_RXN_3C_FROZEN_SPEC["srb_weights"])
    )
    assert n_free == 16


def test_parse_gmtkn55_res_supports_bh76rc_tmer2pp(tmp_path: Path) -> None:
    """GMTKN55 parser must parse both ``$tmer`` and ``tmer2++`` lines used by BH76RC."""
    bh76_dir = tmp_path / "BH76"
    bh76_dir.mkdir()
    res_rc = bh76_dir / ".resRC"
    res_rc.write_text(
        "f=$1\nw=$2\n#comment\n"
        "tmer2++\th/$f\tn2o/$f\toh/$f\tn2/$f\tx\t-1\t-1\t1\t1\t$w\t-64.91\n"
        "tmer2++\tfch3clcomp1/$f\tfch3clcomp2/$f\tx\t-1\t1\t$w\t-26.12\n",
        encoding="utf-8",
    )
    entries = parse_gmtkn55_res(res_rc)
    assert len(entries) == 2
    assert entries[0][0] == "BH76RC_1"
    assert entries[0][2] == pytest.approx(-64.91)
    assert entries[1][0] == "BH76RC_2"
    assert entries[1][1] == (("fch3clcomp1", -1.0), ("fch3clcomp2", 1.0))


def test_archived_v12_and_reviewer_audit_manifests() -> None:
    """Verify archived v1.2 Z_val and peer-review audit manifests satisfy key invariants."""
    hmgb = json.loads((REPO_ROOT / "manifests/v12/hmgb11_gqc_rxn3c_v12.json").read_text())
    assert hmgb["converged"] == 11 and hmgb["total"] == 11
    assert hmgb["overall"]["mad_pm"] < 2.5

    w417 = json.loads((REPO_ROOT / "manifests/v12/w417_geom_v12.json").read_text())
    assert w417["bond_lengths_pm_all"]["mad"] < 0.80

    mor41 = json.loads((REPO_ROOT / "manifests/v12/MOR41_gqc_v12.json").read_text())
    assert mor41["overall"]["mae"] < 3.60

    parity = json.loads(
        (REPO_ROOT / "manifests/pub/reviewer_audits/pyscf_cross_engine_parity_v12.json").read_text()
    )
    assert parity["n_molecules"] == 6
    assert parity["max_abs_dE_cpu_uEh"] < 1.0
    assert parity["max_fd_force_err_mEh_bohr"] < 1.0e-3
