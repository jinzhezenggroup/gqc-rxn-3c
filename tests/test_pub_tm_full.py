"""Tests for H-Rn Z_eff=Z-n_ecp SRB extension, def2-ECP resolution, and TM benchmark parsing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gqc_rxn.pub_tm_and_full_periodic import load_gscdb_subset_bundle, load_mor41_bundle
from gqc_rxn.rxn3c_model import (
    COVALENT_RADIUS_BOHR,
    SRBParams,
    def2_ecp_core_electrons,
    effective_srb_nuclear_charge,
    resolve_pyscf_ecp,
    srb_energy_and_forces,
)


def test_z_eff_preserves_phase1_and_handles_def2_ecp() -> None:
    assert len(COVALENT_RADIUS_BOHR) == 86
    for z in (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 36):
        assert def2_ecp_core_electrons(z) == 0
        assert effective_srb_nuclear_charge(z) == float(z)
    assert def2_ecp_core_electrons(46) == 28  # Pd
    assert effective_srb_nuclear_charge(46) == 18.0
    assert def2_ecp_core_electrons(53) == 28  # I
    assert effective_srb_nuclear_charge(53) == 25.0
    assert def2_ecp_core_electrons(78) == 60  # Pt
    assert effective_srb_nuclear_charge(78) == 18.0

    assert resolve_pyscf_ecp("ma-def2-svp-pol", ["C", "H", "O", "Br"]) is None
    assert resolve_pyscf_ecp("ma-def2-svp-pol", ["C", "H", "I", "Pd"]) == {
        "I": "def2-svp",
        "Pd": "def2-svp",
    }

    # Finite-difference check on Pd-I dimer with z_exp=1.0
    z = np.array([46, 53], dtype=np.int64)
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.9]], dtype=np.float64)
    p = SRBParams(s_srb=306.0 / 75727.0, eta=4.5, z_exp=1.0)
    e0, f0 = srb_energy_and_forces(z, pos, p)
    eps = 1.0e-5
    pos_p = pos.copy()
    pos_p[1, 2] += eps
    pos_m = pos.copy()
    pos_m[1, 2] -= eps
    ep, _ = srb_energy_and_forces(z, pos_p, p)
    em, _ = srb_energy_and_forces(z, pos_m, p)
    f_fd = -(ep - em) / (2.0 * eps)
    assert np.isfinite(e0) and e0 < 0.0
    assert abs(f0[1, 2] - f_fd) < 1.0e-9


def test_tm_bundle_parsers(tmp_path: Path) -> None:
    # MOR41 mini fixture
    mor = tmp_path / "mor"
    for name, sym in (("ED01", "Pd"), ("CO", "C"), ("PR01", "Pd")):
        d = mor / "MOR41" / name
        d.mkdir(parents=True)
        (d / "mol.xyz").write_text(f"1\n{name}\n{sym} 0.0 0.0 0.0\n", encoding="utf-8")
    (mor / "ref.csv").write_text(
        "reaction_id,equation,reference\n1,ED01 + CO -> PR01,-25.5\n", encoding="utf-8"
    )
    b_mor = load_mor41_bundle(mor)
    assert len(b_mor["reactions"]) == 1
    assert b_mor["species"]["ED01"]["atomic_numbers"] == [46]

    # GSCDB mini fixture
    gsc = tmp_path / "gsc"
    (gsc / "Info").mkdir(parents=True)
    (gsc / "Allmols_info.json").write_text(
        json.dumps(
            {
                "M1": {
                    "molecule": "Pt 0.0 0.0 0.0\nH 0.0 0.0 1.5\n",
                    "charge": 0,
                    "multiplicity": 1,
                },
                "M2": {
                    "molecule": "Pt 0.0 0.0 0.0\nH 0.0 0.0 1.8\n",
                    "charge": 0,
                    "multiplicity": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    (gsc / "Info" / "DatasetEval.csv").write_text(
        'Reaction,Dataset,Reference,Stoichiometry\nMOBH28_01,MOBH28,0.02,"1,M2,-1,M1"\n',
        encoding="utf-8",
    )
    b_gsc = load_gscdb_subset_bundle(gsc, "MOBH28")
    assert len(b_gsc["reactions"]) == 1
    assert b_gsc["species"]["M1"]["atomic_numbers"] == [78, 1]
