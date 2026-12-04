"""Tests for benchmark dataset parsers and zero-leakage bundle construction."""

from __future__ import annotations

from pathlib import Path

from gqc_rxn.datasets import (
    build_benchmark_bundle,
    parse_din_entries,
    parse_gmtkn55_res,
    parse_xyz_file,
    save_benchmark_bundle,
)
from gqc_rxn.splits import validate_no_leakage


def _write_xyz(
    path: Path, charge: int, mult: int, atoms: list[tuple[str, float, float, float]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), f"{charge} {mult}"]
    for sym, x, y, z in atoms:
        lines.append(f"{sym} {x:.6f} {y:.6f} {z:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_parse_din_and_gmtkn55_res(tmp_path: Path) -> None:
    din = tmp_path / "sample.din"
    din.write_text(
        "# comment\n1\nMOL_TS\n-1\nMOL_R\n0\n12.5 rxn1_fwd\n",
        encoding="utf-8",
    )
    entries = parse_din_entries(din)
    assert entries == [("rxn1_fwd", (("MOL_TS", 1.0), ("MOL_R", -1.0)), 12.5)]

    res_dir = tmp_path / "SIE4x4"
    res_dir.mkdir()
    res = res_dir / ".res"
    res.write_text(
        "$tmer h{,2+_1.0}/$f x 1 -1 $w 64.4\n$tmer a/$f b/$f x -1 1 $w 5.2\n",
        encoding="utf-8",
    )
    parsed = parse_gmtkn55_res(res)
    assert parsed[0] == ("SIE4x4_1", (("h", 1.0), ("h2+_1.0", -1.0)), 64.4)
    assert parsed[1] == ("SIE4x4_2", (("a", -1.0), ("b", 1.0)), 5.2)


def test_build_and_save_synthetic_zero_leakage_bundle(tmp_path: Path) -> None:
    refdata = tmp_path / "refdata"
    gmtkn = tmp_path / "GMTKN55"
    (refdata / "10_din").mkdir(parents=True)

    # Synthetic BH9 with 3 reactions across class 01 (2 singlets, 1 doublet radical)
    bh_lines = []
    re_lines = []
    for idx, mult, shift in ((1, 1, 0.0), (2, 1, 0.3), (3, 2, 0.6)):
        _write_xyz(
            refdata / "20_bh9" / f"BH9_01_{idx}R.xyz",
            0,
            mult,
            [("C", 0.0, 0.0, 0.0), ("H", 1.09, 0.0, 0.0), ("O", 2.5 + shift, 0.0, 0.0)],
        )
        _write_xyz(
            refdata / "20_bh9" / f"BH9_01_{idx}TS.xyz",
            0,
            mult,
            [("C", 0.0, 0.0, 0.0), ("H", 1.35 + 0.1 * idx, 0.0, 0.0), ("O", 2.7 + shift, 0.0, 0.0)],
        )
        _write_xyz(
            refdata / "20_bh9" / f"BH9_01_{idx}P.xyz",
            0,
            mult,
            [("C", 0.0, 0.0, 0.0), ("O", 2.6 + shift, 0.0, 0.0), ("H", 3.55 + shift, 0.0, 0.0)],
        )
        bh_lines.append(
            f"1\nBH9_01_{idx}TS\n-1\nBH9_01_{idx}R\n0\n{10.0 + idx} BH9_{idx}_forward\n"
        )
        bh_lines.append(f"1\nBH9_01_{idx}TS\n-1\nBH9_01_{idx}P\n0\n{8.0 + idx} BH9_{idx}_reverse\n")
        re_lines.append(f"1\nBH9_01_{idx}P\n-1\nBH9_01_{idx}R\n0\n2.0 BH9_{idx}_re\n")
    (refdata / "10_din" / "bh9_bh.din").write_text("".join(bh_lines), encoding="utf-8")
    (refdata / "10_din" / "bh9_re.din").write_text("".join(re_lines), encoding="utf-8")

    # S66x8 + W4-17 (include one Al species in W4-17 to verify Phase-1 filtering)
    _write_xyz(
        refdata / "20_s66x8" / "W_1.00.xyz", 0, 1, [("O", 0.0, 0.0, 0.0), ("H", 0.96, 0.0, 0.0)]
    )
    _write_xyz(refdata / "20_s66x8" / "W_1.xyz", 0, 1, [("O", 0.0, 0.0, 0.0)])
    (refdata / "10_din" / "s66x8.din").write_text("1\nW_1.00\n-1\nW_1\n0\n-4.5\n", encoding="utf-8")

    _write_xyz(refdata / "20_w4-17" / "h2.xyz", 0, 1, [("H", 0.0, 0.0, 0.0), ("H", 0.74, 0.0, 0.0)])
    _write_xyz(refdata / "20_w4-17" / "h.xyz", 0, 2, [("H", 0.0, 0.0, 0.0)])
    _write_xyz(
        refdata / "20_w4-17" / "alh.xyz", 0, 1, [("Al", 0.0, 0.0, 0.0), ("H", 1.6, 0.0, 0.0)]
    )
    (refdata / "10_din" / "w4-17_cc.din").write_text(
        "-1\nh2\n2\nh\n0\n109.5\n-1\nalh\n1\nh\n0\n70.0\n",
        encoding="utf-8",
    )

    # GMTKN55 subsets (minimal 1 reaction each, plus He exclusion in SIE4x4)
    for subset in ("BH76", "BHPERI", "BHDIV10", "INV24", "PX13", "WCPT18", "RSE43"):
        _write_xyz(
            gmtkn / subset / "r" / "struc.xyz", 0, 1, [("H", 0.0, 0.0, 0.0), ("H", 0.74, 0.0, 0.0)]
        )
        _write_xyz(
            gmtkn / subset / "ts" / "struc.xyz", 0, 1, [("H", 0.0, 0.0, 0.0), ("H", 1.1, 0.0, 0.0)]
        )
        (gmtkn / subset / ".res").write_text("$tmer r/$f ts/$f x -1 1 $w 15.0\n", encoding="utf-8")

    _write_xyz(gmtkn / "SIE4x4" / "h" / "struc.xyz", 0, 1, [("H", 0.0, 0.0, 0.0)])
    (gmtkn / "SIE4x4" / "h" / ".UHF").write_text("1\n", encoding="utf-8")
    _write_xyz(
        gmtkn / "SIE4x4" / "h2+_1.0" / "struc.xyz",
        0,
        1,
        [("H", 0.0, 0.0, 0.0), ("H", 1.0, 0.0, 0.0)],
    )
    (gmtkn / "SIE4x4" / "h2+_1.0" / ".CHRG").write_text("1\n", encoding="utf-8")
    (gmtkn / "SIE4x4" / "h2+_1.0" / ".UHF").write_text("1\n", encoding="utf-8")
    _write_xyz(gmtkn / "SIE4x4" / "he" / "struc.xyz", 0, 1, [("He", 0.0, 0.0, 0.0)])
    (gmtkn / "SIE4x4" / ".res").write_text(
        "$tmer h{,2+_1.0}/$f x 1 -1 $w 64.4\n$tmer he/$f h/$f x 1 -1 $w 50.0\n",
        encoding="utf-8",
    )

    species, reactions, manifest = build_benchmark_bundle(
        refdata_dir=refdata, gmtkn55_dir=gmtkn, version="unit-test-v1"
    )
    assert validate_no_leakage(manifest) == []
    # Al in W4-17 and He in SIE4x4 must be excluded.
    assert all(sp.in_phase1 for sp in species.values())
    assert sum(1 for r in reactions if r.dataset == "W4-17") == 1
    assert sum(1 for r in reactions if r.dataset == "SIE4x4") == 1
    # All GMTKN55 barrier subsets must be locked in blind_test.
    for ds in ("BH76", "BHPERI", "BHDIV10", "INV24", "PX13", "WCPT18"):
        ds_rxns = [r for r in reactions if r.dataset == ds]
        assert ds_rxns and all(r.split == "blind_test" for r in ds_rxns)

    # Check parse_xyz_file preserves explicit charge/multiplicity on SIE4x4 h2+.
    h2p = parse_xyz_file(
        gmtkn / "SIE4x4" / "h2+_1.0" / "struc.xyz",
        species_id="h2+",
        dataset="SIE4x4",
        charge_override=1,
        multiplicity_override=2,
    )
    assert h2p.charge == 1 and h2p.multiplicity == 2 and h2p.spin_policy == "uks"

    summary = save_benchmark_bundle(
        tmp_path / "out", version="unit-test-v1", species=species, reactions=reactions
    )
    assert summary["total_reactions"] == len(reactions)
    assert (tmp_path / "out" / "benchmark_bundle_unit-test-v1.json").exists()
