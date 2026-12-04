"""Tests for zero-leakage reaction-family splits and blind-test isolation."""

from __future__ import annotations

from gqc_rxn.splits import ReactionRecord, SplitManifest, validate_no_leakage


def _rec(
    record_id: str,
    *,
    dataset: str = "BH9",
    split: str = "train",
    family: str = "fam_a",
    scaffold: str = "scaf_a",
    pair: str = "pair_a",
    traj: str = "traj_a",
    spin: str = "rks",
) -> ReactionRecord:
    return ReactionRecord(
        record_id=record_id,
        dataset=dataset,
        split=split,  # type: ignore[arg-type]
        reaction_family_id=family,
        scaffold_id=scaffold,
        reaction_pair_id=pair,
        trajectory_id=traj,
        spin_policy=spin,  # type: ignore[arg-type]
    )


def test_clean_manifest_has_zero_violations() -> None:
    manifest = SplitManifest(
        version="2026-12-04-v1",
        records=(
            _rec("r1", split="train", family="sn2_cl", scaffold="me_cl", pair="p1", traj="t1"),
            _rec("r2", split="train", family="sn2_cl", scaffold="me_cl", pair="p1", traj="t1"),
            _rec("r3", split="val", family="da_diene", scaffold="c4h6", pair="p2", traj="t2"),
            _rec(
                "r4",
                dataset="BH76",
                split="blind_test",
                family="hat_oh",
                scaffold="ch4_oh",
                pair="p3",
                traj="t3",
                spin="uks",
            ),
        ),
    )
    assert validate_no_leakage(manifest) == []
    assert len(manifest.records_for_split("train")) == 2
    assert len(manifest.records_for_split("blind_test")) == 1


def test_detects_reaction_family_and_irc_leakage() -> None:
    manifest = SplitManifest(
        version="test",
        records=(
            _rec("r1", split="train", family="hat_ch", scaffold="s1", pair="p1", traj="irc_1"),
            _rec("r2", split="val", family="hat_ch", scaffold="s2", pair="p2", traj="irc_1"),
        ),
    )
    violations = validate_no_leakage(manifest)
    kinds = {v.kind for v in violations}
    assert "reaction_family_leakage" in kinds
    assert "irc_trajectory_leakage" in kinds


def test_detects_reverse_reaction_or_spin_state_leakage() -> None:
    manifest = SplitManifest(
        version="test",
        records=(
            _rec(
                "fwd",
                split="train",
                family="f1",
                scaffold="s1",
                pair="rxn_42",
                traj="t1",
                spin="rks",
            ),
            _rec(
                "rev",
                split="blind_test",
                family="f2",
                scaffold="s2",
                pair="rxn_42",
                traj="t2",
                spin="uks",
            ),
        ),
    )
    violations = validate_no_leakage(manifest)
    assert any(v.kind == "reaction_pair_or_spin_leakage" for v in violations)


def test_detects_gmtkn55_zero_shot_blind_breach() -> None:
    manifest = SplitManifest(
        version="test",
        records=(
            _rec(
                "b1",
                dataset="BHPERI",
                split="val",
                family="peri1",
                scaffold="s1",
                pair="p1",
                traj="t1",
            ),
        ),
    )
    violations = validate_no_leakage(manifest)
    assert len(violations) == 1
    assert violations[0].kind == "blind_dataset_breach"


def test_detects_duplicate_record_ids() -> None:
    manifest = SplitManifest(
        version="test",
        records=(
            _rec("dup", split="train", family="f1", scaffold="s1", pair="p1", traj="t1"),
            _rec("dup", split="train", family="f1", scaffold="s1", pair="p1", traj="t1"),
        ),
    )
    violations = validate_no_leakage(manifest)
    assert any(v.kind == "duplicate_record_id" for v in violations)
