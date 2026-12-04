"""Zero-leakage reaction-family split manifest and integrity validator.

Enforces Design RFC Invariant 4: train, validation, and blind-test partitions must
never share an atom-mapped reaction-center bond-change family, substrate scaffold,
reverse-reaction pair, IRC trajectory, or spin-state variant. Furthermore, GMTKN55
reaction-barrier subsets are strictly locked to ``blind_test``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from gqc_rxn.constants import ZERO_SHOT_BLIND_DATASETS

SplitName = Literal["train", "val", "blind_test"]


@dataclass(frozen=True, slots=True)
class ReactionRecord:
    """Metadata for one reaction or path-frame entry in a split manifest.

    ``reaction_family_id`` identifies the atom-mapped bond-change topology class.
    ``reaction_pair_id`` canonically groups forward and reverse reactions as well as
    different spin states (RKS/UKS) of the same elementary step.
    ``trajectory_id`` groups all IRC frames (R, pre-TS, TS, post-TS, P) of one path.
    """

    record_id: str
    dataset: str
    split: SplitName
    reaction_family_id: str
    scaffold_id: str
    reaction_pair_id: str
    trajectory_id: str
    spin_policy: Literal["rks", "uks"]
    is_anchor: bool = False


@dataclass(frozen=True, slots=True)
class LeakageViolation:
    """Structured report for a single split-leakage or blind-lock violation."""

    kind: str
    key: str
    splits: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class SplitManifest:
    """Versioned collection of reaction records forming a train/val/blind split."""

    version: str
    records: tuple[ReactionRecord, ...]

    def records_for_split(self, split: SplitName) -> tuple[ReactionRecord, ...]:
        """Return all records assigned to the given split."""
        return tuple(rec for rec in self.records if rec.split == split)


def validate_no_leakage(manifest: SplitManifest) -> list[LeakageViolation]:
    """Audit a ``SplitManifest`` for any cross-split leakage or blind-set breach.

    Returns an empty list when the manifest satisfies all zero-leakage invariants.
    """
    violations: list[LeakageViolation] = []

    seen_ids: set[str] = set()
    family_splits: dict[str, set[str]] = defaultdict(set)
    scaffold_splits: dict[str, set[str]] = defaultdict(set)
    pair_splits: dict[str, set[str]] = defaultdict(set)
    traj_splits: dict[str, set[str]] = defaultdict(set)

    for rec in manifest.records:
        if rec.record_id in seen_ids:
            violations.append(
                LeakageViolation(
                    kind="duplicate_record_id",
                    key=rec.record_id,
                    splits=(rec.split,),
                    detail=f"duplicate record_id {rec.record_id!r}",
                )
            )
        seen_ids.add(rec.record_id)

        # GMTKN55 reaction-barrier subsets are 100% zero-shot blind-test only.
        if rec.dataset in ZERO_SHOT_BLIND_DATASETS and rec.split != "blind_test":
            violations.append(
                LeakageViolation(
                    kind="blind_dataset_breach",
                    key=rec.dataset,
                    splits=(rec.split,),
                    detail=(
                        f"zero-shot blind dataset {rec.dataset!r} record {rec.record_id!r} "
                        f"must stay in 'blind_test', found in {rec.split!r}"
                    ),
                )
            )

        family_splits[rec.reaction_family_id].add(rec.split)
        scaffold_splits[rec.scaffold_id].add(rec.split)
        pair_splits[rec.reaction_pair_id].add(rec.split)
        traj_splits[rec.trajectory_id].add(rec.split)

    group_checks = (
        ("reaction_family_leakage", family_splits),
        ("scaffold_leakage", scaffold_splits),
        ("reaction_pair_or_spin_leakage", pair_splits),
        ("irc_trajectory_leakage", traj_splits),
    )
    for kind, mapping in group_checks:
        for key, splits in sorted(mapping.items()):
            if len(splits) > 1:
                ordered = tuple(sorted(splits))
                violations.append(
                    LeakageViolation(
                        kind=kind,
                        key=key,
                        splits=ordered,
                        detail=f"{kind}: key {key!r} appears across splits {ordered}",
                    )
                )

    return violations
