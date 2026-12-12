"""Dataset ingestion, zero-leakage reaction-family splitting, and compact bundle I/O.

Implements M0-1 (#3): parses official BH9, W4-17, S66x8 (refdata .din/.xyz) and
GMTKN55 (.res/struc.xyz/.CHRG/.UHF) benchmarks, enforces the Phase-1 11-element
boundary and explicit RKS/UKS spin tagging, groups reactions via union-find over
bond-change reaction-family topology and substrate scaffold, and writes a single
compact versioned JSON/HDF5 bundle with zero-leakage verification.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from gqc_rxn.constants import PHASE1_ELEMENTS, ZERO_SHOT_BLIND_DATASETS
from gqc_rxn.splits import ReactionRecord, SplitManifest, SplitName, validate_no_leakage

ANGSTROM_TO_BOHR: float = 1.8897261246257702

# Atomic numbers for the full periodic table H-Rn (Z = 1..86).
SYMBOL_TO_Z: dict[str, int] = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Tc": 43,
    "Ru": 44,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Cd": 48,
    "In": 49,
    "Sn": 50,
    "Sb": 51,
    "Te": 52,
    "I": 53,
    "Xe": 54,
    "Cs": 55,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Pr": 59,
    "Nd": 60,
    "Pm": 61,
    "Sm": 62,
    "Eu": 63,
    "Gd": 64,
    "Tb": 65,
    "Dy": 66,
    "Ho": 67,
    "Er": 68,
    "Tm": 69,
    "Yb": 70,
    "Lu": 71,
    "Hf": 72,
    "Ta": 73,
    "W": 74,
    "Re": 75,
    "Os": 76,
    "Ir": 77,
    "Pt": 78,
    "Au": 79,
    "Hg": 80,
    "Tl": 81,
    "Pb": 82,
    "Bi": 83,
    "Po": 84,
    "At": 85,
    "Rn": 86,
}

# Pyykko & Atsumi (Chem. Eur. J. 2009, 15, 186) single-bond covalent radii (Angstrom), H-Rn.
# Exact values for Phase-1 11 elements {H,B,C,N,O,F,Si,P,S,Cl,Br} are preserved bit-for-bit.
COVALENT_RADIUS_ANG: dict[str, float] = {
    "H": 0.32,
    "He": 0.46,
    "Li": 1.33,
    "Be": 1.02,
    "B": 0.85,
    "C": 0.75,
    "N": 0.71,
    "O": 0.63,
    "F": 0.64,
    "Ne": 0.67,
    "Na": 1.55,
    "Mg": 1.39,
    "Al": 1.26,
    "Si": 1.16,
    "P": 1.11,
    "S": 1.03,
    "Cl": 0.99,
    "Ar": 0.96,
    "K": 1.96,
    "Ca": 1.71,
    "Sc": 1.48,
    "Ti": 1.36,
    "V": 1.34,
    "Cr": 1.22,
    "Mn": 1.19,
    "Fe": 1.16,
    "Co": 1.11,
    "Ni": 1.10,
    "Cu": 1.12,
    "Zn": 1.18,
    "Ga": 1.24,
    "Ge": 1.21,
    "As": 1.21,
    "Se": 1.16,
    "Br": 1.14,
    "Kr": 1.17,
    "Rb": 2.10,
    "Sr": 1.85,
    "Y": 1.63,
    "Zr": 1.54,
    "Nb": 1.47,
    "Mo": 1.38,
    "Tc": 1.28,
    "Ru": 1.25,
    "Rh": 1.25,
    "Pd": 1.20,
    "Ag": 1.28,
    "Cd": 1.36,
    "In": 1.42,
    "Sn": 1.40,
    "Sb": 1.40,
    "Te": 1.36,
    "I": 1.33,
    "Xe": 1.31,
    "Cs": 2.32,
    "Ba": 1.96,
    "La": 1.80,
    "Ce": 1.63,
    "Pr": 1.76,
    "Nd": 1.74,
    "Pm": 1.73,
    "Sm": 1.72,
    "Eu": 1.68,
    "Gd": 1.69,
    "Tb": 1.68,
    "Dy": 1.67,
    "Ho": 1.66,
    "Er": 1.65,
    "Tm": 1.64,
    "Yb": 1.70,
    "Lu": 1.62,
    "Hf": 1.52,
    "Ta": 1.46,
    "W": 1.37,
    "Re": 1.31,
    "Os": 1.29,
    "Ir": 1.22,
    "Pt": 1.23,
    "Au": 1.24,
    "Hg": 1.33,
    "Tl": 1.44,
    "Pb": 1.44,
    "Bi": 1.51,
    "Po": 1.45,
    "At": 1.47,
    "Rn": 1.42,
}

ObservableKind = Literal[
    "barrier_fwd",
    "barrier_rev",
    "reaction_energy",
    "atomization",
    "interaction",
    "rse",
    "sie",
    "barrier",
]


@dataclass(frozen=True, slots=True)
class SpeciesGeometry:
    """Single molecular geometry with explicit electronic state."""

    species_id: str
    dataset: str
    symbols: tuple[str, ...]
    atomic_numbers: tuple[int, ...]
    coords_angstrom: tuple[tuple[float, float, float], ...]
    charge: int
    multiplicity: int

    @property
    def spin_policy(self) -> Literal["rks", "uks"]:
        """Closed-shell singlets default to RKS; open-shell multiplicities require UKS."""
        return "rks" if self.multiplicity == 1 else "uks"

    @property
    def in_phase1(self) -> bool:
        """True iff every atom belongs to the Phase-1 11-element scope."""
        return all(sym in PHASE1_ELEMENTS for sym in self.symbols)


@dataclass(frozen=True, slots=True)
class BenchmarkReaction:
    """Single thermochemical or kinetic entry referencing species in a bundle."""

    reaction_id: str
    dataset: str
    observable: ObservableKind
    stoichiometry: tuple[tuple[str, float], ...]
    reference_kcal_mol: float
    spin_policy: Literal["rks", "uks"]
    reaction_family_id: str
    scaffold_id: str
    reaction_pair_id: str
    trajectory_id: str
    mechanism_class: str
    split: SplitName
    is_anchor: bool = False


def parse_xyz_file(
    path: Path,
    *,
    species_id: str,
    dataset: str,
    charge_override: int | None = None,
    multiplicity_override: int | None = None,
) -> SpeciesGeometry:
    """Parse an XYZ file, optionally reading ``charge multiplicity`` from line 2."""
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(raw_lines) < 3:
        raise ValueError(f"XYZ file {path} has fewer than 3 lines")
    natoms = int(raw_lines[0].strip())
    header_tokens = raw_lines[1].strip().split()

    charge = 0
    multiplicity = 1
    if (
        len(header_tokens) >= 2
        and header_tokens[0].lstrip("+-").isdigit()
        and header_tokens[1].isdigit()
    ):
        charge = int(header_tokens[0])
        multiplicity = int(header_tokens[1])
    if charge_override is not None:
        charge = charge_override
    if multiplicity_override is not None:
        multiplicity = multiplicity_override

    symbols: list[str] = []
    atomic_numbers: list[int] = []
    coords: list[tuple[float, float, float]] = []
    for line in raw_lines[2 : 2 + natoms]:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed coordinate line in {path}: {line!r}")
        sym = parts[0].strip().capitalize()
        if sym not in SYMBOL_TO_Z:
            raise ValueError(f"Unsupported element symbol {sym!r} in {path}")
        symbols.append(sym)
        atomic_numbers.append(SYMBOL_TO_Z[sym])
        coords.append((float(parts[1]), float(parts[2]), float(parts[3])))

    if len(symbols) != natoms:
        raise ValueError(f"Expected {natoms} atoms in {path}, found {len(symbols)}")

    return SpeciesGeometry(
        species_id=species_id,
        dataset=dataset,
        symbols=tuple(symbols),
        atomic_numbers=tuple(atomic_numbers),
        coords_angstrom=tuple(coords),
        charge=charge,
        multiplicity=multiplicity,
    )


def parse_din_entries(
    din_path: Path,
) -> list[tuple[str, tuple[tuple[str, float], ...], float]]:
    """Parse an Otero-de-la-Roza ``refdata`` ``.din`` file.

    Returns a list of ``(label, stoichiometry, ref_kcal_mol)`` tuples where
    ``stoichiometry`` is ``((mol_name, coeff), ...)``.
    """
    lines = [
        line.strip() for line in din_path.read_text(encoding="utf-8", errors="replace").splitlines()
    ]
    entries: list[tuple[str, tuple[tuple[str, float], ...], float]] = []
    i = 0
    idx = 0
    while i < len(lines):
        line = lines[i]
        if not line or line.startswith("#"):
            i += 1
            continue
        stoich: list[tuple[str, float]] = []
        while i < len(lines):
            tok = lines[i]
            if not tok or tok.startswith("#"):
                i += 1
                continue
            coeff = float(tok)
            i += 1
            if coeff == 0.0:
                break
            while i < len(lines) and (not lines[i] or lines[i].startswith("#")):
                i += 1
            if i >= len(lines):
                raise ValueError(f"Unexpected EOF after coefficient in {din_path}")
            mol_name = lines[i].split()[0]
            stoich.append((mol_name, coeff))
            i += 1
        while i < len(lines) and (not lines[i] or lines[i].startswith("#")):
            i += 1
        if i >= len(lines):
            break
        val_parts = lines[i].split()
        ref_val = float(val_parts[0])
        idx += 1
        label = val_parts[1] if len(val_parts) > 1 else f"{din_path.stem}_{idx}"
        entries.append((label, tuple(stoich), ref_val))
        i += 1
    return entries


def _expand_gmtkn_species_token(token: str) -> list[str]:
    """Expand GMTKN55 ``.res`` brace expressions such as ``h{,2+_1.0}/$f``."""
    parts = [p.strip() for p in token.split("/") if p.strip() and not p.strip().startswith("$")]
    if not parts:
        return []
    raw = parts[-1]
    if "{" not in raw:
        return [raw]
    m = re.fullmatch(r"([^{}]*)\{([^}]+)\}([^{}]*)", raw)
    if m is None:
        raise ValueError(f"Cannot expand GMTKN55 brace token: {token!r}")
    prefix, inner, suffix = m.groups()
    return [f"{prefix}{item.strip()}{suffix}" for item in inner.split(",")]


def parse_gmtkn55_res(
    res_path: Path,
) -> list[tuple[str, tuple[tuple[str, float], ...], float]]:
    """Parse a Grimme-lab GMTKN55 ``.res`` file into stoichiometry and reference energy."""
    entries: list[tuple[str, tuple[tuple[str, float], ...], float]] = []
    subset = "BH76RC" if res_path.name == ".resRC" else res_path.parent.name
    rxn_idx = 0
    for line in res_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not (stripped.startswith("$tmer") or stripped.startswith("tmer")):
            continue
        tokens = stripped.split()
        if "x" not in tokens:
            continue
        x_idx = tokens.index("x")
        species_tokens = tokens[1:x_idx]
        species: list[str] = []
        for tok in species_tokens:
            species.extend(_expand_gmtkn_species_token(tok))

        coeffs: list[float] = []
        ref_val: float | None = None
        after_w = False
        for tok in tokens[x_idx + 1 :]:
            if tok.startswith("$w"):
                after_w = True
                continue
            if not after_w:
                coeffs.append(float(tok))
            else:
                ref_val = float(tok)
                break
        if ref_val is None or len(species) != len(coeffs):
            raise ValueError(f"Malformed GMTKN55 .res line in {res_path}: {line!r}")
        rxn_idx += 1
        entries.append((f"{subset}_{rxn_idx}", tuple(zip(species, coeffs, strict=True)), ref_val))
    return entries


def _heavy_scaffold_signature(species: SpeciesGeometry) -> str:
    """Compute a deterministic geometry-based heavy-atom connectivity scaffold hash.

    Using sorted heavy-atom degrees and element-pair bond counts makes the scaffold
    invariant to atom permutation and captures closely related substituent isomers
    without requiring external cheminformatics dependencies.
    """
    coords = np.asarray(species.coords_angstrom, dtype=np.float64)
    syms = species.symbols
    heavy_idx = [i for i, sym in enumerate(syms) if sym != "H"]
    if not heavy_idx:
        return "H_only_" + str(len(syms))

    h_coords = coords[heavy_idx]
    h_syms = [syms[i] for i in heavy_idx]
    radii = np.array([COVALENT_RADIUS_ANG.get(s, 1.0) for s in h_syms], dtype=np.float64)
    diff = h_coords[:, None, :] - h_coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    cutoff = 1.25 * (radii[:, None] + radii[None, :])
    adj = (dist > 0.1) & (dist <= cutoff)

    degrees = adj.sum(axis=1)
    node_tokens = sorted(f"{h_syms[i]}:{int(degrees[i])}" for i in range(len(h_syms)))
    edge_tokens = sorted(
        f"{min(h_syms[i], h_syms[j])}-{max(h_syms[i], h_syms[j])}"
        for i in range(len(h_syms))
        for j in range(i + 1, len(h_syms))
        if adj[i, j]
    )
    payload = "|".join(node_tokens) + "||" + "|".join(edge_tokens)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _bond_counts(species: SpeciesGeometry) -> Counter[str]:
    """Count covalent bonds by canonical element pair using Pyykko radii."""
    coords = np.asarray(species.coords_angstrom, dtype=np.float64)
    syms = species.symbols
    radii = np.array([COVALENT_RADIUS_ANG.get(s, 1.0) for s in syms], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    adj = (dist > 0.1) & (dist <= 1.25 * (radii[:, None] + radii[None, :]))
    counts: Counter[str] = Counter()
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            if adj[i, j]:
                counts[f"{min(syms[i], syms[j])}-{max(syms[i], syms[j])}"] += 1
    return counts


def _bh9_reaction_family_signature(
    ts_species: SpeciesGeometry,
    reactant_species: list[SpeciesGeometry],
    product_species: list[SpeciesGeometry],
    mechanism_class: str,
) -> str:
    """Compute a reaction-center family ID from R->P bond changes + local TS center.

    Combining the exact reactant-to-product bond-count delta with the heavy-atom
    coordination environment around the TS's most stretched/partial bonds groups
    true homologs together while avoiding collapsing an entire BH9 class into one
    giant component.
    """
    r_bonds: Counter[str] = Counter()
    for sp in reactant_species:
        r_bonds += _bond_counts(sp)
    p_bonds: Counter[str] = Counter()
    for sp in product_species:
        p_bonds += _bond_counts(sp)
    formed = sorted((p_bonds - r_bonds).items())
    broken = sorted((r_bonds - p_bonds).items())

    coords = np.asarray(ts_species.coords_angstrom, dtype=np.float64)
    syms = ts_species.symbols
    radii = np.array([COVALENT_RADIUS_ANG.get(s, 1.0) for s in syms], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    r_sum = radii[:, None] + radii[None, :]
    bonded = (dist > 0.1) & (dist <= 1.25 * r_sum)
    partial = (dist >= 1.15 * r_sum) & (dist <= 1.70 * r_sum)

    # Identify atoms participating in partial TS bonds and their 1-hop neighbor element counts.
    active_atoms = sorted({i for i in range(len(syms)) if np.any(partial[i])})
    local_env: list[str] = []
    for idx in active_atoms:
        nbrs = sorted(syms[j] for j in range(len(syms)) if bonded[idx, j])
        local_env.append(f"{syms[idx]}({''.join(nbrs)})")
    local_env.sort()

    sig = f"cls{mechanism_class}|+{formed}|-{broken}|env={','.join(local_env[:6])}"
    return f"bh9_fam_{mechanism_class}_{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:10]}"


class _UnionFind:
    """Disjoint-set structure ensuring zero leakage across linked keys."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self._parent.setdefault(x, x)
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb


def _assign_group_splits(
    group_sizes: dict[str, int],
    *,
    train_frac: float,
    val_frac: float,
    seed_salt: str,
) -> dict[str, SplitName]:
    """Deterministically assign whole atomic groups to train/val/blind_test.

    Uses largest-group-first balanced deficit packing (with SHA-256 tie-breaking)
    so large connected components never distort target split ratios.
    """
    total = sum(group_sizes.values())
    blind_frac = max(0.0, 1.0 - train_frac - val_frac)
    targets: dict[SplitName, float] = {}
    if train_frac > 0.0:
        targets["train"] = total * train_frac
    if val_frac > 0.0:
        targets["val"] = total * val_frac
    if blind_frac > 1e-9:
        targets["blind_test"] = total * blind_frac

    ordered = sorted(
        group_sizes,
        key=lambda g: (
            -group_sizes[g],
            hashlib.sha256(f"{seed_salt}:{g}".encode()).hexdigest(),
        ),
    )
    counts: dict[SplitName, int] = dict.fromkeys(targets, 0)
    assigned: dict[str, SplitName] = {}
    for grp in ordered:
        sz = group_sizes[grp]
        # Pick the split with the highest normalized remaining deficit.
        best_split = max(
            targets,
            key=lambda sp: ((targets[sp] - counts[sp]) / max(targets[sp], 1.0), sp),
        )
        assigned[grp] = best_split
        counts[best_split] += sz
    return assigned


def build_benchmark_bundle(
    *,
    refdata_dir: Path,
    gmtkn55_dir: Path,
    version: str = "2026-12-04-v1",
) -> tuple[dict[str, SpeciesGeometry], list[BenchmarkReaction], SplitManifest]:
    """Ingest BH9, GMTKN55 barriers, and anchor sets into a zero-leakage bundle.

    Enforces:
    - Phase-1 11-element scope (excluding Al entries in W4-17 and He entries in SIE4x4)
    - BH9 stratified by 9 mechanism classes: ~30% train, ~10% val, ~60% sealed blind_test,
      with union-find coupling reaction_family_id, scaffold_id, and forward/reverse/RE triplets
    - GMTKN55 barrier subsets 100% sealed in blind_test
    - W4-17, S66x8, RSE43, SIE4x4 anchors partitioned ~70% train / ~30% val by scaffold
    """
    species_map: dict[str, SpeciesGeometry] = {}
    reactions: list[BenchmarkReaction] = []

    def add_refdata_species(dataset: str, subdir: str, mol_name: str) -> SpeciesGeometry:
        sid = f"{dataset}::{mol_name}"
        if sid not in species_map:
            xyz_path = refdata_dir / subdir / f"{mol_name}.xyz"
            species_map[sid] = parse_xyz_file(xyz_path, species_id=sid, dataset=dataset)
        return species_map[sid]

    # --- 1. BH9 (449 reactions: forward BH, reverse BH, and reaction energy) ---
    bh9_bh = parse_din_entries(refdata_dir / "10_din" / "bh9_bh.din")
    bh9_re = parse_din_entries(refdata_dir / "10_din" / "bh9_re.din")

    # Group all BH9 entries by canonical (mechanism_class, rxn_num).
    bh9_groups: dict[
        str, list[tuple[str, ObservableKind, tuple[tuple[str, float], ...], float]]
    ] = defaultdict(list)
    bh9_ts_name: dict[str, str] = {}
    bh9_class: dict[str, str] = {}

    def _bh9_rxn_key(stoich: tuple[tuple[str, float], ...], label: str) -> tuple[str, str]:
        for mol_name, _ in stoich:
            m = re.match(r"^BH9_(\d{2})_(\d+)(TS|R|P)", mol_name)
            if m:
                cls_id, num = m.group(1), m.group(2)
                key = f"BH9_{cls_id}_{num}"
                if m.group(3) == "TS":
                    bh9_ts_name[key] = mol_name
                bh9_class[key] = cls_id
                return key, cls_id
        raise ValueError(f"Cannot extract BH9 key from {label}: {stoich}")

    for label, stoich, ref in bh9_bh:
        key, _ = _bh9_rxn_key(stoich, label)
        obs: ObservableKind = "barrier_rev" if "reverse" in label.lower() else "barrier_fwd"
        bh9_groups[key].append((label, obs, stoich, ref))

    for label, stoich, ref in bh9_re:
        key, _ = _bh9_rxn_key(stoich, label)
        bh9_groups[key].append((label, "reaction_energy", stoich, ref))

    # Build union-find per BH9 mechanism class so no family or scaffold leaks across splits.
    bh9_meta: dict[str, tuple[str, str]] = {}
    for key in sorted(bh9_groups):
        ts_mol = bh9_ts_name[key]
        ts_geom = add_refdata_species("BH9", "20_bh9", ts_mol)
        re_entries = [e for e in bh9_groups[key] if e[1] == "reaction_energy"]
        reactant_sps: list[SpeciesGeometry] = []
        product_sps: list[SpeciesGeometry] = []
        if re_entries:
            for mol_name, coeff in re_entries[0][2]:
                sp = add_refdata_species("BH9", "20_bh9", mol_name)
                if coeff < 0:
                    reactant_sps.append(sp)
                else:
                    product_sps.append(sp)
        fam_id = _bh9_reaction_family_signature(ts_geom, reactant_sps, product_sps, bh9_class[key])
        scaf_id = f"bh9_scaf_{_heavy_scaffold_signature(ts_geom)}"
        bh9_meta[key] = (fam_id, scaf_id)

    uf_bh9 = _UnionFind()
    for key, (fam_id, scaf_id) in bh9_meta.items():
        uf_bh9.union(f"rxn:{key}", f"fam:{fam_id}")
        uf_bh9.union(f"rxn:{key}", f"scaf:{scaf_id}")

    # Assign splits stratified by BH9 mechanism class (using connected components).
    comp_to_keys: dict[str, list[str]] = defaultdict(list)
    for key in sorted(bh9_groups):
        comp_to_keys[uf_bh9.find(f"rxn:{key}")].append(key)

    class_comps: dict[str, dict[str, int]] = defaultdict(dict)
    for comp, keys in comp_to_keys.items():
        primary_cls = Counter(bh9_class[k] for k in keys).most_common(1)[0][0]
        class_comps[primary_cls][comp] = len(keys)

    comp_split: dict[str, SplitName] = {}
    for cls_id, c_sizes in sorted(class_comps.items()):
        comp_split.update(
            _assign_group_splits(
                c_sizes,
                train_frac=0.30,
                val_frac=0.10,
                seed_salt=f"{version}:BH9:{cls_id}",
            )
        )

    for key in sorted(bh9_groups):
        comp = uf_bh9.find(f"rxn:{key}")
        split = comp_split[comp]
        fam_id, scaf_id = bh9_meta[key]
        cls_id = bh9_class[key]
        for label, obs, stoich, ref in bh9_groups[key]:
            s_pairs: list[tuple[str, float]] = []
            sp_list: list[SpeciesGeometry] = []
            for mol_name, coeff in stoich:
                sp = add_refdata_species("BH9", "20_bh9", mol_name)
                s_pairs.append((sp.species_id, coeff))
                sp_list.append(sp)
            if not all(sp.in_phase1 for sp in sp_list):
                continue
            spin_pol: Literal["rks", "uks"] = (
                "uks" if any(sp.spin_policy == "uks" for sp in sp_list) else "rks"
            )
            reactions.append(
                BenchmarkReaction(
                    reaction_id=f"BH9::{label}",
                    dataset="BH9",
                    observable=obs,
                    stoichiometry=tuple(s_pairs),
                    reference_kcal_mol=ref,
                    spin_policy=spin_pol,
                    reaction_family_id=fam_id,
                    scaffold_id=scaf_id,
                    reaction_pair_id=key,
                    trajectory_id=key,
                    mechanism_class=f"BH9_class_{cls_id}",
                    split=split,
                    is_anchor=False,
                )
            )

    # --- 2. Refdata Anchors: S66x8 and W4-17 (train/val only, grouped by scaffold) ---
    for ds_name, din_name, geom_dir, obs_kind in (
        ("S66x8", "s66x8.din", "20_s66x8", "interaction"),
        ("W4-17", "w4-17_cc.din", "20_w4-17", "atomization"),
    ):
        raw_entries = parse_din_entries(refdata_dir / "10_din" / din_name)
        valid_items: list[
            tuple[str, tuple[tuple[str, float], ...], float, Literal["rks", "uks"], str]
        ] = []
        grp_sizes: dict[str, int] = defaultdict(int)
        for label, stoich, ref in raw_entries:
            s_pairs = []
            sp_list = []
            for mol_name, coeff in stoich:
                sp = add_refdata_species(ds_name, geom_dir, mol_name)
                s_pairs.append((sp.species_id, coeff))
                sp_list.append(sp)
            if not all(sp.in_phase1 for sp in sp_list):
                continue
            # Keep all 8 distance points of the same S66x8 dimer in one group.
            if ds_name == "S66x8":
                base_complex = stoich[0][0].rsplit("_", 1)[0]
                grp = f"s66x8_{base_complex}"
            else:
                grp = f"w417_{_heavy_scaffold_signature(sp_list[0])}"
            spin_pol = "uks" if any(sp.spin_policy == "uks" for sp in sp_list) else "rks"
            valid_items.append((label, tuple(s_pairs), ref, spin_pol, grp))
            grp_sizes[grp] += 1

        grp_splits = _assign_group_splits(
            grp_sizes, train_frac=0.70, val_frac=0.30, seed_salt=f"{version}:{ds_name}"
        )
        for label, s_pairs, ref, spin_pol, grp in valid_items:
            reactions.append(
                BenchmarkReaction(
                    reaction_id=f"{ds_name}::{label}",
                    dataset=ds_name,
                    observable=obs_kind,  # type: ignore[arg-type]
                    stoichiometry=s_pairs,
                    reference_kcal_mol=ref,
                    spin_policy=spin_pol,
                    reaction_family_id=f"{ds_name.lower()}_fam_{grp}",
                    scaffold_id=f"{ds_name.lower()}_scaf_{grp}",
                    reaction_pair_id=f"{ds_name}::{grp}",
                    trajectory_id=f"{ds_name}::{grp}",
                    mechanism_class=ds_name,
                    split=grp_splits[grp],
                    is_anchor=True,
                )
            )

    # --- 3. GMTKN55: 6 zero-shot blind barrier subsets + 2 anchor sets (RSE43, SIE4x4) ---
    gmtkn_specs: tuple[tuple[str, ObservableKind, bool], ...] = (
        ("BH76", "barrier", False),
        ("BHPERI", "barrier", False),
        ("BHDIV10", "barrier", False),
        ("INV24", "barrier", False),
        ("PX13", "barrier", False),
        ("WCPT18", "barrier", False),
        ("RSE43", "rse", True),
        ("SIE4x4", "sie", True),
    )

    def add_gmtkn_species(subset: str, mol_name: str) -> SpeciesGeometry:
        sid = f"{subset}::{mol_name}"
        if sid not in species_map:
            mdir = gmtkn55_dir / subset / mol_name
            chrg_f = mdir / ".CHRG"
            uhf_f = mdir / ".UHF"
            charge = int(chrg_f.read_text().strip()) if chrg_f.exists() else 0
            uhf = int(uhf_f.read_text().strip()) if uhf_f.exists() else 0
            species_map[sid] = parse_xyz_file(
                mdir / "struc.xyz",
                species_id=sid,
                dataset=subset,
                charge_override=charge,
                multiplicity_override=uhf + 1,
            )
        return species_map[sid]

    for subset, obs_kind, is_anchor in gmtkn_specs:
        raw_entries = parse_gmtkn55_res(gmtkn55_dir / subset / ".res")
        valid_items = []
        grp_sizes = defaultdict(int)
        for label, stoich, ref in raw_entries:
            s_pairs = []
            sp_list = []
            for mol_name, coeff in stoich:
                sp = add_gmtkn_species(subset, mol_name)
                s_pairs.append((sp.species_id, coeff))
                sp_list.append(sp)
            if not all(sp.in_phase1 for sp in sp_list):
                continue
            # Group SIE4x4 by dimer series (h2+, nh3_2+, h2o_2+) and others by largest species.
            largest = max(sp_list, key=lambda s: len(s.symbols))
            if subset == "SIE4x4":
                base = stoich[-1][0].rsplit("_", 1)[0]
                grp = f"sie4x4_{base}"
            else:
                grp = f"{subset.lower()}_{_heavy_scaffold_signature(largest)}"
            spin_pol = "uks" if any(sp.spin_policy == "uks" for sp in sp_list) else "rks"
            valid_items.append((label, tuple(s_pairs), ref, spin_pol, grp))
            grp_sizes[grp] += 1

        if subset in ZERO_SHOT_BLIND_DATASETS:
            grp_splits = dict.fromkeys(grp_sizes, "blind_test")  # type: ignore[arg-type]
        else:
            grp_splits = _assign_group_splits(
                grp_sizes, train_frac=0.70, val_frac=0.30, seed_salt=f"{version}:{subset}"
            )

        for label, s_pairs, ref, spin_pol, grp in valid_items:
            reactions.append(
                BenchmarkReaction(
                    reaction_id=f"{subset}::{label}",
                    dataset=subset,
                    observable=obs_kind,
                    stoichiometry=s_pairs,
                    reference_kcal_mol=ref,
                    spin_policy=spin_pol,
                    reaction_family_id=f"{subset.lower()}_fam_{grp}",
                    scaffold_id=f"{subset.lower()}_scaf_{grp}",
                    reaction_pair_id=f"{subset}::{grp}",
                    trajectory_id=f"{subset}::{grp}",
                    mechanism_class=subset,
                    split=grp_splits[grp],
                    is_anchor=is_anchor,
                )
            )

    # Filter species_map to only species actually referenced by retained Phase-1 reactions.
    used_sids = {sid for rxn in reactions for sid, _ in rxn.stoichiometry}
    retained_species = {sid: species_map[sid] for sid in sorted(used_sids)}

    # Construct SplitManifest and assert zero leakage before returning.
    manifest = SplitManifest(
        version=version,
        records=tuple(
            ReactionRecord(
                record_id=rxn.reaction_id,
                dataset=rxn.dataset,
                split=rxn.split,
                reaction_family_id=rxn.reaction_family_id,
                scaffold_id=rxn.scaffold_id,
                reaction_pair_id=rxn.reaction_pair_id,
                trajectory_id=rxn.trajectory_id,
                spin_policy=rxn.spin_policy,
                is_anchor=rxn.is_anchor,
            )
            for rxn in reactions
        ),
    )
    violations = validate_no_leakage(manifest)
    if violations:
        sample = "; ".join(v.detail for v in violations[:5])
        raise AssertionError(f"Split leakage detected ({len(violations)}): {sample}")

    return retained_species, reactions, manifest


def save_benchmark_bundle(
    output_dir: Path,
    *,
    version: str,
    species: dict[str, SpeciesGeometry],
    reactions: list[BenchmarkReaction],
) -> dict[str, object]:
    """Write a compact versioned JSON bundle + blind-lock checksum summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / f"benchmark_bundle_{version}.json"
    summary_path = output_dir / f"benchmark_summary_{version}.json"

    payload = {
        "schema": "gqc-rxn.benchmark-bundle.v1",
        "version": version,
        "phase1_elements": sorted(PHASE1_ELEMENTS),
        "species": {sid: asdict(sp) for sid, sp in sorted(species.items())},
        "reactions": [asdict(rxn) for rxn in reactions],
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    bundle_path.write_text(encoded + "\n", encoding="utf-8")
    bundle_sha256 = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    # Compute blind-partition lock hash separately for auditability.
    blind_ids = sorted(rxn.reaction_id for rxn in reactions if rxn.split == "blind_test")
    blind_sha256 = hashlib.sha256(json.dumps(blind_ids).encode("utf-8")).hexdigest()

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    spin_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rxn in reactions:
        counts[rxn.dataset][rxn.split] += 1
        spin_counts[rxn.dataset][rxn.spin_policy] += 1

    summary: dict[str, object] = {
        "schema": "gqc-rxn.benchmark-summary.v1",
        "version": version,
        "bundle_file": bundle_path.name,
        "bundle_sha256": bundle_sha256,
        "blind_partition_sha256": blind_sha256,
        "total_species": len(species),
        "total_reactions": len(reactions),
        "splits_by_dataset": {ds: dict(v) for ds, v in sorted(counts.items())},
        "spin_by_dataset": {ds: dict(v) for ds, v in sorted(spin_counts.items())},
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
