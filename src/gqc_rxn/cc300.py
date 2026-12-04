"""GQC-Rxn-CC300 path extraction and GPU DF-CCSD(T)/CBS E+F labeling (M0-3, #5).

Selects 300 diverse C1-C7 Transition1x reaction paths (5 canonical frames each:
R, pre-TS, TS, post-TS, P = 1,500 frames), groups them into zero-leakage
reaction families (70% train/val, 30% sealed blind_test), and drives
GenerativeQC's GPU ``CCSDTCBSCalculator`` to produce coupled-cluster energies
and full analytical Cartesian nuclear forces.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gqc_rxn.datasets import ANGSTROM_TO_BOHR, COVALENT_RADIUS_ANG, _assign_group_splits, _UnionFind
from gqc_rxn.splits import ReactionRecord, SplitManifest, validate_no_leakage

TRANSITION1X_URL = "https://ndownloader.figshare.com/files/36035789"
TRANSITION1X_SIZE_BYTES = 6623929000
_FORMULA_RE = re.compile(r"([CHNO])([1-9][0-9]*)?")
_Z_TO_SYM = {1: "H", 6: "C", 7: "N", 8: "O"}
_SYM_TO_Z = {v: k for k, v in _Z_TO_SYM.items()}
_FRAME_ROLES = ("R", "pre_TS", "TS", "post_TS", "P")


class RemoteRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader for selective HDF5 extraction without full download.

    Enforces strict ``206 Partial Content`` responses, consistent strong ``ETag``,
    and bounded byte budget with exponential retry for transient proxy hiccups.
    """

    def __init__(
        self,
        url: str,
        size: int,
        *,
        budget: int = 256 * 2**20,
        block_size: int = 2**18,
        max_retries: int = 4,
    ) -> None:
        super().__init__()
        import requests

        self.url = url
        self.size = size
        self.budget = budget
        self.block_size = block_size
        self.max_retries = max_retries
        self.position = 0
        self.charge_bytes = 0
        self.etag: str | None = None
        self.blocks: dict[int, bytes] = {}
        self.session = requests.Session()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        origins = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}
        if whence not in origins or origins[whence] + offset < 0:
            raise ValueError("invalid seek position")
        self.position = origins[whence] + offset
        return self.position

    def _block(self, start: int) -> bytes:
        if start in self.blocks:
            return self.blocks[start]
        length = min(self.block_size, self.size - start)
        if self.charge_bytes + length > self.budget:
            raise OSError(f"HTTP range budget exceeded ({self.budget} bytes) at {start}")
        end = start + length - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with self.session.get(
                    self.url, headers=headers, stream=True, timeout=(15, 45)
                ) as resp:
                    if (
                        resp.status_code != 206
                        or resp.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}"
                        or resp.headers.get("Content-Length") != str(length)
                    ):
                        raise OSError(
                            f"unexpected range response {resp.status_code} for {start}-{end}"
                        )
                    etag = resp.headers.get("ETag")
                    if not etag or (self.etag is not None and self.etag != etag):
                        raise OSError(f"ETag mismatch: expected {self.etag!r}, got {etag!r}")
                    self.etag = etag
                    data = resp.raw.read(length + 1)
                    if len(data) != length:
                        raise OSError(f"short read at {start}: got {len(data)}, expected {length}")
                self.charge_bytes += length
                self.blocks[start] = data
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (2**attempt))
        raise OSError(f"range read failed after {self.max_retries} attempts: {last_err}")

    def readinto(self, buffer: Any) -> int:
        if self.closed:
            raise ValueError("read from closed RemoteRangeFile")
        view = memoryview(buffer).cast("B")
        count = max(0, min(len(view), self.size - self.position))
        done = 0
        while done < count:
            start = (self.position // self.block_size) * self.block_size
            chunk = self._block(start)
            offset = self.position - start
            n = min(count - done, len(chunk) - offset)
            view[done : done + n] = chunk[offset : offset + n]
            done += n
            self.position += n
        return done

    def close(self) -> None:
        if not self.closed:
            self.session.close()
        super().close()


def _parse_chno_formula(formula: str) -> Counter[str] | None:
    parts = _FORMULA_RE.findall(formula)
    if not parts or "".join(s + c for s, c in parts) != formula:
        return None
    counts: Counter[str] = Counter()
    for sym, cnt in parts:
        counts[sym] += int(cnt or 1)
    return counts


def _heavy_count(formula_counts: Counter[str]) -> int:
    return sum(cnt for sym, cnt in formula_counts.items() if sym != "H")


def _bond_change_family(
    atomic_numbers: np.ndarray, r_xyz: np.ndarray, p_xyz: np.ndarray, formula: str
) -> tuple[str, str]:
    """Compute bond-change reaction family and heavy-atom scaffold for one path."""
    syms = [_Z_TO_SYM[int(z)] for z in atomic_numbers]
    radii = np.array([COVALENT_RADIUS_ANG[s] for s in syms], dtype=np.float64)
    cutoff = 1.25 * (radii[:, None] + radii[None, :])

    def _adj(xyz: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        return (d > 0.1) & (d <= cutoff)

    adj_r = _adj(r_xyz)
    adj_p = _adj(p_xyz)
    formed: list[str] = []
    broken: list[str] = []
    n = len(syms)
    for i in range(n):
        for j in range(i + 1, n):
            pair = f"{min(syms[i], syms[j])}-{max(syms[i], syms[j])}"
            if adj_p[i, j] and not adj_r[i, j]:
                formed.append(pair)
            elif adj_r[i, j] and not adj_p[i, j]:
                broken.append(pair)
    formed.sort()
    broken.sort()
    fam_payload = f"{formula[:2]}|+{','.join(formed)}|-{','.join(broken)}"
    fam_id = f"cc300_fam_{hashlib.sha256(fam_payload.encode()).hexdigest()[:10]}"

    # Scaffold uses reactant heavy-atom degree & edge signature.
    heavy = [i for i, s in enumerate(syms) if s != "H"]
    h_deg = sorted(f"{syms[i]}:{int(adj_r[i, heavy].sum())}" for i in heavy)
    scaf_payload = f"{formula}|" + ",".join(h_deg)
    scaf_id = f"cc300_scaf_{hashlib.sha256(scaf_payload.encode()).hexdigest()[:10]}"
    return fam_id, scaf_id


def extract_five_key_frames(
    atomic_numbers: np.ndarray,
    positions: np.ndarray,
    r_pos: np.ndarray,
    ts_pos: np.ndarray,
    p_pos: np.ndarray,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Extract 5 canonical frames (R, pre_TS, TS, post_TS, P) from a Transition1x NEB band.

    Transition1x packs 10 images for the initial band followed by 8 interior images
    for each retained NEB iteration, keeping endpoints fixed at indices 0 and 9.
    """
    if positions.ndim != 3 or positions.shape[0] < 18 or (positions.shape[0] - 10) % 8 != 0:
        raise ValueError(f"unexpected Transition1x NEB shape {positions.shape}")
    first = positions[:10]
    tail = positions[-8:]
    if not np.allclose(r_pos, first[0], atol=1e-6) or not np.allclose(p_pos, first[-1], atol=1e-6):
        raise ValueError("endpoint mismatch between anchors and first NEB band")
    ts_hits = np.flatnonzero(np.all(np.isclose(tail, ts_pos, atol=1e-6), axis=(1, 2)))
    if len(ts_hits) != 1:
        raise ValueError(f"expected unique TS match in final band, found {len(ts_hits)}")

    # Reconstruct the 10-image final band [0..9] and map back to archive indices.
    count = positions.shape[0]
    band_archive_idx = [0, *range(count - 8, count), 9]
    band = np.concatenate((first[:1], tail, first[-1:]), axis=0)
    ts_band_idx = int(ts_hits[0]) + 1
    pre_idx = max(1, ts_band_idx - 1)
    post_idx = min(8, ts_band_idx + 1)
    chosen_band_idx = (0, pre_idx, ts_band_idx, post_idx, 9)

    frames = band[list(chosen_band_idx)]
    if not np.isfinite(frames).all():
        raise ValueError("non-finite coordinates in extracted 5-frame path")
    archive_indices = tuple(int(band_archive_idx[k]) for k in chosen_band_idx)
    return frames.astype(np.float64), archive_indices


def select_and_extract_cc300(
    *,
    output_json: Path,
    target_paths: int = 300,
    max_heavy_atoms: int = 7,
    max_atoms: int = 16,
    version: str = "2026-12-04-v1",
    local_h5: Path | None = None,
) -> dict[str, Any]:
    """Select ``target_paths`` diverse C1-C7 Transition1x paths and freeze zero-leakage splits."""
    import h5py

    opener = (
        h5py.File(local_h5, "r")
        if local_h5 is not None
        else h5py.File(RemoteRangeFile(TRANSITION1X_URL, TRANSITION1X_SIZE_BYTES), "r")
    )

    extracted: list[dict[str, Any]] = []
    with opener as archive:
        data_grp = archive["data"]
        # Collect eligible C1-C7 formulas sorted by heavy-atom count for balanced coverage.
        eligible_by_heavy: dict[int, list[str]] = defaultdict(list)
        for formula in sorted(data_grp.keys()):
            counts = _parse_chno_formula(formula)
            if counts is None:
                continue
            n_heavy = _heavy_count(counts)
            n_tot = sum(counts.values())
            if 1 <= n_heavy <= max_heavy_atoms and n_tot <= max_atoms:
                eligible_by_heavy[n_heavy].append(formula)

        # Interleave formulas across C1-C7 heavy-atom buckets LAZILY so we never open
        # hundreds of unused HDF5 groups over HTTP Range requests.
        formula_queues: dict[int, list[str]] = {}
        for n_heavy in sorted(eligible_by_heavy):
            formula_queues[n_heavy] = sorted(
                eligible_by_heavy[n_heavy],
                key=lambda f: hashlib.sha256(f"{version}:formula:{f}".encode()).hexdigest(),
            )

        ordered_formulas: list[tuple[int, str]] = []
        active_keys = sorted(formula_queues.keys())
        pos = dict.fromkeys(active_keys, 0)
        while True:
            progressed = False
            for k in active_keys:
                if pos[k] < len(formula_queues[k]):
                    ordered_formulas.append((k, formula_queues[k][pos[k]]))
                    pos[k] += 1
                    progressed = True
            if not progressed:
                break

        for n_heavy, formula in ordered_formulas:
            if len(extracted) >= target_paths:
                break
            f_grp = data_grp[formula]
            rxn_names = sorted(
                f_grp.keys(),
                key=lambda r: hashlib.sha256(f"{version}:{formula}:{r}".encode()).hexdigest(),
            )
            quota = 12 if n_heavy <= 4 else 8
            taken = 0
            for rxn_name in rxn_names:
                if len(extracted) >= target_paths or taken >= quota:
                    break
                grp = f_grp[rxn_name]
                try:
                    nums = np.asarray(grp["atomic_numbers"][:], dtype=np.int32)
                    if not all(int(z) in _Z_TO_SYM for z in nums):
                        continue
                    positions = np.asarray(grp["positions"][:], dtype=np.float64)
                    r_pos = np.asarray(grp["reactant"]["positions"][0], dtype=np.float64)
                    ts_pos = np.asarray(grp["transition_state"]["positions"][0], dtype=np.float64)
                    p_pos = np.asarray(grp["product"]["positions"][0], dtype=np.float64)
                    frames, arch_idx = extract_five_key_frames(
                        nums, positions, r_pos, ts_pos, p_pos
                    )
                    pub_e = grp["wB97x_6-31G(d).energy"][:]
                    pub_f = grp["wB97x_6-31G(d).forces"][:]
                except (KeyError, ValueError, OSError):
                    continue

                fam_id, scaf_id = _bond_change_family(nums, frames[0], frames[4], formula)
                path_id = f"T1x::{formula}::{rxn_name}"
                extracted.append(
                    {
                        "path_id": path_id,
                        "formula": formula,
                        "rxn_name": rxn_name,
                        "n_atoms": int(len(nums)),
                        "n_heavy": int(np.sum(nums > 1)),
                        "atomic_numbers": nums.tolist(),
                        "symbols": [_Z_TO_SYM[int(z)] for z in nums],
                        "charge": 0,
                        "multiplicity": 1,
                        "spin_policy": "rks",
                        "reaction_family_id": fam_id,
                        "scaffold_id": scaf_id,
                        "frames": [
                            {
                                "frame_id": f"{path_id}::{role}",
                                "role": role,
                                "archive_index": int(a_idx),
                                "coords_angstrom": frames[k].tolist(),
                                "comparator_wb97x_631gd_ev": float(pub_e[a_idx]),
                                "comparator_wb97x_631gd_forces_ev_ang": np.asarray(
                                    pub_f[a_idx], dtype=np.float64
                                ).tolist(),
                            }
                            for k, (role, a_idx) in enumerate(
                                zip(_FRAME_ROLES, arch_idx, strict=True)
                            )
                        ],
                    }
                )
                taken += 1
                if len(extracted) % 25 == 0:
                    msg = f"Extracted {len(extracted)}/{target_paths} ({formula}/{rxn_name})"
                    print(msg, flush=True)

    # Zero-leakage 70% Train/Val (50% train, 20% val) / 30% blind_test split via union-find.
    uf = _UnionFind()
    for p in extracted:
        uf.union(f"path:{p['path_id']}", f"fam:{p['reaction_family_id']}")
        uf.union(f"path:{p['path_id']}", f"scaf:{p['scaffold_id']}")

    comp_sizes: dict[str, int] = defaultdict(int)
    for p in extracted:
        comp_sizes[uf.find(f"path:{p['path_id']}")] += 1

    comp_splits = _assign_group_splits(
        comp_sizes, train_frac=0.50, val_frac=0.20, seed_salt=f"{version}:CC300"
    )
    records: list[ReactionRecord] = []
    split_counts: Counter[str] = Counter()
    heavy_counts: Counter[int] = Counter()
    for p in extracted:
        sp = comp_splits[uf.find(f"path:{p['path_id']}")]
        p["split"] = sp
        split_counts[sp] += 1
        heavy_counts[p["n_heavy"]] += 1
        for fr in p["frames"]:
            records.append(
                ReactionRecord(
                    record_id=fr["frame_id"],
                    dataset="GQC-Rxn-CC300",
                    split=sp,
                    reaction_family_id=p["reaction_family_id"],
                    scaffold_id=p["scaffold_id"],
                    reaction_pair_id=p["path_id"],
                    trajectory_id=p["path_id"],
                    spin_policy="rks",
                )
            )

    manifest = SplitManifest(version=version, records=tuple(records))
    violations = validate_no_leakage(manifest)
    if violations:
        raise AssertionError(f"CC300 split leakage detected: {violations[0].detail}")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "gqc-rxn.cc300-geometries.v1",
        "version": version,
        "source": "Transition1x v4 (10.6084/m9.figshare.19614657.v4)",
        "n_paths": len(extracted),
        "n_frames": sum(len(p["frames"]) for p in extracted),
        "splits": dict(split_counts),
        "paths_by_heavy_atoms": dict(sorted(heavy_counts.items())),
        "paths": extracted,
    }
    output_json.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return {
        "n_paths": payload["n_paths"],
        "n_frames": payload["n_frames"],
        "splits": payload["splits"],
        "paths_by_heavy_atoms": payload["paths_by_heavy_atoms"],
        "output_json": str(output_json),
    }


def extract_from_parquet(
    *,
    parquet_path: Path,
    output_json: Path,
    target_paths: int = 300,
    max_heavy_atoms: int = 7,
    max_atoms: int = 16,
    version: str = "2026-12-04-v1",
) -> dict[str, Any]:
    """Extract ``target_paths`` diverse C1-C7 5-frame reaction paths from Transition1x Parquet.

    Groups frames by reaction ``sid``, identifies the two low-energy endpoints
    (``R`` and ``P`` separated by largest heavy-atom geometry distance), the
    highest-energy transition-state frame (``TS``) from the late NEB frames, and
    one intermediate frame on each side (``pre_TS``, ``post_TS``). Enforces
    zero-leakage reaction-family + scaffold splitting (50% train / 20% val / 30% blind).
    """
    import pyarrow.parquet as pq

    table = pq.read_table(
        parquet_path,
        columns=["sid", "fid", "natoms", "atomic_numbers", "pos", "y", "force"],
    )
    sids = table["sid"].to_numpy()
    fids = table["fid"].to_numpy()
    ys = table["y"].to_numpy()
    nums_col = table["atomic_numbers"]
    pos_col = table["pos"]
    force_col = table["force"]

    by_sid: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(sids)):
        by_sid[int(sids[idx])].append(idx)

    # Bucket eligible sids by heavy-atom count for balanced C3-C7 coverage.
    by_heavy: dict[int, list[int]] = defaultdict(list)
    for sid, idxs in by_sid.items():
        if len(idxs) < 12:
            continue
        z = [int(round(v)) for v in nums_col[idxs[0]].as_py()]
        if not all(v in _Z_TO_SYM for v in z):
            continue
        n_heavy = sum(1 for v in z if v > 1)
        if 1 <= n_heavy <= max_heavy_atoms and len(z) <= max_atoms:
            by_heavy[n_heavy].append(sid)

    for k in by_heavy:
        by_heavy[k].sort(key=lambda s: hashlib.sha256(f"{version}:pq:{s}".encode()).hexdigest())

    # Interleave heavy-atom buckets round-robin so smaller C3-C5 and larger C6-C7 are balanced.
    ordered_sids: list[int] = []
    keys = sorted(by_heavy.keys())
    cursors = dict.fromkeys(keys, 0)
    while len(ordered_sids) < target_paths * 4:
        progressed = False
        for k in keys:
            if cursors[k] < len(by_heavy[k]):
                ordered_sids.append(by_heavy[k][cursors[k]])
                cursors[k] += 1
                progressed = True
        if not progressed:
            break

    extracted: list[dict[str, Any]] = []
    for sid in ordered_sids:
        if len(extracted) >= target_paths:
            break
        idxs = by_sid[sid]
        # Order frames by NEB archive index fid.
        idxs.sort(key=lambda i: int(fids[i]))
        z_arr = np.array([int(round(v)) for v in nums_col[idxs[0]].as_py()], dtype=np.int32)
        e_arr = np.array([float(ys[i]) for i in idxs], dtype=np.float64)
        coords_list = [np.asarray(pos_col[i].as_py(), dtype=np.float64) for i in idxs]
        if not all(np.isfinite(c).all() for c in coords_list):
            continue

        # Identify R (global minimum energy frame) and P (distant low-energy frame).
        n_fr = len(idxs)
        r_loc = int(np.argmin(e_arr))
        r_xyz = coords_list[r_loc]
        dists_from_r = np.array(
            [float(np.linalg.norm(c - r_xyz)) for c in coords_list], dtype=np.float64
        )
        # Pick P among frames in the bottom 40% of energy that are farthest from R.
        e_cut = float(np.quantile(e_arr, 0.40))
        low_mask = np.where(e_arr <= e_cut)[0]
        p_loc = int(low_mask[int(np.argmax(dists_from_r[low_mask]))])
        if p_loc == r_loc or dists_from_r[p_loc] < 0.5:
            continue
        p_xyz = coords_list[p_loc]

        # Pick TS as the highest-energy frame from the later half of NEB frames (converged band).
        late_start = n_fr // 2
        ts_loc = late_start + int(np.argmax(e_arr[late_start:]))
        if ts_loc in (r_loc, p_loc):
            continue
        # Require a genuine chemical barrier (>= 0.20 eV ~ 4.6 kcal/mol above both R and P).
        if e_arr[ts_loc] - max(e_arr[r_loc], e_arr[p_loc]) < 0.20:
            continue
        ts_xyz = coords_list[ts_loc]

        # Pick pre_TS (closer to R than P, distinct from R/TS) and post_TS (closer to P than R).
        remaining = [k for k in range(n_fr) if k not in (r_loc, p_loc, ts_loc)]
        if len(remaining) < 2:
            continue
        d_to_r = np.array([float(np.linalg.norm(coords_list[k] - r_xyz)) for k in remaining])
        d_to_p = np.array([float(np.linalg.norm(coords_list[k] - p_xyz)) for k in remaining])
        d_to_ts = np.array([float(np.linalg.norm(coords_list[k] - ts_xyz)) for k in remaining])

        # Select pre_TS near midpoint between R and TS; post_TS near midpoint between TS and P.
        pre_score = np.abs(d_to_r - d_to_ts) + 0.5 * (d_to_r + d_to_ts)
        pre_idx_in_rem = int(np.argmin(pre_score))
        pre_loc = remaining[pre_idx_in_rem]

        post_cands = [j for j in range(len(remaining)) if j != pre_idx_in_rem]
        post_score = np.array(
            [abs(d_to_p[j] - d_to_ts[j]) + 0.5 * (d_to_p[j] + d_to_ts[j]) for j in post_cands]
        )
        post_loc = remaining[post_cands[int(np.argmin(post_score))]]

        chosen = (r_loc, pre_loc, ts_loc, post_loc, p_loc)
        syms = [_Z_TO_SYM[int(z)] for z in z_arr]
        formula = "".join(
            f"{el}{cnt if cnt > 1 else ''}" for el, cnt in sorted(Counter(syms).items())
        )
        fam_id, scaf_id = _bond_change_family(
            z_arr, coords_list[r_loc], coords_list[p_loc], formula
        )
        path_id = f"T1x::{formula}::sid{sid}"

        frames_payload = []
        for role, loc in zip(_FRAME_ROLES, chosen, strict=True):
            row_i = idxs[loc]
            f_arr = np.asarray(force_col[row_i].as_py(), dtype=np.float64)
            frames_payload.append(
                {
                    "frame_id": f"{path_id}::{role}",
                    "role": role,
                    "archive_index": int(fids[row_i]),
                    "coords_angstrom": coords_list[loc].tolist(),
                    "comparator_wb97x_631gd_ev": float(e_arr[loc]),
                    "comparator_wb97x_631gd_forces_ev_ang": f_arr.tolist(),
                }
            )
        extracted.append(
            {
                "path_id": path_id,
                "formula": formula,
                "rxn_name": f"sid{sid}",
                "n_atoms": int(len(z_arr)),
                "n_heavy": int(np.sum(z_arr > 1)),
                "atomic_numbers": z_arr.tolist(),
                "symbols": syms,
                "charge": 0,
                "multiplicity": 1,
                "spin_policy": "rks",
                "reaction_family_id": fam_id,
                "scaffold_id": scaf_id,
                "frames": frames_payload,
            }
        )

    uf = _UnionFind()
    for p in extracted:
        uf.union(f"path:{p['path_id']}", f"fam:{p['reaction_family_id']}")
        uf.union(f"path:{p['path_id']}", f"scaf:{p['scaffold_id']}")
    comp_sizes: dict[str, int] = defaultdict(int)
    for p in extracted:
        comp_sizes[uf.find(f"path:{p['path_id']}")] += 1
    comp_splits = _assign_group_splits(
        comp_sizes, train_frac=0.50, val_frac=0.20, seed_salt=f"{version}:CC300"
    )
    records: list[ReactionRecord] = []
    split_counts: Counter[str] = Counter()
    heavy_counts: Counter[int] = Counter()
    for p in extracted:
        sp = comp_splits[uf.find(f"path:{p['path_id']}")]
        p["split"] = sp
        split_counts[sp] += 1
        heavy_counts[p["n_heavy"]] += 1
        for fr in p["frames"]:
            records.append(
                ReactionRecord(
                    record_id=fr["frame_id"],
                    dataset="GQC-Rxn-CC300",
                    split=sp,
                    reaction_family_id=p["reaction_family_id"],
                    scaffold_id=p["scaffold_id"],
                    reaction_pair_id=p["path_id"],
                    trajectory_id=p["path_id"],
                    spin_policy="rks",
                )
            )
    manifest = SplitManifest(version=version, records=tuple(records))
    violations = validate_no_leakage(manifest)
    if violations:
        raise AssertionError(f"CC300 split leakage detected: {violations[0].detail}")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "gqc-rxn.cc300-geometries.v1",
        "version": version,
        "source": f"Transition1x parquet ({parquet_path.name})",
        "n_paths": len(extracted),
        "n_frames": sum(len(p["frames"]) for p in extracted),
        "splits": dict(split_counts),
        "paths_by_heavy_atoms": dict(sorted(heavy_counts.items())),
        "paths": extracted,
    }
    output_json.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return {
        "n_paths": payload["n_paths"],
        "n_frames": payload["n_frames"],
        "splits": payload["splits"],
        "paths_by_heavy_atoms": payload["paths_by_heavy_atoms"],
        "output_json": str(output_json),
    }


def run_cc300_cbs_shard(
    *,
    geoms_json: Path,
    checkpoint_json: Path,
    low_basis: str = "cc-pvtz",
    high_basis: str = "cc-pvqz",
    low_aux: str = "cc-pvtz-jkfit",
    high_aux: str = "cc-pvqz-jkfit",
    low_cardinal: int = 3,
    high_cardinal: int = 4,
    hf_reference: str = "df",
    budget_mib: int = 16384,
    shard_index: int = 0,
    shard_count: int = 1,
    max_paths: int | None = None,
    reverse: bool = False,
) -> dict[str, Any]:
    """Run GenerativeQC GPU DF-CCSD(T)/CBS E+F on one shard of GQC-Rxn-CC300 paths."""
    from generativeqc import CBSBasis, CCSDTCBSCalculator, load_basis

    data = json.loads(geoms_json.read_text(encoding="utf-8"))
    paths = data["paths"]
    if max_paths is not None:
        paths = paths[:max_paths]
    shard_paths = [p for idx, p in enumerate(paths) if idx % shard_count == shard_index]
    if reverse:
        shard_paths = list(reversed(shard_paths))

    results: dict[str, Any] = {}
    if checkpoint_json.exists():
        results = json.loads(checkpoint_json.read_text(encoding="utf-8")).get("frames", {})

    def _save() -> None:
        checkpoint_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_json.with_suffix(checkpoint_json.suffix + ".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "schema": "gqc-rxn.cc300-labels.v1",
                    "protocol": {
                        "low_basis": low_basis,
                        "high_basis": high_basis,
                        "low_aux": low_aux,
                        "high_aux": high_aux,
                        "low_cardinal": low_cardinal,
                        "high_cardinal": high_cardinal,
                        "hf_reference": hf_reference,
                        "budget_mib": budget_mib,
                    },
                    "shard_index": shard_index,
                    "shard_count": shard_count,
                    "frames": results,
                },
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        tmp.replace(checkpoint_json)

    # Load pre-snapshotted basis JSON files directly (zero PySCF dependency at runtime)
    # or fall back to PySCF basis_snapshot for named strings.
    snap_cache: dict[tuple[str, tuple[int, ...]], Any] = {}

    def _get_snap(name: str, z_tuple: tuple[int, ...]) -> Any:
        if name.endswith(".json"):
            key = (name, ())
            if key not in snap_cache:
                snap_cache[key] = load_basis(Path(name))
            return snap_cache[key]
        key = (name, z_tuple)
        if key not in snap_cache:
            from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

            snap_cache[key] = basis_snapshot(name, list(z_tuple))
        return snap_cache[key]

    budget_bytes = budget_mib << 20
    completed_paths = 0
    for path_rec in shard_paths:
        z_list = [int(z) for z in path_rec["atomic_numbers"]]
        z_tuple = tuple(sorted(set(z_list)))
        low_orb = _get_snap(low_basis, z_tuple)
        high_orb = _get_snap(high_basis, z_tuple)
        low_fit = _get_snap(low_aux, z_tuple)
        high_fit = _get_snap(high_aux, z_tuple)

        calc = CCSDTCBSCalculator(
            (CBSBasis(low_orb, low_cardinal), CBSBasis(high_orb, high_cardinal)),
            auxiliary_bases=(low_fit, high_fit),
            hf_reference=hf_reference,
            device="cuda",
            policy="standard",
            preconvergence="auto",
            calculator_options={"correlation_memory_budget_bytes": budget_bytes},
        )
        path_ok = True
        for fr in path_rec["frames"]:
            fid = fr["frame_id"]
            if fid in results and results[fid].get("converged"):
                continue
            atoms = [
                (z, (x * ANGSTROM_TO_BOHR, y * ANGSTROM_TO_BOHR, zc * ANGSTROM_TO_BOHR))
                for z, (x, y, zc) in zip(z_list, fr["coords_angstrom"], strict=True)
            ]
            t0 = time.perf_counter()
            try:
                res = calc.singlepoint(
                    atoms, charge=0, multiplicity=1, properties=("energy", "forces")
                )
                elapsed = time.perf_counter() - t0
                forces = np.asarray(res.forces, dtype=np.float64)
                ok = bool(np.isfinite(res.energy) and np.isfinite(forces).all())
                results[fid] = {
                    "frame_id": fid,
                    "path_id": path_rec["path_id"],
                    "role": fr["role"],
                    "converged": ok,
                    "energy_hartree": float(res.energy) if ok else None,
                    "hf_energy_hartree": float(res.hf_energy) if ok else None,
                    "mp2_corr_hartree": float(res.mp2_correlation_energy) if ok else None,
                    "delta_ccsdt_hartree": float(res.delta_ccsdt_energy) if ok else None,
                    "forces_eh_bohr": forces.tolist() if ok else None,
                    "wall_seconds": elapsed,
                    "executed_backend": str(res.executed_backend),
                }
            except Exception as exc:
                path_ok = False
                results[fid] = {
                    "frame_id": fid,
                    "path_id": path_rec["path_id"],
                    "role": fr["role"],
                    "converged": False,
                    "energy_hartree": None,
                    "forces_eh_bohr": None,
                    "wall_seconds": time.perf_counter() - t0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        if path_ok:
            completed_paths += 1
        _save()

    return {
        "shard_index": shard_index,
        "completed_paths": completed_paths,
        "n_frames": len(results),
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="GQC-Rxn-CC300 extraction and CBS labeling.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--out", type=Path, required=True)
    p_ext.add_argument("--target-paths", type=int, default=300)
    p_ext.add_argument("--max-heavy", type=int, default=7)
    p_ext.add_argument("--max-atoms", type=int, default=16)
    p_ext.add_argument("--local-h5", type=Path)
    p_ext.add_argument("--parquet", type=Path)

    p_lbl = sub.add_parser("label")
    p_lbl.add_argument("--geoms", type=Path, required=True)
    p_lbl.add_argument("--checkpoint", type=Path, required=True)
    p_lbl.add_argument("--low-basis", default="cc-pvdz")
    p_lbl.add_argument("--high-basis", default="cc-pvtz")
    p_lbl.add_argument("--low-aux", default="cc-pvdz-ri")
    p_lbl.add_argument("--high-aux", default="cc-pvtz-ri")
    p_lbl.add_argument("--low-cardinal", type=int, default=2)
    p_lbl.add_argument("--high-cardinal", type=int, default=3)
    p_lbl.add_argument("--hf-reference", choices=("exact", "df"), default="exact")
    p_lbl.add_argument("--budget-mib", type=int, default=16384)
    p_lbl.add_argument("--shard-index", type=int, default=0)
    p_lbl.add_argument("--shard-count", type=int, default=1)
    p_lbl.add_argument("--max-paths", type=int)
    p_lbl.add_argument("--reverse", action="store_true")

    args = parser.parse_args()
    if args.cmd == "extract":
        if args.parquet is not None:
            summary = extract_from_parquet(
                parquet_path=args.parquet,
                output_json=args.out,
                target_paths=args.target_paths,
                max_heavy_atoms=args.max_heavy,
                max_atoms=args.max_atoms,
            )
        else:
            summary = select_and_extract_cc300(
                output_json=args.out,
                target_paths=args.target_paths,
                max_heavy_atoms=args.max_heavy,
                max_atoms=args.max_atoms,
                local_h5=args.local_h5,
            )
        print(json.dumps(summary, indent=2))
    else:
        summary = run_cc300_cbs_shard(
            geoms_json=args.geoms,
            checkpoint_json=args.checkpoint,
            low_basis=args.low_basis,
            high_basis=args.high_basis,
            low_aux=args.low_aux,
            high_aux=args.high_aux,
            low_cardinal=args.low_cardinal,
            high_cardinal=args.high_cardinal,
            hf_reference=args.hf_reference,
            budget_mib=args.budget_mib,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            max_paths=args.max_paths,
            reverse=args.reverse,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
