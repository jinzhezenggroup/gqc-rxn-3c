"""Tests for GQC-Rxn-CC300 5-frame extraction and zero-leakage path splitting."""

from __future__ import annotations

import numpy as np

from gqc_rxn.cc300 import extract_five_key_frames


def test_extract_five_key_frames_from_neb_band() -> None:
    rng = np.random.default_rng(42)
    # 10 initial frames + 8 final interior frames = 18 total rows, 3 atoms.
    positions = rng.normal(size=(18, 3, 3))
    r_pos = positions[0].copy()
    p_pos = positions[9].copy()
    # Place TS at final interior index 3 (archive index 10 + 3 = 13 -> band index 4).
    ts_pos = positions[13].copy()

    frames, arch_idx = extract_five_key_frames(
        np.array([6, 7, 1], dtype=np.int32), positions, r_pos, ts_pos, p_pos
    )
    assert frames.shape == (5, 3, 3)
    assert arch_idx == (0, 12, 13, 14, 9)
    np.testing.assert_allclose(frames[0], r_pos)
    np.testing.assert_allclose(frames[2], ts_pos)
    np.testing.assert_allclose(frames[4], p_pos)
