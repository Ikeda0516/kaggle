"""tools/specs.py: preprocessing and the approximate cosine (11-16)."""

import sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import specs as S


def test_top_peaks_filters_sorts_and_normalises():
    mz, it = S.top_peaks(
        [300.0, 100.0, 200.0, 50.0, 400.0],
        [1.0, 0.25, 0.0005, 0.04, 0.9],
        precursor=301.0,
        k=2,
    )
    assert list(mz) == [
        100.0,
        300.0,
    ]  # 400 > precursor + 2 dropped, 200 below 0.1%, top 2 by intensity
    assert np.allclose(np.linalg.norm(it), 1) and it[1] > it[0]
    assert S.top_peaks([], [], 100.0)[0].shape == (0,)


def test_cosine_many_identity_disjoint_and_tolerance():
    q_mz, q_it = S.top_peaks([100.0, 150.0, 200.0], [1.0, 0.5, 0.25], 300.0)
    L_mz = np.zeros((3, 4), np.float32)
    L_it = np.zeros((3, 4), np.float32)
    L_mz[0, :3], L_it[0, :3] = q_mz, q_it  # the same spectrum
    m2, i2 = S.top_peaks([101.0, 151.0], [1.0, 1.0], 300.0)
    L_mz[1, :2], L_it[1, :2] = m2, i2  # shifted by 1 Da: no match
    L_mz[2, :3], L_it[2, :3] = q_mz + 0.005, q_it  # within 0.01 Da
    s = S.cosine_many(q_mz, q_it, L_mz, L_it, tol=0.01)
    assert (
        s[0] == pytest.approx(1, abs=1e-5)
        and s[1] == 0
        and s[2] == pytest.approx(1, abs=1e-5)
    )
    assert S.cosine_many(q_mz, q_it, L_mz[:0], L_it[:0]).shape == (0,)
