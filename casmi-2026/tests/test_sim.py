"""tools/sim_glacier.py (11-16, H-SIM): the peak packing (the model itself runs only inside the box)."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sim_glacier as S


def test_pack_keeps_the_most_intense_peaks_sorted_and_scaled():
    mz = np.arange(1, 101, dtype=float) * 3.0
    it = np.linspace(0.01, 1.0, 100)
    it[10] = 5.0
    m, t = S.pack(mz, it, k=8)
    assert (
        m.shape == t.shape == (8,)
        and m.dtype == np.float32
        and (np.diff(m) > 0).all()
        and t.max() == 1.0
        and m[0] == 33.0
        and set(m[1:]) == set(mz[-7:].astype(np.float32))
    )
    m, t = S.pack([50.0, 0.0, 70.0], [1.0, 2.0, 0.0], k=4)
    assert m.tolist() == [50.0, 0, 0, 0] and t.tolist() == [
        1.0,
        0,
        0,
        0,
    ]  # zero m/z or intensity dropped, zero padded
    m, t = S.pack([], [], k=4)
    assert not m.any() and not t.any()


def test_prep_of_simulated_spectra_matches_the_real_ones_form():
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "exp/2026-11-16")
    )
    import build_work_sim as B

    mz = np.array([[50.0, 100.0, 305.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    it = np.array([[1.0, 0.25, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0]])
    m, w = B.prep(mz, it, np.array([300.0, 200.0]))
    assert m[0].tolist() == [
        50.0,
        100.0,
        0.0,
        0.0,
    ]  # the peak above precursor + 2 is dropped, peaks first
    assert (
        np.allclose(w[0, :2], np.array([1.0, 0.5]) / np.sqrt(1.25))
        and abs(np.linalg.norm(w[0]) - 1) < 1e-6
        and not w[1].any()
    )
