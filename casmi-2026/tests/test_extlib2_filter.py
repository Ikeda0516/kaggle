import sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "exp/2026-11-24"), str(R / "exp/2026-11-19")]
import extlib2_filter as X


def test_filter_keeps_aligned_slices():
    meta = pd.DataFrame({"inchikey14": ["AAA", "BBB", "CCC"]})
    off = np.array([0, 2, 5, 6])
    mz = np.arange(6, dtype=np.float32)
    it = mz * 10
    m, o, z, i, n = X.filt(meta, off, mz, it, {"BBB"})
    assert (
        n == 1
        and list(m.inchikey14) == ["AAA", "CCC"]
        and list(o) == [0, 2, 3]
    )
    assert list(z) == [0, 1, 5] and list(i) == [0, 10, 50]
