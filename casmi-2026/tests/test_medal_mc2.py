"""exp/2026-12-12/medal_mc2.py: the molecule weights are the v4 weights (N3, K3 and C3 share one 0.35), as in allnb_hold.weights."""

import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "exp" / "2026-12-12"), str(R / "exp" / "2026-12-03")]
import medal_mc2 as M  # noqa: E402


def test_weights_pool_the_groups_of_one_class():
    grp = ["N2"] * 4 + ["K2"] * 2 + ["N3"] + ["K3"] * 6
    sh = {"N2": 0.3375, "K2": 0.1125, "N3": 0.35, "K3": 0.35}
    w = M.mol_weights([dict(grp=g, share=sh[g]) for g in grp])
    t = 0.3375 + 0.1125 + 0.35
    assert np.allclose(w[:4], 0.3375 / t / 4) and np.allclose(w[4:6], 0.1125 / t / 2)
    assert np.allclose(w[6:], 0.35 / t / 7)  # one class-3 pool: an N3 molecule counts like a K3 molecule
    assert abs(w.sum() - 1) < 1e-12
