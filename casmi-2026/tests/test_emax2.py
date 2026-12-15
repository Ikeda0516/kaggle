import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp" / "2026-12-14"))
import emax2 as E  # noqa: E402


def mol(b, auth, nost, full):
    return {"set": "x", "mol": "m", "rr": {"s531neon": b, E.AUTH: auth, E.TUNED: auth, "nostratneon": nost, E.NOST: full, "n524neon": b, E.N524: b, E.NPC: b}}


def test_no_flips_gives_the_lists_own_points_and_full_flips_mirror_them():
    box, ev = [mol(0.5, 0.6, 0.7, 0.8)] * 3, [mol(0.5, 0.6, 0.7, 0.8)] * 2
    w = np.full(3, 1 / 3)
    got, blk = E.run(box, ev, w, 0, 0, 0, 0, draws=5)
    assert np.allclose(blk, 0.5) and np.allclose(got[E.AUTH], 0.6) and np.allclose(got[E.NOST], 0.8) and np.allclose(got[E.N524], 0.5)
    got, _ = E.run(box, ev, w, 1, 0, 0, 1, draws=5)
    assert np.allclose(got[E.AUTH], 0.4) and np.allclose(got[E.NOST], 0.2)
