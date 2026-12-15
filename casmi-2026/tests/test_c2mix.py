"""tools/c2mix.py (11-18 H-C2MIX): our PubChem-scale candidates inserted into the chain's 25 guesses."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import c2mix as X


def test_insert_skips_duplicates_and_keeps_25():
    chain = [f"c{i}" for i in range(25)]
    key = lambda s: s.upper()
    out = X.insert(chain, ["C3", "o1", "o2"], m=2, r=2, key=key)
    assert (
        out[:4] == ["c0", "o1", "o2", "c1"]
        and len(out) == 25
        and out[-1] == "c22"
    )  # "C3" is chain's c3 (same key): skipped
    assert X.insert(chain[:3], ["o1"], m=1, r=5, key=key) == [
        "c0",
        "c1",
        "c2",
        "o1",
    ]  # a short list: appended
    assert X.insert(chain, [], m=3, r=2, key=key) == chain


def test_our_lists_order_by_the_combined_score():
    npz = dict(
        mol=np.array(["C_K1", "C_K2"]),
        off=np.array([0, 3, 4]),
        score=np.array([3.0, 2.0, 1.0, 5.0]),
        smiles=np.array(["a", "b", "c", "d"]),
    )
    s2 = np.array([0.0, 0.0, 9.0, 1.0])
    L = X.our_lists(npz, s2, lam=0.0)
    assert L == {"K1": ["a", "b", "c"], "K2": ["d"]}
    L = X.our_lists(npz, s2, lam=10.0)
    assert L["K1"][0] == "c"


def test_rr():
    key = lambda s: s
    assert (
        X.rr(["a", "b", "c"], "b", key) == 0.5
        and X.rr(["a"], "z", key) == 0.0
        and X.rr([f"x{i}" for i in range(30)] + ["z"], "z", key) == 0.0
    )
