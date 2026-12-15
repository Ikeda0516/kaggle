"""11-26 H-DREAMSNET (PLAN.md): tools/dreamsnet.py pools DreaMS embeddings per (structure, polarity) and per (query molecule,
polarity), finds the K nearest library structures of the same polarity, and moves the chain's 25 by -log(rank) + lam * f(c)."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dreamsnet as D


def test_pool_normalizes_rows_then_means_per_key():
    E = np.array([[3, 0], [0, 4], [1, 1]], np.float32)
    keys = pd.DataFrame(
        dict(k=["a", "a", "b"], pol=["positive", "positive", "negative"])
    )
    P, idx = D.pool(E, keys, ["k", "pol"])
    a = P[idx.index(("a", "positive"))]
    b = P[idx.index(("b", "negative"))]
    assert np.allclose(
        a, np.array([1, 1]) / np.sqrt(2), atol=1e-6
    )  # mean of unit rows, renormalized
    assert np.allclose(b, np.array([1, 1]) / np.sqrt(2), atol=1e-6)


def test_neighbours_only_same_polarity_and_sorted():
    L = np.array([[1, 0], [0.8, 0.6], [1, 0]], np.float32)
    lpol = np.array(["positive", "positive", "negative"])
    q = np.array([1, 0], np.float32)
    ix, s = D.neighbours(q, "positive", L, lpol, k=5)
    assert list(ix) == [0, 1] and np.isclose(s[0], 1) and np.isclose(s[1], 0.8)


def test_features_max_and_soft():
    T = np.array([[1.0, 0.0], [0.2, 0.9]])  # candidate x neighbour Tanimoto
    s = np.array([0.9, 0.5])
    fmax, fsoft = D.features(T, s, temp=0.05)
    assert np.allclose(fmax, [0.9, 0.45])
    w = np.exp((s - s.max()) / 0.05)
    w /= w.sum()
    assert np.allclose(fsoft, T @ w)


def test_rerank_lam0_keeps_chain_and_lam_moves():
    L = ["A", "B", "C"]
    f = {"A": 0.0, "B": 0.0, "C": 5.0}
    assert D.rerank(L, f.get, 0.0) == L
    out = D.rerank(L, f.get, 1.0)  # C: -log3 + 5 beats A: -log1
    assert out[0] == "C" and out[1:] == ["A", "B"]
    assert D.rerank(L, {"A": 0.0}.get, 1.0) == L  # missing feature = 0
