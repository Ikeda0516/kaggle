"""Tests for exp/2026-12-11/ionprior.py (H-ION, PLAN.md 12-11 14:40): the ion-mode evidence re-rank."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-11"))
import ionprior as I  # noqa: E402


def test_features_shape_and_bad_smiles():
    f = I.features("CC(=O)O")
    assert f.shape == (len(I.DESC) + I.NBITS,)
    assert f[I.DESC.index("fr_COO")] == 1
    assert I.features("not a smiles") is None
    assert I.features("") is None


def test_evidence_presence_and_absence():
    p = np.array([0.9, 0.1, 0.5])
    assert I.evidence(p, neg_seen=True, absence=False) == pytest.approx(np.log([0.9, 0.1, 0.5]))
    assert np.all(I.evidence(p, neg_seen=False, absence=False) == 0)  # absence is not evidence unless asked
    assert I.evidence(p, neg_seen=False, absence=True) == pytest.approx(np.log([0.1, 0.9, 0.5]))
    q = I.evidence(np.array([0.0, 1.0]), neg_seen=True, absence=False)
    assert q == pytest.approx(np.log([0.02, 0.98]))  # clipped


def test_rerank_by_evidence():
    ev = np.log(np.array([0.05, 0.9, 0.5]))
    # 1/1 + 0.4 * log(0.05) = -0.198 < 1/2 + 0.4 * log(0.9) = 0.458: the second becomes first
    assert I.rerank(3, ev, lam=0.4, k=3, keep1=False) == [1, 2, 0]
    assert I.rerank(3, ev, lam=0.4, k=3, keep1=True) == [0, 1, 2]  # 1/2 + .. vs 1/3 + ..: 0.458 > 0.056
    assert I.rerank(3, ev, lam=0.0, k=3, keep1=False) == [0, 1, 2]
    assert I.rerank(3, ev, lam=0.4, k=2, keep1=False) == [1, 0, 2]  # the third stays outside K
    assert I.rerank(3, np.zeros(3), lam=0.4, k=3, keep1=False) == [0, 1, 2]


def test_grid_and_choose():
    g = I.grid()
    assert len(g) == 4 * 3 * 2 * 2 and len(set(g)) == len(g)
    tune = {r: 0.0 for r in g}
    assert I.choose(tune) == (0.05, 2, True, False)  # (lam, k, keep1, absence): the cautious corner
    tune[(0.4, 5, False, True)] = 0.003
    assert I.choose(tune) == (0.4, 5, False, True)


def test_new_lists_shield_and_presence():
    sets = {"x": dict(mols=["a", "b", "c"], okeys=[["k1", "k2"], ["k1", "k2"], ["k1", "k2"]],
                      p=[[0.05, 0.9], [0.05, 0.9], [0.05, 0.9]], neg=[True, False, True])}
    rule = (0.4, 2, False, False)
    new = I.new_lists(sets, rule, shield={("x", "c"): True})
    assert new[("x", "a")] == ["k2", "k1"]  # negative seen, k1 rarely ionises in negative mode
    assert new[("x", "b")] == ["k1", "k2"]  # no negative spectrum, presence only
    assert new[("x", "c")] == ["k1", "k2"]  # shielded
