"""12-09 H-IONPROF: exp/2026-12-09/ionprof.py (P(observed polarities and adducts | structure) as isomer evidence)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-09")]

import ionprof as I  # noqa: E402


def test_adduct_set_drops_dimers_and_unknown_types():
    s = I.adduct_set(["[M+H]+", "[2M+Na]+", "[M-H]-", "[2M-H]-", "[M+H]+", "[M+Br]-"])
    assert s == frozenset({"[M+H]+", "[M-H]-"})
    assert I.adduct_set(["[2M+Na]+"]) == frozenset()


def test_classes():
    assert I.classes(frozenset({"[M+H]+"})) == (0, 0, -1)
    assert I.classes(frozenset({"[M+H]+", "[M+Na]+"})) == (0, 1, -1)
    assert I.classes(frozenset({"[M+NH4]+"})) == (0, 2, -1)
    assert I.classes(frozenset({"[M-H]-"})) == (1, -1, 0)
    assert I.classes(frozenset({"[M+CH2O2-H]-", "[M-H]-"})) == (1, -1, 1)
    assert I.classes(frozenset({"[M+H]+", "[M+CH2O2-H]-"})) == (2, 0, 2)
    assert I.classes(frozenset({"[M-H2O+H]+", "[M-H2O-H]-"})) == (2, 2, 2)
    assert I.classes(frozenset()) is None


def test_loglik_uses_only_applicable_factors():
    probs = {"mode": np.array([[0.5, 0.2, 0.3], [0.1, 0.1, 0.8]]),
             "pos": np.array([[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]]),
             "neg": np.array([[0.7, 0.2, 0.1], [0.0, 0.5, 0.5]])}
    ll = I.loglik(probs, (0, 1, -1))  # positive only, [M+H]+ and others
    assert ll == pytest.approx(np.log([0.5 * 0.3, 0.1 * 0.2]))
    ll = I.loglik(probs, (2, 0, 0))  # both modes; the zero is clipped
    assert ll[0] == pytest.approx(np.log(0.3 * 0.6 * 0.7))
    assert ll[1] == pytest.approx(np.log(0.8) + np.log(0.2) + np.log(I.EPS))


def test_rerank_and_rr():
    keys = ["a", "b", "c", "d"]
    assert I.rerank(keys, [0.0, 0.0, 0.0, 0.0], 1.0) == [0, 1, 2, 3]  # equal evidence keeps the order
    assert I.rerank(keys, [-5.0, 0.0, np.nan, 0.0], 0.0) == [0, 1, 2, 3]  # w 0 keeps the order
    new = I.rerank(keys, [-5.0, 0.0, np.nan, 0.0], 1.0)
    assert new[0] == 1 and new.index(0) > new.index(2)  # the candidate with bad evidence falls below one without a value
    assert I.rr(["x", "y"], "y") == 0.5 and I.rr(["x"], "z") == 0.0


def test_splits_are_deterministic():
    assert I.val_key("ABCDEFGHIJKLMN") == I.val_key("ABCDEFGHIJKLMN")
    share = np.mean([I.val_key(f"K{i:06d}") for i in range(5000)])
    assert 0.07 < share < 0.13
    assert np.mean([I.tune_half(f"K{i:06d}") for i in range(5000)]) == pytest.approx(0.5, abs=0.03)


def test_feats_one_counts_groups():
    pytest.importorskip("rdkit")
    a = I.feats_one("OC(=O)c1ccccc1O")  # salicylic acid: COOH + phenol
    b = I.feats_one("CN(C)CCc1ccccc1")  # basic aliphatic amine
    assert a is not None and b is not None and len(a) == len(b) == 2048 + len(I.SMARTS) + 9
    names = list(I.SMARTS)
    ga, gb = a[2048:2048 + len(names)], b[2048:2048 + len(names)]
    assert ga[names.index("cooh")] == 1 and ga[names.index("phenol")] == 1 and ga[names.index("amine_aliph")] == 0
    assert gb[names.index("amine_aliph")] == 1 and gb[names.index("cooh")] == 0
    assert I.feats_one("not a smiles") is None
