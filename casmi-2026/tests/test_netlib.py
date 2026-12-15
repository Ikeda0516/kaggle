import importlib.util
from pathlib import Path

import numpy as np
import pytest

s = importlib.util.spec_from_file_location("netlib_1212", Path(__file__).resolve().parents[1] / "exp/2026-12-12/netlib.py")
N = importlib.util.module_from_spec(s)
s.loader.exec_module(N)
C = N.C


def spectra(n, rng):
    out = []
    for _ in range(n):
        k = int(rng.integers(0, 90))
        p = float(rng.uniform(150, 600))
        out.append((np.sort(rng.uniform(50, p + 5, k)), rng.uniform(0, 1, k), p))
    return out


def packed(sp):
    off = np.concatenate([[0], np.cumsum([len(x[0]) for x in sp])])
    return N.pack(off, np.concatenate([x[0] for x in sp]).astype(np.float32), np.concatenate([x[1] for x in sp]).astype(np.float32), np.array([x[2] for x in sp]))


def test_pack_equals_the_cells_prep():
    sp = spectra(40, np.random.default_rng(0))
    M, W = packed(sp)
    for i, (mz, it, p) in enumerate(sp):
        a, w, _ = C.prep(mz, it, p)
        k = W[i] > 0
        assert k.sum() == len(a)
        assert np.allclose(np.sort(M[i][k]), np.sort(a), atol=1e-3) and np.allclose(np.sort(W[i][k]), np.sort(w), atol=1e-4)


def test_bound_is_never_below_the_exact_value():
    rng = np.random.default_rng(1)
    base = spectra(1, rng)[0]
    base = (np.sort(rng.uniform(60, 290, 30)), rng.uniform(0.1, 1, 30), 300.0)
    sp = [base, (np.concatenate([base[0][:15], base[0][15:] + 14.0157]), base[1], 314.0157), *spectra(20, rng)]
    M, W = packed(sp)
    lib = dict(M=M, W=W, pmz=np.array([x[2] for x in sp], np.float32), pos=np.ones(len(sp), bool), sid=np.arange(len(sp)))
    S = N.Search(lib, "cpu")
    q = C.prep(*base)
    b, n = S.bound(q)
    for i, x in enumerate(sp):
        c, k = C.modcos(q, C.prep(*x), with_n=True)
        assert float(b[i]) >= c - 1e-3 and int(n[i]) >= min(k, 1)
    hit = S.query(q, True)
    assert hit[0] == pytest.approx(1.0, abs=1e-3) and hit[1] == pytest.approx(1.0, abs=1e-3)
    assert S.query(q, False) == {}


def test_mass_table_and_library_gate():
    assert N.is_bio(162.0530) and N.is_bio(-14.0150) and N.is_bio(0.002) and not N.is_bio(13.5) and not N.is_bio(float("nan"))
    rows = [("A", 0.95, 0.001), ("B", 0.9, 14.0157), ("C", 0.8, 13.0), ("D", 0.65, 15.995), ("E", 0.5, 2.0157)]
    assert N.lib_refs(rows, 0.6, False) == [("B", 0.9), ("C", 0.8), ("D", 0.65)]
    assert N.lib_refs(rows, 0.6, True) == [("B", 0.9), ("D", 0.65)] and N.lib_refs(rows, 0.7, True, top=1) == [("B", 0.9)]


def test_test_refs_current_edges_and_the_gated_ones():
    pairs = {"m": [("x", 0.9), ("y", 0.7), ("z", 0.7)]}
    mass = {"m": 300.0, "x": 333.3, "y": 314.0157, "z": 313.0}
    assert N.test_refs("m", pairs, mass, None) == [("x", 0.9)]
    assert N.test_refs("m", pairs, mass, 0.65) == [("x", 0.9), ("y", 0.7)]


def test_new_order_equals_the_cell_and_keeps():
    cn = [0.1, 0.6, 0.2, 0.0, 0.3]
    assert N.new_order(8, cn, [0] * 5, 0.0, 5, None) == C.rerank(8, cn + [0.0] * 3, 2.0, 5)
    o = N.new_order(8, cn, [0, 0, 0, 1, 0], 2.0, 5, 0)
    assert o[0] == 0 and o[1] == 3 and sorted(o) == list(range(8)) and o[5:] == [5, 6, 7]
    assert N.new_order(1, [0], [0], 1.0, 5, None) == [0]


def test_best_takes_the_first_of_a_tie():
    assert N.best({"cautious": 0.1, "bold": 0.1}) == "cautious"
    assert len(N.grid_a()) == 3 and len(N.grid_b()) == 36 and N.grid_b()[0][1][3] is True
