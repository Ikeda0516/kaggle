"""Tests for exp/2026-12-11/neontune.py (H-TUNE, PLAN.md 12-11): replay neon17's ranks 2-25 order from its dumped inputs."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-11"))
import neontune as T  # noqa: E402


def neon_ref(sig_self, jn4_z, z_rrf, z_rrf_self, valid, a, w, r):
    """The neon17 cell's arithmetic, written out again (its _zscore and the order line)."""
    def z(v, ok):
        v = np.asarray(v, float)
        ok = np.isfinite(v) & np.asarray(ok, bool)
        if ok.sum() < 2 or v[ok].std() < 1e-8:
            return np.zeros(len(v))
        o = np.zeros(len(v))
        o[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
        return o
    use_jn = jn4_z is not None and a > 0.0
    lin = (1 - a) * np.asarray(sig_self) + a * np.asarray(jn4_z) if use_jn else np.asarray(sig_self, float)
    zl = z(lin, valid)
    rr = np.asarray(z_rrf if use_jn else z_rrf_self, float)
    sig = z((1 - r) * zl + r * rr, valid) if r > 0 else zl
    k = len(sig_self)
    sc = -np.log1p(np.arange(k, dtype=float)) + w * sig
    return [0] + list(1 + np.argsort(-sc[1:], kind="stable"))


def row(k=6, seed=0, jn=True):
    g = np.random.default_rng(seed)
    v = [True] * k
    v[-1] = False
    return dict(mid="m", top25=[f"s{i}" for i in range(k)], valid=v, sig_self=list(g.normal(size=k)),
                jn4_z=list(g.normal(size=k)) if jn else None, z_rrf=list(g.normal(size=k)), z_rrf_self=list(g.normal(size=k)))


def test_zscore_matches_the_cell():
    v = np.array([1.0, 2.0, np.nan, 4.0])
    ok = np.array([True, True, True, False])
    out = T.zscore(v, ok)
    assert out[2] == 0 and out[3] == 0 and np.isclose(out[0], -1) and np.isclose(out[1], 1)
    assert not T.zscore(np.ones(3), np.ones(3, bool)).any()
    assert not T.zscore(np.array([1.0, 2.0]), np.array([True, False])).any()


@pytest.mark.parametrize("a,w,r", [(0.45, 0.31, 0.25), (0.0, 0.31, 0.25), (1.0, 0.8, 0.0), (0.65, 1.5, 0.75), (0.25, 0.0, 0.5)])
def test_order_matches_the_cells_arithmetic(a, w, r):
    for seed in range(20):
        for jn in (True, False):
            x = row(k=8, seed=seed, jn=jn)
            got = T.order(x, a, w, r)
            ref = neon_ref(x["sig_self"], x["jn4_z"], x["z_rrf"], x["z_rrf_self"], x["valid"], a, w, r)
            assert list(got) == [int(i) for i in ref]


def test_rank_one_is_kept_and_w0_is_identity():
    for seed in range(10):
        x = row(k=10, seed=seed)
        o = T.order(x, 0.45, 2.0, 0.25)
        assert o[0] == 0 and sorted(o) == list(range(10))
        assert list(T.order(x, 0.45, 0.0, 0.25)) == list(range(10))


def test_rr_first_occurrence_and_missing():
    assert T.rr(["a", "b", "c"], [0, 2, 1], "b") == pytest.approx(1 / 3)
    assert T.rr(["a", "b", "b"], [0, 2, 1], "b") == pytest.approx(1 / 2)
    assert T.rr(["a", None, "c"], [0, 1, 2], "z") == 0.0
    assert T.rr(["a"], [0, 1, 2], "c") == 0.0  # a key list shorter than the order


def test_choose_prefers_best_then_default_then_nearest():
    d = T.DEFAULT
    assert T.choose({d: 0.5, (0.65, 0.31, 0.25): 0.6}) == (0.65, 0.31, 0.25)
    assert T.choose({d: 0.6, (0.65, 0.31, 0.25): 0.6}) == d
    near, far = (0.65, 0.31, 0.25), (1.0, 1.5, 0.75)
    assert T.choose({d: 0.5, far: 0.6, near: 0.6}) == near


def test_grid_contains_default_and_is_216():
    assert T.DEFAULT in T.GRID and len(T.GRID) == 216 and len(set(T.GRID)) == 216


def test_verdict():
    assert T.verdict(dict(diff=0.002, se=0.001), dict(diff=-0.0005, se=0.001)) == (True, True, True)
    assert T.verdict(dict(diff=0.0009, se=0.001), dict(diff=0.0, se=0.001))[2] is False
    assert T.verdict(dict(diff=0.002, se=0.001), dict(diff=-0.002, se=0.001))[2] is False
