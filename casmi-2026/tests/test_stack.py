"""11-24 H-STACK: tools/stack.py, a listwise ranker over the chain's own per-candidate evidence, with grouped cross-fitting."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stack as S


def fake(n=300, k=10, seed=0):
    r = np.random.default_rng(seed)
    rows = []
    for m in range(n):
        ans = r.integers(k)
        f1 = r.normal(size=k)
        f1[ans] += 2.0  # f1 is informative
        rank = (
            np.argsort(np.argsort(-(f1 + r.normal(scale=3, size=k)))) + 1
        )  # the chain's order is noisy
        for c in range(k):
            rows.append(
                dict(
                    mol=f"m{m}",
                    group=f"g{m // 2}",
                    cand=f"c{c}",
                    rank=int(rank[c]),
                    f1=f1[c],
                    f2=r.normal(),
                    y=int(c == ans),
                    top1_formula=bool(c % 2 == 0),
                )
            )
    return pd.DataFrame(rows)


def test_rr_of_order():
    d = pd.DataFrame(
        dict(mol=["a"] * 3 + ["b"] * 2, y=[0, 0, 1, 0, 0], s=[3, 2, 1, 1, 0])
    )
    r = S.rr(d, "s")
    assert r["a"] == 1 / 3 and r["b"] == 0.0


def test_crossfit_learns_and_beats_the_noisy_order():
    d = fake()
    p = S.crossfit(d, ["rank", "f1", "f2"], folds=5, epochs=200, seed=0)
    assert len(p) == len(d) and np.isfinite(p).all()
    d["s_chain"] = -d["rank"]
    d["s_stack"] = p
    assert (
        pd.Series(S.rr(d, "s_stack")).mean()
        > pd.Series(S.rr(d, "s_chain")).mean() + 0.05
    )


def test_crossfit_never_trains_on_the_scored_group():
    d = fake(n=40)
    seen = []
    S.crossfit(d, ["rank", "f1"], folds=4, epochs=5, seed=0, _spy=seen.append)
    for tr_groups, te_groups in seen:
        assert not (set(tr_groups) & set(te_groups))
    assert set().union(*[set(t) for _, t in seen]) == set(d.group)


def test_constrained_orders():
    d = pd.DataFrame(
        dict(
            mol=["a"] * 4,
            rank=[1, 2, 3, 4],
            s=[0.0, 5.0, 1.0, 9.0],
            top1_formula=[True, True, False, False],
            y=[0, 1, 0, 0],
        )
    )
    assert S.order(d, "s", "free")["a"] == [3, 1, 2, 0]
    assert S.order(d, "s", "keep1")["a"] == [0, 3, 1, 2]
    assert (
        S.order(d, "s", "formula")["a"] == [1, 0, 2, 3]
    )  # only the top-1 formula group (ranks 1, 2) is re-ordered, in its own slots


def test_fit_apply_scores_an_unseen_set_with_train_only_scaling():
    tr, te = fake(seed=1), fake(n=100, seed=2)
    p = S.fit_apply(tr, te, ["rank", "f1", "f2"], epochs=200, seed=0)
    assert len(p) == len(te) and np.isfinite(p).all()
    te["s_chain"] = -te["rank"]
    te["s_stack"] = p
    assert (
        pd.Series(S.rr(te, "s_stack")).mean()
        > pd.Series(S.rr(te, "s_chain")).mean() + 0.05
    )
    te2 = te.copy()
    te2.loc[te2.index[:10], "f2"] += (
        100  # changing test rows must not change the scaling of others
    )
    p2 = S.fit_apply(tr, te2, ["rank", "f1", "f2"], epochs=200, seed=0)
    assert np.allclose(p[10:], p2[10:], atol=1e-5)
