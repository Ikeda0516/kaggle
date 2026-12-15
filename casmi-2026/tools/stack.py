#!/usr/bin/env python3
"""11-24 H-STACK (PLAN.md): learn to re-order the chain's candidates from its own per-candidate evidence (the frozen evidence of the
0.505 notebook: ranks of its engines, library max, ICEBERG / GLACIER cosines, neural scores, variant ranks, + our FLARE scores).
A listwise model (softmax over a molecule's candidates, cross-entropy on the answer; a small MLP with weight decay) cross-fitted over
groups (the answer's InChIKey-14: the C3 molecules shared by cv2a and cv2b and any duplicate never sit on both sides).
  rr(df, score_col)             -> {mol: reciprocal rank@25 of the answer when ordered by score (desc)}
  crossfit(df, feats, folds)    -> out-of-fold scores (z-scored features, NaN -> 0 + missing flags left to the caller)
  order(df, score_col, mode)    -> {mol: row positions in the new order}; mode free | keep1 (rank 1 stays) | formula (only the chain's
                                   top-1 formula group is re-ordered, inside the slots it already holds)
Tests: tests/test_stack.py."""

import numpy as np, pandas as pd


def rr(df, s):
    out = {}
    for m, g in df.groupby("mol", sort=False):
        y = g["y"].to_numpy()[np.argsort(-g[s].to_numpy(), kind="stable")][:25]
        h = np.flatnonzero(y)
        out[m] = 1.0 / (h[0] + 1) if len(h) else 0.0
    return out


def order(df, s, mode="free"):
    out = {}
    for m, g in df.groupby("mol", sort=False):
        base = list(np.argsort(g["rank"].to_numpy(), kind="stable"))
        sc = g[s].to_numpy()
        if mode == "free":
            o = list(np.argsort(-sc, kind="stable"))
        elif mode == "keep1":
            o = [base[0]] + [
                i for i in np.argsort(-sc, kind="stable") if i != base[0]
            ]
        elif mode == "formula":
            grp = [i for i in base if bool(g["top1_formula"].to_numpy()[i])]
            slots = [p for p, i in enumerate(base) if i in set(grp)]
            new = sorted(grp, key=lambda i: -sc[i])
            o = list(base)
            for p, i in zip(slots, new):
                o[p] = i
        else:
            raise ValueError(mode)
        out[m] = [int(i) for i in o]
    return out


def _fit(X, y, gid, epochs, seed, hidden=32, wd=1e-3, lr=3e-3):
    import torch

    torch.manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    g = torch.as_tensor(gid, dtype=torch.long)
    G = int(g.max()) + 1
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hidden),
        torch.nn.GELU(),
        torch.nn.Linear(hidden, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    has = torch.zeros(G).index_add_(0, g, y) > 0
    for _ in range(epochs):
        s = net(X).squeeze(-1)
        mx = torch.full((G,), -1e9).scatter_reduce(0, g, s, "amax")
        e = torch.exp(s - mx[g])
        den = torch.zeros(G).index_add_(0, g, e)
        pos = torch.zeros(G).index_add_(
            0, g, s * y
        )  # the answer's score (one per molecule)
        loss = -(pos - mx - torch.log(den))[has].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def crossfit(df, feats, folds=5, epochs=300, seed=0, _spy=None):
    X = df[feats].to_numpy(np.float64)
    X = np.nan_to_num(X, nan=0.0)
    groups = df["group"].astype(str).to_numpy()
    ug = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    fold_of = {u: i % folds for i, u in enumerate(ug)}
    f = np.array([fold_of[u] for u in groups])
    out = np.full(len(df), np.nan)
    mol = df["mol"].astype(str).to_numpy()
    for k in range(folds):
        tr, te = f != k, f == k
        if _spy:
            _spy((sorted(set(groups[tr])), sorted(set(groups[te]))))
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        _, gid = np.unique(mol[tr], return_inverse=True)
        net = _fit(
            (X[tr] - mu) / sd, df["y"].to_numpy()[tr], gid, epochs, seed
        )
        import torch

        with torch.no_grad():
            out[te] = (
                net(torch.as_tensor((X[te] - mu) / sd, dtype=torch.float32))
                .squeeze(-1)
                .numpy()
            )
    return out


def fit_apply(train, test, feats, epochs=300, seed=0):
    """11-25: fit on all of train (scaling from train only), score test (an external set, e.g. np2b2f)"""
    import torch

    X = np.nan_to_num(train[feats].to_numpy(np.float64), nan=0.0)
    Z = np.nan_to_num(test[feats].to_numpy(np.float64), nan=0.0)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    _, gid = np.unique(
        train["mol"].astype(str).to_numpy(), return_inverse=True
    )
    net = _fit((X - mu) / sd, train["y"].to_numpy(), gid, epochs, seed)
    with torch.no_grad():
        return (
            net(torch.as_tensor((Z - mu) / sd, dtype=torch.float32))
            .squeeze(-1)
            .numpy()
        )
