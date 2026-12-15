"""Ensembles of the public and own lists and the models, on the GPU.

A list enters as -log(rank), a model as its standardised score. The
weights are searched for the Trust CV v4 MRR@25 of the tune half of the
clean sets only (bagged: the mean over resampled molecules minus a
share of their spread). No Public score enters anywhere. The hold half
and the sets that came later are only reported; the search itself holds
no other molecule than those of the tune half.
"""

import numpy as np
import torch

from casmi.lab import cvset
from casmi.lab.names import LISTS, NUM, PARTS

LATE = -9.0
GUARD = ("A1", "A2", "B1", "N2", "K2")
CORE = ("A1", "A2", "B1", "N2", "N3")


def terms(sets, models, use_num):
    """Return (names, tensor [terms, mols, cands])."""
    names, out = [], []
    for n in LISTS:
        names.append(n)
        own = n.startswith("own_")
        x = sets.listed(n) if own else sets.chain(n)
        out.append(torch.where(torch.isfinite(x), x, LATE))
    if use_num:
        for n, x in zip(NUM, sets.num, strict=True):
            names.append(n)
            out.append(sets.zscore(x))
    for n, flat in models.items():
        names.append(n)
        out.append(sets.zscore(cvset.to_grid(sets, flat)))
    return names, torch.stack(out).float()


def bags(w, groups, n, seed):
    """Return [n, molecules] weights of molecule resamples."""
    rng = np.random.default_rng(seed)
    out = [w]
    for _ in range(n - 1):
        x = np.zeros_like(w)
        for _, g in PARTS:
            idx = np.flatnonzero((w > 0) & np.isin(groups, g))
            if len(idx):
                c = np.bincount(rng.choice(idx, len(idx)), minlength=len(w))
                x += c * w
        out.append(x / max(x.sum(), 1e-12))
    return np.array(out, np.float32)


def group_means(groups):
    """Return [groups, molecules] weights: the mean of each guarded one.

    An option of the search: no group is paid for another. The numbers
    the jobs are ordered by do not know it (they are the Trust CV).
    """
    out = []
    for g in GUARD:
        m = groups == g
        out.append(m / max(m.sum(), 1))
    return np.array(out, np.float32)


def search(sets, names, t, opt, seed, log=print, beat=None):
    """Return the best weight vector found on the tune half."""
    gen = torch.Generator(sets.device).manual_seed(seed)
    use = sets.tune & sets.clean
    rows = torch.as_tensor(np.flatnonzero(use), device=sets.device)
    t, valid, hit = t[:, rows], sets.valid[rows], sets.hit[rows]
    w0 = sets.weights(use).cpu().numpy()[use]
    bag = bags(w0, sets.m_set[use], opt["bags"], seed)
    bag = torch.as_tensor(bag, device=sets.device)
    best = torch.zeros(len(names), device=sets.device)
    best[names.index(opt["start"])] = 1.0

    def many(w, chunk=32):
        out = []
        for i in range(0, len(w), chunk):
            s = torch.einsum("vt,tmc->vmc", w[i : i + chunk], t)
            out.append(cvset.rr(s, valid, hit))
        return torch.cat(out)

    ref = many(best[None])[0]

    guard = torch.as_tensor(group_means(sets.m_set[use]), device=sets.device)

    def value(w):
        d = many(w) - ref
        v = d @ bag.T
        cost = opt["spread"] * v.std(1, correction=0)
        cost = cost + opt["guard"] * (d @ guard.T).clamp(max=0).abs().sum(1)
        return v[:, 0] - cost - opt["l1"] * w.abs().sum(1)

    top, step, stuck = value(best[None])[0], opt["step"], 0
    for it in range(opt["iters"]):
        shape = (opt["pop"], len(names))
        e = torch.randn(shape, generator=gen, device=sets.device)
        on = torch.rand(shape, generator=gen, device=sets.device)
        w = best + step * e * (on < opt["dense"])
        w = w.clamp(min=0) if opt["positive"] else w
        v = value(w)
        k = int(v.argmax())
        if v[k] > top + 1e-7:
            top, best, stuck = v[k], w[k].clone(), 0
        else:
            stuck += 1
            step = max(step * 0.97, 0.01)
            if stuck > 200:
                step, stuck = opt["step"], 0
        if it % 500 == 0:
            log(f"ens iter {it} value {float(top):+.5f} step {step:.3f}")
        if beat and it % 20 == 0:
            beat()
    return best


def options(seed):
    """Return the options of an ensemble job."""
    rng = np.random.default_rng([31, seed])

    def pick(*v):
        return v[rng.integers(len(v))]

    return dict(
        start=pick("own_p5", "own_p5", "own_k1p5", "ma5_base", "ma509_kmax1"),
        n_models=int(pick(0, 1, 2, 4, 8, 16)),
        use_num=bool(pick(0, 0, 1)),
        bags=int(pick(1, 16, 32, 64)),
        spread=float(pick(0.0, 0.5, 1.0, 2.0)),
        l1=float(pick(0.0, 0.0001, 0.0005)),
        guard=float(pick(0.0, 0.0, 0.0, 1.0)),
        step=float(pick(0.1, 0.3, 0.6)),
        dense=float(pick(0.15, 0.3, 0.6)),
        positive=bool(pick(1, 1, 0)),
        pop=128,
        iters=int(pick(500, 1500, 4000)),
    )


def references(sets):
    """Return the RR of the lists that every result is compared with."""
    return {
        "p5": sets.rr(sets.p5()),
        "base": sets.rr(sets.listed("ma5_base")),
        "kmax1": sets.rr(sets.listed("ma509_kmax1")),
        "k1p5": sets.rr(sets.listed("own_k1p5")),
    }


def report(sets, rr, refs):
    """Return the numbers of an order against several references."""
    out = {}
    for name, ref in refs.items():
        r = cvset.summary(sets, rr, ref)
        d = (rr - ref).cpu().numpy()
        m = sets.later
        r["later_n"] = int(m.sum())
        if m.any():
            r["later"] = float(d[m].mean())
            r["later_se"] = float(d[m].std() / np.sqrt(m.sum()))
        out[name] = r
    return out


def moved(sets, s):
    """Return how often the first candidate changes (core groups).

    Core = the groups whose answers the chain can find (A1, A2, B1, N2,
    N3): elsewhere late candidates lead the list and any rule moves it.
    """
    out = {}
    core = sets.old & np.isin(sets.m_set, CORE)
    use = torch.as_tensor(core, device=s.device)
    a = s.masked_fill(~sets.valid, float("-inf")).argmax(-1)
    for name in ("ma5_base", "ma509_kmax1"):
        b = sets.listed(name).masked_fill(~sets.valid, float("-inf"))
        out[name] = round(float((a != b.argmax(-1))[use].float().mean()), 4)
    return out


def job(sets, models, seed, log=print, beat=None):
    """Run one ensemble search; return its record."""
    opt = options(seed)
    rng = np.random.default_rng([32, seed])
    names = list(models)
    n = min(opt["n_models"], len(names))
    if n:
        p = 1.0 / np.arange(2, len(names) + 2)
        pick = rng.choice(len(names), n, replace=False, p=p / p.sum())
        models = {names[i]: models[names[i]] for i in sorted(pick)}
    else:
        models = {}
    names, t = terms(sets, models, opt["use_num"])
    w = search(sets, names, t, opt, seed, log, beat)
    s = torch.einsum("t,tmc->mc", w, t)
    rr = sets.rr(s)
    if not torch.isfinite(s[sets.valid]).all():
        raise FloatingPointError("the ensemble's scores are not finite")
    out = report(sets, rr, references(sets))
    weights = zip(names, w.tolist(), strict=True)
    return dict(
        kind="ens",
        seed=seed,
        options=opt,
        tune=(out["p5"]["clean_tune"] + out["base"]["clean_tune"]) / 2,
        weights={k: round(v, 4) for k, v in weights if v != 0},
        first_changed=moved(sets, s),
        **out,
    )
