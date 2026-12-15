"""12-08 H-CVLB (PLAN.md; user 12-08 18:27 prompt: 「Trust CVの値が信用できるものか…確かめてください」): does Trust CV agree with the Public LB?

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04):
    python exp/2026-12-08/cvlb.py OUT.json TAG=PUBLIC[:QUALITY] ...   [--npub=160] [--sims=2000] [--weights=W.json]
TAG: a source of exp/2026-12-04/sameenv.py with lists on all four clean sets (the same box). PUBLIC: its Public score. QUALITY:
"sub" (my own submission of that notebook) or "title" (the score the author claims).

What it writes (every number on all 1,560 molecules of np2b2f, np3, nk2f, nkf, v4 weights):
- per chain: Trust CV (v4), the three parts (n2 = in PubChem and NP, k2 = in PubChem and not NP, c3 = not in PubChem), per set;
- correlations of Public with Trust CV and with each part (Pearson, Spearman);
- every pair: CV difference with its bootstrap SE, Public difference, the Public SE expected for such a pair if Public were
  NPUB molecules drawn from the CV's v4 mix, and z = (Public diff - CV diff) / combined SE;
- the null of "Public is a random sample of the CV's distribution": NPUB molecules drawn with the v4 weights, SIMS times, gives
  the Spearman of Trust CV with a simulated Public; the observed Spearman's percentile in that distribution, and for each pair
  how often the simulated Public orders it as Trust CV does.
Report only: no decision is taken here.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROUND_VAR = 2 * (0.001**2) / 12  # two Public scores rounded to 3 decimals


def wmean(x, w):
    """Weighted mean (weights sum to 1)."""
    return float(np.asarray(w) @ np.asarray(x))


def wsd(d, w):
    """Weighted SD of the per-molecule values d (weights sum to 1): the SD of one molecule drawn with the weights."""
    d, w = np.asarray(d, float), np.asarray(w, float)
    m = w @ d
    return float(np.sqrt(max(w @ (d - m) ** 2, 0.0)))


def ranks(x):
    """Average ranks (1-based) with ties."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        ix = np.where(x == v)[0]
        if len(ix) > 1:
            r[ix] = r[ix].mean()
    return r


def pearson(x, y):
    """Pearson correlation (nan when a side is constant)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    """Spearman correlation (Pearson of average ranks)."""
    return pearson(ranks(x), ranks(y))


def pair_z(cv_diff, cv_se, pub_diff, pub_se):
    """z of the Public difference against the CV difference, both noisy (and Public rounded)."""
    return (pub_diff - cv_diff) / np.sqrt(cv_se**2 + pub_se**2 + ROUND_VAR)


def sim_public(rr, w, npub, sims, seed=0, rounding=True):
    """rr: chains x molecules reciprocal ranks. Draw npub molecules with the weights w, sims times.
    Return sims x chains mean RR (rounded to 3 decimals like the LB when rounding)."""
    rr, w = np.asarray(rr, float), np.asarray(w, float)
    rng = np.random.default_rng(seed)
    out = np.empty((sims, rr.shape[0]))
    p = w / w.sum()
    for k in range(sims):
        ix = rng.choice(rr.shape[1], size=npub, replace=True, p=p)
        out[k] = rr[:, ix].mean(axis=1)
    return np.round(out, 3) if rounding else out


def order_agreement(sim, truth):
    """For each pair (i < j) with truth[i] != truth[j]: the share of simulations that order it as the truth does
    (a tie in a simulation counts as half)."""
    out = {}
    n = len(truth)
    for i in range(n):
        for j in range(i + 1, n):
            if truth[i] == truth[j]:
                continue
            s = np.sign(truth[i] - truth[j])
            d = np.sign(sim[:, i] - sim[:, j])
            out[(i, j)] = float(((d == s).sum() + 0.5 * (d == 0).sum()) / len(d))
    return out


def external_weights(table, rows):
    """Weights of the rows from {"set|mol": w} (a row without one gets 0), normalised to sum 1."""
    w = np.array([float(table.get(f"{r[0]}|{r[1]}", 0.0)) for r in rows])
    if w.sum() <= 0:
        raise SystemExit("no row has a weight")
    return w / w.sum()


def parse(args):
    """Return ([(tag, public, quality)], options)."""
    pool, opt = [], {}
    for a in args:
        if a.startswith("--"):
            k, _, v = a[2:].partition("=")
            opt[k] = v
            continue
        tag, _, rest = a.partition("=")
        pub, _, q = rest.partition(":")
        pool.append((tag, float(pub), q or "sub"))
    if len({t for t, _, _ in pool}) != len(pool):
        raise SystemExit("a tag twice")
    return pool, opt


def main(argv=None):
    """Write the numbers."""
    a = sys.argv[1:] if argv is None else argv
    out_path = Path(a[0])
    pool, opt = parse(a[1:])
    npub, sims = int(opt.get("npub", 160)), int(opt.get("sims", 2000))
    sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04"]
    import allnb_hold as H  # noqa: PLC0415  (DL-BoxII only)
    import varfuse as VF  # noqa: PLC0415
    from casmi.lab import chem  # noqa: PLC0415

    tags = [t for t, _, _ in pool]
    pub = np.array([p for _, p, _ in pool])
    rows, lists = VF.load(tags)
    w, parts = H.weights(rows)
    if opt.get("weights"):  # 12-08 H-AV: another weighting of the same molecules ({"set|mol": w}, e.g. exp/2026-12-08/avshift.py's)
        w = external_weights(json.loads(Path(opt["weights"]).read_text()), rows)
        parts = {"all": list(range(len(rows)))}
    rr = np.array([H.rr_of(lists[t], rows) for t in tags])
    cv = rr @ w
    hold = np.array([chem.half(r[3]) == 1 for r in rows])
    part_of = np.array([H.PART[r[2]] for r in rows])
    res = dict(npub=npub, sims=sims, molecules=len(rows), chains={}, corr={}, pairs=[], null={})
    for k, (t, p, q) in enumerate(pool):
        c = dict(public=p, quality=q, cv=round(float(cv[k]), 5),
                 hold=round(float(rr[k][hold] @ (w[hold] / w[hold].sum())), 5))
        for prt in ("n2", "k2", "c3"):
            m = part_of == prt
            c[prt] = round(float(rr[k][m].mean()), 5) if m.any() else None
        for s in H.SETS:
            m = np.array([r[0] == s for r in rows])
            c[s] = round(float(rr[k][m].mean()), 5)
        res["chains"][t] = c
    for name, x in [("cv", cv), ("hold", [res["chains"][t]["hold"] for t in tags])] + [
            (prt, [res["chains"][t][prt] for t in tags]) for prt in ("n2", "k2", "c3")] + [
            (s, [res["chains"][t][s] for t in tags]) for s in H.SETS]:
        res["corr"][name] = dict(pearson=round(pearson(x, pub), 3), spearman=round(spearman(x, pub), 3))
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            d = rr[i] - rr[j]
            cd, cs = float(w @ d), float(H.boot_se(d, parts, w))
            ps = wsd(d, w) / np.sqrt(npub)
            pd_ = float(pub[i] - pub[j])
            res["pairs"].append(dict(a=tags[i], b=tags[j], cv_diff=round(cd, 5), cv_se=round(cs, 5), public_diff=round(pd_, 4),
                                     public_se=round(ps, 4), z=round(float(pair_z(cd, cs, pd_, ps)), 2),
                                     moved=int((d != 0).sum())))
    sim = sim_public(rr, w, npub, sims)
    sp = np.array([spearman(cv, s) for s in sim])
    sp = sp[np.isfinite(sp)]
    obs = spearman(cv, pub)
    agree = order_agreement(sim, cv)
    res["null"] = dict(spearman_obs=round(obs, 3), spearman_sim_median=round(float(np.median(sp)), 3),
                       spearman_sim_p05=round(float(np.quantile(sp, 0.05)), 3),
                       spearman_obs_percentile=round(float((sp <= obs).mean()), 3),
                       pairs_public_orders_as_cv={f"{tags[i]}>{tags[j]}" if cv[i] > cv[j] else f"{tags[j]}>{tags[i]}": round(v, 3)
                                                  for (i, j), v in agree.items()})
    zs = np.array([p["z"] for p in res["pairs"]])
    res["z_summary"] = dict(pairs=len(zs), mean_z2=round(float((zs**2).mean()), 2), over_2=int((np.abs(zs) > 2).sum()),
                            mean_z=round(float(zs.mean()), 2))
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(corr=res["corr"], null={k: v for k, v in res["null"].items() if k != "pairs_public_orders_as_cv"},
                          z=res["z_summary"]), indent=1))


if __name__ == "__main__":
    main()
