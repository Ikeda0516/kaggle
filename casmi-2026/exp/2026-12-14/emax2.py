"""12-13 Task 4 (docs/final_pick.md): the pairs of the decision table on the same draws of 275 Private molecules. Report only.

  tools/dock.sh run python exp/2026-12-14/emax2.py pairs RR.json     E[max] - block per pair and case (RR from fullcmp.py read)
  tools/dock.sh run python exp/2026-12-14/emax2.py tuned RR.json     the tuned constants against the author's: box, ev250 and Public put together
  ... emax2.py post RR.json A B PUBLIC_DIFF                       the same for lists A and B (a - b) with their Public difference
pairs: as exp/2026-12-13/emax.py (a list = block + lineage difference + own stages; each moved molecule's sign is flipped with a probability),
with nostrat as a third lineage: its difference to s531 (no STRAT, no neural rank-1 swap) has its own flip probability."""
import json
import sys

import numpy as np

C1, N_PRIV, N_PUB = 0.28, 275, 125
TUNED, AUTH, N524, NPC, NOST = "s531neontunepc+netlib", "s531neonpc+netlib", "n524neon+netlib", "n524neonpc+netlib", "nostratneonpc+netlib"
BASED = {N524: "n524neon", NPC: "n524neon", NOST: "nostratneon"}  # the lineage a list stands on
PAIRS = [(AUTH, N524), (AUTH, NPC), (AUTH, NOST), (TUNED, N524), (TUNED, NOST), (AUTH, TUNED), (NOST, N524), (AUTH, AUTH), (TUNED, TUNED), (NOST, NOST)]
# own stages, tuning, s531 against n524, s531 against nostrat: the share of moved molecules whose sign is reversed
CASES = {"central": (0.25, 0.5, 0.25, 0.25), "the box is right": (0, 0, 0, 0), "our stages are noise": (0.5, 0.5, 0.25, 0.25),
         "all lineages are equal": (0.25, 0.5, 0.5, 0.5), "both box orders reversed (n524 > s531 > nostrat)": (0.25, 0.5, 0.75, 0.75),
         "Public's order (s531 above both)": (0.25, 0.5, 0.25, 0.75)}


def load(path):
    r = json.load(open(path))
    box, ev = [x for x in r if x["set"] != "ev250"], [x for x in r if x["set"] == "ev250"]
    cnt = {}
    for x in box:
        cnt[x["set"]] = cnt.get(x["set"], 0) + 1
    return box, ev, cnt


def weights(box, path="/home/yuma/kg/casmi/work/endgame/rrdump_1212.json"):
    sys.path.insert(0, "exp/2026-12-12")
    import medal_mc2 as M
    M.RR = path
    b, _, w = M.load()
    at = {(x["set"], x["mol"]): v for x, v in zip(b, w, strict=True)}
    w = np.array([at[(x["set"], x["mol"])] for x in box])
    return w / w.sum()


def signs(rng, p, n):
    return np.where(rng.random(n) < p, -1, 1)


def run(box, ev, w, own, tune, lin, strat, draws=20000, seed=0, c1=C1, tags=(TUNED, AUTH, N524, NPC, NOST)):
    rng = np.random.default_rng(seed)
    need = {"s531neon", *tags, *(BASED[t] for t in tags if t in BASED)}
    v = {k: np.concatenate([[x["rr"][k] for x in box], [x["rr"][k] for x in ev]]).astype(float) for k in need}
    got, blk = {k: np.zeros(draws) for k in tags}, np.zeros(draws)
    for t in range(draws):
        m1 = rng.binomial(N_PRIV, c1)
        i = np.concatenate([rng.choice(len(box), N_PRIV - m1, p=w), len(box) + rng.integers(0, len(ev), m1)])
        fo, ft, fl, fs = (signs(rng, p, N_PRIV) for p in (own, tune, lin, strat))
        b = v["s531neon"][i]
        auth = b + (v[AUTH][i] - b) * fo
        out = {AUTH: auth, TUNED: auth + (v[TUNED][i] - v[AUTH][i]) * ft}
        for k in tags:
            if k in BASED:
                s = v[BASED[k]][i]
                out[k] = b + (s - b) * (fs if k == NOST else fl) + (v[k][i] - s) * fo
        blk[t] = b.mean()
        for k in tags:
            got[k][t] = out[k].mean()
    return got, blk


def pairs(path):
    box, ev, cnt = load(path)
    w = weights(box)
    tags = [t for t in (TUNED, AUTH, N524, NPC, NOST) if t in box[0]["rr"]]
    print(cnt, len(ev), "tags", tags)
    for name, c in CASES.items():
        got, blk = run(box, ev, w, *c, tags=tuple(tags))
        print(f"## {name} {c}: alone " + ", ".join(f"{k} {1000 * (g - blk).mean():+.1f}" for k, g in got.items()), "(x 0.001 above the block)")
        for a, b in PAIRS:
            if a in got and b in got:
                d = np.maximum(got[a], got[b]) - blk
                print(f"  {a:22s} + {b:22s} E[max] {1000 * d.mean():+.1f}  P(above) {np.mean(d > 1e-9):.2f}  P(+0.003) {np.mean(d >= 0.003):.2f}  10 % {1000 * np.quantile(d, 0.1):+.1f}")


def tuned(path, pub=-0.003, tau=0.002, draws=20000, seed=0, a=TUNED, b=AUTH):
    """The true gain of list a over b (default: of the tuned constants on the test: the box and ev250 as the prior (its SE and a transfer SD tau), Public as the likelihood."""
    box, ev, _ = load(path)
    w = weights(box)
    d = np.array([x["rr"][a] - x["rr"][b] for x in box])
    e = np.array([x["rr"][a] - x["rr"][b] for x in ev])
    rng = np.random.default_rng(seed)
    mu = (1 - C1) * w @ d + C1 * e.mean()
    boot = [(1 - C1) * d[rng.choice(len(d), len(d), p=w)].mean() + C1 * e[rng.integers(0, len(e), len(e))].mean() for _ in range(2000)]
    se = float(np.std(boot))
    pubs = np.empty(draws)
    for t in range(draws):
        m1 = rng.binomial(N_PUB, C1)
        pubs[t] = (d[rng.choice(len(d), N_PUB - m1, p=w)].sum() + e[rng.integers(0, len(e), m1)].sum()) / N_PUB
    sp = float(np.hypot(pubs.std(), 0.0004))
    v0 = se ** 2 + tau ** 2
    post = (mu / v0 + pub / sp ** 2) / (1 / v0 + 1 / sp ** 2)
    psd = (1 / v0 + 1 / sp ** 2) ** -0.5
    from math import erf
    print(json.dumps(dict(moved=dict(box=float(np.mean(d != 0)), ev=float(np.mean(e != 0))), mix_mean=round(mu, 5), se=round(se, 5), tau=tau,
                          public=pub, public_sd=round(sp, 5), p_public_this_low_if_box_right=float(np.mean(pubs <= pub + 0.0005)),
                          posterior=round(post, 5), posterior_sd=round(psd, 5), p_a_better=round(0.5 * (1 + erf(post / psd / 2 ** 0.5)), 3))))


if __name__ == "__main__":
    if sys.argv[1] == "pairs":
        pairs(sys.argv[2])
    elif sys.argv[1] == "tuned":
        for tau in (0.001, 0.002, 0.004):
            tuned(sys.argv[2], tau=tau)
    elif sys.argv[1] == "post":  # post RR.json A B PUBLIC_DIFF: the same for any two lists
        for tau in (0.001, 0.002, 0.004):
            tuned(sys.argv[2], pub=float(sys.argv[5]), tau=tau, a=sys.argv[3], b=sys.argv[4])
    else:
        sys.exit(__doc__)
