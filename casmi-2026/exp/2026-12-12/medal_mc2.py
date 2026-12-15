"""12-12 15:2x (user: "最終的なprivate scoreでメダル圏内に入れそうでしょうか。"): a Monte Carlo of the Private leaderboard.

  tools/dock.sh run python exp/2026-12-12/medal_mc2.py
Data: the whole Public leaderboard (exp/2026-12-12/lbcount.py) and the per-molecule reciprocal ranks of our versions, the 0.532 block
(s531neon), the 0.531 block (s531snap) and the 0.524 cluster (n524snap) in the same boxes (exp/2026-12-12/rrdump.py).
- Private = 275 molecules drawn from the boxes: a share c1 from ev250 (class 1), the rest by the v4 shares. Ours and the blocks are
  scored on the SAME draw, so their differences keep the measured size.
- flip: our box gains may not carry over (ISDB, MULTIFAM and no7 won in the box and lost on Public). Every molecule our stages moved
  gets its sign flipped with this probability: 0 = the box is right, 0.5 = our stages are pure noise of the measured size.
- pubex: the box cannot show it. Public moved about one molecule by +0.5 (EXP-183), so the Private count is Poisson with a
  Gamma(1.5) / 125 rate; brk = the chance that the published examples ARE answers in Private (then about 3 molecules are lost).
- Every other team: Private - block = lam * (Public - 0.532) + noise (lam * s_pub^2 + s_priv^2); equal Public scores with >= 10 teams are one
  notebook. Variants of the block (0.533-0.539) have the smaller noise `sv`, the rest `so` (both as SD per molecule).
- two: the share of the 0.532 block whose second final is the 0.531 notebook (the better of the two counts).
- above_x: more teams above the block until the deadline. Not modelled: a new, higher public notebook copied by hundreds (reported apart)."""

import itertools
import json
import sys

import numpy as np

LB = "/home/yuma/kg/casmi/work/lb/lb_1212_0458.json"
RR = "/home/yuma/kg/casmi/work/endgame/rrdump_1212.json"
N_PUB, N_PRIV = 125, 275
PICK1, PICK2 = "s531neontunepc+net", "n524neon+net"


PART = {"N2": "n2", "A2": "n2", "K2": "k2", "N3": "c3", "K3": "c3", "C3": "c3"}  # exp/2026-12-03/allnb_hold.py


def mol_weights(box):
    """v4 weights (sum 1). Until 12-14 04:30 N3 and K3 each got the whole class-3 share, so 28 N3 molecules carried 30 % of the box (a bug)."""
    n = {}
    for x in box:
        n[PART[x["grp"]]] = n.get(PART[x["grp"]], 0) + 1
    w = np.array([x["share"] / n[PART[x["grp"]]] for x in box])
    return w / w.sum()


def load():
    r = json.load(open(RR))
    box, ev = [x for x in r if x["set"] != "ev250"], [x for x in r if x["set"] == "ev250"]
    return box, ev, mol_weights(box)


def arr(rows, v):
    return np.array([x["rr"][v] for x in rows])


def sim(box, ev, w, scores, p1, p2, *, c1, flip, brk, lam, sv, so, two, above_x, draws, rng, new_block=None, pub=1.0, base2="n524snap", lin=0.0):
    n = len(scores)
    silver, bronze, gold = int(n * 0.05), int(n * 0.10), 10 + int(n * 0.002)
    names = list(dict.fromkeys(["s531neon", "s531snap", "n524snap", base2, p1, p2]))
    B = {v: arr(box, v) for v in names}
    E = {v: arr(ev, v) for v in names}
    key = np.round(scores, 3)
    uniq, cntu = np.unique(key, return_counts=True)
    cl = [(u, c) for u, c in zip(uniq, cntu) if c >= 10 and u not in (0.532, 0.531, 0.524)]
    single = np.array([s for s in key if s not in (0.532, 0.531, 0.524) and s not in {u for u, _ in cl}])
    # a Public score shared by >= 10 teams above the block is many different variants, not one notebook: treat as singles
    single = np.concatenate([single] + [np.full(int(c), u) for u, c in cl if u >= 0.533])
    cl = [(u, c) for u, c in cl if u < 0.531 and u > 0.40]
    single = single[single > 0.40]
    top = single[single >= 0.533]
    k = int(round(len(top) * (above_x - 1)))
    if k > 0:
        single = np.concatenate([single, rng.choice(top, k)])
    nb, ns, n4 = int((key == 0.532).sum()), int((key == 0.531).sum()), int((key == 0.524).sum())
    cu, cc = np.array([u for u, _ in cl]), np.array([c for _, c in cl])
    res = dict(gold=0, silver=0, bronze=0, p1_above=0, p1_tie=0, p2_above=0, any_above=0)
    ranks, d1s = [], []
    for _ in range(draws):
        m1 = rng.binomial(N_PRIV, c1)
        ib = rng.choice(len(box), N_PRIV - m1, p=w)
        ie = rng.integers(0, len(ev), m1)
        tot = {v: np.concatenate([B[v][ib], E[v][ie]]) for v in names}
        blk = tot["s531neon"].sum()
        kp = rng.poisson(pub * rng.gamma(1.5) / N_PUB * N_PRIV)
        gain = rng.choice([0.5, 1 / 6, 0.05], kp, p=[0.5, 0.25, 0.25]).sum() if kp else 0.0
        if rng.random() < brk:
            gain -= 0.95 * rng.poisson(3)

        def ours(v, base):
            d = tot[v] - tot[base]
            f = np.where(rng.random(len(d)) < flip, -1, 1)
            got = tot[base].sum() + (d * f).sum() + gain
            if lin and base != "s531neon":  # the lineage's own difference to the block may not carry over either
                e = tot[base] - tot["s531neon"]
                got -= 2 * (e * (rng.random(len(e)) < lin)).sum()
            return got

        a, b = ours(p1, "s531neon"), ours(p2, base2)
        best = max(a, b)
        s5, s4 = tot["s531snap"].sum(), tot["n524snap"].sum()

        def field(p):
            s = np.where((p >= 0.533) & (p < 0.5395), sv, so)
            sd = np.sqrt(lam * s**2 / N_PUB + s**2 / N_PRIV)
            return blk + N_PRIV * (lam * (p - 0.532) + sd * rng.standard_normal(len(p)))

        fs, fc = field(single), field(cu)
        eps = 1e-9
        nb2 = int(nb * two)
        above = (fs > best + eps).sum() + cc[fc > best + eps].sum()
        above += (nb - nb2) * (blk >= best - eps) + nb2 * (max(blk, s5) >= best - eps)
        above += ns * (s5 >= best - eps) + n4 * (s4 >= best - eps)
        if new_block:
            above += new_block[0] * (blk + N_PRIV * new_block[1] + np.sqrt(N_PRIV) * new_block[2] * rng.standard_normal() >= best)
        r = int(above) + 1
        ranks.append(r)
        d1s.append((a - blk) / N_PRIV)
        res["gold"] += r <= gold
        res["silver"] += r <= silver
        res["bronze"] += r <= bronze
        res["p1_above"] += a > blk + eps
        res["p1_tie"] += abs(a - blk) <= eps
        res["p2_above"] += b > blk + eps
        res["any_above"] += best > blk + eps
    out = {k: v / draws for k, v in res.items()}
    out["rank"] = np.percentile(ranks, [10, 50, 90]).astype(int).tolist()
    out["d1"] = (round(float(np.mean(d1s)), 4), round(float(np.std(d1s)), 4))
    return out


def main():
    rng = np.random.default_rng(0)
    box, ev, w = load()
    scores = np.array([r[3] for r in json.load(open(LB))])
    print("per-molecule SD of the difference (box, v4 weights; ev250) and mean:")
    for a, b in [(PICK1, "s531neon"), ("s531neonpc+net", "s531neon"), ("s531neon+net", "s531neon"), ("s531neon", "s531snap"),
                 ("s531neon", "n524snap"), (PICK2, "n524snap"), (PICK2, "s531neon")]:
        d, e = arr(box, a) - arr(box, b), arr(ev, a) - arr(ev, b)
        mu = (w * d).sum()
        print(f"  {a:22s} - {b:9s} box {mu:+.4f} sd {np.sqrt((w * (d - mu) ** 2).sum()):.3f} | ev250 {e.mean():+.4f} sd {e.std():.3f}"
              f" | moved {np.mean(d != 0):.2f} / {np.mean(e != 0):.2f}")
    base = dict(c1=0.28, flip=0.25, brk=0.05, lam=0.5, sv=0.08, so=0.17, two=0.5, above_x=1.2)
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 4000

    def show(name, **kw):
        p1, p2 = kw.pop("p1", PICK1), kw.pop("p2", PICK2)
        r = sim(box, ev, w, scores, p1, p2, draws=D, rng=rng, **{**base, **kw})
        print(f"{name:46s} medal {r['bronze']:.2f} silver+ {r['silver']:.2f} gold {r['gold']:.3f} | pick1>block {r['p1_above']:.2f}"
              f" tie {r['p1_tie']:.2f} pick2>block {r['p2_above']:.2f} | rank 10/50/90 % {r['rank']} | d1 {r['d1']}", flush=True)
        return r

    show("central")
    show("pick1 = author constants (pc+net)", p1="s531neonpc+net")
    show("pick1 = v3 (net only)", p1="s531neon+net")
    show("pick2 = pick1's lineage (v3)", p2="s531neon+net")
    for f in (0.0, 0.5):
        show(f"our stages: flip {f}", flip=f)
    show("no pubex gain, flip 0.5 (brk 1.0 = examples inside)", flip=0.5, brk=1.0)
    show("pubex does nothing in Private", pub=0.0)
    show("pubex does nothing, our stages flip 0.5", pub=0.0, flip=0.5)
    for x in (0.2, 0.4):
        show(f"class-1 share {x}", c1=x)
    for x in (0.3, 0.8):
        show(f"lam {x}", lam=x)
    show("noisier field (sv 0.12, so 0.22)", sv=0.12, so=0.22)
    show("calmer field (sv 0.05, so 0.12)", sv=0.05, so=0.12)
    for x in (0.0, 1.0):
        show(f"block's second final = 0.531: {x}", two=x)
    show("teams above x1.6", above_x=1.6)
    show("new notebook: 500 copies, true +0.004", new_block=(500, 0.004, 0.10))
    show("new notebook: 500 copies, true +0.010", new_block=(500, 0.010, 0.12))
    if "--nogrid" in sys.argv:
        return
    grid = [show(f"  grid flip {f} lam {la} sv {s} two {t}", flip=f, lam=la, sv=s, so=2 * s, two=t)["bronze"]
            for f, la, s, t in itertools.product((0.1, 0.4), (0.3, 0.7), (0.06, 0.11), (0.3, 0.8))]
    print("grid of 16: medal min %.2f median %.2f max %.2f" % (min(grid), np.median(grid), max(grid)))


if __name__ == "__main__":
    main()
