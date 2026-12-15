"""12-08 H-MULTIFAM diagnostics (PLAN.md): is the ensemble's gain the kind that fell on Public before (EXP-092..095: the stacking
lifted well-documented answers, the hidden test's are less documented)?

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-07):
    python exp/2026-12-08/mfpop.py LISTS.json [NEW=ens_p5] [OLD=report]
LISTS.json from exp/2026-12-08/multifam.py --p5 --save-lists. Popularity = isoprior's P2 (log substance ids + log PubMed ids of the
public dmitriigluzdov/casmi26-pubchem-popularity-prior; None when the key is in none of its tables). Prints (1) for the molecules
whose first guess changes: P2(new first) - P2(old first) and how often the new one is the better documented; (2) the RR gain
NEW - OLD by the answer's P2 (no prior first, then quartiles). Tests: tests/test_mfpop.py."""

import json
import sys

import numpy as np


def rr(lst, ans):
    """Return 1/rank of ans in the top 25 of lst (0 if absent)."""
    lst = lst[:25]
    return 1.0 / (1 + lst.index(ans)) if ans in lst else 0.0


def bins(gains, pops, q=4):
    """Return [{label, n, mean, se}]: the rows without a prior first, then q quantile bins of the others."""
    g = np.asarray(gains, float)
    has = np.array([p is not None for p in pops])
    out = []

    def one(label, x):
        out.append(dict(label=label, n=int(len(x)), mean=float(x.mean()) if len(x) else 0.0,
                        se=float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0))

    one("no prior", g[~has])
    if has.any():
        p = np.array([v for v in pops if v is not None], float)
        gh = g[has]
        order = np.argsort(p, kind="stable")
        for i, ix in enumerate(np.array_split(order, q)):
            if len(ix):
                one(f"q{i + 1} P2 {p[ix].min():.1f}..{p[ix].max():.1f}", gh[ix])
    return out


def changed_pairs(hold, new, old):
    """Return [(row key, new first, old first, answer)] for the rows whose first guess changes."""
    out = []
    for s, m, _, a in hold:
        k = f"{s}|{m}"
        n1, o1 = (new.get(k) or [None])[0], (old.get(k) or [None])[0]
        if n1 != o1:
            out.append((k, n1, o1, a))
    return out


def main():
    """Print the two tables."""
    import isoprior as IP  # noqa: PLC0415  (DL-BoxII only)
    d = json.load(open(sys.argv[1]))
    new_n = sys.argv[2] if len(sys.argv) > 2 else "ens_p5"
    old_n = sys.argv[3] if len(sys.argv) > 3 else "report"
    new, old, hold = d[new_n], d[old_n], d["hold"]
    ch = changed_pairs(hold, new, old)
    keys = {x for c in ch for x in c[1:] if x} | {r[3] for r in hold}
    f = IP.lookup(keys)
    P = {k: IP.priors(f.get(k))[1] for k in keys}
    dif = [(P[n1] or 0.0) - (P[o1] or 0.0) for _, n1, o1, _ in ch if n1 and o1]
    more = sum(1 for _, n1, o1, _ in ch if n1 and o1 and (P[n1] or 0.0) > (P[o1] or 0.0))
    right_new = sum(1 for _, n1, _, a in ch if n1 == a)
    right_old = sum(1 for _, _, o1, a in ch if o1 == a)
    print(f"first guess changed: {len(ch)} (new right {right_new}, old right {right_old}); P2(new) - P2(old) mean "
          f"{np.mean(dif):+.3f} (se {np.std(dif, ddof=1) / np.sqrt(len(dif)):.3f}); new better documented in {more}/{len(dif)}")
    gains = [rr(new.get(f"{s}|{m}", []), a) - rr(old.get(f"{s}|{m}", []), a) for s, m, _, a in hold]
    pops = [P.get(r[3]) for r in hold]
    for b in bins(gains, pops):
        print(f"  answer {b['label']:24s} n {b['n']:4d}  RR gain {b['mean']:+.4f} (se {b['se']:.4f})")
    for s in sorted({r[0] for r in hold}):
        ix = [i for i, r in enumerate(hold) if r[0] == s]
        print(f"  set {s}: answers with a prior {sum(pops[i] is not None for i in ix)}/{len(ix)}, median P2 "
              f"{np.median([pops[i] for i in ix if pops[i] is not None]) if any(pops[i] is not None for i in ix) else float('nan'):.2f}")


if __name__ == "__main__":
    main()
