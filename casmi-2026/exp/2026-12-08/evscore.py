"""12-08 H-EV250 (PLAN.md): score chains on the class-1 Enveda set ev250 and set the order beside Public.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08):
    python exp/2026-12-08/evscore.py OUT.json REF TAG[=PUBLIC] ...
TAG: own/TAG@ev250/submission.csv of the box (exp/2026-12-08/box_ev.py, exp/2026-12-08/box_mf.py); "nostrat" = k527snap's snap_c36.csv.
Untrusted files become key lists through casmi.allnb's child (exp/2026-12-04/sameenv.key_lists). Every molecule counts once (one
group, E1). Pairs: TAG - REF per molecule, SE = sd / sqrt(n); moves = molecules whose first guess differs. With two or more
Public scores: Spearman of ev250 MRR against Public (11-chain null of exp/2026-12-08/cvlb.py is not rerun here). Report only.
"""

import json
import sys
from pathlib import Path

import numpy as np

SET = "ev250"


def rr(lists, ans, mols, top=25):
    """Return RR per molecule of mols for lists {mol: keys} and answers {mol: key}."""
    out = np.zeros(len(mols))
    for i, m in enumerate(mols):
        g = lists.get(m, [])[:top]
        a = ans[m]
        out[i] = 1.0 / (1 + g.index(a)) if a in g else 0.0
    return out


def pair(x, y, lx, ly, mols):
    """Return the paired difference of x - y with its SE, up/down counts and first-guess moves."""
    d = x - y
    n = len(d)
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    moves = sum(1 for m in mols if (lx.get(m) or [None])[0] != (ly.get(m) or [None])[0])
    return dict(diff=float(d.mean()), se=se, up=int((d > 0).sum()), down=int((d < 0).sum()), moves=moves)


def spearman(x, y):
    """Return Spearman's rho with average ranks for ties."""
    def ranks(v):
        v = np.asarray(v, float)
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            t = v == u
            r[t] = r[t].mean()
        return r

    a, b = ranks(x), ranks(y)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def table(lists, ans, ref, public=None):
    """Return the report of {tag: {mol: keys}} against answers, pairs against ref, and the order beside Public."""
    mols = sorted(ans)
    r = {t: rr(v, ans, mols) for t, v in lists.items()}
    out = dict(n=len(mols), mrr={t: float(v.mean()) for t, v in r.items()},
               top1={t: float((v == 1).mean()) for t, v in r.items()},
               top25={t: float((v > 0).mean()) for t, v in r.items()},
               pairs={t: pair(r[t], r[ref], lists[t], lists[ref], mols) for t in r if t != ref})
    pub = {t: p for t, p in (public or {}).items() if t in r}
    if len(pub) >= 2:
        ts = sorted(pub)
        out["public"] = dict(tags=ts, spearman=spearman([out["mrr"][t] for t in ts], [pub[t] for t in ts]))
    return out


def parse(args):
    """Return [(tag, public or None)] of TAG[=PUBLIC] arguments."""
    out = []
    for a in args:
        t, _, p = a.partition("=")
        out.append((t, float(p) if p else None))
    return out


def main(argv=None):
    """Write the report."""
    argv = sys.argv[1:] if argv is None else argv
    out_path, ref, tags = Path(argv[0]), argv[1], parse(argv[2:])
    import allnb_hold as H  # noqa: PLC0415
    import box_ev  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415

    box_ev.register()
    ans = H.answers(SET)
    mols = sorted(ans)
    lists = {}
    for t in [ref] + [t for t, _ in tags if t != ref]:
        p = E.OWN / ("k527snap@ev250/snap_c36.csv" if t == "nostrat" else f"{t}@{SET}/submission.csv")
        if not p.exists():
            print(t, "missing", p, flush=True)
            continue
        lists[t] = E.key_lists(p, mols)
    if ref not in lists:
        raise SystemExit(f"no list for the reference {ref}")
    res = table(lists, ans, ref, {t: p for t, p in tags if p is not None})
    res.update(set=SET, ref=ref, note="class 1 with a known leak: public scorers trained on these spectra (PLAN.md H-EV250)")
    out_path.write_text(json.dumps(res, indent=1))
    for t in lists:
        pr = res["pairs"].get(t)
        s = "" if pr is None else " | vs %s %+.4f ± %.4f (up %d, down %d, moves %d)" % (
            ref, pr["diff"], pr["se"], pr["up"], pr["down"], pr["moves"])
        print("%-10s MRR %.4f top1 %.3f top25 %.3f%s" % (t, res["mrr"][t], res["top1"][t], res["top25"][t], s), flush=True)
    if "public" in res:
        print("Spearman (ev250 MRR, Public) over", res["public"]["tags"], "= %.2f" % res["public"]["spearman"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
