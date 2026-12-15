"""H-ALLNB-HOLD (PLAN.md 12-03): the fusion with b134, chosen on tune, on hold.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib):
    python exp/2026-12-03/allnb_hold.py OUT.json [OTHER_ID ...]

Sets np2b2f, np3, nk2f, nkf. Bases ma5_base (0.505) and own_p5 (p5d1)
from the RankLab packs (key space). The other list is read from the
untrusted submission of the screening by casmi.allnb's child process.
(k, w) is chosen once on the tune half of the four sets together with
the v4 shares; hold = the other half. Report-only extras: the 0.505 base,
and the greedy choice of several lists (helpful + greedy on tune).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "tools")

from casmi import allnb  # noqa: E402
from casmi.lab import chem  # noqa: E402

SETS = ("np2b2f", "np3", "nk2f", "nkf")
PACK = Path("/var/tmp/casmi_base/in/ranklab/cv")
ROOT = Path("/var/tmp/casmi_base/allnb")
CHAIN = Path.home() / "kg/casmi/work/chain"
SHARE = {"N2": 0.3375, "A2": 0.3375, "K2": 0.1125, "N3": 0.35, "K3": 0.35,
         "C3": 0.35}
PART = {"N2": "n2", "A2": "n2", "K2": "k2", "N3": "c3", "K3": "c3",
        "C3": "c3"}
BOOT = 2000


def pack_lists(s):
    """Return ({mol: keys of ma5_base}, {mol: keys of own_p5}, {mol: group})."""
    z = np.load(PACK / f"{s}.npz")
    mol, key, lists = z["c_mol"], z["c_key"], z["c_lists"]
    ids, grp = z["m_id"], z["m_set"]
    out = []
    for col in (0, 4):
        r = lists[:, col]
        d = {}
        for m in np.unique(mol):
            use = (mol == m) & np.isfinite(r)
            order = np.argsort(r[use], kind="stable")
            d[str(ids[m])] = [str(k) for k in key[use][order]][:allnb.TOP]
        out.append(d)
    return out[0], out[1], {str(i): str(g) for i, g in zip(ids, grp)}


def answers(s):
    """Return {molecule: answer key} of a whole set."""
    a = pd.read_parquet(CHAIN / f"{allnb.SETS[s][0]}.parquet")
    keys = allnb.Keys(ROOT / "keys" / "cache.sqlite").get(a.smiles)
    return {
        str(m): keys[x]
        for m, x in zip(a.molecule_id, a.smiles, strict=True)
        if keys.get(x)
    }


def weights(rows):
    """Return v4 weights (sum 1) of rows [(set, mol, group, key)]."""
    parts = {}
    for i, r in enumerate(rows):
        parts.setdefault(PART[r[2]], []).append(i)
    w = np.zeros(len(rows))
    total = sum(SHARE[rows[ix[0]][2]] for ix in parts.values())
    for ix in parts.values():
        w[ix] = SHARE[rows[ix[0]][2]] / total / len(ix)
    return w, parts


def rr_of(lists, rows):
    """Return RR per row for lists {(set, mol): keys}."""
    out = np.zeros(len(rows))
    for i, (s, m, _, a) in enumerate(rows):
        g = lists.get((s, m), [])[: allnb.TOP]
        out[i] = 1.0 / (1 + g.index(a)) if a in g else 0.0
    return out


def boot_se(d, parts, w, seed=0):
    """Return the SE of sum(w d) by resampling within each part."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(BOOT):
        v = 0.0
        for ix in parts.values():
            ix = np.asarray(ix)
            take = rng.choice(ix, len(ix))
            v += (w[take] * d[take]).sum()
        vals.append(v)
    return float(np.std(vals))


def fused(base, other, k, w):
    """Return fused lists for every key (molecule) of base."""
    out = {}
    for key, g in base.items():
        f = allnb.fuse({0: g}, {0: other.get(key, [])}, k, w)
        out[key] = f[0]
    return out


def main():
    """Write the numbers."""
    out_path = Path(sys.argv[1])
    others = sys.argv[2:] or ["b134"]
    r = allnb.Runner(ROOT, ROOT.parent, CHAIN, Path("oof"), "0")
    rows, base5, basep5, lists = [], {}, {}, {o: {} for o in others}
    seen, dropped = set(), set()
    for s in SETS:
        b5, bp, grp = pack_lists(s)
        ans = answers(s)
        ids = sorted(set(b5) & set(ans))
        print(s, "pack", len(b5), "answers", len(ans), "both", len(ids),
              flush=True)
        for o in others:
            if o in dropped:
                continue
            x = r.lists(ROOT / "subs" / f"{o}@{s}.csv", ids)
            if x is None:
                if o == others[0]:
                    raise SystemExit(f"{o}@{s}: unreadable")
                print(f"{o}@{s}: unreadable, left out", flush=True)
                dropped.add(o)
                continue
            for m in ids:
                lists[o][(s, m)] = [k for k in x.get(m, []) if k]
        for m in ids:
            a = ans[m]
            if (a, grp[m]) in seen:
                continue
            seen.add((a, grp[m]))
            rows.append((s, m, grp[m], a))
            base5[(s, m)] = b5[m]
            basep5[(s, m)] = bp[m]
    for o in dropped:
        lists.pop(o)
    res_dropped = sorted(dropped)
    half = np.array([chem.half(r_[3]) for r_ in rows])
    res = dict(n=len(rows), tune=int((half == 0).sum()),
               hold=int((half == 1).sum()), dropped=res_dropped)
    tune_rows = [x for x, h in zip(rows, half, strict=True) if h == 0]
    # Check against the screening's tune numbers (already seen).
    for s in SETS:
        sub = [x for x in tune_rows if x[0] == s]
        print("check", s, "tune n", len(sub), "0.505 MRR",
              round(float(rr_of(base5, sub).mean()), 5), flush=True)
    hold_rows = [x for x, h in zip(rows, half, strict=True) if h == 1]
    wt, _ = weights(tune_rows)
    wh, parts_h = weights(hold_rows)
    rr5_h = rr_of(base5, hold_rows)
    rrp_h = rr_of(basep5, hold_rows)
    res["hold_mrr_v4"] = dict(base505=float(wh @ rr5_h),
                              p5d1=float(wh @ rrp_h))
    for bname, base in (("p5d1", basep5), ("base505", base5)):
        o = others[0]
        grid = [(None, None)] + allnb.GRID
        best, pick = -1.0, (None, None)
        for k, w in grid:
            f = base if k is None else fused(base, lists[o], k, w)
            v = float(wt @ rr_of(f, tune_rows))
            if v > best + 1e-9:
                best, pick = v, (k, w)
        k, w = pick
        f = base if k is None else fused(base, lists[o], k, w)
        rr_h = rr_of(f, hold_rows)
        one = {}
        for ref, rr_ref in (("p5d1", rrp_h), ("base505", rr5_h)):
            d = rr_h - rr_ref
            one[ref] = dict(diff=float(wh @ d),
                            se=boot_se(d, parts_h, wh),
                            up=int((d > 0).sum()), down=int((d < 0).sum()))
        by_set = {}
        for s in SETS:
            ix = [i for i, x in enumerate(hold_rows) if x[0] == s]
            if ix:
                d = rr_h[ix] - (rrp_h if bname == "p5d1" else rr5_h)[ix]
                by_set[s] = dict(n=len(ix), mean=float(d.mean()),
                                 se=float(d.std(ddof=1) / np.sqrt(len(ix))))
        res[f"{bname}+{o}"] = dict(k=k, w=w, tune_v4=best, hold=one,
                                   hold_by_set=by_set)
        print(bname, "+", o, "k", k, "w", w, json.dumps(one), flush=True)
    if len(others) > 1:
        tune_ans = {(x[0], x[1]): x[3] for x in tune_rows}
        helpful = allnb.helpful(basep5, lists, tune_ans)
        steps = allnb.greedy(basep5, helpful, tune_ans)
        now = dict(basep5)
        for st in steps:
            now = fused(now, lists[st["add"]], st["k"], st["w"])
        d = rr_of(now, hold_rows) - rrp_h
        res["greedy_p5d1"] = dict(steps=steps, diff=float(wh @ d),
                                  se=boot_se(d, parts_h, wh))
        print("greedy", json.dumps(res["greedy_p5d1"]), flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
