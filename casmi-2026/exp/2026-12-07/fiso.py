"""12-07 H-ISO (PLAN.md): re-order same-formula candidates of n523's final list by FIORA-OS cosines; tune chooses, hold is read once.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools):
    python exp/2026-12-07/fiso.py OUT.json [--score cos_max]

Inputs: ~/kg/casmi/work/fiora/fiora_SET.json (exp/2026-12-07/fiora_run.py in the box) and the same list
/var/tmp/casmi_base/in/n523_lists/SET.csv (keys through the screening's cached child, same entries in the same order).
Inside each same-formula group with scores (2 or more), the group's slots stay; its members are sorted by
z(-rank) + lam * z(score) (z within the group). keep1: the list's rank 1 never moves. Registered grid: lam in LAMS x keep1 in
(True, False), score cos_max. Choice on the tune half (v4, at least STEP above the base); hold read once: (a) diff > +2 SE,
(b) no set below -2 SE. Report-only: the other scores, and how often the answer's cosine beats a same-formula decoy above it.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04", "tools"]
LAMS = (0.25, 0.5, 1.0, 2.0, 4.0)
STEP = 0.002
SCORES = {"cos_max": 2, "cos_mean": 3, "cosw_max": 4, "cosw_mean": 5}
FIORA = Path.home() / "kg/casmi/work/fiora"
LISTS = Path("/var/tmp/casmi_base/in/n523_lists")


def z(v):
    """Return v standardised (zeros when flat)."""
    v = np.asarray(v, float)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def reorder(entries, lam, keep1, col):
    """Return the new order (indices) of one list. entries: [[smiles, formula, scores...] ...]."""
    groups = {}
    for i, e in enumerate(entries):
        if len(e) > col and e[col] is not None and math.isfinite(e[col]):
            groups.setdefault(e[1], []).append(i)
    order = list(range(len(entries)))
    for g in groups.values():
        if keep1 and 0 in g:
            g = [i for i in g if i != 0]
        if len(g) < 2:
            continue
        s = z([-i for i in g]) + lam * z([entries[i][col] for i in g])
        best = [g[j] for j in np.argsort(-s, kind="stable")]
        for slot, i in zip(g, best):
            order[slot] = i
    return order


def main():
    import allnb_hold as H
    import sameenv as E
    from casmi import allnb

    out_path = Path(sys.argv[1])
    rows, base, keys_of, ent_of = [], [], {}, {}
    for s in H.SETS:
        ans, grp = H.answers(s), H.pack_lists(s)[2]
        mols = sorted(m for m in ans if grp.get(m) in H.SHARE)
        keys = E.key_lists(LISTS / f"{s}.csv", mols)
        ent = json.loads((FIORA / f"fiora_{s}.json").read_text())
        for m in mols:
            k, e = keys.get(m, []), ent.get(m, [])
            if len(k) != len(e):
                raise SystemExit(f"{s} {m}: {len(k)} keys, {len(e)} entries")
            rows.append((s, m, grp[m], ans[m]))
            keys_of[(s, m)], ent_of[(s, m)] = k, e
    tune = np.array([allnb.in_tune(r[3]) for r in rows])

    def rr(lam, keep1, col):
        out = np.zeros(len(rows))
        for i, (s, m, _, a) in enumerate(rows):
            k, e = keys_of[(s, m)], ent_of[(s, m)]
            new = [k[j] for j in reorder(e, lam, keep1, col)] if lam else k
            new = new[: allnb.TOP]
            out[i] = 1.0 / (1 + new.index(a)) if a in new else 0.0
        return out

    def part(mask):
        sub = [r for r, t in zip(rows, mask) if t]
        w, parts = H.weights(sub)
        return w, parts

    wt, _ = part(tune)
    wh, ph = part(~tune)
    r0 = rr(0, False, 2)
    res = {"base": dict(tune=float(wt @ r0[tune]), hold=float(wh @ r0[~tune]))}
    grid = {}
    for col_name, col in SCORES.items():
        for lam in LAMS:
            for keep1 in (True, False):
                r = rr(lam, keep1, col)
                grid[f"{col_name}|{lam}|{int(keep1)}"] = dict(tune=float(wt @ r[tune]) - res["base"]["tune"], _r=r)
    reg = {k: v for k, v in grid.items() if k.startswith("cos_max|")}
    best = max(reg, key=lambda k: reg[k]["tune"])
    chosen = best if reg[best]["tune"] >= STEP else None
    res["tune_grid"] = {k: round(v["tune"], 5) for k, v in grid.items()}
    res["chosen"] = chosen
    if chosen:
        d = grid[chosen]["_r"] - r0
        dh = d[~tune]
        res["hold"] = dict(diff=float(wh @ dh), se=H.boot_se(dh, ph, wh))
        per = {}
        for s in H.SETS:
            ix = np.array([r[0] == s for r in rows])
            sub = [r for r, t in zip(rows, ix) if t]
            w, p = H.weights(sub)
            per[s] = dict(diff=float(w @ d[ix]), se=H.boot_se(d[ix], p, w))
        res["per_set_all"] = per
        ok_a = res["hold"]["diff"] > 2 * res["hold"]["se"]
        ok_b = all(v["diff"] > -2 * v["se"] for v in per.values())
        res["pass"] = bool(ok_a and ok_b)
    else:
        res["pass"] = False
    # report-only: pair accuracy of FIORA on (answer, same-formula decoy above it)
    acc = {}
    for s_name in H.SETS:
        win = tot = 0
        for (s, m, _, a) in rows:
            if s != s_name:
                continue
            k, e = keys_of[(s, m)], ent_of[(s, m)]
            if a not in k:
                continue
            ia = k.index(a)
            if len(e[ia]) <= 2 or e[ia][2] is None or not math.isfinite(e[ia][2]):
                continue
            for j in range(ia):
                if e[j][1] == e[ia][1] and k[j] != a and len(e[j]) > 2 and e[j][2] is not None and math.isfinite(e[j][2]):
                    tot += 1
                    win += e[ia][2] > e[j][2]
        acc[s_name] = dict(pairs=tot, answer_wins=win, rate=round(win / tot, 3) if tot else None)
    res["pair_accuracy"] = acc
    print(json.dumps({k: v for k, v in res.items() if k != "tune_grid"}, indent=1), flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
