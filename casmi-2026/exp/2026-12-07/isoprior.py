"""12-07 H-ISOPRIOR (PLAN.md): re-order same-formula candidates of n523's final list by a documentation / natural-product prior.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools):
    python exp/2026-12-07/isoprior.py OUT.json

Lists: /var/tmp/casmi_base/in/n523_lists/SET.csv (keys through the screening's cached child); formulas from the H-ISO runs
(~/kg/casmi/work/fiora/fiora_SET.json, same entries in the same order). Prior per key from the public
dmitriigluzdov/casmi26-pubchem-popularity-prior arrays (pc_*, delta_pc_*, growth_pc_*; ik14): np bits, LOTUS references,
ln(1+substances), ln(1+PubMed). Only candidates found there take part in the re-order (fiso.reorder skips None).
P1 = [np bits > 0] + 0.5 ln(1 + LOTUS refs); P2 = lsid + lpmid; P3 = P1 + P2. Grid P x LAMS x keep1, chosen on tune (v4, at
least STEP above the base); hold read once with fuse2.compare: (a) diff > +2 SE, (b) no hold set below -2 SE. Rows as tailcut.py
(one per answer key and group; halves by chem.half). Report-only: on tune, how often the prior puts the answer above a
same-formula decoy that the list has above it.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-05", "exp/2026-12-07", "tools"]
LAMS = (0.25, 0.5, 1.0, 2.0)
STEP = 0.002
POP = Path("/var/tmp/casmi_base/in/dmitriigluzdov__casmi26-pubchem-popularity-prior")
FIORA = Path.home() / "kg/casmi/work/fiora"
LISTS = Path("/var/tmp/casmi_base/in/n523_lists")


def lookup(keys, root=POP, step=20_000_000):
    """Return {key: [np bits, lotus refs, lsid, lpmid]} for the keys found in the three tables."""
    want = np.array(sorted({k for k in keys if k}), dtype="S14")
    out = {}
    for pre in ("pc", "delta_pc", "growth_pc"):
        ik = np.load(root / f"{pre}_ik14.npy", mmap_mode="r")
        col = {c: np.load(root / f"{pre}_{c}.npy", mmap_mode="r") for c in ("np", "lotus_refs", "lsid", "lpmid")}
        for a in range(0, len(ik), step):
            chunk = np.asarray(ik[a : a + step])
            for j in np.nonzero(np.isin(chunk, want))[0]:
                r, k = a + int(j), chunk[j].decode()
                f = [int(col["np"][r]), int(col["lotus_refs"][r]), float(col["lsid"][r]), float(col["lpmid"][r])]
                g = out.get(k)
                out[k] = f if g is None else [g[0] | f[0], max(g[1], f[1]), max(g[2], f[2]), max(g[3], f[3])]
        print(pre, "found", len(out), "of", len(want), flush=True)
    return out


def priors(f):
    """Return (P1, P2, P3) of one feature row, or Nones."""
    if f is None:
        return None, None, None
    p1 = float(f[0] > 0) + 0.5 * math.log1p(f[1])
    p2 = f[2] + f[3]
    return p1, p2, p1 + p2


def main():
    import allnb_hold as H
    import fiso
    import fuse2 as F2
    import sameenv as E
    from casmi.lab import chem

    out_path = Path(sys.argv[1])
    rows, seen, keys_of, ent_of = [], set(), {}, {}
    for s in H.SETS:
        ans, grp = H.answers(s), H.pack_lists(s)[2]
        mols = sorted(m for m in ans if grp.get(m) in H.SHARE)
        keys = E.key_lists(LISTS / f"{s}.csv", mols)
        ent = json.loads((FIORA / f"fiora_{s}.json").read_text())
        for m in mols:
            k, e = keys.get(m, []), ent.get(m, [])
            if len(k) != len(e):
                raise SystemExit(f"{s} {m}: {len(k)} keys, {len(e)} entries")
            keys_of[(s, m)], ent_of[(s, m)] = k, e
            if (ans[m], grp[m]) not in seen:
                seen.add((ans[m], grp[m]))
                rows.append((s, m, grp[m], ans[m]))
    feats = lookup([k for v in keys_of.values() for k in v])
    pri = {sm: [priors(feats.get(k)) for k in v] for sm, v in keys_of.items()}

    def lists(p, lam, keep1):
        out = {}
        for sm, k in keys_of.items():
            if lam == 0:
                out[sm] = k
                continue
            e = [[x[0], x[1], pr[p]] for x, pr in zip(ent_of[sm], pri[sm])]
            out[sm] = [k[j] for j in fiso.reorder(e, lam, keep1, 2)]
        return out

    half = [chem.half(r[3]) for r in rows]
    tune = [r for r, h in zip(rows, half, strict=True) if h == 0]
    hold = [r for r, h in zip(rows, half, strict=True) if h == 1]
    wt, _ = H.weights(tune)
    base = lists(0, 0, False)
    b_tune = float(wt @ H.rr_of(base, tune))
    grid, cand = {}, {}
    for p, name in enumerate(("P1", "P2", "P3")):
        for lam in LAMS:
            for keep1 in (True, False):
                key = f"{name}|{lam}|{int(keep1)}"
                cand[key] = lists(p, lam, keep1)
                grid[key] = round(float(wt @ H.rr_of(cand[key], tune)) - b_tune, 5)
    best = max(grid, key=lambda x: grid[x])
    chosen = best if grid[best] >= STEP else None
    res = dict(n=len(rows), tune=len(tune), hold=len(hold), base_tune=round(b_tune, 5), tune_grid=grid, chosen=chosen,
               found=len(feats))
    if chosen:
        c = F2.compare(cand[chosen], base, hold)
        ok_a = c["diff"] > 2 * c["se"]
        ok_b = all(x["diff"] >= -2 * x["se"] for x in c["sets"].values())
        res["hold_vs_base"] = c
        res["pass"] = dict(a=ok_a, b=ok_b, both=bool(ok_a and ok_b))
    else:
        res["pass"] = dict(a=False, b=False, both=False, why=f"no setting {STEP} above the base on tune")
    acc = {}
    for p, name in enumerate(("P1", "P2", "P3")):
        for s_name in H.SETS:
            win = tie = tot = 0
            for (s, m, _, a) in tune:
                if s != s_name:
                    continue
                k, e, pr = keys_of[(s, m)], ent_of[(s, m)], pri[(s, m)]
                if a not in k or pr[k.index(a)][p] is None:
                    continue
                ia = k.index(a)
                for j in range(ia):
                    if e[j][1] == e[ia][1] and k[j] != a and pr[j][p] is not None:
                        tot += 1
                        win += pr[ia][p] > pr[j][p]
                        tie += pr[ia][p] == pr[j][p]
            acc[f"{name}|{s_name}"] = dict(pairs=tot, answer_wins=win, ties=tie)
    res["tune_pair_accuracy"] = acc
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps({x: res[x] for x in res if x not in ("tune_grid",)}, indent=1), flush=True)
    for k in sorted(grid, key=lambda x: -grid[x])[:6]:
        print("tune", k, grid[k])


if __name__ == "__main__":
    main()
