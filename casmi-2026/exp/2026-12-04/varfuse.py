"""H-ENDGAME E1/E3 (PLAN.md 12-04): fuse the versions made in the same box.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib):
    python exp/2026-12-04/varfuse.py OUT.json n520,n521a,n521b          # E1
    python exp/2026-12-04/varfuse.py OUT.json n520,n521a,n521b,p5d1     # E3
    python exp/2026-12-04/varfuse.py OUT.json n521aP5,n521a --pair      # E2
    add --tune for the choice only (no hold number); --base=NAME fixes the base

The base is the version of the pool with the best tune v4; the others are
added greedily on tune with the rules of H-FUSE2 (exp/2026-12-04/fuse2.py:
GRID, a step adds >= 0.002, no set's tune mean drops > 0.005, <= 3 steps).
Hold is read once: (a) F - base > +2 SE, (b) no set < -2 SE. F - n520 is
reported. Every list comes from exp/2026-12-04/sameenv.py's sources (the
same box); untrusted files are read by the screening's child process.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "exp/2026-12-03")
sys.path.insert(0, "exp/2026-12-04")

import allnb_hold as H  # noqa: E402
import fuse2 as F2  # noqa: E402
import sameenv as E  # noqa: E402
from casmi.lab import chem  # noqa: E402


def load(pool):
    """Return rows and {version: {(set, mol): keys}} (every set needed)."""
    rows, seen = [], set()
    lists = {v: {} for v in pool}
    for s in H.SETS:
        src = E.sources(s)
        miss = [v for v in pool if v not in src]
        if miss:
            raise SystemExit(f"{s}: not in the box yet: {miss}")
        ans, grp = H.answers(s), H.pack_lists(s)[2]
        mols = sorted(m for m in ans if grp.get(m) in H.SHARE)
        for v in pool:
            x = E.key_lists(src[v], mols)
            lists[v] |= {(s, m): x.get(m, []) for m in mols}
        for m in mols:
            if (ans[m], grp[m]) not in seen:
                seen.add((ans[m], grp[m]))
                rows.append((s, m, grp[m], ans[m]))
        print(s, len(mols), {v: str(src[v].relative_to(H.ROOT)) for v in pool},
              flush=True)
    return rows, lists


def first_moves(a, b, rows):
    """Return how many molecules change their first guess."""
    return sum(1 for r in rows
               if (a.get((r[0], r[1])) or [None])[0]
               != (b.get((r[0], r[1])) or [None])[0])


def main():
    """Write the numbers."""
    out_path, pool = Path(sys.argv[1]), sys.argv[2].split(",")
    tune_only = "--tune" in sys.argv[3:]
    rows, lists = load(pool)
    half = [chem.half(r[3]) for r in rows]
    tune = [r for r, h in zip(rows, half, strict=True) if h == 0]
    hold = [r for r, h in zip(rows, half, strict=True) if h == 1]
    if "--pair" in sys.argv[3:]:  # E2: the first version against the second
        a, b = pool[:2]
        c = F2.compare(lists[a], lists[b], hold)
        ok_a = c["diff"] > 2 * c["se"]
        ok_b = all(x["diff"] >= -2 * x["se"] for x in c["sets"].values())
        res = dict(pair=[a, b], hold=c, all=F2.compare(lists[a], lists[b], rows),
                   first_moves_all=first_moves(lists[a], lists[b], rows),
                   pass_=dict(a=ok_a, b=ok_b, both=bool(ok_a and ok_b)))
        out_path.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    wt, _ = H.weights(tune)
    singles = {v: round(float(wt @ H.rr_of(lists[v], tune)), 5) for v in pool}
    base = max(pool, key=lambda v: singles[v])
    for a in sys.argv[3:]:  # 12-06 H-RAWFUSE: a base fixed before any number
        if a.startswith("--base="):
            base = a.split("=", 1)[1]
            assert base in pool, base
    print("tune v4 of each", singles, "base", base, flush=True)
    F2.NBS = tuple(v for v in pool if v != base)
    steps = F2.choose(lists[base], {v: lists[v] for v in F2.NBS}, tune)
    res = dict(pool=pool, base=base, tune_singles=singles, steps=steps,
               n=len(rows), tune=len(tune), hold=len(hold))
    if not tune_only:
        fused = F2.apply(lists[base], lists, steps)
        res["first_moves_all"] = first_moves(fused, lists[base], rows)
        res["hold_vs_base"] = c = F2.compare(fused, lists[base], hold)
        ok_a = c["diff"] > 2 * c["se"]
        ok_b = all(x["diff"] >= -2 * x["se"] for x in c["sets"].values())
        res["pass"] = dict(a=ok_a, b=ok_b, both=bool(ok_a and ok_b))
        if "n520" in pool:
            res["hold_vs_n520"] = F2.compare(fused, lists["n520"], hold)
            res["all_vs_n520"] = F2.compare(fused, lists["n520"], rows)
            res["singles_all_vs_n520"] = {
                v: F2.compare(lists[v], lists["n520"], rows)
                for v in pool if v != "n520"}
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "steps"}, indent=1))


if __name__ == "__main__":
    main()
