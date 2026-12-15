"""H-FUSE2 (PLAN.md 12-04): public notebooks without b134 fused into p5d1.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib):
    python exp/2026-12-04/fuse2.py OUT.json            # the registered run
    python exp/2026-12-04/fuse2.py OUT.json --tune     # the choice only (no hold)

Every list was made in the same box: the base is p5d1 from
exp/2026-12-04/box_nb.py, the others are the screening's submissions. The
choice sees only the tune half (chem.half of the answer key); hold is read
once. Rules, written before any hold number was seen: PLAN.md H-FUSE2.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "exp/2026-12-03")
sys.path.insert(0, "exp/2026-12-04")

import allnb_hold as H  # noqa: E402
import sameenv as E  # noqa: E402
from casmi import allnb  # noqa: E402
from casmi.lab import chem  # noqa: E402

NBS = ("a076", "a090", "a091", "a096", "a097", "b117", "b118", "b120",
       "b125", "b128", "b135", "b140", "b141")
MOST, STEP, SET_DROP = 3, 0.002, 0.005
B134_DATA = {"ahmedberatozer/casmi26-fpnet-full1",
             "ahmedberatozer/casmi26-v2-pool",
             "ahmedberatozer/casmi26-v3-models",
             "ahmedberatozer/casmi26-v4b-models"}


def load(with_n520):
    """Return rows, the base, the others and n520 (or None) by (set, mol)."""
    rows, base, seen = [], {}, set()
    lists = {n: {} for n in NBS}
    n520 = {} if with_n520 else None
    for s in H.SETS:
        src = E.sources(s)
        if "p5d1mix" not in src:
            raise SystemExit(f"{s}: no p5d1 list from the box yet")
        ans, grp = H.answers(s), H.pack_lists(s)[2]
        mols = sorted(m for m in ans if grp.get(m) in H.SHARE)
        b = E.key_lists(src["p5d1mix"], mols)
        for n in NBS:
            x = E.key_lists(H.ROOT / "subs" / f"{n}@{s}.csv", mols)
            for m in mols:
                lists[n][(s, m)] = [k for k in x.get(m, []) if k]
        if n520 is not None:
            if "n520" not in src:
                n520 = None
            else:
                x = E.key_lists(src["n520"], mols)
                n520 |= {(s, m): x.get(m, []) for m in mols}
        for m in mols:
            if (ans[m], grp[m]) in seen:
                continue
            seen.add((ans[m], grp[m]))
            rows.append((s, m, grp[m], ans[m]))
            base[(s, m)] = b.get(m, [])
        print(s, len(mols), "p5d1", src["p5d1mix"].relative_to(H.ROOT),
              flush=True)
    return rows, base, lists, n520


def per_set(lists, rows):
    """Return {set: mean RR}."""
    out = {}
    for s in H.SETS:
        sub = [r for r in rows if r[0] == s]
        out[s] = float(H.rr_of(lists, sub).mean()) if sub else 0.0
    return out


def choose(base, lists, tune):
    """Return the greedy steps chosen on tune."""
    wt, _ = H.weights(tune)
    keys = [(r[0], r[1]) for r in tune]
    now = {k: base[k] for k in keys}
    level, sets_now = float(wt @ H.rr_of(now, tune)), per_set(now, tune)
    steps, left = [], list(NBS)
    print("tune p5d1 v4", round(level, 5), flush=True)
    while left and len(steps) < MOST:
        best = None
        for n in left:
            other = {k: lists[n][k] for k in keys}
            for k, w in allnb.GRID:
                f = allnb.fuse(now, other, k, w)
                v = float(wt @ H.rr_of(f, tune))
                if best is not None and v <= best[0] + 1e-12:
                    continue
                sets_f = per_set(f, tune)
                if min(sets_f[s] - sets_now[s] for s in H.SETS) < -SET_DROP:
                    continue
                best = (v, n, k, w, f, sets_f)
        if best is None or best[0] - level < STEP:
            break
        v, n, k, w, now, sets_now = best
        steps.append(dict(add=n, k=k, w=w, tune_v4=round(v, 5),
                          gain=round(v - level, 5),
                          tune_sets={s: round(x, 4) for s, x in sets_now.items()}))
        print("step", json.dumps(steps[-1]), flush=True)
        level = v
        left.remove(n)
    return steps


def apply(base, lists, steps):
    """Return the base with the chosen fusions, every key."""
    now = dict(base)
    for st in steps:
        now = allnb.fuse(now, lists[st["add"]], st["k"], st["w"])
    return now


def compare(a_lists, b_lists, rows):
    """Return the v4 difference a - b with its SE and the per-set ones."""
    w, parts = H.weights(rows)
    d = H.rr_of(a_lists, rows) - H.rr_of(b_lists, rows)
    out = dict(diff=round(float(w @ d), 5),
               se=round(H.boot_se(d, parts, w), 5),
               better=int((d > 0).sum()), worse=int((d < 0).sum()),
               sets={})
    for s in H.SETS:
        ix = [i for i, r in enumerate(rows) if r[0] == s]
        x = d[ix]
        out["sets"][s] = dict(n=len(ix), diff=round(float(x.mean()), 5),
                              se=round(float(x.std(ddof=1) / np.sqrt(len(x))), 5))
    return out


def family(steps):
    """Return the chosen notebooks that read b134's model datasets."""
    out = {}
    for st in steps:
        meta = json.loads((H.ROOT / "nb" / st["add"] / "meta.json").read_text())
        out[st["add"]] = sorted(set(meta.get("data", [])) & B134_DATA)
    return out


def main():
    """Write the numbers."""
    out_path, tune_only = Path(sys.argv[1]), "--tune" in sys.argv[2:]
    rows, base, lists, n520 = load(with_n520=not tune_only)
    half = [chem.half(r[3]) for r in rows]
    tune = [r for r, h in zip(rows, half, strict=True) if h == 0]
    hold = [r for r, h in zip(rows, half, strict=True) if h == 1]
    steps = choose(base, lists, tune)
    res = dict(n=len(rows), tune=len(tune), hold=len(hold), steps=steps,
               family=family(steps))
    if not tune_only:
        fused = apply(base, lists, steps)
        res["hold_vs_p5d1"] = c = compare(fused, base, hold)
        ok_a = c["diff"] > 2 * c["se"]
        ok_b = all(x["diff"] >= -2 * x["se"] for x in c["sets"].values())
        res["pass"] = dict(a=ok_a, b=ok_b, both=bool(ok_a and ok_b))
        if n520 is not None:
            res["hold_vs_n520"] = compare(fused, n520, hold)
            res["all_vs_n520"] = compare(fused, n520, rows)
            res["p5d1_all_vs_n520"] = compare(base, n520, rows)
        else:
            res["vs_n520"] = "missing: n520 is not in the box for every set yet"
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "steps"}, indent=1))


if __name__ == "__main__":
    main()
