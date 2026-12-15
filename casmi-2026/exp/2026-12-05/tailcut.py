"""H-TAILCUT (PLAN.md 12-05): where to cut v214's tail, by Trust CV v4.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools):
    python exp/2026-12-05/tailcut.py OUT.json [TAG]     (TAG default n522snap)

Reads own/TAG@SET/snap_cNN.csv, submission.csv and neural_ours.parquet of
the four sets (box runs of exp/2026-12-05/snapnb.py's notebook). Every list
gets the P5 drop with the same run's neural_ours (exp/2026-12-04/p5off.py's
child, limits on). The list at a cut k is the last snapshot at or before
cell k. The reference is the run's final list with the P5 drop. The cut
is chosen on the tune half only (the best tune v4, at least STEP above
the reference); hold is read once for it: (a) diff > +2 SE, (b) no set
below -2 SE. The lists without the P5 drop are reported for reading.
Untrusted files are turned into keys by the screening's child process.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "exp/2026-12-03")
sys.path.insert(0, "exp/2026-12-04")

STEP = 0.002
SNAP = re.compile(r"snap_c(\d{2,3})\.csv")


def snapshots(d):
    """Return {cell index: path} of a run directory."""
    out = {}
    for p in Path(d).iterdir():
        m = SNAP.fullmatch(p.name)
        if m and p.is_file() and not p.is_symlink():
            out[int(m.group(1))] = p
    return out


def at_or_before(snaps, k):
    """Return the snapshot of the last cell <= k, or None."""
    ks = [i for i in snaps if i <= k]
    return snaps[max(ks)] if ks else None


def choose(scores, ref, step):
    """Return the cut with the best tune score >= ref + step (a tie keeps the later cut)."""
    best = None
    for k in sorted(scores):
        if scores[k] >= ref + step and (best is None or scores[k] >= scores[best]):
            best = k
    return best


def p5(sub, ours, out):
    """Write the P5 drop of sub (p5off.py's child) unless it exists."""
    if out.is_file():
        return out
    cmd = [sys.executable, "exp/2026-12-04/p5off.py", "--child", str(sub),
           str(ours), str(out)]
    subprocess.run(cmd, timeout=1900, check=True)
    return out


def main():
    """Write the numbers."""
    import allnb_hold as H
    import fuse2 as F2
    import sameenv as E
    from casmi.lab import chem

    out_path = Path(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else "n522snap"
    rows, seen, raw, dropped, cuts = [], set(), {}, {}, set()
    per_set = {}
    for s in H.SETS:
        d = E.OWN / f"{tag}@{s}"
        snaps = snapshots(d)
        final, ours = d / "submission.csv", d / "neural_ours.parquet"
        for f in (final, ours):
            if not f.is_file() or f.is_symlink():
                raise SystemExit(f"missing: {f}")
        per_set[s] = snaps
        cuts |= set(snaps)
        ans, grp = H.answers(s), H.pack_lists(s)[2]
        mols = sorted(m for m in ans if grp.get(m) in H.SHARE)
        files = {"final": final} | {k: p for k, p in snaps.items()}
        for name, f in files.items():
            x = E.key_lists(f, mols)
            raw.setdefault(name, {}).update({(s, m): x.get(m, []) for m in mols})
            y = E.key_lists(p5(f, ours, d / f"p5_{f.name}"), mols)
            dropped.setdefault(name, {}).update(
                {(s, m): y.get(m, []) for m in mols})
        for m in mols:
            if (ans[m], grp[m]) not in seen:
                seen.add((ans[m], grp[m]))
                rows.append((s, m, grp[m], ans[m]))
        print(s, len(mols), "snapshots", sorted(snaps), flush=True)

    def at_cut(lists, k):
        out = {}
        for s in H.SETS:
            p = at_or_before(per_set[s], k)
            src = lists[int(SNAP.fullmatch(p.name).group(1))] if p else None
            if src is None:
                return None
            out |= {key: v for key, v in src.items() if key[0] == s}
        return out

    half = [chem.half(r[3]) for r in rows]
    tune = [r for r, h in zip(rows, half, strict=True) if h == 0]
    hold = [r for r, h in zip(rows, half, strict=True) if h == 1]
    wt, _ = H.weights(tune)
    ref = dropped["final"]
    ref_tune = float(wt @ H.rr_of(ref, tune))
    cand = {k: at_cut(dropped, k) for k in sorted(cuts)}
    cand = {k: v for k, v in cand.items() if v is not None}
    tune_v4 = {k: round(float(wt @ H.rr_of(v, tune)), 5) for k, v in cand.items()}
    k = choose(tune_v4, ref_tune, STEP)
    res = dict(tag=tag, n=len(rows), tune=len(tune), hold=len(hold),
               snapshots={s: sorted(v) for s, v in per_set.items()},
               ref_tune=round(ref_tune, 5), tune_v4=tune_v4, chosen=k)
    if k is not None:
        c = F2.compare(cand[k], ref, hold)
        ok_a = c["diff"] > 2 * c["se"]
        ok_b = all(x["diff"] >= -2 * x["se"] for x in c["sets"].values())
        res["hold_vs_ref"] = c
        res["pass"] = dict(a=ok_a, b=ok_b, both=bool(ok_a and ok_b))
    else:
        res["pass"] = dict(a=False, b=False, both=False,
                           why=f"no cut {STEP} above the reference on tune")
    # for reading only (not the choice): every cut on all rows
    res["all_p5_vs_ref"] = {k2: F2.compare(v, ref, rows) for k2, v in cand.items()}
    rcut = {k2: at_cut(raw, k2) for k2 in sorted(cuts)}
    res["all_raw_vs_rawfinal"] = {k2: F2.compare(v, raw["final"], rows)
                                  for k2, v in rcut.items() if v is not None}
    res["p5final_vs_rawfinal"] = F2.compare(ref, raw["final"], rows)
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps({x: res[x] for x in ("snapshots", "ref_tune", "tune_v4",
                                          "chosen", "pass")}, indent=1))
    for k2, c in res["all_p5_vs_ref"].items():
        print("P5 cut", k2, c["diff"], c["se"], c["better"], c["worse"])
    for k2, c in res["all_raw_vs_rawfinal"].items():
        print("raw cut", k2, c["diff"], c["se"], c["better"], c["worse"])


if __name__ == "__main__":
    main()
