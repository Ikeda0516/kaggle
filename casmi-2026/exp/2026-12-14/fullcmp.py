"""12-13 Task 1 (PLAN.md H-NOSTRATFULL): the finals as a whole in the box: each chain's list after its own stages and the Kaggle netlib cell,
side by side: MRR per set, paired differences with SE, and how often rank 1 / the top 5 differ (the hedge).

  $PY exp/2026-12-14/fullcmp.py lists [SETS=np3,ev250] TAG ...       (DL-BoxII) K/work/endgame/full/<TAG>@<set>.csv by tools/netlib_cell.run
  $PY exp/2026-12-14/fullcmp.py base RR.json TAG ...          add the plain chains' reciprocal ranks (no netlib) "<TAG>" to RR.json
  $PY exp/2026-12-14/fullcmp.py read OUT.json RR.json TAG ... the table over the tags (the first one is the reference) and, for
                                                          exp/2026-12-12/medal_mc2.py, the reciprocal ranks "<TAG>+netlib" added to rrdump
extd and pubex act on the hidden test only (the examples' structures ARE ev250's answers), so they are not in these lists.
Tests: tests/test_fullcmp.py."""

import json
import sys
from pathlib import Path

PATHS = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09", "exp/2026-12-11", "exp/2026-12-12"]
OUT = Path.home() / "kg/casmi/work/endgame/full"
RR0 = Path.home() / "kg/casmi/work/endgame/rrdump_1212.json"


def mismatch(a, b, keys):
    """{first, top5_set, top5_order}: the share of keys where rank 1, the set of the first five and their order differ."""
    n = max(len(keys), 1)
    f = sum((a[k] or [None])[0] != (b[k] or [None])[0] for k in keys)
    s = sum(set(a[k][:5]) != set(b[k][:5]) for k in keys)
    o = sum(list(a[k][:5]) != list(b[k][:5]) for k in keys)
    return dict(n=len(keys), first=f, first_share=round(f / n, 4), top5_set_share=round(s / n, 4), top5_order_share=round(o / n, 4))


def right_alone(a, b, ans, keys):
    """rank 1 right in a only / in b only / in both, among keys"""
    x = [((a[k] or [None])[0] == ans[k], (b[k] or [None])[0] == ans[k]) for k in keys]
    return dict(a_only=sum(p and not q for p, q in x), b_only=sum(q and not p for p, q in x), both=sum(p and q for p, q in x))


def wanted(names, only):
    """the sets to make: all, or those of the box sets named in `only` (ev250 stands for its two versions)"""
    return [s for s in names if only is None or ("ev250" if s.startswith("ev250") else s) in only]


def make(tags, only=None):
    import netlib as N  # noqa: PLC0415
    import netlib_cell as L  # noqa: PLC0415
    from neglib import EV_DROP  # noqa: PLC0415
    from netprop_chain import libs_of  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    OUT.mkdir(parents=True, exist_ok=True)
    rows, evm = N.box_rows(), sorted(answers_of("ev250"))
    for tag in tags:
        for s in wanted((*N.BOX, *N.EVS), only):
            f = OUT / f"{tag}@{s}.csv"
            if f.is_file():
                continue
            comp = "ev250" if s.startswith("ev250") else s
            mols = evm if comp == "ev250" else [r[1] for r in rows if r[0] == s]
            tmp = f.with_suffix(".tmp")
            info = L.run(N.OWN / f"{tag}@{comp}" / "submission.csv", N.BASE / "in" / f"{comp}_comp" / "test.parquet", libs_of(s), tmp,
                         mols=mols, drop=EV_DROP.get(s, ()), dev="cuda")
            if info["analogs"] != "on":
                raise SystemExit(f"{tag} {s}: {info}")
            tmp.replace(f)
            print(tag, s, info, flush=True)


def read(out, rr_out, tags):
    import numpy as np  # noqa: PLC0415

    import fuse2 as F2  # noqa: PLC0415
    import netlib as N  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from neglib import rr_of  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    import allnb_hold as H  # noqa: PLC0415

    rows, ev = N.box_rows(), answers_of("ev250")
    evm, ans = sorted(ev), {(r[0], r[1]): r[3] for r in rows}
    box, evs = {}, {}
    for t in tags:
        box[t], evs[t] = {}, {}
        for s in N.BOX:
            mols = [r[1] for r in rows if r[0] == s]
            g = E.key_lists(OUT / f"{t}@{s}.csv", mols)
            box[t] |= {(s, m): g.get(m, []) for m in mols}
        for s in N.EVS:
            g = E.key_lists(OUT / f"{t}@{s}.csv", evm)
            evs[t][s] = {m: g.get(m, []) for m in evm}
    w, _ = H.weights(rows)
    keys = [(r[0], r[1]) for r in rows]
    res = dict(n=len(rows), mrr={}, pairs={})
    for t in tags:
        rr = np.array([rr_of(box[t][k], ans[k]) for k in keys])
        res["mrr"][t] = dict(v4=round(float(w @ rr), 5), plain=round(float(rr.mean()), 5),
                             **{s: round(float(np.mean([x for x, k in zip(rr, keys) if k[0] == s])), 5) for s in N.BOX},
                             **{e: round(float(np.mean([rr_of(evs[t][e][m], ev[m]) for m in evm])), 5) for e in N.EVS})
    for i, a in enumerate(tags):
        for b in tags[i + 1:]:
            p = dict(box=F2.compare(box[a], box[b], rows), differ=mismatch(box[a], box[b], keys),
                     differ_np=mismatch(box[a], box[b], [k for k in keys if k[0].startswith("np")]),
                     rank1=right_alone(box[a], box[b], ans, keys))
            for e in N.EVS:
                p[e] = paired([rr_of(evs[a][e][m], ev[m]) for m in evm], [rr_of(evs[b][e][m], ev[m]) for m in evm])
                p[e]["differ"] = mismatch(evs[a][e], evs[b][e], evm)
            res["pairs"][f"{a} - {b}"] = p
    Path(out).write_text(json.dumps(res, indent=1))
    old = json.loads(RR0.read_text())
    for r in old:
        for t in tags:
            if r["set"] == "ev250":
                r["rr"][t + "+netlib"] = rr_of(evs[t]["ev250x"][r["mol"]], ev[r["mol"]])
            elif (r["set"], r["mol"]) in box[t]:
                r["rr"][t + "+netlib"] = rr_of(box[t][(r["set"], r["mol"])], ans[(r["set"], r["mol"])])
    Path(rr_out).write_text(json.dumps(old))
    print(json.dumps(res["mrr"], indent=1))
    for k, p in res["pairs"].items():
        print(k, "| box", p["box"]["diff"], "+-", p["box"]["se"], f"({p['box']['better']}/{p['box']['worse']})", {s: (v["diff"], v["se"]) for s, v in p["box"]["sets"].items()},
              "| ev", [(round(p[e]["diff"], 4), round(p[e]["se"], 4)) for e in N.EVS], "| differ", p["differ"], "| rank1", p["rank1"])


def base(rr_out, tags):
    import netlib as N  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from neglib import rr_of  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    rows, ev = N.box_rows(), answers_of("ev250")
    ans = {(r[0], r[1]): r[3] for r in rows} | {("ev250", m): a for m, a in ev.items()}
    old = json.loads(Path(rr_out).read_text())
    for t in tags:
        got = {}
        for s in (*N.BOX, "ev250"):
            mols = sorted(m for x, m in ans if x == s)
            got |= {(s, m): g for m, g in E.key_lists(N.OWN / f"{t}@{s}" / "submission.csv", mols).items()}
        diff = n = 0
        for r in old:
            k = (r["set"], r["mol"])
            if k in ans:
                v = rr_of(got.get(k, []), ans[k])
                n += 1
                diff += t in r["rr"] and abs(r["rr"][t] - v) > 1e-9
                r["rr"].setdefault(t, v)
        print(t, "molecules", n, "differ from what the file already had", diff)
    Path(rr_out).write_text(json.dumps(old))


if __name__ == "__main__":
    sys.path[:0] = PATHS
    if sys.argv[1] == "lists":
        sets = [a.split("=", 1)[1].split(",") for a in sys.argv[2:] if a.startswith("SETS=")]
        make([a for a in sys.argv[2:] if not a.startswith("SETS=")], sets[0] if sets else None)
    elif sys.argv[1] == "read":
        read(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "base":
        base(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
