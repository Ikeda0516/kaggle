"""H-STACKFUSE (PLAN.md 12-04 07:30): stack1 then the b134 fusion, on hold.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib):
    python exp/2026-12-04/stack_b134_hold.py OUT.json

S = the frozen q00075 stack's order (the lab's saved model scores,
stack.rescore; ties by the pack's order as onenb.orders), in key space.
S+b = allnb.fuse(S, b134, 5, 1.6). P = p5d1 (own_p5), P+b. Hold half of
np2b2f, np3, nk2f, nkf with the v4 weights of exp/2026-12-03/allnb_hold.py.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
sys.path.insert(0, "exp/2026-12-03")

import allnb_hold as ah  # noqa: E402
from casmi import allnb  # noqa: E402
from casmi.lab import chem, cvset, stack  # noqa: E402

RUNS = Path("/var/tmp/casmi_base/ranklab/runs")
RUN = "q00075"
K, W = 5, 1.6


def stack_lists(s, saved):
    """Return {molecule: keys} of the stack's order on a set."""
    sets = cvset.Sets(ah.PACK, [s])
    z = np.load(ah.PACK / f"{s}.npz")
    models = {i: np.load(RUNS / i / "scores.npz")[s] for i in saved["models"]}
    sc = stack.rescore(saved, sets, models).cpu().numpy()
    out = {}
    for r, m in enumerate(z["m_id"]):
        rows = np.flatnonzero(z["c_mol"] == r)
        pos = sets.c_pos[rows]
        v = sc[r, pos]
        keep = np.isfinite(v)
        if keep.any():
            idx = rows[keep][np.lexsort((pos[keep], -v[keep]))]
            out[str(m)] = list(dict.fromkeys(str(k) for k in z["c_key"][idx]))[:allnb.TOP]
    return out


def main():
    """Write the numbers."""
    out_path = Path(sys.argv[1])
    saved = stack.load(RUNS / RUN)
    r = allnb.Runner(ah.ROOT, ah.ROOT.parent, ah.CHAIN, Path("oof"), "0")
    rows, P, S, B = [], {}, {}, {}
    seen = set()
    for s in ah.SETS:
        _, bp, grp = ah.pack_lists(s)
        st = stack_lists(s, saved)
        ans = ah.answers(s)
        ids = sorted(set(bp) & set(ans))
        x = r.lists(ah.ROOT / "subs" / f"b134@{s}.csv", ids)
        if x is None:
            raise SystemExit(f"b134@{s}: unreadable")
        miss = 0
        for m in ids:
            a = ans[m]
            if (a, grp[m]) in seen:
                continue
            seen.add((a, grp[m]))
            rows.append((s, m, grp[m], a))
            P[(s, m)] = bp[m]
            if m not in st:
                miss += 1
            S[(s, m)] = st.get(m, bp[m])
            B[(s, m)] = [k for k in x.get(m, []) if k]
        print(s, "molecules", len(ids), "stack missing", miss, flush=True)
    half = np.array([chem.half(x[3]) for x in rows])
    hold = [x for x, h in zip(rows, half, strict=True) if h == 1]
    tune = [x for x, h in zip(rows, half, strict=True) if h == 0]
    wh, parts = ah.weights(hold)
    wt, _ = ah.weights(tune)
    lists = dict(P=P, S=S, Pb=ah.fused(P, B, K, W), Sb=ah.fused(S, B, K, W))
    rr = {n: ah.rr_of(v, hold) for n, v in lists.items()}
    res = dict(n_hold=len(hold), mrr_v4={n: float(wh @ v) for n, v in rr.items()})

    def cmp(a, b):
        d = rr[a] - rr[b]
        by = {}
        for s in ah.SETS:
            ix = [i for i, x in enumerate(hold) if x[0] == s]
            by[s] = dict(n=len(ix), mean=float(d[ix].mean()))
        return dict(diff=float(wh @ d), se=ah.boot_se(d, parts, wh),
                    up=int((d > 0).sum()), down=int((d < 0).sum()), by_set=by)

    for a, b in (("Sb", "S"), ("Sb", "Pb"), ("S", "P"), ("Pb", "P"), ("Sb", "P")):
        res[f"{a}-{b}"] = cmp(a, b)
        print(a, "-", b, json.dumps({k: v for k, v in res[f"{a}-{b}"].items() if k != "by_set"}), flush=True)
    # report only: (k, w) re-chosen on tune with S as the base
    best, pick = -1.0, (None, None)
    for k, w in [(None, None)] + allnb.GRID:
        f = S if k is None else ah.fused(S, B, k, w)
        v = float(wt @ ah.rr_of(f, tune))
        if v > best + 1e-9:
            best, pick = v, (k, w)
    k, w = pick
    f = S if k is None else ah.fused(S, B, k, w)
    d = ah.rr_of(f, hold) - rr["S"]
    res["report_S_retuned"] = dict(k=k, w=w, diff=float(wh @ d),
                                   se=ah.boot_se(d, parts, wh))
    print("retuned", json.dumps(res["report_S_retuned"]), flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
