"""12-13 H-FINE stage 0 (PLAN.md): do accurate masses hold more isomer information than the 0.2 Da bins of tools/pcfwd.py?

  $PY exp/2026-12-13/fine_oracle.py OUT.json [N=20000]     (DL-BoxII, cwd ~/casmi, PYTHONPATH as exp/2026-12-09/isobound.py; CPU)
The triplets of isobound.train_cmd (q, r1 = another spectrum of the same structure, r2 = a spectrum of an isomer, the same adduct,
instrument family and energy). Share of triplets with cos(q, r1) > cos(q, r2), by the way two spectra are compared: 0.2 Da bins, or
matched peaks within a tolerance. Look-alikes: cos(r1, r2) >= 0.8 in 0.2 Da bins, the same set for every way. Tests: tests/test_fine_oracle.py."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-09"))
import isobound as I  # noqa: E402

TOLS = (0.02, 0.01, 0.005)


def peaks(mz, it):
    ok = (mz > 0) & (it > 0)
    mz, it = np.asarray(mz[ok], np.float64), np.asarray(it[ok], np.float64)
    o = np.argsort(mz, kind="stable")
    return mz[o], it[o] / (np.linalg.norm(it) + 1e-12)


def tcos(a, b, tol):
    """cosine with a greedy one-to-one match of peaks within tol Da (the largest products first)"""
    (ma, wa), (mb, wb) = a, b
    if not len(ma) or not len(mb):
        return 0.0
    lo, hi = np.searchsorted(mb, ma - tol), np.searchsorted(mb, ma + tol, "right")
    n = hi - lo
    if not n.sum():
        return 0.0
    i = np.repeat(np.arange(len(ma)), n)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi, strict=True)])
    p = wa[i] * wb[j]
    ua, ub, s = set(), set(), 0.0
    for k in np.argsort(-p, kind="stable"):
        if i[k] not in ua and j[k] not in ub:
            ua.add(i[k])
            ub.add(j[k])
            s += p[k]
    return float(s)


def rows_of(n):
    import pandas as pd  # noqa: PLC0415
    import pcfwd as P  # noqa: PLC0415

    D = P.D
    Z, M = np.load(f"{D}/specs64.npz"), np.load(f"{D}/train_meta.npz")
    MZ, IT, NPK = Z["mz"], Z["it"], Z["npk"]
    struct, adduct, instr, ce = (M[k] for k in ("struct", "adduct", "instr", "ce"))
    st = pd.read_parquet(f"{D}/structs.parquet", columns=["ik14c", "formula"])
    ex = st.ik14c.isin(set(json.loads((Path(D) / "pc/box_answers.json").read_text()))).values
    val = P.val_struct(st.ik14c.values, 0.02) & ~ex
    ok = (adduct >= 0) & (NPK >= 3) & ~ex[struct]
    idx = np.where(ok)[0]
    group = adduct[idx].astype(np.int64) * 8 + instr[idx].astype(np.int64)
    trip = I.triplets(struct[idx], group, ce[idx].astype(np.float64), pd.factorize(st.formula.values)[0], val, np.random.default_rng(0), n)
    return [(idx[q], idx[a], idx[b], int(struct[idx[q]])) for q, a, b, _ in trip], MZ, IT, instr


def share(rows, way):
    w = [r[way][0] > r[way][1] for r in rows]
    t = [r[way][0] == r[way][1] for r in rows]
    s = np.array(w, float) + 0.5 * np.array(t, float)
    by = {}
    for r, v in zip(rows, s, strict=True):
        by.setdefault(r["s"], []).append(v)
    g = np.array([np.mean(v) for v in by.values()])
    return dict(share=round(float(s.mean()), 4), se=round(float(g.std() / np.sqrt(len(g))), 4))


def main():
    out, opt = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    trip, MZ, IT, instr = rows_of(int(opt.get("N", 20000)))
    print("triplets", len(trip), flush=True)
    B, K, rows = {}, {}, []
    for q, a, b, s in trip:
        for i in (q, a, b):
            if i not in B:
                B[i], K[i] = I.binned(MZ[i], IT[i]), peaks(MZ[i], IT[i])
        r = dict(s=s, tims=int(instr[q]) == 0, alike=I.bcos(B[a], B[b]))
        r["bin0.2"] = (I.bcos(B[q], B[a]), I.bcos(B[q], B[b]))
        for t in TOLS:
            r[f"tol{t}"] = (tcos(K[q], K[a], t), tcos(K[q], K[b], t))
        r["pair"] = tcos(K[a], K[b], 0.01)
        rows.append(r)
    res = {}
    for name, sel in (("all", rows), ("tims", [r for r in rows if r["tims"]]), ("alike", [r for r in rows if r["alike"] >= 0.8]),
                      ("alike_tims", [r for r in rows if r["alike"] >= 0.8 and r["tims"]]), ("alike_0.95", [r for r in rows if r["alike"] >= 0.95])):
        if sel:
            res[name] = dict(n=len(sel), structures=len({r["s"] for r in sel}), pair_median_bin=round(float(np.median([r["alike"] for r in sel])), 3),
                             pair_median_fine=round(float(np.median([r["pair"] for r in sel])), 3), **{w: share(sel, w) for w in ("bin0.2", *(f"tol{t}" for t in TOLS))})
        print(name, json.dumps(res.get(name)), flush=True)
    res["gate"] = bool(res["alike"]["tol0.01"]["share"] >= res["alike"]["bin0.2"]["share"] + 0.03)
    Path(out).write_text(json.dumps(res, indent=1))
    print("gate", res["gate"])


if __name__ == "__main__":
    main()
