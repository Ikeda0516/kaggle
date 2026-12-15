"""11-16 judge of H-FP4 (PLAN.md, registered before any full-data result): a candidate window that fits timsTOF's real accuracy.
  W = the 99% point of |ppm - b| over train's timsTOF molecules that are no query (A, B, C) and no validation structure (b = their median
  signed error; positive mode corrected by -0.000548 Da like the queries). Never taken from the queries' answers.
  Ranking: candidates with |ppm - b| <= W in LL order, then the rest of the 10 ppm window in LL order; against LL order over the 10 ppm window.
  d = 0.45 * (MRR_narrow - MRR_wide) over A and C pooled; mu = tau^2/(tau^2+s^2) d, tau 0.005; adopt mu > 0. B is recorded only (not timsTOF).
Run: tools/dock.sh run python exp/2026-11-16/judge_fp4.py TAG ...   (fingerprint tags: pred_*.npz; contrastive tags: cand_*.npz)"""

import argparse, json, os, sys, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import fpmodel as F

D = "/home/yuma/kg/casmi/work"
TAU = 0.005


def tims_window():
    """(b, W, n) from train's timsTOF molecules outside every query set and the validation split"""
    f = "oof/tims_window.json"
    if os.path.exists(f):
        r = json.load(open(f))
        return r["b"], r["W"], r["n"]
    m = np.load(f"{D}/train_meta.npz")
    Z = np.load(f"{D}/specs64.npz")
    st = pd.read_parquet(f"{D}/structs.parquet")
    key = st.ik14c.values
    q = (
        set(pd.read_parquet(f"{D}/cv/queries_A.parquet").ik14c)
        | set(pd.read_parquet(f"{D}/cv/queries_B.parquet").ik14c)
        | set(pd.read_parquet(f"{D}/cv/structs_C.parquet").ik14c)
    )
    bad = np.isin(key, list(q)) | F.val_struct(key)
    M = F.neutral_masses(Z["prec"].astype(np.float64), m["adduct"])
    M[m["mode"] == 0] -= F.MCORR
    ok = (
        (m["instr"] == 0)
        & (m["adduct"] >= 0)
        & np.isfinite(M)
        & ~bad[m["struct"]]
    )
    g = (
        pd.DataFrame({"s": m["struct"][ok], "M": M[ok]})
        .groupby("s")
        .M.median()
    )
    T = st.mass.values[g.index.values]
    ppm = (g.values - T) / T * 1e6
    ppm = ppm[np.abs(ppm) < 50]  # a wrong adduct label is not a mass error
    b = float(np.median(ppm))
    W = float(np.quantile(np.abs(ppm - b), 0.99))
    r = dict(
        b=b,
        W=W,
        n=int(len(ppm)),
        q50=float(np.median(np.abs(ppm - b))),
        q95=float(np.quantile(np.abs(ppm - b), 0.95)),
    )
    json.dump(r, open(f, "w"))
    print("train timsTOF molecules:", r)
    return b, W, len(ppm)


def rr_of(keys_sorted, key):
    h = np.where(keys_sorted[:25] == key)[0]
    return 1.0 / (h[0] + 1) if len(h) else 0.0


def run(tag, b, W):
    st = pd.read_parquet(f"{D}/structs.parquet")
    sc = pd.read_parquet(f"{D}/cv/structs_C.parquet")
    nT = len(st)
    keys = np.concatenate([st.ik14c.values, sc.ik14c.values]).astype(str)
    mass = np.concatenate([st.mass.values, sc.mass.values])
    out = {}
    cl = os.path.exists(f"{D}/fp/{tag}/cand_A.npz")
    if not cl:
        try:
            fpn = json.load(open(f"{D}/fp/{tag}/args.json")).get(
                "fp", "morgan2"
            )
        except (OSError, ValueError):
            fpn = "morgan2"
        FP = np.concatenate(
            [
                np.load(f"{D}/{F.FPFILES[fpn]}"),
                np.load(f"{D}/cv/fp_C_{fpn}.npy"),
            ]
        )
    for name in ("A", "B", "C"):
        rows = []
        if cl:
            z = np.load(f"{D}/fp/{tag}/cand_{name}.npz", allow_pickle=False)
            it = (
                (
                    m,
                    k,
                    M,
                    z["row"][z["off"][i] : z["off"][i + 1]],
                    z["score"][z["off"][i] : z["off"][i + 1]],
                )
                for i, (m, k, M) in enumerate(
                    zip(z["mol"], z["key"], z["mass"])
                )
            )
        else:
            z = np.load(f"{D}/fp/{tag}/pred_{name}.npz", allow_pickle=False)
            n = len(mass) if name == "C" else nT
            order = np.argsort(mass[:n], kind="stable")
            ms = mass[:n][order]

            def gen():
                for m, k, M, p in zip(
                    z["mol"], z["key"], z["mass"], z["prob"]
                ):
                    if not np.isfinite(M):
                        yield m, k, M, np.zeros(0, int), np.zeros(0)
                        continue
                    tol = max(M * 1e-5, 0.003)
                    a, e = np.searchsorted(ms, [M - tol, M + tol])
                    c = order[a:e]
                    yield (
                        m,
                        k,
                        M,
                        c,
                        (
                            F.loglik_scores(
                                p,
                                np.unpackbits(FP[c], axis=1).astype(
                                    np.float32
                                ),
                            )
                            if len(c)
                            else np.zeros(0)
                        ),
                    )

            it = gen()
        for m, k, M, c, s in it:
            if len(c) == 0:
                rows.append((m, 0.0, 0.0))
                continue
            inside = np.abs((mass[c] - M) / M * 1e6 - b) <= W
            o1 = np.argsort(-s, kind="stable")
            o2 = np.lexsort(
                (-s, ~inside)
            )  # inside first, each part by the score
            rows.append((m, rr_of(keys[c[o1]], k), rr_of(keys[c[o2]], k)))
        out[name] = pd.DataFrame(
            rows, columns=["mol", "rr_wide", "rr_narrow"]
        ).set_index("mol")
    ac = pd.concat([out["A"], out["C"]])
    x = (0.45 * (ac.rr_narrow - ac.rr_wide)).values
    rng = np.random.default_rng(0)
    s = float(
        np.std(
            [x[rng.integers(0, len(x), len(x))].mean() for _ in range(1000)]
        )
    )
    d = float(x.mean())
    mu = TAU**2 / (TAU**2 + s**2) * d
    for name, df in out.items():
        df.reset_index().to_parquet(
            f"oof/fp4_{tag}_{name}_S2.parquet", index=False
        )
    return dict(
        tag=tag,
        A_wide=out["A"].rr_wide.mean(),
        A_narrow=out["A"].rr_narrow.mean(),
        C_wide=out["C"].rr_wide.mean(),
        C_narrow=out["C"].rr_narrow.mean(),
        B_wide=out["B"].rr_wide.mean(),
        B_narrow=out["B"].rr_narrow.mean(),
        d_main=d,
        se=s,
        mu=mu,
        adopt=bool(mu > 0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*")
    a = ap.parse_args()
    b, W, n = tims_window()
    rows = []
    print(
        f"window from train timsTOF ({n} molecules): b {b:+.3f} ppm, W {W:.3f} ppm"
    )
    for t in a.tags:
        try:
            rows.append(run(t, b, W))
        except FileNotFoundError as e:
            print(f"{t}: no result yet ({e.filename})")
    if rows:
        pd.set_option("display.width", 250)
        print(
            pd.DataFrame(rows).to_string(
                index=False, float_format=lambda v: f"{v:.4f}"
            )
        )


if __name__ == "__main__":
    main()
