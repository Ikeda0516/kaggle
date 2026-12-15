"""11-16 H-GEN1b (PLAN.md, registered before any merge result): database candidates and the derivatives of exp/2026-11-16/gen1.py in ONE list,
ordered by the fingerprint log-likelihood with a penalty lambda on the derivatives (score = LL - lambda), the timsTOF window first (H-FP4).
  S2: the answer is in the DB (derivatives are wrong, up to tautomer duplicates of the answer); S3: the answer is taken out of the DB.
  lambda is chosen on B (max of 0.45 * S2 + 0.35 * S3 over the registered grid), then applied to A and C (C2 = with a PubChem CID -> S2,
  C3 = without -> S3). Judge: 0.45 * MRR(S2: A u C2) + 0.35 * MRR(S3: A u C3) against no derivatives (S3 = 0), paired bootstrap, tau 0.01.
Run: tools/dock.sh run python exp/2026-11-16/gen_merge.py --tag fp_wide_e8"""

import argparse, json, sys, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import fpmodel as F, cv2 as V

D = "/home/yuma/kg/casmi/work"
W0 = D
GRID = [0, 2, 5, 10, 20, 50]


def scene(tag, name, mode, win, lams, gate=False):
    """-> DataFrame(mol, base, rr_<lam>...): base = the DB alone (S3: 0)"""
    db = V.load_db(D, with_c=(name == "C" and mode == "S2"))
    o = np.argsort(db["mass"], kind="stable")
    ms = db["mass"][o]
    z = np.load(f"{D}/fp/{tag}/pred_{name}.npz", allow_pickle=False)
    g = np.load(f"{D}/fp/{tag}/gen1_{name}_{mode}.npz", allow_pickle=False)
    gi = {m: i for i, m in enumerate(g["mol"])}
    rows = []
    for m, k, M, p in zip(z["mol"], z["key"], z["mass"], z["prob"]):
        if not np.isfinite(M):
            rows.append([m, 0.0] + [0.0] * len(lams))
            continue
        tol = max(M * 1e-5, 0.003)
        a, b = np.searchsorted(ms, [M - tol, M + tol])
        c = o[a:b]
        isans = db["key"][c] == k
        if mode == "S3":
            c = c[~isans]
            isans = np.zeros(len(c), bool)
        s = (
            F.loglik_scores(
                p,
                np.unpackbits(db["fp"][c], axis=1)[:, : len(p)].astype(
                    np.float32
                ),
            )
            if len(c)
            else np.zeros(0)
        )
        ppm = (db["mass"][c] - M) / M * 1e6
        i = gi.get(m)
        sl = (
            slice(g["off"][i], g["off"][i + 1])
            if i is not None
            else slice(0, 0)
        )
        gs, gp, ga = (
            g["score"][sl].astype(np.float64),
            g["ppm"][sl].astype(np.float64),
            g["isans"][sl],
        )

        def rr(S, P, A):
            if not len(S):
                return 0.0
            h = np.where(A[V.order(S, P, win)][:25])[0]
            return 1.0 / (h[0] + 1) if len(h) else 0.0

        row = [m, rr(s, ppm, isans)]
        if gate:  # H-GEN1c: mix by the score only when the best derivative beats the best DB candidate by more than t
            delta = (gs.max() if len(gs) else -1e9) - (
                s.max() if len(s) else -1e9
            )

            def after():  # the DB candidates in their order, then the derivatives
                A2 = np.concatenate(
                    [
                        isans[V.order(s, ppm, win)] if len(s) else isans,
                        ga[V.order(gs, gp, win)] if len(gs) else ga,
                    ]
                )
                h = np.where(A2[:25])[0]
                return 1.0 / (h[0] + 1) if len(h) else 0.0

            mixed = rr(
                np.concatenate([s, gs]),
                np.concatenate([ppm, gp]),
                np.concatenate([isans, ga]),
            )
            aft = after()
            for t in lams:
                row.append(mixed if delta > t else aft)
        else:
            for lam in lams:
                row.append(
                    rr(
                        np.concatenate([s, gs - lam]),
                        np.concatenate([ppm, gp]),
                        np.concatenate([isans, ga]),
                    )
                )
        rows.append(row)
    return pd.DataFrame(
        rows, columns=["mol", "base"] + [f"l{l}" for l in lams]
    ).set_index("mol")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="fp_wide_e8")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument(
        "--work",
        default=None,
        help="11-18 H-GEN3: work directory of a 10,226-bit model (e.g. work_p10k)",
    )
    a = ap.parse_args()
    global GRID, D
    if a.work:
        D = a.work
    if a.gate:
        GRID = [-30, -20, -10, -5, 0, 5, 10, 20, 40]
    win = json.load(open("oof/tims_window.json"))
    win = (win["b"], win["W"])
    G = a.gate
    B2, B3 = (
        scene(a.tag, "B", "S2", win, GRID, G),
        scene(a.tag, "B", "S3", win, GRID, G),
    )
    tab = pd.DataFrame({"S2": B2.mean(), "S3": B3.mean()})
    tab["obj"] = 0.45 * tab.S2 + 0.35 * tab.S3
    print("B (lambda is chosen here):")
    print(tab.round(4).to_string())
    lam = GRID[int(np.argmax([tab.obj[f"l{l}"] for l in GRID]))]
    col = f"l{lam}"
    print("chosen lambda:", lam)
    cid = pd.read_parquet(f"{W0}/cv/structs_C_cid.parquet")
    c2 = set("C_" + cid.ik14c[cid.has_cid])
    c3 = set("C_" + cid.ik14c[~cid.has_cid])
    A2, A3 = (
        scene(a.tag, "A", "S2", win, [lam], G),
        scene(a.tag, "A", "S3", win, [lam], G),
    )
    C2, C3 = (
        scene(a.tag, "C", "S2", win, [lam], G),
        scene(a.tag, "C", "S3", win, [lam], G),
    )
    C2 = C2[C2.index.isin(c2)]
    C3 = C3[C3.index.isin(c3)]
    S2 = pd.concat([A2, C2])
    S3 = pd.concat([A3, C3])
    for nm, df in (("A S2", A2), ("A S3", A3), ("C2 S2", C2), ("C3 S3", C3)):
        print(
            f"{nm}: n {len(df)}  DB alone {df.base.mean():.4f}  merged {df[col].mean():.4f}"
        )
    # the two terms are over different molecule sets: bootstrap each, add the variances
    rng = np.random.default_rng(0)

    def boot(x):
        x = x.values
        return float(
            np.std(
                [
                    x[rng.integers(0, len(x), len(x))].mean()
                    for _ in range(1000)
                ]
            )
        )

    d2 = 0.45 * (S2[col] - S2.base)
    d3 = 0.35 * (S3[col] - S3.base)
    d = float(d2.mean() + d3.mean())
    se = float(np.hypot(boot(d2), boot(d3)))
    mu = 0.01**2 / (0.01**2 + se**2) * d
    out = dict(
        tag=a.tag,
        lam=lam,
        S2_base=float(S2.base.mean()),
        S2_merged=float(S2[col].mean()),
        S3_base=float(S3.base.mean()),
        S3_merged=float(S3[col].mean()),
        main_terms_base=float(0.45 * S2.base.mean() + 0.35 * S3.base.mean()),
        main_terms_merged=float(0.45 * S2[col].mean() + 0.35 * S3[col].mean()),
        d=d,
        se=se,
        mu=mu,
        adopt=bool(mu > 0),
    )
    print(json.dumps(out))
    json.dump(
        out, open(f"oof/gen_merge_{a.tag}{'_gate' if G else ''}.json", "w")
    )
    for nm, df in (("A_S2", A2), ("A_S3", A3), ("C_S2", C2), ("C_S3", C3)):
        df.reset_index().to_parquet(
            f"oof/genm{'g' if G else ''}_{a.tag}_{nm}.parquet", index=False
        )


if __name__ == "__main__":
    main()
