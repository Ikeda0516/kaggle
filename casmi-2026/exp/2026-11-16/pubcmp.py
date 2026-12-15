"""11-16 H-PUBCMP (PLAN.md, registered before any number): the PUBLIC FPNet (fold-safe checkpoints; logits from tools/pub_fpnet_pred.py run in
the box on cv1's test.parquet) under Trust CV v2's procedure, alone and z-fused 1:1 with our models, on A (250) and cv1's C (300).
Scores over the same candidates (v2 DB rows within 10 ppm; the timsTOF window first): pub = f.z on the 10,226-bit fingerprint;
fr = our fingerprint model's log-likelihood (2048 bits); cl = our contrastive cosine (tools/cl2.py). Judge: fused vs pub alone, tau 0.01.
Run: tools/dock.sh run python exp/2026-11-16/pubcmp.py --pub pub_5fold --fr fr_base_e8 --cl cl_base_e8"""

import argparse, json, sys, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import fpmodel as F, cv2 as V, clmodel as C

W = "/home/yuma/kg/casmi/work"
P10 = "/home/yuma/kg/casmi/work_p10k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pub", default="pub_5fold")
    ap.add_argument("--fr", default="fr_base_e8")
    ap.add_argument("--cl", default="cl_base_e8")
    a = ap.parse_args()
    win = json.load(open("oof/tims_window.json"))
    win = (win["b"], win["W"])
    ans = pd.read_parquet(f"{W}/cv/cvtest_cv1_answers.parquet")
    z = np.load(f"{W}/base/pubcmp/{a.pub}.npz", allow_pickle=False)
    lg = dict(zip(z["molecule_id"], z["logit"].astype(np.float32)))
    out = []
    for name in ("A", "C"):
        db2 = V.load_db(W, with_c=name == "C")
        db10 = V.load_db(P10, with_c=name == "C")
        assert (db2["key"] == db10["key"]).all()
        o = np.argsort(db2["mass"], kind="stable")
        ms = db2["mass"][o]
        pf = np.load(f"{W}/fp/{a.fr}/pred_{name}.npz", allow_pickle=False)
        pi = {m: i for i, m in enumerate(pf["mol"])}
        c2 = np.load(f"{W}/fp/{a.cl}/cand2_{name}.npz", allow_pickle=False)
        ci = {m: i for i, m in enumerate(c2["mol"])}
        for mid, st, key in zip(ans.molecule_id, ans.set, ans.ik14c):
            if st[0] != name:
                continue
            mol = f"{name}_{key}"
            i = pi[mol]
            M = float(pf["mass"][i])
            row = dict(mol=mol, set=st)
            if not np.isfinite(M) or mid not in lg:
                out.append(row)
                continue
            tol = max(M * 1e-5, 0.003)
            a_, b_ = np.searchsorted(ms, [M - tol, M + tol])
            c = o[a_:b_]
            j = ci[mol]
            assert (c2["row"][c2["off"][j] : c2["off"][j + 1]] == c).all()
            s = dict(
                pub=np.unpackbits(db10["fp"][c], axis=1)[
                    :, : len(lg[mid])
                ].astype(np.float32)
                @ lg[mid],
                fr=F.loglik_scores(
                    pf["prob"][i],
                    np.unpackbits(db2["fp"][c], axis=1).astype(np.float32),
                ),
                cl=c2["score"][c2["off"][j] : c2["off"][j + 1]].astype(
                    np.float64
                ),
            )
            ppm = (db2["mass"][c] - M) / M * 1e6
            combos = {
                "pub": ["pub"],
                "fr": ["fr"],
                "cl": ["cl"],
                "fr+cl": ["fr", "cl"],
                "pub+fr": ["pub", "fr"],
                "pub+cl": ["pub", "cl"],
                "pub+fr+cl": ["pub", "fr", "cl"],
            }
            for cn, parts in combos.items():
                sc = (
                    s[parts[0]]
                    if len(parts) == 1
                    else C.zfuse([s[p] for p in parts])
                )
                h = np.where(
                    db2["key"][
                        c[V.order(np.asarray(sc, np.float64), ppm, win)]
                    ][:25]
                    == key
                )[0]
                row[cn] = 1.0 / (h[0] + 1) if len(h) else 0.0
            row["n_cand"] = len(c)
            out.append(row)
    df = pd.DataFrame(out).fillna(0.0)
    df.to_parquet(f"oof/pubcmp_{a.pub}__{a.fr}__{a.cl}.parquet", index=False)
    cols = ["pub", "fr", "cl", "fr+cl", "pub+fr", "pub+cl", "pub+fr+cl"]
    pd.set_option("display.width", 220)
    print(df.groupby("set")[cols + ["n_cand"]].mean().round(4).to_string())
    print("hit@1:")
    print(
        df.groupby("set")[cols]
        .agg(lambda x: (x == 1).mean())
        .round(3)
        .to_string()
    )
    d = df.set_index("mol")
    for cn in ("pub+fr", "pub+cl", "pub+fr+cl", "fr+cl"):
        r = V.paired(d[cn], d["pub"], tau=0.01, w=0.45)
        print(
            f"{cn} vs pub (A u C, 0.45 x): d {r['d']:+.4f} se {r['se']:.4f} mu {r['mu']:+.4f} | A only {d[d.set == 'A'][cn].mean() - d[d.set == 'A'].pub.mean():+.4f}"
        )


if __name__ == "__main__":
    main()
