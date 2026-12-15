"""11-16 judge of H-FP / H-FP2 (PLAN.md, registered before the full runs), Trust CV v1:
  main = 0.20*MRR(A,S1) + 0.45*MRR(A+C,S2) + 0.35*0; S1 is EXP-001's library search for every model here, so the difference of the main
  number d = 0.45 * (S2_model - S2_base) over the pooled molecules of A and C. Base S2 = EXP-001 (mass error only); for C it is computed
  here the same way (candidates = train structures + C structures within max(10 ppm, 0.003 Da), ordered by mass error).
  s = paired molecule bootstrap SE of d (1,000 draws); mu = tau^2/(tau^2+s^2) * d with m 0, tau 0.01 (H-FP; H-FP2 against fp_base_e8 uses
  tau 0.005: --vs TAG --tau 0.005). Adopt: mu > 0 and B-S2 not worse than the reference's.
Run: tools/dock.sh run python exp/2026-11-16/judge_fp.py [--vs REF --tau T] TAG ..."""

import argparse, sys, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import fpmodel as F

D = "/home/yuma/kg/casmi/work"


def load(path):
    return pd.read_parquet(path).set_index("mol").rr


def base_c():
    st = pd.read_parquet(f"{D}/structs.parquet")
    sc = pd.read_parquet(f"{D}/cv/structs_C.parquet")
    keys = np.concatenate([st.ik14c.values, sc.ik14c.values])
    mass = np.concatenate([st.mass.values, sc.mass.values])
    o = np.argsort(mass)
    ms = mass[o]
    z = np.load(f"{D}/cv/queries_C.npz", allow_pickle=False)
    pos = z["mode"] == 0
    M = F.neutral_masses(z["prec"].astype(np.float64), z["adduct"])
    M[pos] -= F.MCORR
    out = {}
    for m in np.unique(z["mol"]):
        sel = (z["mol"] == m) & np.isfinite(M)
        k = z["ik14c"][z["mol"] == m][0]
        if not sel.any():
            out[m] = 0.0
            continue
        Mm = float(np.median(M[sel]))
        tol = max(Mm * 1e-5, 0.003)
        a, b = np.searchsorted(ms, [Mm - tol, Mm + tol])
        c = o[a:b]
        r = c[np.argsort(np.abs(mass[c] - Mm), kind="stable")][:25]
        h = np.where(keys[r] == k)[0]
        out[m] = 1.0 / (h[0] + 1) if len(h) else 0.0
    return pd.Series(out)


def pooled(tag_or_base, base):
    if tag_or_base == "base":
        return pd.concat([base["A"], base["C"]])
    return pd.concat(
        [
            load(f"oof/fp_{tag_or_base}_A_S2.parquet"),
            load(f"oof/fp_{tag_or_base}_C_S2.parquet"),
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--vs", default="base")
    ap.add_argument("--tau", type=float, default=0.01)
    a = ap.parse_args()
    base = {s: load(f"oof/libsearch_v0_{s}_S2.parquet") for s in ("A", "B")}
    base["C"] = base_c()
    s1 = load("oof/libsearch_v0_A_S1.parquet").mean()
    ref = pooled(a.vs, base)
    refB = base["B"] if a.vs == "base" else load(f"oof/fp_{a.vs}_B_S2.parquet")
    print(
        f"reference {a.vs}: A+C S2 {ref.mean():.4f} (n {len(ref)}), B-S2 {refB.mean():.4f} | EXP-001 A-S1 {s1:.4f}, C-S2 {base['C'].mean():.4f}"
    )
    rows = []
    for t in a.tags:
        try:
            m = pooled(t, base)
            mB = load(f"oof/fp_{t}_B_S2.parquet")
        except FileNotFoundError:
            print(f"{t}: no result yet")
            continue
        x = (0.45 * (m.reindex(ref.index) - ref)).values
        rng = np.random.default_rng(0)
        s = float(
            np.std(
                [
                    x[rng.integers(0, len(x), len(x))].mean()
                    for _ in range(1000)
                ]
            )
        )
        d = float(x.mean())
        mu = a.tau**2 / (a.tau**2 + s**2) * d
        dB = float(mB.mean() - refB.reindex(mB.index).mean())
        rows.append(
            dict(
                tag=t,
                AC_S2=m.mean(),
                A_S2=m[m.index.str.startswith("A_")].mean(),
                C_S2=m[m.index.str.startswith("C_")].mean(),
                B_S2=mB.mean(),
                main=0.20 * s1 + 0.45 * m.mean(),
                d_main=d,
                se=s,
                mu=mu,
                dB=dB,
                adopt=bool(mu > 0 and dB >= 0),
            )
        )
    if rows:
        pd.set_option("display.width", 220)
        print(
            pd.DataFrame(rows).to_string(
                index=False, float_format=lambda v: f"{v:.4f}"
            )
        )


if __name__ == "__main__":
    main()
