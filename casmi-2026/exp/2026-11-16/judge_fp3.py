"""11-16 judge of H-FP3 (PLAN.md, registered before any full-data result): the class-2 ranking "fingerprint log-likelihood + a prior on the
precursor mass error", score = LL - 0.5 * (ppm error / sigma)^2 with sigma = 3 ppm (fixed), against the same model's LL alone.
  d = 0.45 * (MRR_prior - MRR_LL) over the pooled molecules of A and C (the S2 term of Trust CV v1's main number); s = paired molecule
  bootstrap SE (1,000 draws); mu = tau^2 / (tau^2 + s^2) * d with tau 0.005; adopt: mu > 0 and the B-S2 difference not negative.
Record only (no decision): for C, whether the model leans to structures it was trained on - the answer's MRR among all candidates, among
the untrained candidates only (C's structures), and the share of trained structures among the candidates and among the top-1.
From saved predictions (work/fp/<tag>/pred_{A,B,C}.npz), no GPU. Run: tools/dock.sh run python exp/2026-11-16/judge_fp3.py TAG ..."""

import argparse, json, sys, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import fpmodel as F

D = "/home/yuma/kg/casmi/work"
SIGMA = 3.0
TAU = 0.005


def rr_of(keys_sorted, key):
    h = np.where(keys_sorted[:25] == key)[0]
    return 1.0 / (h[0] + 1) if len(h) else 0.0


def run(tag):
    try:
        fpn = json.load(open(f"{D}/fp/{tag}/args.json")).get("fp", "morgan2")
    except (OSError, ValueError):
        fpn = "morgan2"
    st = pd.read_parquet(f"{D}/structs.parquet")
    sc = pd.read_parquet(f"{D}/cv/structs_C.parquet")
    nT = len(st)
    FP = np.concatenate(
        [np.load(f"{D}/{F.FPFILES[fpn]}"), np.load(f"{D}/cv/fp_C_{fpn}.npy")]
    )
    keys = np.concatenate([st.ik14c.values, sc.ik14c.values]).astype(str)
    mass = np.concatenate([st.mass.values, sc.mass.values])
    out = {}
    lean = None
    for name in ("A", "B", "C"):
        n = len(mass) if name == "C" else nT
        order = np.argsort(mass[:n], kind="stable")
        ms = mass[:n][order]
        z = np.load(f"{D}/fp/{tag}/pred_{name}.npz", allow_pickle=False)
        rows = []
        stats = []
        for m, k, M, p in zip(z["mol"], z["key"], z["mass"], z["prob"]):
            if not np.isfinite(M):
                rows.append((m, 0.0, 0.0))
                continue
            tol = max(M * 1e-5, 0.003)
            a, b = np.searchsorted(ms, [M - tol, M + tol])
            c = order[a:b]
            if len(c) == 0:
                rows.append((m, 0.0, 0.0))
                continue
            ll = F.loglik_scores(
                p, np.unpackbits(FP[c], axis=1).astype(np.float32)
            )
            ppm = (mass[c] - M) / M * 1e6
            o1 = np.argsort(-ll, kind="stable")
            o2 = np.argsort(-(ll - 0.5 * (ppm / SIGMA) ** 2), kind="stable")
            rows.append((m, rr_of(keys[c[o1]], k), rr_of(keys[c[o2]], k)))
            if name == "C":
                un = c >= nT
                ou = o1[
                    un[o1]
                ]  # the untrained candidates (C's structures), in LL order
                stats.append(
                    (
                        rr_of(keys[c[ou]], k),
                        float((~un).mean()),
                        float(c[o1[0]] < nT),
                        len(c),
                    )
                )
        df = pd.DataFrame(
            rows, columns=["mol", "rr_ll", "rr_prior"]
        ).set_index("mol")
        out[name] = df
        if name == "C" and stats:
            s = np.array(stats)
            lean = dict(
                mrr_all=float(df.rr_ll.mean()),
                mrr_untrained_only=float(s[:, 0].mean()),
                trained_share_of_candidates=float(s[:, 1].mean()),
                trained_share_of_top1=float(s[:, 2].mean()),
                candidates_mean=float(s[:, 3].mean()),
            )
    ac = pd.concat([out["A"], out["C"]])
    x = (0.45 * (ac.rr_prior - ac.rr_ll)).values
    rng = np.random.default_rng(0)
    s = float(
        np.std(
            [x[rng.integers(0, len(x), len(x))].mean() for _ in range(1000)]
        )
    )
    d = float(x.mean())
    mu = TAU**2 / (TAU**2 + s**2) * d
    dB = float((out["B"].rr_prior - out["B"].rr_ll).mean())
    for name, df in out.items():
        df.reset_index().to_parquet(
            f"oof/fp3_{tag}_{name}_S2.parquet", index=False
        )
    return dict(
        tag=tag,
        A_ll=out["A"].rr_ll.mean(),
        A_prior=out["A"].rr_prior.mean(),
        C_ll=out["C"].rr_ll.mean(),
        C_prior=out["C"].rr_prior.mean(),
        B_ll=out["B"].rr_ll.mean(),
        B_prior=out["B"].rr_prior.mean(),
        d_main=d,
        se=s,
        mu=mu,
        dB=dB,
        adopt=bool(mu > 0 and dB >= 0),
    ), lean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    a = ap.parse_args()
    rows = []
    for t in a.tags:
        try:
            r, lean = run(t)
        except FileNotFoundError as e:
            print(f"{t}: no result yet ({e.filename})")
            continue
        rows.append(r)
        print(
            f"{t} lean (C, record only): {json.dumps({k: round(v, 4) for k, v in (lean or {}).items()})}"
        )
    if rows:
        pd.set_option("display.width", 250)
        print(
            pd.DataFrame(rows).to_string(
                index=False, float_format=lambda v: f"{v:.4f}"
            )
        )


if __name__ == "__main__":
    main()
