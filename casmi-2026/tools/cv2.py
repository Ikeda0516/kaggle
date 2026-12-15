#!/usr/bin/env python3
"""Trust CV v2 (11-16, PLAN.md): the class-2 scene with the PUBLIC pool as the candidate DB (train + COCONUT + others, 710,701 structures,
the public pipeline's own pool: work/pool/pool_meta.parquet, keys = the metric's), instead of the train structures alone. From saved
predictions (work/fp/<tag>/pred_{A,B,C}.npz of tools/fpmodel.py), no GPU.
  DB = the train structures (work/structs.parquet, rows kept in order) + the pool structures that are not among them (Morgan radius 2,
       2048 bits, computed once -> work/pool/db_v2.npz); for query set C its own structures are added (S2: known structure, no spectrum).
  Ranking: candidates within max(10 ppm, 0.003 Da); "wide" = by the score; "narrow" = those with |ppm - b| <= W first (H-FP4: b, W from
  train's timsTOF molecules, oof/tims_window.json), then the rest.
  cv2.py build                      (once)
  cv2.py judge TAG ... [--vs REF]   the same table from saved oof/cv2_<tag>_<set>_S2.parquet (models scored elsewhere: tools/cl2.py, tools/fprank.py)
  cv2.py eval TAG ... [--vs REF]    -> oof/cv2_<tag>_<set>_S2.parquet and a table: A, C, B MRR (wide / narrow), the main-number term
                                       0.45 * MRR(A u C, narrow) and, with --vs, the paired difference d, its bootstrap SE and mu (tau)
Tests: tests/test_cv2.py."""

import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F

D = F.D


def order(score, ppm, window):
    """candidate order: by the score, or (window = (b, W)) the candidates inside the window first"""
    if window is None:
        return np.argsort(-score, kind="stable")
    b, W = window
    return np.lexsort((-score, ~(np.abs(ppm - b) <= W)))


def build_db(st, fp_train, pool, nproc=14):
    """train structures first (their rows), then the pool's other structures; -> dict(key, mass, fp (packed), train_row)"""
    new = (
        pool[~pool.key.isin(set(st.ik14c))]
        .drop_duplicates("key")
        .reset_index(drop=True)
    )
    if len(new):
        if nproc > 1:
            from multiprocessing import Pool

            with Pool(nproc) as p:
                fps = p.map(
                    F.morgan_packed, new.smiles.tolist(), chunksize=2000
                )
        else:
            fps = [F.morgan_packed(s) for s in new.smiles]
        fpn = np.stack(fps)
    else:
        fpn = np.zeros((0, fp_train.shape[1]), np.uint8)
    return dict(
        key=np.concatenate(
            [st.ik14c.to_numpy(dtype=str), new.key.to_numpy(dtype=str)]
        ).astype(str),
        mass=np.concatenate(
            [st.mass.values, new.mass.values.astype(np.float64)]
        ),
        fp=np.concatenate([fp_train, fpn]),
        train_row=np.concatenate([np.arange(len(st)), np.full(len(new), -1)]),
    )


def load_db(work=None, with_c=False):
    work = work or D
    z = np.load(f"{work}/pool/db_v2.npz", allow_pickle=False)
    db = {k: z[k] for k in ("key", "mass", "fp", "train_row")}
    if with_c:
        sc = pd.read_parquet(f"{work}/cv/structs_C.parquet")
        db = dict(
            key=np.concatenate(
                [db["key"], sc.ik14c.to_numpy(dtype=str)]
            ).astype(str),
            mass=np.concatenate([db["mass"], sc.mass.values]),
            fp=np.concatenate(
                [db["fp"], np.load(f"{work}/cv/fp_C_morgan2.npy")]
            ),
            train_row=np.concatenate([db["train_row"], np.full(len(sc), -2)]),
        )
    return db


def eval_tag(tag, name, db, work=None, window=None):
    work = work or D
    o = np.argsort(db["mass"], kind="stable")
    ms = db["mass"][o]
    z = np.load(f"{work}/fp/{tag}/pred_{name}.npz", allow_pickle=False)
    rows = []
    lg = (
        z["logit"] if "logit" in z.files else None
    )  # optional: logits instead of probabilities
    for j, (m, k, M, p) in enumerate(
        zip(z["mol"], z["key"], z["mass"], z["prob"])
    ):
        if not np.isfinite(M):
            rows.append((m, 0.0, 0.0, 0))
            continue
        tol = max(M * 1e-5, 0.003)
        a, b = np.searchsorted(ms, [M - tol, M + tol])
        c = o[a:b]
        if len(c) == 0:
            rows.append((m, 0.0, 0.0, 0))
            continue
        bits = np.unpackbits(db["fp"][c], axis=1).astype(np.float32)
        if lg is not None and lg.ndim == 3:
            s = np.nanmax(
                bits @ lg[j].astype(np.float32).T, axis=1
            )  # per-spectrum logits [n_spec, nbits] (nan padded): the best spectrum
        elif lg is not None:
            s = bits @ lg[j].astype(
                np.float32
            )  # f.z with the molecule's logits (H-AGG)
        else:
            s = F.loglik_scores(p, bits)
        ppm = (db["mass"][c] - M) / M * 1e6
        rr = []
        for w in (None, window):
            h = np.where(db["key"][c[order(s, ppm, w)]][:25] == k)[0]
            rr.append(1.0 / (h[0] + 1) if len(h) else 0.0)
        rows.append((m, rr[0], rr[1], len(c)))
    return pd.DataFrame(
        rows, columns=["mol", "rr_wide", "rr_narrow", "n_cand"]
    )


def paired(a, b, tau=0.01, w=0.45, draws=1000):
    """a, b: per-molecule reciprocal ranks (same index); the main-number difference w * (a - b), its bootstrap SE and the shrunk mu"""
    x = (w * (a - b.reindex(a.index))).values
    rng = np.random.default_rng(0)
    s = float(
        np.std(
            [x[rng.integers(0, len(x), len(x))].mean() for _ in range(draws)]
        )
    )
    d = float(x.mean())
    return dict(d=d, se=s, mu=tau**2 / (tau**2 + s**2) * d if s > 0 else d)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "eval", "judge"))
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--vs", default=None)
    ap.add_argument("--tau", type=float, default=0.01)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        db = build_db(
            pd.read_parquet(f"{D}/structs.parquet"),
            np.load(f"{D}/fp_morgan2.npy"),
            pd.read_parquet(
                f"{D}/pool/pool_meta.parquet",
                columns=["key", "smiles", "mass"],
            ),
        )
        np.savez(f"{D}/pool/db_v2.npz", **db)
        print(
            "DB v2:",
            len(db["key"]),
            "structures,",
            int((db["train_row"] < 0).sum()),
            "from the pool only",
        )
        return
    res = {}
    SETS = [
        n
        for n in ("A", "B", "C")
        if n != "C" or os.path.exists(f"{D}/cv/structs_C.parquet")
    ]
    if (
        a.cmd == "judge"
    ):  # from oof/cv2_<tag>_<set>_S2.parquet (any model that wrote them)
        for t in a.tags + ([a.vs] if a.vs and a.vs not in a.tags else []):
            try:
                res[t] = {
                    n: pd.read_parquet(f"oof/cv2_{t}_{n}_S2.parquet")
                    for n in SETS
                }
            except FileNotFoundError as e:
                print(f"{t}: no v2 scores yet ({e.filename})")
    else:
        win = json.load(open("oof/tims_window.json"))
        win = (win["b"], win["W"])
        dbs = {False: load_db()}
        if "C" in SETS:
            dbs[True] = load_db(with_c=True)
        for t in a.tags + ([a.vs] if a.vs and a.vs not in a.tags else []):
            try:
                res[t] = {
                    n: eval_tag(t, n, dbs[n == "C"], window=win) for n in SETS
                }
            except FileNotFoundError as e:
                print(f"{t}: no prediction yet ({e.filename})")
                continue
            for n, df in res[t].items():
                df.to_parquet(f"oof/cv2_{t}_{n}_S2.parquet", index=False)
    rows = []
    for t in a.tags:
        if t not in res:
            continue
        r = res[t]
        AC = [n for n in ("A", "C") if n in r]
        ac = pd.concat([r[n] for n in AC]).set_index("mol")
        row = dict(
            tag=t,
            A_wide=r["A"].rr_wide.mean(),
            A=r["A"].rr_narrow.mean(),
            A_hit1=(r["A"].rr_narrow == 1).mean(),
            C=r["C"].rr_narrow.mean() if "C" in r else float("nan"),
            B=r["B"].rr_narrow.mean(),
            AC=ac.rr_narrow.mean(),
            s2_term=0.45 * ac.rr_narrow.mean(),
            n_cand_A=r["A"].n_cand.median(),
            n_cand_C=r["C"].n_cand.median() if "C" in r else float("nan"),
        )
        if a.vs and a.vs in res and a.vs != t:
            ref = pd.concat([res[a.vs][n] for n in AC]).set_index("mol")
            row.update(paired(ac.rr_narrow, ref.rr_narrow, a.tau))
            row["dB"] = (
                r["B"].rr_narrow.mean() - res[a.vs]["B"].rr_narrow.mean()
            )
            row["adopt"] = bool(row["mu"] > 0 and row["dB"] >= 0)
        rows.append(row)
    if rows:
        pd.set_option("display.width", 250)
        print(
            pd.DataFrame(rows).to_string(
                index=False, float_format=lambda v: f"{v:.4f}"
            )
        )


if __name__ == "__main__":
    main()
