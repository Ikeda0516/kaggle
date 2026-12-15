#!/usr/bin/env python3
"""11-26 H-DREAMSNET (PLAN.md): DreaMS-embedding neighbours as evidence for the chain's 25.
lib:   pool the train embeddings (tools/dreams_embed.py output) per (InChIKey14, polarity), every CV answer structure removed.
score: pool the query spectra per (molecule, polarity); K nearest library structures of the same polarity (cosine s_n);
       candidate c gets f_max = max_n s_n * T(c, n) and f_soft = sum_n w_n T(c, n) (w = softmax(s / temp)), T = Morgan2 2048 Tanimoto;
       the chain's 25 are reordered by -log(rank) + lam * f; scored per lam on the answers (oof/dn_{tag}.parquet). Tests: tests/test_dreamsnet.py.
usage: dreamsnet.py lib --emb DIR --exclude ans1.parquet,... --out DIR
       dreamsnet.py score --lib DIR --emb DIR --sub SUB.csv --answers ANS.parquet --tag NAME [--k 20] [--lams 0,0.5,1,2,4]"""

import argparse, os, sys, json
import numpy as np, pandas as pd


def pool(E, keys, cols):
    """unit-normalize each row, mean per key, renormalize -> (P, list of key tuples); zero rows are skipped"""
    import torch

    X = torch.tensor(np.asarray(E, np.float32))
    nr = X.norm(dim=1, keepdim=True)
    ok = (nr[:, 0] > 0).numpy()
    X = X / nr.clamp_min(1e-12)
    k = keys[cols].astype(str).agg("\x1f".join, axis=1).to_numpy()
    codes, uniq = pd.factorize(k[ok])
    S = torch.zeros((len(uniq), X.shape[1])).index_add_(
        0, torch.tensor(codes), X[torch.tensor(ok)]
    )
    S = S / S.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return S.numpy(), [tuple(u.split("\x1f")) for u in uniq]


def neighbours(q, pol, L, lpol, k=20):
    """indices and cosines of the k nearest library rows of the same polarity (rows of L are unit vectors)"""
    m = np.flatnonzero(lpol == pol)
    if len(m) == 0:
        return np.array([], int), np.array([])
    s = L[m] @ q
    k = min(k, len(m))
    top = np.argpartition(-s, k - 1)[:k]
    top = top[np.argsort(-s[top])]
    return m[top], s[top]


def features(T, s, temp=0.05):
    """T: candidates x neighbours Tanimoto; s: neighbour cosines -> (f_max, f_soft) per candidate"""
    T = np.asarray(T, float)
    s = np.asarray(s, float)
    if T.size == 0:
        return np.zeros(len(T)), np.zeros(len(T))
    w = np.exp((s - s.max()) / temp)
    w /= w.sum()
    return (T * s[None, :]).max(1), T @ w


def rerank(L, f, lam):
    if lam == 0:
        return list(L)
    sc = {t: -np.log(i + 1) + lam * (f(t) or 0.0) for i, t in enumerate(L)}
    return sorted(L, key=lambda t: -sc[t])


def _fps(smiles):
    from rdkit import Chem, RDLogger, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = {}
    for s in smiles:
        m = (
            Chem.MolFromSmiles(s)
            if isinstance(s, str) and len(s) < 2000
            else None
        )
        if m is not None:
            out[s] = g.GetFingerprint(m)
    return out


def lib(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import metric as M

    excl = set()
    for f in a.exclude.split(","):
        if f:
            excl |= {M.ik14(s) for s in pd.read_parquet(f).smiles}
    keys = pd.read_parquet(os.path.join(a.emb, "keys.parquet"))
    E = np.load(os.path.join(a.emb, "emb.npy"), mmap_mode="r")
    keep = ~keys.inchikey14.isin(excl).to_numpy()
    print(
        f"rows {len(keys)} -> {keep.sum()} (CV answer structures removed {len(excl)})",
        flush=True,
    )
    import torch

    keys = keys[keep].reset_index(drop=True)
    ix = np.flatnonzero(keep)
    codes, uniq = pd.factorize(
        keys.inchikey14.astype(str) + "\x1f" + keys.ionization_mode.astype(str)
    )
    S = torch.zeros((len(uniq), E.shape[1]))
    for c0 in range(
        0, len(ix), 400000
    ):  # sum of unit rows per key, slice by slice
        X = torch.tensor(np.asarray(E[ix[c0 : c0 + 400000]], np.float32))
        X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
        S.index_add_(0, torch.tensor(codes[c0 : c0 + 400000]), X)
    nz = (S.norm(dim=1) > 0).numpy()
    P = (S / S.norm(dim=1, keepdim=True).clamp_min(1e-12)).numpy()[nz]
    lk = pd.DataFrame(
        [u.split("\x1f") for u in uniq[nz]],
        columns=["inchikey14", "ionization_mode"],
    )
    sm = (
        keys.drop_duplicates("inchikey14")
        .set_index("inchikey14")
        .normalized_smiles
    )
    lk["smiles"] = lk.inchikey14.map(sm).to_numpy()
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "L.npy"), P.astype(np.float16))
    lk.to_parquet(os.path.join(a.out, "lkeys.parquet"))
    print(
        f"library structures x polarity {len(lk)}",
        lk.ionization_mode.value_counts().to_dict(),
        flush=True,
    )


def score(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cvtest as T, stackfeat as F
    from rdkit import DataStructs

    L = np.load(os.path.join(a.lib, "L.npy")).astype(np.float32)
    lk = pd.read_parquet(os.path.join(a.lib, "lkeys.parquet"))
    lpol = lk.ionization_mode.to_numpy()
    qk = pd.read_parquet(os.path.join(a.emb, "keys.parquet"))
    QE = np.load(os.path.join(a.emb, "emb.npy"))
    Q, qu = pool(QE, qk, ["molecule_id", "ionization_mode"])
    sub = F.lists(a.sub)
    ans = pd.read_parquet(a.answers)
    nb = {}
    qpol = np.array([p for _, p in qu])
    for pol in np.unique(
        qpol
    ):  # one matrix product per polarity (same result as neighbours())
        m_ = np.flatnonzero(lpol == pol)
        qj = np.flatnonzero(qpol == pol)
        if len(m_) == 0:
            continue
        Sm = Q[qj] @ L[m_].T
        k = min(a.k, len(m_))
        for r, j in enumerate(qj):
            top = np.argpartition(-Sm[r], k - 1)[:k]
            top = top[np.argsort(-Sm[r][top])]
            nb.setdefault(qu[j][0], []).append((m_[top], Sm[r][top]))
    need = {t for Ls in sub.values() for t in Ls} | set(
        lk.smiles.iloc[
            np.concatenate([ix for v in nb.values() for ix, _ in v])
        ].dropna()
    )
    fp = _fps(sorted(need))
    feats = {}
    for m, Ls in sub.items():
        if m not in nb:
            continue
        ix = np.concatenate([i for i, _ in nb[m]])
        s = np.concatenate([x for _, x in nb[m]])
        nfp = [fp.get(x) for x in lk.smiles.iloc[ix]]
        okn = np.array([x is not None for x in nfp])
        if not okn.any():
            continue
        nfp = [x for x in nfp if x is not None]
        s = s[okn]
        Tm = np.array(
            [
                DataStructs.BulkTanimotoSimilarity(fp[t], nfp)
                if t in fp
                else [0.0] * len(nfp)
                for t in Ls
            ]
        )
        fmax, fsoft = features(Tm, s, a.temp)
        feats[m] = {"max": dict(zip(Ls, fmax)), "soft": dict(zip(Ls, fsoft))}
    os.makedirs(a.tmp, exist_ok=True)
    res = []
    for kind in ["max", "soft"]:
        for lam in [float(x) for x in a.lams.split(",")]:
            rows = [
                (
                    m,
                    ";".join(
                        rerank(Ls, feats.get(m, {}).get(kind, {}).get, lam)
                    ),
                )
                for m, Ls in sub.items()
            ]
            f = os.path.join(a.tmp, f"dn_{a.tag}_{kind}_{lam}.csv")
            pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(
                f, index=False
            )
            d = T.score(f, ans).assign(lam=lam, kind=kind)
            res.append(d)
            print(
                f"SCORED {a.tag} {kind} lam={lam} {d.rr.mean():.4f}",
                d.groupby("set").rr.mean().round(4).to_dict(),
                flush=True,
            )
    os.makedirs("oof", exist_ok=True)
    pd.concat(res).to_parquet(
        os.path.join("oof", f"dn_{a.tag}.parquet"), index=False
    )
    # component check: Tanimoto of the answer to the nearest neighbours vs a random library structure
    rng = np.random.default_rng(0)
    top, rnd = [], []
    for _, r in ans.iterrows():
        m = r.molecule_id
        afp = _fps([r.smiles]).get(r.smiles)
        if m not in nb or afp is None:
            continue
        ix = np.concatenate([i for i, _ in nb[m]])[:5]
        nfp = [fp.get(x) for x in lk.smiles.iloc[ix] if fp.get(x) is not None]
        rr = [
            x
            for x in _fps(
                lk.smiles.iloc[rng.integers(0, len(lk), 5)].tolist()
            ).values()
        ]
        if nfp:
            top.append(max(DataStructs.BulkTanimotoSimilarity(afp, nfp)))
        if rr:
            rnd.append(max(DataStructs.BulkTanimotoSimilarity(afp, rr)))
    print(
        f"COMPONENT {a.tag}: answer vs top-5 neighbours max Tanimoto median {np.median(top):.3f} (n {len(top)}); vs 5 random {np.median(rnd):.3f}",
        flush=True,
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    l = sp.add_parser("lib")
    l.add_argument("--emb", required=True)
    l.add_argument("--exclude", default="")
    l.add_argument("--out", required=True)
    s = sp.add_parser("score")
    s.add_argument("--lib", required=True)
    s.add_argument("--emb", required=True)
    s.add_argument("--sub", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--k", type=int, default=20)
    s.add_argument("--temp", type=float, default=0.05)
    s.add_argument("--lams", default="0,0.25,0.5,1,2,4")
    s.add_argument("--tmp", default="/tmp/dn")
    a = ap.parse_args(argv)
    (lib if a.cmd == "lib" else score)(a)


if __name__ == "__main__":
    main()
