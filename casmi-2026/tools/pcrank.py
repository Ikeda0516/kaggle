#!/usr/bin/env python3
"""Our first stage over PubChem-scale candidates (11-18 H-C2PC, PLAN.md).

The public chain scores 0.000 on C2 (Enveda-180 structures that are in PubChem but have no spectra; cv1b, EXP-022). Our own DB re-ranking
gets C 0.33, but our DB is far smaller than PubChem, so that number is optimistic. Here the candidates of a query are all compounds of the
public PubChem tier (dmitriigluzdov/casmi26-pubchem-popularity-prior: pc_mass float64 sorted, pc_off int64, pc_smiles uint8 bytes; read with
allow_pickle=False, never unpickled) inside the query's mass window (oof/tims_window.json: |ppm - b| <= W), scored by the fingerprint model's
log-likelihood. The best `keep` per molecule go to fp/<tag>/gen1_<set>_PC.npz in gen1.py's format, so `flare.py genrank --mode PC` can
re-rank them with FLARE.

  pcrank.py run --tag T --set C [--work DIR --tier DIR --keep 64 --cap 20000 --nproc 16 --limit N]
      -> oof/pcrank_<T>_<set>.parquet (mol, n, present, rank, rr) + the npz + one summary line
Tests: tests/test_pcrank.py."""

import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F

D = F.D
TIER = "/var/tmp/casmi_base/in/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/pubchem_tier__"  # the chain's own copy (v43 hashes).
# 11-18: the popularity-prior copy on DL-BoxII has a corrupt pc_mass.npy (1.05 GB for a 0.85 GB header; garbage and unsorted from row 25,690,096).


class Tier:
    def __init__(s, d):
        """d: a directory (pc_mass.npy ...) or a path prefix (.../pubchem_tier__ -> .../pubchem_tier__pc_mass.npy)"""
        pre = d.rstrip("/") + "/" if os.path.isdir(d) else d
        L = lambda n: np.load(
            f"{pre}{n}.npy", mmap_mode="r", allow_pickle=False
        )
        s.mass, s.off, s.raw = L("pc_mass"), L("pc_off"), L("pc_smiles")
        assert len(s.off) == len(s.mass) + 1 and int(s.off[-1]) == len(
            s.raw
        ), "pc_off does not fit pc_mass / pc_smiles"

    def __len__(s):
        return len(s.mass)

    def smiles(s, i):
        return bytes(s.raw[int(s.off[i]) : int(s.off[i + 1])]).decode(
            "ascii", "replace"
        )

    def window(s, M, b, W):
        """rows with |ppm - b| <= W, ppm = (mass - M) / M * 1e6"""
        return tuple(
            int(x)
            for x in np.searchsorted(
                s.mass,
                [M * (1 + (b - W) * 1e-6), M * (1 + (b + W) * 1e-6)],
                side="left",
            )
        )


def rank_one(cands, prob, logit, fpfn, key, keep=64, plain_key=None, ppm=None):
    """candidates (SMILES) of one query -> dict(n, present, rank, rr, score, ppm, isans, smiles); rank by the fingerprint log-likelihood"""
    import metric as M
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = dict(
        n=0,
        present=False,
        rank=0,
        rr=0.0,
        score=np.zeros(0, np.float32),
        ppm=np.zeros(0, np.float32),
        isans=np.zeros(0, bool),
        smiles=[],
    )
    ok, bits, pp = [], [], []
    for j, c in enumerate(cands):
        try:
            b = np.unpackbits(fpfn(c))
        except Exception:
            continue
        ok.append(c)
        bits.append(b)
        pp.append(0.0 if ppm is None else ppm[j])
    if not ok:
        return out
    n = len(prob) if logit is None else len(logit)
    B = np.stack(bits).astype(np.float32)
    B = (
        B[:, :n]
        if B.shape[1] >= n
        else np.pad(B, ((0, 0), (0, n - B.shape[1])))
    )
    if logit is not None:
        sc = B @ logit.astype(np.float32)
    else:
        p = np.clip(prob.astype(np.float64), 1e-4, 1 - 1e-4)
        sc = B @ np.log(p) + (1 - B) @ np.log(1 - p)
    order = np.argsort(-sc, kind="stable")
    out["n"] = len(ok)
    if plain_key is not None:

        def pk(c):
            m = Chem.MolFromSmiles(c)
            return Chem.MolToInchiKey(m)[:14] if m is not None else None

        out["present"] = any(pk(c) == plain_key for c in ok)
    else:
        out["present"] = any(M.ik14(c) == key for c in ok)
    for pos, j in enumerate(
        order[:200]
    ):  # the metric's key only for the best 200
        if M.ik14(ok[j]) == key:
            out["rank"] = pos + 1
            out["present"] = True
            break
    out["rr"] = 1.0 / out["rank"] if 0 < out["rank"] <= 25 else 0.0
    top = order[:keep]
    out["score"] = sc[top].astype(np.float32)
    out["ppm"] = np.asarray(pp, np.float32)[top]
    out["smiles"] = [ok[j] for j in top]
    out["isans"] = np.zeros(len(top), bool)
    if 0 < out["rank"] <= keep:
        out["isans"][out["rank"] - 1] = True
    return out


G_ = {}


def _one(i):
    z, T, a = G_["z"], G_["T"], G_["a"]
    m, key, Mq = str(z["mol"][i]), str(z["key"][i]), float(z["mass"][i])
    if not np.isfinite(Mq):
        return m, dict(
            n=0,
            present=False,
            rank=0,
            rr=0.0,
            score=np.zeros(0, np.float32),
            ppm=np.zeros(0, np.float32),
            isans=np.zeros(0, bool),
            smiles=[],
        )
    lo, hi = T.window(Mq, *G_["win"])
    idx = np.arange(lo, hi)
    pm = (np.asarray(T.mass[lo:hi]) - Mq) / Mq * 1e6
    if len(idx) > a.cap:
        k = np.argsort(np.abs(pm - G_["win"][0]), kind="stable")[: a.cap]
        idx, pm = idx[k], pm[k]
    cands = [T.smiles(j) for j in idx]
    lg = z["logit"][i] if "logit" in z else None
    pr = z["prob"][i] if "prob" in z else None
    return m, rank_one(
        cands,
        pr,
        lg,
        G_["fpfn"],
        G_["mkey"][key],
        a.keep,
        plain_key=G_["pkey"][key],
        ppm=pm,
    )


def run(a):
    import metric as M
    from rdkit import Chem

    work = a.work or D
    t0 = time.time()
    z = dict(
        np.load(f"{work}/fp/{a.tag}/pred_{a.set}.npz", allow_pickle=False)
    )
    st = pd.read_parquet(
        f"{work}/structs.parquet", columns=["ik14c", "smiles"]
    )
    s_of = dict(zip(st.ik14c.astype(str), st.smiles))
    if os.path.exists(f"{work}/cv/structs_C.parquet"):
        c = pd.read_parquet(f"{work}/cv/structs_C.parquet")
        s_of.update(dict(zip(c.ik14c.astype(str), c.smiles)))
    keys = sorted(set(str(k) for k in z["key"]))
    mkey = {k: M.ik14(s_of[k]) for k in keys}
    pkey = {
        k: Chem.MolToInchiKey(Chem.MolFromSmiles(s_of[k]))[:14] for k in keys
    }
    if a.fp == "morgan":
        fpfn = F.morgan_packed
    else:
        import fp10k

        bidx = np.load(a.bits or f"{work}/pool/fp_bits.npy").astype(np.int64)
        fpfn = lambda s_: fp10k.packed(s_, bidx)
    win = json.load(open("oof/tims_window.json"))
    G_.update(
        z=z,
        T=Tier(a.tier),
        a=a,
        fpfn=fpfn,
        mkey=mkey,
        pkey=pkey,
        win=(win["b"], win["W"]),
    )
    idx = np.arange(len(z["mol"]))
    if a.limit:
        idx = np.random.default_rng(0).choice(
            idx, min(a.limit, len(idx)), replace=False
        )
    if a.nproc > 1:
        with Pool(a.nproc) as p:
            res = p.map(_one, idx.tolist(), chunksize=1)
    else:
        res = [_one(i) for i in idx]
    df = pd.DataFrame(
        [(m, r["n"], r["present"], r["rank"], r["rr"]) for m, r in res],
        columns=["mol", "n", "present", "rank", "rr"],
    )
    os.makedirs("oof", exist_ok=True)
    df.to_parquet(
        f"oof/pcrank_{a.tag}_{a.set}.parquet"
        if a.name == "PC"
        else f"oof/pcrank{a.name}_{a.tag}_{a.set}.parquet",
        index=False,
    )
    off = np.cumsum([0] + [len(r["smiles"]) for _, r in res])
    np.savez(
        f"{work}/fp/{a.tag}/gen1_{a.set}_{a.name}.npz",
        mol=np.array([m for m, _ in res], dtype=str),
        off=off,
        score=np.concatenate([r["score"] for _, r in res]),
        ppm=np.concatenate([r["ppm"] for _, r in res]),
        isans=np.concatenate([r["isans"] for _, r in res]),
        smiles=np.array([x for _, r in res for x in r["smiles"]], dtype=str),
    )
    x = df.rr.values
    rng = np.random.default_rng(0)
    se = float(
        np.std(
            [x[rng.integers(0, len(x), len(x))].mean() for _ in range(1000)]
        )
    )
    print(
        ("H-C2PC " if a.name == "PC" else f"H-{a.name} ")
        + json.dumps(
            dict(
                set=a.set,
                tag=a.tag,
                n=len(df),
                cands_median=float(df.n.median()),
                present=float(df.present.mean()),
                mrr25=float(x.mean()),
                se=se,
                hit1=float((df["rank"] == 1).mean()),
                top200=float((df["rank"] > 0).mean()),
                minutes=(time.time() - t0) / 60,
            )
        ),
        flush=True,
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--tag")
    ap.add_argument("--set", default="C")
    ap.add_argument("--work")
    ap.add_argument("--tier", default=TIER)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fp", choices=("p10k", "morgan"), default="p10k")
    ap.add_argument("--bits")
    ap.add_argument(
        "--name",
        default="PC",
        help="11-19: the output's name (PC = the PubChem tier; NP67 = tools/np67.py)",
    )
    a = ap.parse_args(argv)
    run(a)


if __name__ == "__main__":
    main()
