"""11-16 H-GEN1 (PLAN.md, registered before any result): class-3 candidates by one-step transformations of DB structures (tools/derive.py).
Scene S3: the true structure is taken out of the v2 DB. For a query of neutral mass M and each rule (mass difference d): parents = DB
structures within 5 ppm of M - d, the 20 best by the fingerprint log-likelihood under the query's predicted fingerprint; products with a
mass within 5 ppm of M that are not DB structures become candidates, ranked by the log-likelihood of their own fingerprint.
--mode S2 (H-GEN1b): the answer stays in the DB (it can be a parent; products that equal it are DB structures and are dropped).
Out: oof/gen1_<tag>_<set>_<mode>.parquet (mol, n_prod, recall, rank, rr, rule), work/fp/<tag>/gen1_<set>_<mode>.npz (per molecule its 60 best
products: score = log-likelihood, ppm, isans, smiles; off) and the summary line.
Run: tools/dock.sh run python exp/2026-11-16/gen1.py --tag fp_wide_e8 --set A [--mode S2] [--limit N]"""

import argparse, json, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, "tools")
import fpmodel as F, cv2 as V, derive as G, metric as M
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

D = "/home/yuma/kg/casmi/work"
W0 = D
PPM = 5.0
NPAR = 20
KEEP = 60
EMPTY = (
    np.zeros(0, np.float32),
    np.zeros(0, np.float32),
    np.zeros(0, bool),
    [],
)
NPAR2 = 8
_MOVE = [
    "O-methyl",
    "N-methyl",
    "C-methyl",
    "hydroxyl",
    "acetyl",
    "hexosyl",
    "deoxyhexosyl",
    "pentosyl",
]
_UNDO = {
    "O-methyl": "O-demethyl",
    "N-methyl": "N-demethyl",
    "C-methyl": "C-demethyl",
    "hydroxyl": "dehydroxyl",
    "acetyl": "deacetyl",
    "hexosyl": "dehexosyl",
    "deoxyhexosyl": "dedeoxyhexosyl",
    "pentosyl": "depentosyl",
}
PAIRS = (
    [(_UNDO[x], x) for x in _MOVE]  # a substituent moves to another position
    + [
        ("N-demethyl", "O-methyl"),
        ("O-demethyl", "N-methyl"),
        ("O-demethyl", "C-methyl"),
        ("C-demethyl", "O-methyl"),  # a methyl hops between atoms
        ("reduce-CC", "desaturate"),
        ("reduce-CO", "oxidize-OH"),
        ("dehydrate", "hydrate"),  # a double bond / carbonyl / hydroxyl moves
        ("hydroxyl", "O-methyl"),
        ("O-demethyl", "dehydroxyl"),
        ("hydroxyl", "hydroxyl"),
        ("dehydroxyl", "dehydroxyl"),
        ("O-methyl", "O-methyl"),
        ("O-demethyl", "O-demethyl"),
        ("C-methyl", "C-methyl"),
        ("C-demethyl", "C-demethyl"),
        ("hydroxyl", "oxidize-OH"),
        ("dehexosyl", "deoxyhexosyl"),
        ("dedeoxyhexosyl", "hexosyl"),
        ("dehexosyl", "pentosyl"),
        ("depentosyl", "hexosyl"),
    ]
)
G_ = {}


def one(i):
    db, z, smi = G_["db"], G_["z"], G_["smi"]
    m, key, Mq, p = z["mol"][i], z["key"][i], float(z["mass"][i]), z["prob"][i]
    if not np.isfinite(Mq):
        return (m, 0, 0, 0, 0.0, "", EMPTY)
    o, ms = G_["order"], G_["ms"]
    if (
        "logit" in z
    ):  # a model scored by f.z (the public FPNet's logits, tools/fpft.py)
        lgv = z["logit"][i].astype(np.float64)
        ll = lambda bits: bits @ lgv
    else:
        lp = np.log(np.clip(p.astype(np.float64), 1e-4, 1 - 1e-4))
        l1 = np.log(1 - np.clip(p.astype(np.float64), 1e-4, 1 - 1e-4))
        ll = lambda bits: bits @ lp + (1 - bits) @ l1
    prods = {}
    for rule, pm in G.parent_masses(Mq):
        if pm < 50:
            continue
        tol = pm * PPM * 1e-6
        a, b = np.searchsorted(ms, [pm - tol, pm + tol])
        c = o[a:b]
        if G_["mode"] == "S3":
            c = c[
                db["key"][c] != key
            ]  # S3: the answer is not in the DB (it cannot be a parent)
        if len(c) == 0:
            continue
        if len(c) > NPAR:
            c = c[
                np.argsort(
                    -ll(np.unpackbits(db["fp"][c], axis=1).astype(np.float32))
                )[:NPAR]
            ]
        for r in c:
            for s in G.apply_rule(smi[r], rule, 32):
                if s not in prods:
                    prods[s] = rule
    for r1, r2 in G_[
        "pairs"
    ]:  # H-GEN2: two steps (formula-preserving edits and common double steps)
        pm = Mq - G.RULES[r1][0] - G.RULES[r2][0]
        if pm < 50:
            continue
        tol = pm * PPM * 1e-6
        a, b = np.searchsorted(ms, [pm - tol, pm + tol])
        c = o[a:b]
        if G_["mode"] == "S3":
            c = c[db["key"][c] != key]
        if len(c) == 0:
            continue
        if len(c) > NPAR2:
            c = c[
                np.argsort(
                    -ll(np.unpackbits(db["fp"][c], axis=1).astype(np.float32))
                )[:NPAR2]
            ]
        for r in c:
            for mid in G.apply_rule(smi[r], r1, 12):
                for s in G.apply_rule(mid, r2, 12):
                    if s not in prods:
                        prods[s] = r1 + ">" + r2
    if not prods:
        return (m, 0, 0, 0, 0.0, "", EMPTY)
    S = list(prods)
    mols = [Chem.MolFromSmiles(s) for s in S]
    keep = [
        j
        for j, x in enumerate(mols)
        if x is not None and abs(ExactMolWt(x) - Mq) <= Mq * PPM * 1e-6
    ]
    S = [S[j] for j in keep]
    if not S:
        return (m, 0, 0, 0, 0.0, "", EMPTY)
    raw = [Chem.MolToInchiKey(mols[j])[:14] for j in keep]
    new = [
        j
        for j, k in enumerate(raw)
        if k not in G_["dbkeys"] or (k == key and G_["mode"] == "S3")
    ]  # not a DB structure (S3: the answer was taken out)
    seen = set()
    uniq = []
    for j in new:
        if raw[j] not in seen:
            seen.add(raw[j])
            uniq.append(j)
    S = [S[j] for j in uniq]
    if not S:
        return (m, 0, 0, 0, 0.0, "", EMPTY)
    bits = np.stack([np.unpackbits(G_["fpfn"](s)) for s in S]).astype(
        np.float32
    )
    sc = ll(bits)
    order = np.argsort(-sc, kind="stable")
    pm_ = np.array(
        [
            (ExactMolWt(Chem.MolFromSmiles(S[j])) - Mq) / Mq * 1e6
            for j in order[:KEEP]
        ]
    )
    rank = 0
    rule = ""
    for pos, j in enumerate(
        order[:200]
    ):  # the metric's key (slow) only for the best 200
        if M.ik14(S[j]) == key:
            rank = pos + 1
            rule = prods[S[j]]
            break
    top = order[:KEEP]
    isans = np.zeros(len(top), bool)
    if 0 < rank <= KEEP:
        isans[rank - 1] = True
    return (
        m,
        len(S),
        int(rank > 0),
        rank,
        1.0 / rank if 0 < rank <= 25 else 0.0,
        rule,
        (
            sc[top].astype(np.float32),
            pm_.astype(np.float32),
            isans,
            [S[j] for j in top],
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="fp_wide_e8")
    ap.add_argument("--set", default="A")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=("S2", "S3"), default="S3")
    ap.add_argument(
        "--pairs",
        action="store_true",
        help="H-GEN2: two-step products too (outputs gen2_*)",
    )
    ap.add_argument(
        "--work",
        default=None,
        help="another work directory for the DB fingerprint and the predictions (e.g. work_p10k)",
    )
    a = ap.parse_args()
    t0 = time.time()
    G_["mode"] = a.mode
    G_["pairs"] = PAIRS if a.pairs else []
    gname = "gen2" if a.pairs else "gen1"
    global D
    if a.work:
        D = a.work
    db = V.load_db(D, with_c=(a.set == "C" and a.mode == "S2"))
    if db["fp"].shape[1] == 256:
        G_["fpfn"] = F.morgan_packed
    else:  # the public 10,226-bit fingerprint (tools/fp10k.py)
        import fp10k

        bidx = np.load(f"{W0}/pool/fp_bits.npy").astype(np.int64)
        nby = db["fp"].shape[1]
        G_["fpfn"] = lambda s_: np.pad(
            fp10k.packed(s_, bidx), (0, nby - (len(bidx) + 7) // 8)
        )
    st0 = None
    st = pd.read_parquet(f"{W0}/structs.parquet")
    pool = pd.read_parquet(
        f"{W0}/pool/pool_meta.parquet", columns=["key", "smiles"]
    )
    s_of = dict(zip(pool.key, pool.smiles))
    s_of.update(dict(zip(st.ik14c, st.smiles)))
    if a.set == "C" and a.mode == "S2":
        sc_ = pd.read_parquet(f"{W0}/cv/structs_C.parquet")
        s_of.update(dict(zip(sc_.ik14c, sc_.smiles)))
    smi = np.array([s_of[k] for k in db["key"]], dtype=object)
    z = dict(np.load(f"{D}/fp/{a.tag}/pred_{a.set}.npz", allow_pickle=False))
    idx = np.arange(len(z["mol"]))
    if a.limit:
        idx = np.random.default_rng(0).choice(
            idx, min(a.limit, len(idx)), replace=False
        )
    o = np.argsort(db["mass"], kind="stable")
    G_.update(
        db=db,
        z=z,
        smi=smi,
        order=o,
        ms=db["mass"][o],
        dbkeys=set(db["key"].tolist()),
    )
    with Pool(14) as p:
        rows = p.map(one, idx.tolist(), chunksize=2)
    df = pd.DataFrame(
        [r[:6] for r in rows],
        columns=["mol", "n_prod", "recall", "rank", "rr", "rule"],
    )
    df.to_parquet(f"oof/{gname}_{a.tag}_{a.set}_{a.mode}.parquet", index=False)
    off = np.cumsum([0] + [len(r[6][0]) for r in rows])
    np.savez(
        f"{D}/fp/{a.tag}/{gname}_{a.set}_{a.mode}.npz",
        mol=np.array([r[0] for r in rows], dtype=str),
        off=off,
        score=np.concatenate([r[6][0] for r in rows]),
        ppm=np.concatenate([r[6][1] for r in rows]),
        isans=np.concatenate([r[6][2] for r in rows]),
        smiles=np.array([x for r in rows for x in r[6][3]], dtype=str),
    )
    x = df.rr.values
    rng = np.random.default_rng(0)
    se = float(
        np.std(
            [x[rng.integers(0, len(x), len(x))].mean() for _ in range(1000)]
        )
    )
    print(
        json.dumps(
            dict(
                gen=gname,
                set=a.set,
                mode=a.mode,
                tag=a.tag,
                n=len(df),
                products_median=float(df.n_prod.median()),
                recall_top200=float(df.recall.mean()),
                mrr25=float(x.mean()),
                se=se,
                hit1=float((df["rank"] == 1).mean()),
                hit25=float(((df["rank"] > 0) & (df["rank"] <= 25)).mean()),
                minutes=(time.time() - t0) / 60,
                rules=df[df.rr > 0].rule.value_counts().to_dict(),
            )
        )
    )


if __name__ == "__main__":
    main()
