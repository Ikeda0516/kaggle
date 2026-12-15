"""11-21 H-KNOWNSW (E-05): within a chain rank-1/2 same-formula pair with exactly one train-known structure K, put K first iff the
best cosine between the query spectra and K's train spectra >= theta, else put the unknown one first. Base = chain + H-NPFIRST."""

import sys, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc

sys.path.insert(0, "tools")
sys.path.insert(0, "exp/2026-11-21")
import metric as M, c2mix as X
from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
key = lru_cache(maxsize=None)(M.ik14)
W = "/home/yuma/kg/casmi"
THS = (0.5, 0.6, 0.7, 0.8)
MAIN = 0.7
SELF = 0.98


@lru_cache(maxsize=None)
def info(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None
    Chem.RemoveStereochemistry(m)
    return CalcMolFormula(m), Chem.MolToInchiKey(m)[:14]


NP = set(pd.read_parquet(f"{W}/work/npkeys/np_keys.parquet").k)
TR = set(
    pq.read_table(f"{W}/data/train.parquet", columns=["inchikey14"])
    .column(0)
    .to_pylist()
)


def isnp(s):
    return info(s)[1] in NP or key(s) in NP


def kkey(s):  # the train key of s, or None
    for k in (info(s)[1], key(s)):
        if k in TR:
            return k
    return None


def same(L):
    return (
        len(L) >= 2
        and info(L[0])[0] is not None
        and info(L[0])[0] == info(L[1])[0]
    )


def cos(a, b, prec, tol=0.01):
    (ma, ia), (mb, ib) = a, b
    ka, kb = ma <= prec + 0.5, mb <= prec + 0.5
    ma, ia, mb, ib = ma[ka], np.sqrt(ia[ka]), mb[kb], np.sqrt(ib[kb])
    if len(ma) == 0 or len(mb) == 0:
        return 0.0
    used, s = set(), 0.0  # greedy one-to-one matching by product
    pairs = sorted(
        (
            (ia[i] * ib[j], i, j)
            for i in range(len(ma))
            for j in np.nonzero(np.abs(mb - ma[i]) <= tol)[0]
        ),
        reverse=True,
    )
    ui = set()
    for p, i, j in pairs:
        if i in ui or j in used:
            continue
        ui.add(i)
        used.add(j)
        s += p
    return s / (np.linalg.norm(ia) * np.linalg.norm(ib) + 1e-12)


SETS = (
    (
        "cv1b",
        "cv1b",
        "work/cv/cvtest_cv1_answers.parquet",
        "work/cv/comp_tests/cv1_test.parquet",
    ),
    (
        "cv2a",
        "cv2a",
        "work/cv/cvtest_cv2a_answers.parquet",
        "work/cv/comp_tests/cv2a_test.parquet",
    ),
    (
        "cv2b",
        "cv2b",
        "work/cv/cvtest_cv2b_answers.parquet",
        "work/cv/comp_tests/cv2b_test.parquet",
    ),
    (
        "np2b2",
        "r492np2b",
        "work/chain/ans_np2b2.parquet",
        "work/cv/np2b_comp/test.parquet",
    ),
)
todo = []  # (lab, grp, mid, ans key, base list, K index)
for lab, run, ans, tst in SETS:
    sub = X.read_sub(f"{W}/work/base/{run}/submission.csv")
    a = pd.read_parquet(f"{W}/{ans}")
    grp = a["set"] if "set" in a.columns else pd.Series([lab] * len(a))
    for mid, smi, g in zip(a.molecule_id, a.smiles, grp):
        L0 = sub.get(mid, [])
        L = (
            [L0[1], L0[0]] + L0[2:]
            if same(L0) and not isnp(L0[0]) and isnp(L0[1])
            else L0
        )
        kk = [kkey(s) if len(L) >= 2 else None for s in L[:2]]
        ki = (
            (0 if kk[0] else 1)
            if same(L) and (kk[0] is None) != (kk[1] is None)
            else None
        )
        todo.append(
            (
                lab,
                "np2b2" if lab == "np2b2" else g,
                mid,
                key(smi),
                L,
                ki,
                kk[ki] if ki is not None else None,
                tst,
            )
        )
need = {t[6] for t in todo if t[6]}
tr = pq.read_table(
    f"{W}/data/train.parquet",
    columns=[
        "inchikey14",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "precursor_mz",
    ],
    filters=[("inchikey14", "in", list(need))],
).to_pandas()
TS = {
    k: [
        (
            np.asarray(r.ms2_mzs, float),
            np.asarray(r.ms2_normalized_intensities, float),
        )
        for r in g.itertuples()
    ]
    for k, g in tr.groupby("inchikey14")
}
Q = {}
for tst in {t[7] for t in todo}:
    q = pd.read_parquet(f"{W}/{tst}")
    ids = {t[2] for t in todo if t[7] == tst and t[5] is not None}
    for mid, g in q[q.molecule_id.isin(ids)].groupby("molecule_id"):
        Q[(tst, mid)] = [
            (
                (
                    np.asarray(r.ms2_mzs, float),
                    np.asarray(r.ms2_normalized_intensities, float),
                ),
                float(r.precursor_mz),
            )
            for r in g.itertuples()
        ]
rows = []
for lab, grp, mid, k, L, ki, kk, tst in todo:
    s = None
    if (
        ki is not None
    ):  # drop train copies of the query spectra themselves (cos >= SELF)
        qq = Q.get((tst, mid), [])
        M_ = [[cos(qs, ts, prec) for ts in TS.get(kk, [])] for qs, prec in qq]
        keep = [
            j
            for j in range(len(TS.get(kk, [])))
            if not any(row[j] >= SELF for row in M_)
        ]
        s = max((row[j] for row in M_ for j in keep), default=0.0)
    r = dict(
        lab=lab,
        grp=grp,
        b=X.rr(L, k, key),
        s=s,
        ki=ki,
        ansK=(ki is not None and k == key(L[ki])),
    )
    for th in THS:
        n = L
        if ki is not None:
            first = ki if s >= th else 1 - ki
            if first == 1:
                n = [L[1], L[0]] + L[2:]
        r[f"n{th}"] = X.rr(n, k, key)
    rows.append(r)
d = pd.DataFrame(rows)
rng = np.random.default_rng(0)


def se(x):
    x = np.asarray(x)
    return np.std(
        [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    )


p = d[d.ki.notna()]
print(
    "pairs with one known:",
    len(p),
    "| s when answer is K:",
    np.round(np.percentile(p[p.ansK].s, [10, 50, 90]), 2).tolist()
    if p.ansK.any()
    else None,
    "| s when answer is the unknown:",
    np.round(np.percentile(p[~p.ansK & (p.b > 0)].s, [10, 50, 90]), 2).tolist()
    if (~p.ansK & (p.b > 0)).any()
    else None,
)
for th in THS:
    print(f"--- theta {th}{' (registered)' if th == MAIN else ''}")
    for lab in ("cv1b", "main"):
        x0 = d[d.lab == "cv1b"] if lab == "cv1b" else d[d.lab != "cv1b"]
        for name, x in [("ALL", x0)] + list(x0.groupby("grp")):
            dl = x[f"n{th}"] - x.b
            print(
                f"{lab:5s} {name:6s} n {len(x):4d} base {x.b.mean():.4f} new {x[f'n{th}'].mean():.4f} diff {dl.mean():+.4f} SE {se(dl):.4f} up {(dl > 0).sum()} down {(dl < 0).sum()}"
            )
