"""12-09 H-ISDB (PLAN.md): the ISDB post cell. The chain's final 25 of each molecule are re-ordered with the ISDB-LOTUS in-silico
spectra (CFM-ID 4, ISDB v5.0.0, CC BY 4.0; public Kaggle dataset hemantkumarbk/isdb-np-insilico-msms-library, isdb_spectra.parquet,
read as columns only), exactly as the registered CV did (exp/2026-12-09/isdb_cv.py): the cosine of the chain's Stage 7 (square-root
intensities, greedy pairs within 0.015 Da, at least 2 pairs) between the molecule's same-polarity spectra and each candidate's ISDB
spectra, best over the pairs; new score -log(rank) + w * (cos - median cos of the candidates with a spectrum), candidates without one
neutral; lists with fewer than 2 candidates with a spectrum are left alone. Keys: InChIKey first block of the tautomer-canonical
structure (as tools/extd.py), looked up in the union of the file's inchikey14 and inchikey_file first blocks.
Embedded in the notebook by tools/mknb.py ("isdb"); tests: tests/test_isdb_post.py.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

W, NEUTRAL, MIN_PAIRS, TOP = 8.0, "median", 2, 25


def prep_query(mz, it, prec):
    """Return the query peaks as the chain keeps them: positive, at most precursor + 0.5, sorted."""
    m = np.asarray(mz, dtype=np.float64)
    i = np.asarray(it, dtype=np.float64)
    ok = (m > 0) & (i > 0) & (m <= prec + 0.5)
    m, i = m[ok], i[ok]
    o = np.argsort(m)
    return m[o], i[o]


def calc_cosine(qm, qi, rm, ri, tol=0.015):
    """Return (cosine, pairs) exactly as the chain computes them."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, "left")
    j1 = np.searchsorted(rm, qm + tol, "right")
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += p
        n += 1
    return float(s), n


def queries_of(test):
    """Return {molecule: [query]} from a test frame (peaks and polarity)."""
    out = {}
    for r in test.itertuples(index=False):
        prec = float(r.precursor_mz)
        mode = 1 if "pos" in str(getattr(r, "ionization_mode", "positive")).lower() else -1
        m, i = prep_query(r.ms2_mzs, r.ms2_normalized_intensities, prec)
        out.setdefault(str(r.molecule_id), []).append(dict(mz=m, it=i, prec=prec, mode=mode))
    return out


def _valid(p):
    return "sample_submission" not in p.replace("\\", "/").split("/")


def find_test(inp):
    """Return the competition's test.parquet, as the chain finds it."""
    ps = sorted((p for p in glob.glob(inp + "/**/test.parquet", recursive=True) if _valid(p)),
                key=lambda p: ("mass-spectra" not in p.lower(), len(p)))
    if not ps:
        raise FileNotFoundError("test.parquet")
    return ps[0]


def find_isdb(inp):
    """Return the ISDB spectra file."""
    ps = sorted(glob.glob(inp + "/**/isdb_spectra.parquet", recursive=True), key=len)
    if not ps:
        raise FileNotFoundError("isdb_spectra.parquet")
    return ps[0]


def rerank_idx(keys, cos, w=W, neutral=NEUTRAL):
    """Return the new order (indices) by -log(rank) + w * (cos - median); cos holds the candidates with a spectrum."""
    present = [cos[k] for k in keys if k in cos]
    if len(present) < 2 or w == 0:
        return list(range(len(keys)))
    med = float(np.median(present))
    miss = 0.0 if neutral == "median" else w * (0.0 - med)

    def score(i):
        k = keys[i]
        return -np.log(i + 1.0) + (w * (cos[k] - med) if k in cos else miss)

    return sorted(range(len(keys)), key=lambda i: (-score(i), i))


def best_cos(queries, specs, min_pairs=MIN_PAIRS):
    """Return the best cosine between the queries and the spectra {mode: [(mz, it)]} of the same polarity (0 if none)."""
    best = 0.0
    for q in queries:
        for m, i in specs.get(q["mode"], ()):
            c, n = calc_cosine(q["mz"], q["it"], m, i)
            if n >= min_pairs and c > best:
                best = c
    return best


def load_isdb(path, need):
    """Return {key14: {mode: [(mz, it)]}} for the keys in need (inchikey14 or the first block of inchikey_file)."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    t = pq.read_table(path, columns=["inchikey14", "inchikey_file", "polarity", "mz", "intensity"])
    k14 = t.column("inchikey14").to_pylist()
    kf = [None if x is None else str(x)[:14] for x in t.column("inchikey_file").to_pylist()]
    need = set(need)
    rows = [r for r in range(len(k14)) if k14[r] in need or kf[r] in need]
    sub = t.take(rows)
    pol = sub.column("polarity").to_pylist()
    mz = sub.column("mz").to_pylist()
    it = sub.column("intensity").to_pylist()
    out = {}
    for j, r in enumerate(rows):
        mode = 1 if str(pol[j]).lower().startswith("pos") else -1
        m = np.asarray(mz[j], dtype=np.float64)
        i = np.asarray(it[j], dtype=np.float64)
        ok = (m > 0) & (i > 0)
        o = np.argsort(m[ok])
        spec = (m[ok][o], i[ok][o])
        for k in {k14[r], kf[r]} & need:
            out.setdefault(k, {}).setdefault(mode, []).append(spec)
    return out


def run(work="/kaggle/working", inp="/kaggle/input", w=W):
    """Re-rank work/submission.csv; return a status line. Raises before writing anything when something is missing."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    memo = {}

    def k14(s):
        if s not in memo:
            try:
                m = Chem.MolFromSmiles(s)
                memo[s] = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if m is not None else ""
            except Exception:
                memo[s] = ""
        return memo[s]

    sub_path = os.path.join(work, "submission.csv")
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    isdb_path = find_isdb(inp)
    q = queries_of(pd.read_parquet(find_test(inp)))
    lists = [[x for x in s.split(";") if x][:TOP] for s in sub.smiles.astype(str)]
    keys = [[k14(x) for x in smis] for smis in lists]
    isdb = load_isdb(isdb_path, {k for ks in keys for k in ks if k})
    out, n2, moved, first = [], 0, 0, 0
    for mid, smis, ks in zip(sub.molecule_id.astype(str), lists, keys):
        cos = {}
        if mid in q:
            for k in ks:
                if k and k in isdb and k not in cos:
                    cos[k] = best_cos(q[mid], isdb[k])
        n2 += sum(k in cos for k in ks) >= 2
        order = rerank_idx(ks, cos, w)
        new = [smis[i] for i in order]
        moved += new != smis
        first += bool(smis) and new[0] != smis[0]
        out.append(";".join(new))
    res = sub.copy()
    res["smiles"] = [o if o else s for o, s in zip(out, sub.smiles.astype(str))]
    lens = res.smiles.str.split(";").map(len)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    assert ((lens >= 1) & (lens <= TOP)).all()
    assert all(sorted(a.split(";")) == sorted(b) for a, b in zip(res.smiles, lists) if b)
    sub.to_csv(os.path.join(work, "submission_before_post.csv"), index=False)
    tmp = os.path.join(work, "submission.tmp.csv")
    res.to_csv(tmp, index=False)
    os.replace(tmp, sub_path)
    audit = dict(molecules=len(sub), isdb_keys=len(isdb), lists_with_2=int(n2), moved=int(moved), new_rank1=int(first), w=w)
    with open(os.path.join(work, "isdb_audit.json"), "w") as f:
        json.dump(audit, f)
    return "applied: " + json.dumps(audit)
