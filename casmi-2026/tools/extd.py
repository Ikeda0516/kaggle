"""12-08 H-EXTLIB (PLAN.md): the "Source D" post cell. The declared extra libraries' spectra of structures that train, MassBank and
GNPS-full do not hold (private dataset ikeda0516/casmi-extlib-d, built by exp/2026-12-08/extlib_d.py) are matched the way the chain's own
Stage 7 matches Sources A and B (s531 notebook, _apex_extlib_overlay): same ion mode, precursor within 10 ppm + 0.002 Da, cosine of
square-root intensities over greedy pairs within 0.015 Da, at least 4 pairs, the best over the molecule's spectra, the match's exact
mass within 15 ppm of the query's neutral mass, cosine >= 0.80 to rank 1 and [0.72, 0.80) to rank 2. A molecule is left alone when the
chain's library evidence is already strong (library_max >= 0.90) or Sources A and B match it at least as well (the chain placed that).
The simulation on the clean sets (exp/2026-12-08/extlib_sim.py) moves 2 of 1,810 molecules when their answers are not in Source D.
Embedded in the notebook by tools/mknb.py ("extd"); tests: tests/test_extd.py.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

ADDUCT_DELTA = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M+NH4]+": 18.033823,
    "[M+CH2O2-H]-": 44.998201, "[M+HCOO]-": 44.998201, "[M+CHO2]-": 44.998201, "[M+Cl]-": 34.969402,
    "[M-H2O+H]+": -17.003289, "[M+CH3COO]-": 59.013851,
    "[M-2H2O+H]+": -35.013853, "[M-H2O-H]-": -19.017841,
}
TAU, TIER2, K_PEAKS, MAX_PPM, LIB_TAU, TOP = 0.80, 0.72, 4, 15.0, 0.90, 25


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


class Refs:
    """Reference spectra sorted by precursor m/z: prec, mode (+1/-1), smiles, and a peaks getter by original index."""

    def __init__(self, prec, mode, smiles, peaks):
        self.order = np.argsort(np.asarray(prec, dtype=np.float64), kind="stable")
        self.prec = np.asarray(prec, dtype=np.float64)[self.order]
        self.mode = np.asarray(mode)[self.order]
        self.smiles = np.asarray(smiles, dtype=object)[self.order]
        self.peaks = peaks

    def best(self, queries, k=K_PEAKS):
        """Return (cosine, pairs, smiles, query neutral mass) of the best match over the queries, or (0, 0, None, 0)."""
        out = (0.0, 0, None, 0.0)
        for q in queries:
            tol = q["prec"] * 10e-6 + 0.002
            lo = np.searchsorted(self.prec, q["prec"] - tol, "left")
            hi = np.searchsorted(self.prec, q["prec"] + tol, "right")
            for r in range(lo, hi):
                if self.mode[r] != q["mode"]:
                    continue
                rm, ri = self.peaks(int(self.order[r]))
                c, n = calc_cosine(q["mz"], q["it"], rm, ri)
                if n >= k and c > out[0]:
                    out = (c, n, self.smiles[r], q["nm"])
        return out


def place(smis, keys, msmi, mkey, cos, tau=TAU, tier2=TIER2):
    """Return the SMILES list after the chain's placing of a match (msmi, key mkey, cosine cos); keys[i] is the key of smis[i]."""
    smis, keys = list(smis), list(keys)
    if not smis or not mkey:
        return smis[:TOP]
    if cos >= tau:
        if keys[0] == mkey:
            return smis[:TOP]
        if mkey in keys[1:]:
            j = keys.index(mkey, 1)
            return ([smis[j], smis[0]] + [s for i, s in enumerate(smis[1:], 1) if i != j])[:TOP]
        rest = [s for s, k in zip(smis[1:], keys[1:]) if k != mkey and s != msmi]
        return ([msmi, smis[0]] + rest)[:TOP]
    if tier2 is not None and cos >= tier2:
        if mkey in keys[:2]:
            return smis[:TOP]
        if mkey in keys[2:]:
            j = keys.index(mkey, 2)
            return ([smis[0], smis[j]] + [s for i, s in enumerate(smis[1:], 1) if i != j])[:TOP]
        return ([smis[0], msmi] + smis[1:])[:TOP]
    return smis[:TOP]


def queries_of(test):
    """Return {molecule: [query]} from a test frame, as the chain builds them."""
    out = {}
    for r in test.itertuples(index=False):
        prec = float(r.precursor_mz)
        mode = 1 if "pos" in str(getattr(r, "ionization_mode", "positive")).lower() else -1
        m, i = prep_query(r.ms2_mzs, r.ms2_normalized_intensities, prec)
        nm = prec - ADDUCT_DELTA.get(str(getattr(r, "adduct", "")), 1.007276 * mode)
        out.setdefault(str(r.molecule_id), []).append(dict(mz=m, it=i, prec=prec, mode=mode, nm=nm))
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


def load_d(inp):
    """Return Source D as Refs, from the directory holding extd_meta.parquet."""
    ps = sorted(glob.glob(inp + "/**/extd_meta.parquet", recursive=True), key=len)
    if not ps:
        raise FileNotFoundError("extd_meta.parquet")
    d = os.path.dirname(ps[0])
    meta = pd.read_parquet(ps[0], columns=["smiles", "precursor_mz", "ionization_mode"])
    off = np.load(os.path.join(d, "extd_offsets.npy"))
    mz = np.load(os.path.join(d, "extd_mz.npy"))
    it = np.load(os.path.join(d, "extd_in.npy"))
    if len(off) != len(meta) + 1 or off[-1] != len(mz) or len(mz) != len(it):
        raise ValueError("Source D files do not agree")
    mode = np.where(meta.ionization_mode.astype(str).values == "positive", 1, -1)
    return Refs(meta.precursor_mz.astype(float).values, mode, meta.smiles.astype(str).values,
                lambda i: (mz[off[i]:off[i + 1]].astype(np.float64), it[off[i]:off[i + 1]].astype(np.float64)))


def load_ab(inp, windows):
    """Return the chain's Sources A (GNPS-full) and B (MassBank harmonized) as Refs, only the references inside the windows
    [(lo, hi)] of precursor m/z (the queries of the molecules Source D matched)."""
    precs, modes, smis, getters = [], [], [], []

    def inside(p):
        p = np.asarray(p, dtype=np.float64)
        ok = np.zeros(len(p), dtype=bool)
        for lo, hi in windows:
            ok |= (p >= lo) & (p <= hi)
        return ok

    ps = sorted((p for p in glob.glob(inp + "/**/ext_meta.parquet", recursive=True) if _valid(p)), key=len)
    if ps:
        d = os.path.dirname(ps[0])
        meta = pd.read_parquet(ps[0])
        mz_all = np.load(os.path.join(d, "ext_mz.npy"), mmap_mode="r")
        in_all = np.load(os.path.join(d, "ext_in.npy"), mmap_mode="r")
        ok = inside(meta.precursor_mz.astype(float).values)
        if "source_library" in meta.columns:
            ok &= ~meta.source_library.astype(str).str.contains("NIST", case=False, na=False).values
        for i in np.flatnonzero(ok):
            m = np.asarray(mz_all[i], dtype=np.float64)
            t = np.asarray(in_all[i], dtype=np.float64)
            keep = (m > 0) & (t > 0)
            o = np.argsort(m[keep])
            precs.append(float(meta.precursor_mz.iat[i]))
            modes.append(1 if "pos" in str(meta.ionization_mode.iat[i]).lower() else -1)
            smis.append(str(meta.normalized_smiles.iat[i]))
            getters.append((m[keep][o], t[keep][o]))
    ps = sorted((p for p in glob.glob(inp + "/**/spectra.parquet", recursive=True) if _valid(p)),
                key=lambda p: ("massbank" not in p.lower(), len(p)))
    if ps and "massbank" in ps[0].lower():
        mb = pd.read_parquet(ps[0], columns=["smiles", "exact_mass", "ion_mode", "mzs", "intensities", "is_casmi_subset"])
        mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
        mode = np.where(mb.ion_mode.astype(str).str.lower().str.contains("pos").values, 1, -1)
        prec = mb.exact_mass.astype(float).values + 1.007276 * mode
        for j in np.flatnonzero(inside(prec)):
            m = np.asarray(mb.mzs.iat[j], dtype=np.float64)
            t = np.asarray(mb.intensities.iat[j], dtype=np.float64)
            keep = (m > 0) & (t > 0)
            o = np.argsort(m[keep])
            precs.append(float(prec[j]))
            modes.append(int(mode[j]))
            smis.append(str(mb.smiles.iat[j]))
            getters.append((m[keep][o], t[keep][o]))
    return Refs(precs, modes, smis, lambda i: getters[i])


def run(work="/kaggle/working", inp="/kaggle/input"):
    """Apply Source D to work/submission.csv; return a status line. Raises before writing anything when something is missing."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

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
    q = queries_of(pd.read_parquet(find_test(inp)))
    d = load_d(inp)
    lib_max = {}
    ev = os.path.join(work, "frozen_candidate_evidence.parquet")
    if os.path.exists(ev):
        try:
            e = pd.read_parquet(ev, columns=["molecule_id", "library_max"])
            lib_max = {str(m): float(v) for m, v in e.groupby("molecule_id", sort=False).library_max.max().items()}
        except Exception:
            lib_max = {}
    hits, shielded, mass_rejected = {}, 0, 0
    for mid in sub.molecule_id.astype(str):
        if mid not in q:
            continue
        c, n, smi, nm = d.best(q[mid])
        if smi is None or c < TIER2:
            continue
        if lib_max.get(mid, 0.0) >= LIB_TAU:
            shielded += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        mw = CalcExactMolWt(mol) if mol is not None else None
        if mw is None or nm <= 0 or abs(mw - nm) / nm > MAX_PPM * 1e-6:
            mass_rejected += 1
            continue
        hits[mid] = (c, smi)
    windows = [(x["prec"] - (x["prec"] * 10e-6 + 0.002), x["prec"] + (x["prec"] * 10e-6 + 0.002)) for m in hits for x in q[m]]
    ab = load_ab(inp, windows) if hits else None
    live = {m: h for m, h in hits.items() if h[0] > ab.best(q[m])[0]}
    out, first, moved = [], 0, 0
    for mid, s in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        smis = [x for x in s.split(";") if x]
        if mid in live and smis:
            c, msmi = live[mid]
            new = place(smis, [k14(x) for x in smis], msmi, k14(msmi), c)
            moved += new != smis[:TOP]
            first += new[0] != smis[0]
            smis = new
        out.append(";".join(smis) if smis else s)
    res = sub.copy()
    res["smiles"] = out
    lens = res.smiles.str.split(";").map(len)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    assert ((lens >= 1) & (lens <= TOP)).all()
    assert res.smiles.str.split(";").map(lambda a: all(a) and len(set(a)) == len(a)).all()
    sub.to_csv(os.path.join(work, "submission_before_post.csv"), index=False)
    tmp = os.path.join(work, "submission.tmp.csv")
    res.to_csv(tmp, index=False)
    os.replace(tmp, sub_path)
    audit = dict(molecules=len(sub), d_hits=len(hits), live=len(live), moved=moved, new_rank1=first, shielded=shielded,
                 mass_rejected=mass_rejected)
    with open(os.path.join(work, "extd_audit.json"), "w") as f:
        json.dump(audit, f)
    return "applied: " + json.dumps(audit)
