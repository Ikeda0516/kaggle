"""12-08 H-EXTLIB (PLAN.md): what Source D would do to the chain's final lists on sets whose answers it never holds.

usage (DL-BoxII): python exp/2026-12-08/extlib_sim.py OUT.json [CHAIN=s531snap] [SETS=np2b2f,np3,nk2f,nkf,ev250]
Source D (exp/2026-12-08/extlib_d.py) holds no structure of train.parquet, so on the four clean sets and on ev250 every Source D match is a
wrong structure: the change of the reciprocal rank is the harm a post cell would do. The match and the placing follow the chain's own
Stage 7 (_apex_extlib_overlay of the s531 notebook): same ion mode, precursor within 10 ppm + 0.002 Da, cosine of square-root
intensities with greedy pairs within 0.015 Da, at least 4 pairs, the best over the molecule's spectra, the exact mass of the match
within 15 ppm of the query's neutral mass (else nothing), cosine >= 0.80 to rank 1 and [0.72, 0.80) to rank 2. A molecule is left alone
when the chain's own Sources A and B (the set's own copies, answers removed) match at least as well: the chain placed that already.
Tests: tests/test_extlib_sim.py.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path("/var/tmp/casmi_base/in")
EXTD = Path("/home/yuma/kg/casmi/work/endgame/extd")
GN = "taeyangg4__casmi26-extlib-gnps-full"
MB = "samartalwar__casmi-2026-spectral-library-massbankharmonized"
ADDUCT_DELTA = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M+NH4]+": 18.033823,
    "[M+CH2O2-H]-": 44.998201, "[M+HCOO]-": 44.998201, "[M+CHO2]-": 44.998201, "[M+Cl]-": 34.969402,
    "[M-H2O+H]+": -17.003289, "[M+CH3COO]-": 59.013851,
}
TAU, TIER2, K_PEAKS, MAX_PPM = 0.80, 0.72, 4, 15.0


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

    def __init__(self, prec, mode, smiles, peaks, keys=None):
        self.order = np.argsort(np.asarray(prec, dtype=np.float64), kind="stable")
        self.prec = np.asarray(prec, dtype=np.float64)[self.order]
        self.mode = np.asarray(mode)[self.order]
        self.smiles = np.asarray(smiles, dtype=object)[self.order]
        self.keys = None if keys is None else np.asarray(keys, dtype=object)[self.order]
        self.peaks = peaks

    def best(self, queries, k=K_PEAKS, banned=frozenset()):
        """Return (cosine, pairs, smiles, query neutral mass) of the best match over the queries, or (0, 0, None, 0).
        References whose key is in banned (the set's own answers, 12-08) are skipped."""
        out = (0.0, 0, None, 0.0)
        for q in queries:
            tol = q["prec"] * 10e-6 + 0.002
            lo = np.searchsorted(self.prec, q["prec"] - tol, "left")
            hi = np.searchsorted(self.prec, q["prec"] + tol, "right")
            for r in range(lo, hi):
                if self.mode[r] != q["mode"]:
                    continue
                if banned and self.keys is not None and self.keys[r] in banned:
                    continue
                rm, ri = self.peaks(int(self.order[r]))
                c, n = calc_cosine(q["mz"], q["it"], rm, ri)
                if n >= k and c > out[0]:
                    out = (c, n, self.smiles[r], q["nm"])
        return out


def place(keys, mkey, cos, tau=TAU, tier2=TIER2):
    """Return the list after the chain's placing of a match with key mkey and cosine cos (keys only, at most 25)."""
    keys = list(keys)
    if not keys or not mkey:
        return keys[:25]
    if cos >= tau:
        if keys[0] == mkey:
            return keys[:25]
        rest = [k for k in keys[1:] if k != mkey]
        return ([mkey, keys[0]] + rest)[:25]
    if tier2 is not None and cos >= tier2:
        if mkey in keys[:2]:
            return keys[:25]
        rest = [k for k in keys[1:] if k != mkey]
        return ([keys[0], mkey] + rest)[:25]
    return keys[:25]


def rr(keys, ans):
    """Return the reciprocal rank of ans in keys (0 when absent)."""
    for i, k in enumerate(keys[:25]):
        if k == ans:
            return 1.0 / (i + 1)
    return 0.0


def queries_of(test):
    """Return {molecule: [query]} from a test frame, as the chain builds them."""
    out = {}
    for r in test.itertuples(index=False):
        prec = float(r.precursor_mz)
        mode = 1 if "pos" in str(r.ionization_mode).lower() else -1
        m, i = prep_query(r.ms2_mzs, r.ms2_normalized_intensities, prec)
        nm = prec - ADDUCT_DELTA.get(str(r.adduct), 1.007276 * mode)
        out.setdefault(str(r.molecule_id), []).append(dict(mz=m, it=i, prec=prec, mode=mode, nm=nm))
    return out


def load_d():
    """Return Source D as Refs."""
    meta = pd.read_parquet(EXTD / "extd_meta.parquet")
    off = np.load(EXTD / "extd_offsets.npy")
    mz = np.load(EXTD / "extd_mz.npy")
    it = np.load(EXTD / "extd_in.npy")
    mode = np.where(meta.ionization_mode.values == "positive", 1, -1)
    return Refs(meta.precursor_mz.values, mode, meta.smiles.values,
                lambda i: (mz[off[i]:off[i + 1]].astype(np.float64), it[off[i]:off[i + 1]].astype(np.float64)),
                keys=meta.inchikey14.values)


def load_ab(suffix_gn, suffix_mb):
    """Return the chain's Sources A (GNPS-full) and B (MassBank) of a set's own copies as Refs."""
    from rdkit.Chem import Descriptors  # noqa: F401  (the caller's environment has RDKit)

    g = IN / (GN + suffix_gn)
    meta = pd.read_parquet(g / "ext_meta.parquet")
    mz_all = np.load(g / "ext_mz.npy", mmap_mode="r")
    in_all = np.load(g / "ext_in.npy", mmap_mode="r")
    keep = np.ones(len(meta), dtype=bool)
    if "source_library" in meta.columns:
        keep &= ~meta.source_library.astype(str).str.contains("NIST", case=False, na=False).values
    idx = np.flatnonzero(keep)
    prec = meta.precursor_mz.astype(float).values[idx]
    mode = np.where(meta.ionization_mode.astype(str).str.lower().str.contains("pos").values[idx], 1, -1)
    smi = meta.normalized_smiles.astype(str).values[idx]

    def gpeaks(j):
        m = np.asarray(mz_all[idx[j]], dtype=np.float64)
        i = np.asarray(in_all[idx[j]], dtype=np.float64)
        ok = (m > 0) & (i > 0)
        o = np.argsort(m[ok])
        return m[ok][o], i[ok][o]

    mb = pd.read_parquet(IN / (MB + suffix_mb) / "spectra.parquet",
                         columns=["smiles", "exact_mass", "ion_mode", "mzs", "intensities", "is_casmi_subset"])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()].reset_index(drop=True)
    mmode = np.where(mb.ion_mode.astype(str).str.lower().str.contains("pos").values, 1, -1)
    mprec = mb.exact_mass.astype(float).values + 1.007276 * mmode
    n_g = len(idx)

    def peaks(j):
        if j < n_g:
            return gpeaks(j)
        r = mb.iloc[j - n_g]
        m = np.asarray(r.mzs, dtype=np.float64)
        i = np.asarray(r.intensities, dtype=np.float64)
        ok = (m > 0) & (i > 0)
        o = np.argsort(m[ok])
        return m[ok][o], i[ok][o]

    return Refs(np.concatenate([prec, mprec]), np.concatenate([mode, mmode]),
                np.concatenate([smi, mb.smiles.astype(str).values]), peaks)


def main():
    """Simulate a Source D post cell on each set and write the numbers."""
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    import allnb_hold as H
    import box_ev
    import sameenv as E
    from casmi import allnb
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    RDLogger.DisableLog("rdApp.*")
    box_ev.register()
    out_path = Path(sys.argv[1])
    opt = dict(a.split("=", 1) for a in sys.argv[2:])
    chain = opt.get("CHAIN", "s531snap")
    sets = opt.get("SETS", "np2b2f,np3,nk2f,nkf,ev250").split(",")
    d = load_d()
    res = {}
    for s in sets:
        test = pd.read_parquet(IN / f"{s}_comp/test.parquet")
        q = queries_of(test)
        ans = H.answers(s)
        mols = sorted(m for m in q if m in ans)
        lists = E.key_lists(E.sources(s)[chain], mols)
        banned = set()
        if opt.get("BAN", "1") == "1":  # the set's answers out of Source D: raw and tautomer-normalised InChIKey14
            a = pd.read_parquet(Path("/home/yuma/kg/casmi/work/chain") / f"{allnb.SETS[s][0]}.parquet")
            for x in a.smiles.astype(str):
                mol = Chem.MolFromSmiles(x)
                if mol is not None:
                    banned.add(Chem.MolToInchiKey(mol)[:14])
            banned |= set(ans.values())
        hits = {}
        for m in mols:
            c, n, smi, nm = d.best(q[m], banned=banned)
            if smi is None or c < TIER2:
                continue
            mol = Chem.MolFromSmiles(smi)
            mw = CalcExactMolWt(mol) if mol is not None else None
            if mw is None or nm <= 0 or abs(mw - nm) / nm > MAX_PPM * 1e-6:
                continue
            hits[m] = dict(cos=c, n=n, smiles=smi)
        sfx = allnb.SETS[s][1]
        ab = load_ab(sfx.get(GN, ""), sfx.get(MB, "")) if hits else None
        for m, h in hits.items():
            h["ab_cos"] = ab.best(q[m])[0]
        live = {m: h for m, h in hits.items() if h["cos"] > h["ab_cos"]}
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "d.csv"
            pd.DataFrame(dict(molecule_id=list(live), smiles=[h["smiles"] for h in live.values()])).to_csv(f, index=False)
            dkeys = E.key_lists(f, list(live)) if live else {}
        diffs, rows = [], []
        for m in mols:
            old = lists.get(m) or []
            new = old
            if m in live and dkeys.get(m):
                new = place(old, dkeys[m][0], live[m]["cos"])
            a, b = rr(old, ans[m]), rr(new, ans[m])
            diffs.append(b - a)
            if m in live:
                rows.append(dict(m=m, cos=round(live[m]["cos"], 3), ab=round(live[m]["ab_cos"], 3), old_rr=a, new_rr=b,
                                 is_answer=bool(dkeys.get(m) and dkeys[m][0] == ans[m])))
        x = np.asarray(diffs)
        res[s] = dict(molecules=len(mols), d_hits=len(hits), d_live=len(live), rank1=sum(h["cos"] >= TAU for h in live.values()),
                      tier2=sum(h["cos"] < TAU for h in live.values()), mean_diff=float(x.mean()),
                      se=float(x.std(ddof=1) / np.sqrt(len(x))), down=int((x < 0).sum()), up=int((x > 0).sum()),
                      answers_in_d=sum(r["is_answer"] for r in rows), rows=rows[:40])
        print(s, json.dumps({k: v for k, v in res[s].items() if k != "rows"}), flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
