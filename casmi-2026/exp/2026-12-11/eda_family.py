"""EDA (12-11): do the questions of one set form families (close structures with close spectra)?

For each box set and ev250: the answers' nearest other answer (Morgan r2 Tanimoto), the s531neon rank,
and how often a wrong molecule has a family member whose first guess is right. Run on DL-BoxII:
  PYTHONPATH=src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11 \
  $PY exp/2026-12-11/eda_family.py OUT.json [TAG=s531neon]
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path("/var/tmp/casmi_base")


def prep(mzs, ints, pmz, k=60):
    mz, it = np.asarray(mzs, float), np.asarray(ints, float)
    keep = (mz < pmz - 0.5) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) > k:
        top = np.argsort(-it)[:k]
        mz, it = mz[top], it[top]
    w = np.sqrt(it)
    n = np.linalg.norm(w)
    return mz, (w / n if n > 0 else w), float(pmz)


def modcos(a, b, tol=0.02):
    """Greedy modified cosine (peaks match directly or shifted by the precursor difference)."""
    ma, wa, pa = a
    mb, wb, pb = b
    if not len(ma) or not len(mb):
        return 0.0
    d = ma[:, None] - mb[None, :]
    m = (np.abs(d) <= tol) | (np.abs(d - (pa - pb)) <= tol)
    ii, jj = np.nonzero(m)
    if not len(ii):
        return 0.0
    sc = wa[ii] * wb[jj]
    ua, ub, tot = set(), set(), 0.0
    for o in np.argsort(-sc):
        i, j = ii[o], jj[o]
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        tot += sc[o]
    return float(tot)


def main():
    import pandas as pd  # noqa: PLC0415
    from rdkit import Chem, DataStructs, RDLogger  # noqa: PLC0415
    from rdkit.Chem import rdFingerprintGenerator  # noqa: PLC0415

    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from casmi import allnb  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    out_path = Path(sys.argv[1])
    tag = dict(a.split("=", 1) for a in sys.argv[2:]).get("TAG", "s531neon")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    multi = set(a3.molecule_id[a3.multiplex.astype(bool)].astype(str))
    res = {}
    for s in (*H.SETS, "ev250"):
        ans = answers_of(s)
        af = Path.home() / "kg/casmi/work/chain" / (f"{allnb.SETS[s][0]}.parquet" if s in H.SETS else "ans_ev250.parquet")
        smi = dict(zip(pd.read_parquet(af).molecule_id.astype(str), pd.read_parquet(af).smiles, strict=True))
        mols = sorted(m for m in ans if m in smi and not (s == "np3" and m in multi))
        path = BASE / "allnb/own" / f"{tag}@{s}" / "submission.csv"
        keys = E.key_lists(path, mols)
        rank = {m: (keys.get(m, []).index(ans[m]) + 1 if ans[m] in keys.get(m, []) else 99) for m in mols}
        fps = [gen.GetFingerprint(Chem.MolFromSmiles(smi[m])) for m in mols]
        sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
        np.fill_diagonal(sim, 0)
        q = pd.read_parquet(BASE / "in" / f"{s}_comp" / "test.parquet")
        sp = {}
        for r in q.itertuples(index=False):
            sp.setdefault(str(r.molecule_id), []).append((str(r.ionization_mode)[:3].lower(),
                                                          prep(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)))
        mx = sim.max(1)
        fam = {}
        for i, m in enumerate(mols):
            nb = [mols[j] for j in np.nonzero(sim[i] >= 0.7)[0]]
            fam[m] = nb
        # spectra of family pairs vs random pairs
        rng = np.random.default_rng(0)
        def best(m1, m2):
            v = [modcos(x[1], y[1]) for x in sp.get(m1, []) for y in sp.get(m2, []) if x[0] == y[0]]
            return max(v) if v else None
        fpairs = [(mols[i], mols[j]) for i in range(len(mols)) for j in range(i + 1, len(mols)) if sim[i, j] >= 0.7]
        rpairs = [tuple(rng.choice(mols, 2, replace=False)) for _ in range(300)]
        fs = [b for b in (best(*p) for p in fpairs[:400]) if b is not None]
        rs = [b for b in (best(*p) for p in rpairs) if b is not None]
        wrong = [m for m in mols if rank[m] != 1]
        helped = [m for m in wrong if any(rank[n] == 1 for n in fam[m])]
        inlist = [m for m in wrong if rank[m] <= 25]
        res[s] = dict(
            n=len(mols), top1=sum(rank[m] == 1 for m in mols), in25=sum(rank[m] <= 25 for m in mols),
            maxtc_ge=dict((str(t), int((mx >= t).sum())) for t in (0.5, 0.7, 0.85)),
            wrong=len(wrong), wrong_in25=len(inlist),
            wrong_with_family=sum(bool(fam[m]) for m in wrong),
            wrong_with_family_right=len(helped),
            wrong_in25_with_family_right=sum(1 for m in helped if rank[m] <= 25),
            family_pairs=len(fpairs),
            modcos_family=dict(n=len(fs), median=float(np.median(fs)) if fs else None,
                               ge07=float(np.mean(np.array(fs) >= 0.7)) if fs else None),
            modcos_random=dict(n=len(rs), median=float(np.median(rs)) if rs else None,
                               ge07=float(np.mean(np.array(rs) >= 0.7)) if rs else None),
        )
        print(s, json.dumps(res[s]), flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
