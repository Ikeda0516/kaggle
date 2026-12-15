"""12-08 H-AV (PLAN.md; user 12-08 18:27 prompt: train/test distribution, adversarial validation): how unlike the hidden test are
the four clean CV sets, and which CV molecules look like it?

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04): python exp/2026-12-08/avshift.py OUT.json WEIGHTS.json

The test-like side is enveda-np-examples (train.parquet: 250 structures, timsTOF, the same source and processing as the hidden test).
- Novelty class of each Enveda example (as the organisers define it, with the data I have): 1 = the structure has spectra in another
  library (train.parquet's other libraries, the chain's GNPS-full and extlib), 2 = not 1 but in the chain's PubChem tier or an NP
  table (COCONUT index, NP knowledge table), 3 = neither. Plain InChIKey-14. Also: in an NP table or not.
- Adversarial validation: LightGBM, 5 stratified folds, CV molecules (label 0) against the Enveda examples (label 1), on
  (a) structure descriptors (RDKit, from the answer's SMILES), (b) spectrum summaries (mean over a molecule's spectra), (c) both.
  AUC per feature group and the gain importance of (a).
- WEIGHTS.json: {"set|molecule": weight} = the density ratio p / (1 - p) of (a)'s out-of-fold p, clipped at its 99th percentile,
  normalised to sum 1; for exp/2026-12-08/cvlb.py --weights. The effective sample size is reported.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path("/var/tmp/casmi_base/in")
CHAIN = Path.home() / "kg/casmi/work/chain"
ANS = {"np2b2f": "ans_np2b2", "np3": "ans_np3", "nk2f": "ans_nk2f", "nkf": "ans_nkf"}
COMP = {"np2b2f": "np2b2f_comp", "np3": "np3_comp", "nk2f": "nk2f_comp", "nkf": "nkf_comp"}
EX = IN / "takumuhata__casmi26-extlib"
GN = IN / "taeyangg4__casmi26-extlib-gnps-full"
PC = IN / "dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy"
NPT = IN / "dmitriigluzdov__casmi26-natural-product-knowledge-table/natural_products.parquet"
STRUCT = ["mw", "logp", "tpsa", "hbd", "hba", "rotb", "rings", "arom", "fsp3", "heavy", "n_N", "n_O", "n_S", "n_P", "n_hal",
          "chiral", "charge", "o_per_c", "n_per_c"]
SPEC = ["log_peaks", "entropy", "top_share", "high_share", "mean_rel_mz", "log_prec", "pos_share", "mh_share", "na_share",
        "n_spectra"]


def structure(smiles):
    """RDKit descriptors of one SMILES (None when RDKit cannot read it)."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    el = [a.GetSymbol() for a in m.GetAtoms()]
    c = max(el.count("C"), 1)
    return dict(mw=Descriptors.ExactMolWt(m), logp=Crippen.MolLogP(m), tpsa=rdMolDescriptors.CalcTPSA(m),
                hbd=Lipinski.NumHDonors(m), hba=Lipinski.NumHAcceptors(m), rotb=Lipinski.NumRotatableBonds(m),
                rings=rdMolDescriptors.CalcNumRings(m), arom=rdMolDescriptors.CalcNumAromaticRings(m),
                fsp3=rdMolDescriptors.CalcFractionCSP3(m), heavy=m.GetNumHeavyAtoms(), n_N=el.count("N"), n_O=el.count("O"),
                n_S=el.count("S"), n_P=el.count("P"), n_hal=sum(el.count(x) for x in ("F", "Cl", "Br", "I")),
                chiral=len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
                charge=Chem.GetFormalCharge(m), o_per_c=el.count("O") / c, n_per_c=el.count("N") / c)


def spectrum(mzs, its, prec, mode, adduct):
    """Summaries of one spectrum (peaks with m/z > 0)."""
    mz, it = np.asarray(mzs, float), np.asarray(its, float)
    keep = (mz > 0) & np.isfinite(it) & (it > 0)
    mz, it = mz[keep], it[keep]
    n = len(mz)
    if n == 0 or not np.isfinite(prec) or prec <= 0:
        return dict(log_peaks=0.0, entropy=0.0, top_share=1.0, high_share=0.0, mean_rel_mz=0.0,
                    log_prec=float(np.log(max(prec, 1.0))) if np.isfinite(prec) else 0.0,
                    pos=float(str(mode).lower().startswith("pos")), mh=float(adduct == "[M+H]+"), na=float(adduct == "[M+Na]+"))
    p = it / it.sum()
    return dict(log_peaks=float(np.log1p(n)), entropy=float(-(p * np.log(p)).sum()), top_share=float(p.max()),
                high_share=float(p[mz > 0.5 * prec].sum()), mean_rel_mz=float((p * mz).sum() / prec), log_prec=float(np.log(prec)),
                pos=float(str(mode).lower().startswith("pos")), mh=float(adduct == "[M+H]+"), na=float(adduct == "[M+Na]+"))


def per_molecule(spectra):
    """Mean of the spectrum summaries of one molecule ([dict]) -> the SPEC features."""
    f = pd.DataFrame(spectra).mean()
    return dict(log_peaks=f.log_peaks, entropy=f.entropy, top_share=f.top_share, high_share=f.high_share,
                mean_rel_mz=f.mean_rel_mz, log_prec=f.log_prec, pos_share=f.pos, mh_share=f.mh, na_share=f.na,
                n_spectra=float(len(spectra)))


def novelty(keys, other_lib, pubchem, nptab):
    """Class 1 / 2 / 3 of plain InChIKey-14 keys (see the module docstring) and the NP flag."""
    cls = [1 if k in other_lib else (2 if (k in pubchem or k in nptab) else 3) for k in keys]
    return cls, [k in nptab for k in keys]


def density_weights(p, clip_q=0.99):
    """p / (1 - p), clipped at the quantile clip_q, normalised to sum 1; and the effective sample size."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    r = p / (1 - p)
    r = np.minimum(r, np.quantile(r, clip_q))
    w = r / r.sum()
    return w, float(1.0 / (w**2).sum())


def av_auc(X, y, seed=0):
    """Out-of-fold probabilities, AUC and gain importances of a small LightGBM, 5 stratified folds."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y))
    imp = np.zeros(X.shape[1])
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        imp += m.booster_.feature_importance("gain")
    return oof, float(roc_auc_score(y, oof)), imp / imp.sum()


def main():
    """Write the numbers and the weights."""
    out_path, w_path = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04"]
    import varfuse as VF  # noqa: PLC0415  (DL-BoxII only)

    rows, _ = VF.load(["n523snap"])
    tr = pd.read_parquet(IN / "comp_full/train.parquet",
                         columns=["ingest_lib", "inchikey14", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities",
                                  "precursor_mz", "ionization_mode", "adduct"])
    env = tr[tr.ingest_lib == "enveda-np-examples"]
    other = set(tr.loc[tr.ingest_lib != "enveda-np-examples", "inchikey14"].astype(str))
    for d in (EX, GN):
        other |= set(pd.read_parquet(d / "ext_meta.parquet", columns=["inchikey14"]).inchikey14.astype(str).str[:14])
    pubchem = set(x.decode() for x in np.load(PC, mmap_mode="r", allow_pickle=False))
    nptab = set(pd.read_parquet(EX / "coconut_index.parquet", columns=["inchikey14"]).inchikey14.astype(str))
    nptab |= set(pd.read_parquet(NPT, columns=["ik14"]).ik14.astype(str))
    del tr
    # the Enveda examples, one row per structure
    E = []
    for k, g in env.groupby("inchikey14"):
        s = structure(g.normalized_smiles.iloc[0])
        if s is None:
            continue
        sp = [spectrum(a, b, p, m, ad) for a, b, p, m, ad in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz,
                                                              g.ionization_mode, g.adduct)]
        E.append(dict(key=str(k), **s, **per_molecule(sp)))
    E = pd.DataFrame(E)
    cls, isnp = novelty(E.key.tolist(), other, pubchem, nptab)
    E["cls"], E["np"] = cls, isnp
    # the CV molecules
    C = []
    for s in ("np2b2f", "np3", "nk2f", "nkf"):
        a = pd.read_parquet(CHAIN / f"{ANS[s]}.parquet").set_index("molecule_id")
        t = pd.read_parquet(IN / COMP[s] / "test.parquet")
        mols = {r[1]: r for r in rows if r[0] == s}
        for m, g in t.groupby("molecule_id"):
            if m not in mols or m not in a.index:
                continue
            st = structure(a.loc[m, "smiles"])
            if st is None:
                continue
            sp = [spectrum(x, y, p, md, ad) for x, y, p, md, ad in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz,
                                                                   g.ionization_mode, g.adduct)]
            C.append(dict(set=s, mol=m, group=mols[m][2], **st, **per_molecule(sp)))
    C = pd.DataFrame(C)
    res = dict(enveda=dict(n=len(E), cls={int(c): int((E.cls == c).sum()) for c in (1, 2, 3)}, np=int(E.np.sum()),
                           cls_np={f"{c}{'np' if n else 'x'}": int(((E.cls == c) & (E.np == n)).sum()) for c in (1, 2, 3)
                                   for n in (True, False)}),
               cv=dict(n=len(C), groups=C.group.value_counts().to_dict(), sets=C.set.value_counts().to_dict()), av={})
    y = np.r_[np.zeros(len(C)), np.ones(len(E))]
    both = pd.concat([C, E], ignore_index=True)
    for name, cols in (("structure", STRUCT), ("spectrum", SPEC), ("both", STRUCT + SPEC)):
        X = both[cols].to_numpy(float)
        oof, auc, imp = av_auc(X, y)
        res["av"][name] = dict(auc=round(auc, 4), top=sorted(((c, round(float(v), 3)) for c, v in zip(cols, imp)),
                                                             key=lambda kv: -kv[1])[:8])
        if name == "structure":
            p = oof[: len(C)]
            w, ess = density_weights(p)
            res["av"][name]["ess"] = round(ess, 1)
            res["av"][name]["weight_by_set"] = {s: round(float(w[C.set.to_numpy() == s].sum()), 4) for s in ANS}
            res["av"][name]["weight_by_group"] = {g: round(float(w[C.group.to_numpy() == g].sum()), 4)
                                                  for g in sorted(C.group.unique())}
            w_path.write_text(json.dumps({f"{s}|{m}": float(x) for s, m, x in zip(C.set, C.mol, w)}))
    res["means"] = {c: dict(cv=round(float(C[c].mean()), 3), enveda=round(float(E[c].mean()), 3)) for c in STRUCT + SPEC}
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "means"}, indent=1))


if __name__ == "__main__":
    main()
