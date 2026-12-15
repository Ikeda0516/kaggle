"""12-09 H-IONPROF (PLAN.md): which polarities and adducts a molecule shows, as evidence independent of the MS/MS scorers.

H-ISOBOUND: every added MS/MS model errs where the chain errs (hard isomer pairs at 0.40-0.48). The test also tells which ion types each
molecule was recorded as (positive / negative mode; [M+H]+ vs Na/K/NH4/water-loss; [M-H]- vs formate/Cl). That depends on acidic and
basic groups, which differ between isomers. P(pattern | structure) is learned from enveda-180 (timsTOF, Enveda acquisition, 183k
structures), counting only the test's 10 ion types (dimers dropped), as three factors:
    mode  = pos only / neg only / both
    pos   = [M+H]+ only / [M+H]+ and others / others only          (when the molecule has positive spectra)
    neg   = [M-H]- only / [M-H]- and others / others only          (when it has negative spectra)
log P(pattern | c) = log P(mode) + log P(pos class) + log P(neg class), LightGBM on Morgan counts + ionisable-group counts.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/ionprof.py fit OUT_DIR            labels, features, models (val = 10 % of structures by key hash), AUCs and
                                                         the isomer test on val (same-formula val structures as decoys)
    python exp/2026-12-09/ionprof.py lists OUT_DIR SET...   log P(observed pattern | candidate) for every candidate of the s531 lists of
                                                         the sets (ev250 = enveda-np-examples, the test's acquisition), the hard/easy
                                                         pair shares and the rerank on the tune half / hold half (ISDB rule)
Tests: tests/test_ionprof.py."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TEST_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M-H2O+H]+",
                "[M-2H2O+H]+", "[M-H2O-H]-")
FACTORS = ("mode", "pos", "neg")
EPS = 1e-4
WS = (0.25, 0.5, 1.0, 2.0, 4.0)
SMARTS = {
    "cooh": "[CX3](=O)[OX2H1,OX1-]",
    "phenol": "c[OX2H1]",
    "catechol": "c([OX2H1])c[OX2H1]",
    "alcohol": "[CX4][OX2H1]",
    "enol": "[CX3]=[CX3][OX2H1]",
    "amine_aliph": "[NX3;!$(N-[#6]=[O,S,N]);!$(N-a);!$(N-[S,P]=O);!$(N-N=O);$(N[#6])]",
    "amine_prim": "[NX3;H2;!$(N-[#6]=[O,S,N]);!$(N-a);$(N[CX4])]",
    "aniline": "[NX3;H2,H1,H0;!$(N-[#6]=[O,S,N]);$(N-a)]",
    "pyridine": "[nX2;r6]",
    "azole_n": "[nX2;r5]",
    "nh_arom": "[nX3H1]",
    "amide": "[NX3][CX3]=O",
    "imide": "[CX3](=O)[NX3][CX3]=O",
    "sulfonamide": "[SX4](=O)(=O)[NX3]",
    "sulfonamide_nh": "[SX4](=O)(=O)[NX3;H1,H2]",
    "so3h": "[SX4](=O)(=O)[OX2H1,OX1-]",
    "phos": "P(=O)[OX2H1,OX1-]",
    "ester": "[CX3](=O)[OX2][#6]",
    "lactone": "[CX3;R](=O)[OX2;R]",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ether": "[OD2]([#6])[#6]",
    "acetal": "[OX2;R][CX4;R][OX2]",
    "nitro": "[N+](=O)[O-]",
    "quat": "[N+,n+;!$([N+]=O);!$([N+]-[O-]);!$([n+]-[O-])]",
    "amidine": "[NX3][CX3]=[NX2]",
    "tetrazole": "c1nnn[nH]1",
    "dicarbonyl13": "[CX3](=O)[CX4][CX3](=O)",
    "urea": "[NX3][CX3](=O)[NX3]",
    "carbamate": "[NX3][CX3](=O)[OX2]",
    "nitrile": "C#N",
    "halogen": "[F,Cl,Br,I]",
    "thiol": "[SX2H1]",
}


def adduct_set(adducts):
    """The test's ion types among a molecule's adducts (dimers and other types dropped)."""
    return frozenset(a for a in adducts if a in TEST_ADDUCTS)


def classes(s):
    """(mode, pos, neg) classes of an ion-type set; -1 where the factor does not apply; None for an empty set."""
    pos = {a for a in s if a.endswith("+")}
    neg = {a for a in s if a.endswith("-")}
    if not pos and not neg:
        return None
    mode = 0 if not neg else 1 if not pos else 2
    pc = -1 if not pos else 0 if pos == {"[M+H]+"} else 1 if "[M+H]+" in pos else 2
    nc = -1 if not neg else 0 if neg == {"[M-H]-"} else 1 if "[M-H]-" in neg else 2
    return mode, pc, nc


def loglik(probs, cls):
    """log P(pattern) from per-factor class probabilities {factor: (n, 3)} and classes (mode, pos, neg) of one pattern;
    rows = candidates."""
    out = np.log(np.clip(probs["mode"][:, cls[0]], EPS, 1.0))
    for f, c in zip(("pos", "neg"), cls[1:], strict=True):
        if c >= 0:
            out = out + np.log(np.clip(probs[f][:, c], EPS, 1.0))
    return out


def val_key(key, frac=0.1):
    """Deterministic structure split by key hash."""
    return int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def tune_half(key):
    """The tune half of a CV set (md5 parity of the answer key, as H-PCLOUD)."""
    return int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2 == 0


def rerank(rank_keys, ll, w):
    """New order of one list: -log(rank) + w * (ll - median ll of the candidates with a value); candidates without a value keep
    -log(rank). Returns indices into rank_keys."""
    ll = np.asarray(ll, np.float64)
    ok = np.isfinite(ll)
    base = -np.log(np.arange(1, len(rank_keys) + 1))
    if ok.any() and w:
        base = base + np.where(ok, w * (ll - np.median(ll[ok])), 0.0)
    return list(np.argsort(-base, kind="stable"))


def rr(keys, ans, top=25):
    for i, k in enumerate(keys[:top]):
        if k == ans:
            return 1.0 / (i + 1)
    return 0.0


def feats_one(smiles, nbits=2048):
    """Morgan count fingerprint (radius 2, folded) + ionisable-group counts + a few descriptors; None if RDKit cannot parse."""
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors  # noqa: PLC0415

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    gen = feats_one.gen if hasattr(feats_one, "gen") else rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits)
    feats_one.gen = gen
    if not hasattr(feats_one, "pats"):
        feats_one.pats = [Chem.MolFromSmarts(s) for s in SMARTS.values()]
    fp = np.asarray(gen.GetCountFingerprintAsNumPy(m), np.float32)
    grp = np.array([len(m.GetSubstructMatches(p)) for p in feats_one.pats], np.float32)
    desc = np.array([rdMolDescriptors.CalcTPSA(m), Crippen.MolLogP(m), rdMolDescriptors.CalcNumHBD(m),
                     rdMolDescriptors.CalcNumHBA(m), rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcFractionCSP3(m),
                     m.GetNumHeavyAtoms(), Descriptors.NumValenceElectrons(m), sum(a.GetFormalCharge() != 0 for a in m.GetAtoms())],
                    np.float32)
    return np.concatenate([fp, grp, desc])


def featurise(smiles, procs=32):
    from multiprocessing import Pool  # noqa: PLC0415

    with Pool(procs) as pool:
        rows = pool.map(feats_one, smiles, chunksize=256)
    dim = next(len(r) for r in rows if r is not None)
    X = np.zeros((len(rows), dim), np.float32)
    ok = np.zeros(len(rows), bool)
    for i, r in enumerate(rows):
        if r is not None:
            X[i], ok[i] = r, True
    return X, ok


def fit_cmd(out_dir):
    import lightgbm as lgb  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet("/var/tmp/casmi_base/in/comp_full/train.parquet",
                         columns=["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula", "adduct"],
                         filters=[("ingest_lib", "==", "enveda-180")])
    excl = set(json.loads((Path.home() / "kg/casmi/work/pc/box_answers.json").read_text()))
    for f in ("ans_ev250", "ans_cv2a", "ans_cv2b"):
        excl |= set(pd.read_parquet(Path.home() / f"kg/casmi/work/chain/{f}.parquet").ik14c)
    g = tr.groupby("inchikey14")
    lab = pd.DataFrame({"smiles": g.normalized_smiles.first(), "formula": g.molecular_formula.first(),
                        "cls": g.adduct.apply(lambda a: classes(adduct_set(a)))})
    lab = lab[lab.cls.notna() & ~lab.index.isin(excl)]
    print("structures", len(lab), "excluded", len(excl), flush=True)
    X, ok = featurise(lab.smiles.tolist())
    lab, X = lab[ok], X[ok]
    va = np.array([val_key(k) for k in lab.index])
    C = np.array(lab.cls.tolist())
    res = dict(n=len(lab), n_val=int(va.sum()), auc={}, class_share={})
    probs = {}
    for j, f in enumerate(FACTORS):
        y = C[:, j]
        use = y >= 0
        res["class_share"][f] = np.bincount(y[use], minlength=3).tolist()
        m = lgb.LGBMClassifier(objective="multiclass", n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=40,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=32, verbose=-1)
        m.fit(X[use & ~va], y[use & ~va], eval_set=[(X[use & va], y[use & va])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        m.booster_.save_model(str(out / f"{f}.txt"))
        p = m.predict_proba(X[va])
        probs[f] = p
        yv = y[va]
        res["auc"][f] = {str(c): float(roc_auc_score(yv[yv >= 0] == c, p[yv >= 0, c])) for c in range(3) if (yv == c).any()}
        print(f, res["auc"][f], "best iter", m.best_iteration_, flush=True)
    # isomer test on val: S1's own pattern scored on S1 and on same-formula val structures
    vl = lab[va].reset_index()
    cls_v = C[va]
    share, share_diff, n_pairs, n_diff = [], [], 0, 0
    for _, grp in vl.groupby("formula"):
        ix = grp.index.to_numpy()
        if len(ix) < 2:
            continue
        for i in ix:
            cl = tuple(int(x) for x in cls_v[i])
            ll = loglik({f: probs[f][ix] for f in FACTORS}, cl)
            me = ll[ix == i][0]
            for k, j in enumerate(ix):
                if j == i:
                    continue
                win = 1.0 if me > ll[k] else 0.5 if me == ll[k] else 0.0
                share.append(win)
                n_pairs += 1
                if tuple(cls_v[j]) != cl:
                    share_diff.append(win)
                    n_diff += 1
    res["isomer_pairs"] = dict(n=n_pairs, share=float(np.mean(share)) if share else None, n_diff_pattern=n_diff,
                               share_diff_pattern=float(np.mean(share_diff)) if share_diff else None)
    print(json.dumps(res["isomer_pairs"]), flush=True)
    (out / "fit.json").write_text(json.dumps(res, indent=1))


def load_models(d):
    import lightgbm as lgb  # noqa: PLC0415

    return {f: lgb.Booster(model_file=str(Path(d) / f"{f}.txt")) for f in FACTORS}


def predict(models, X):
    return {f: m.predict(X) for f, m in models.items()}


def lists_cmd(out_dir, sets):
    import pandas as pd  # noqa: PLC0415

    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from pc_cv import smiles_lists  # noqa: PLC0415

    out = Path(out_dir)
    models = load_models(out)
    comp = {"ev250": "ev250_comp", "np2b2f": "np2b2f_comp", "np3": "np3_comp", "nk2f": "nk2f_comp", "nkf": "nkf_comp"}
    ans_file = {"ev250": "ans_ev250", "np2b2f": "ans_np2b2", "np3": "ans_np3", "nk2f": "ans_nk2f", "nkf": "ans_nkf"}
    res = {}
    for s in sets:
        t = pd.read_parquet(f"/var/tmp/casmi_base/in/{comp[s]}/test.parquet", columns=["molecule_id", "adduct"])
        pat = {str(m): classes(adduct_set(a)) for m, a in t.groupby("molecule_id").adduct}
        a = pd.read_parquet(Path.home() / f"kg/casmi/work/chain/{ans_file[s]}.parquet")
        keys_of = H.allnb.Keys(H.ROOT / "keys" / "cache.sqlite").get(a.smiles)
        ans = {str(m): keys_of.get(x) for m, x in zip(a.molecule_id, a.smiles, strict=True) if keys_of.get(x)}
        path = E.sources(s)["s531snap"]
        mols = sorted(ans)
        keys, smi = E.key_lists(path, mols), smiles_lists(path, set(mols))
        allsmi = sorted({x for m in mols for x in smi.get(m, [])[:25]})
        X, ok = featurise(allsmi)
        P = predict(models, X)
        row = {x: i for i, x in enumerate(allsmi)}
        lls, base, rows = {}, [], []
        for m in mols:
            if m not in keys or m not in smi or pat.get(m) is None:
                continue
            k25, s25 = keys[m][:25], smi[m][:25]
            if len(k25) != len(s25):
                continue
            ix = [row[x] for x in s25]
            ll = loglik({f: P[f][ix] for f in FACTORS}, pat[m])
            ll[~ok[ix]] = np.nan
            lls[m] = (k25, ll)
            base.append(rr(k25, ans[m]))
            if ans[m] in k25:
                ia = k25.index(ans[m])
                for j, k in enumerate(k25):
                    if k != ans[m] and np.isfinite(ll[j]) and np.isfinite(ll[ia]):
                        rows.append((j < ia, ll[ia], ll[j]))
        hard = [r for r in rows if r[0]]
        easy = [r for r in rows if not r[0]]
        sh = lambda xs: float(np.mean([(r[1] > r[2]) + 0.5 * (r[1] == r[2]) for r in xs])) if xs else None  # noqa: E731
        r = dict(n_mols=len(lls), base_mrr=float(np.mean(base)), hard=dict(n=len(hard), share=sh(hard)),
                 easy=dict(n=len(easy), share=sh(easy)), by_w={})
        tune = {m: tune_half(ans[m]) for m in lls}
        for w in WS:
            d_t, d_h = [], []
            for m, (k25, ll) in lls.items():
                new = [k25[i] for i in rerank(k25, ll, w)]
                (d_t if tune[m] else d_h).append(rr(new, ans[m]) - rr(k25, ans[m]))
            r["by_w"][str(w)] = dict(tune=float(np.mean(d_t)), tune_se=float(np.std(d_t) / np.sqrt(len(d_t))),
                                     hold=float(np.mean(d_h)), hold_se=float(np.std(d_h) / np.sqrt(len(d_h))), n_tune=len(d_t),
                                     n_hold=len(d_h))
        res[s] = r
        print(s, json.dumps({k: v for k, v in r.items() if k != "by_w"}), flush=True)
        for w, v in r["by_w"].items():
            print("   w", w, {k: round(x, 4) if isinstance(x, float) else x for k, x in v.items()}, flush=True)
    (out / f"lists_{'_'.join(sets)}.json").write_text(json.dumps(res, indent=1))


def main():
    cmd = sys.argv[1]
    if cmd == "fit":
        return fit_cmd(sys.argv[2]) or 0
    if cmd == "lists":
        return lists_cmd(sys.argv[2], sys.argv[3:]) or 0
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
