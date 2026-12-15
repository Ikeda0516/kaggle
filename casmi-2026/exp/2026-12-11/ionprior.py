"""H-ION (PLAN.md 12-11): which ion modes / adducts a molecule shows is evidence about its structure.

enveda-180 (train.parquet, same timsTOF and processing as the test, ~183k structures) says, per structure, whether it
gave negative-mode spectra. A classifier on structure features learns P(negative seen | structure). A question that
shows a negative-mode spectrum makes candidates that rarely ionize in negative mode less likely (presence only: the box
questions keep a sample of spectra, so absence is not evidence there).

  fit OUT_DIR                 (DL-BoxII) features + 5-fold AUC + the model (box answers and ev250 structures left out)
  build OUT_DIR [TAG=s531neon] (DL-BoxII) per set: lists, keys, P(negative) of the top KMAX, negative seen
  sim OUT_DIR NEGLIB.parquet OUT.json (DL-BoxII) the registered grid, pick on tune, hold, ev250x/xx, the verdict
PYTHONPATH=src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path("/var/tmp/casmi_base")
DESC = ("MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds", "RingCount", "NumAromaticRings",
        "FractionCSP3", "fr_COO", "fr_COO2", "fr_Ar_OH", "fr_phenol", "fr_NH0", "fr_NH1", "fr_NH2", "fr_Ar_N", "fr_Ar_NH",
        "fr_amide", "fr_sulfonamd", "fr_sulfone", "fr_ester", "fr_ketone", "fr_aldehyde", "fr_ether", "fr_halogen",
        "fr_nitro", "fr_imidazole", "fr_pyridine", "fr_quatN", "fr_SH", "fr_tetrazole", "fr_urea", "fr_guanido",
        "fr_amidine", "fr_lactone", "fr_Al_OH", "fr_aniline", "fr_imide", "fr_phos_acid", "fr_phos_ester", "fr_HOCCN")
NBITS = 512
KMAX = 5
LAMS = (0.05, 0.1, 0.2, 0.4)
KS = (2, 3, 5)
KEEP1S = (True, False)
ABSENCES = (False, True)
CLIP = (0.02, 0.98)


def evidence(p, neg_seen, absence):
    """log P(what was seen | candidate): presence of a negative spectrum always counts, its absence only if asked."""
    p = np.clip(np.asarray(p, float), *CLIP)
    if neg_seen:
        return np.log(p)
    if absence:
        return np.log(1 - p)
    return np.zeros(len(p))


def rerank(n, ev, lam, k, keep1):
    """New order of a list of n: 1/rank + lam * ev inside the top k (keep1: the first stays); ties keep the order."""
    k = min(k, n, len(ev))
    start = 1 if keep1 else 0
    if lam == 0 or k - start < 2:
        return list(range(n))
    head = sorted(range(start, k), key=lambda q: (-(1.0 / (q + 1) + lam * float(ev[q])), q))
    return list(range(start)) + head + list(range(k, n))


def grid():
    import itertools  # noqa: PLC0415

    return list(itertools.product(LAMS, KS, KEEP1S, ABSENCES))


def choose(tune):
    """Largest tune difference; ties go to the cautious rule (keep1, no absence, small lambda, small k)."""
    return sorted(tune, key=lambda r: (-round(tune[r], 9), not r[2], r[3], r[0], r[1]))[0]


def new_lists(sets, rule, shield=None):
    """sets: {name: dict(mols, okeys, p, neg)} -> {(set, mol): reordered keys}; shield keeps a whole list."""
    lam, k, keep1, absence = rule
    shield = shield or {}
    out = {}
    for s, d in sets.items():
        for i, m in enumerate(d["mols"]):
            keys = d["okeys"][i]
            p = [x if x is not None else 0.5 for x in d["p"][i]]
            if shield.get((s, m)) or not p:
                out[(s, m)] = list(keys)
                continue
            ev = evidence(p, bool(d["neg"][i]), absence)
            out[(s, m)] = [keys[q] for q in rerank(len(keys), ev, lam, k, keep1)]
    return out


def features(smiles):
    """[len(DESC) descriptors + NBITS Morgan r2 counts] or None."""
    from rdkit import Chem, RDLogger  # noqa: PLC0415
    from rdkit.Chem import Descriptors, rdFingerprintGenerator  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    fn = dict(Descriptors.descList)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    try:
        m = Chem.MolFromSmiles(smiles) if smiles and len(smiles) < 2000 else None
        if m is None:
            return None
        d = [float(fn[k](m)) for k in DESC]
        c = gen.GetCountFingerprintAsNumPy(m).astype(float)
        return np.concatenate([np.array(d), c])
    except Exception:  # noqa: BLE001
        return None


def raw_ik14(smiles):
    from rdkit import Chem, RDLogger  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:  # noqa: BLE001
        return None


def labels(train_path):
    """{ik14: (smiles, has_neg, has_pos)} of enveda-180."""
    import pyarrow.compute as pc  # noqa: PLC0415
    import pyarrow.dataset as ds  # noqa: PLC0415

    t = ds.dataset(str(train_path)).to_table(columns=["inchikey14", "normalized_smiles", "ionization_mode"],
                                             filter=pc.field("ingest_lib") == "enveda-180").to_pandas()
    t["neg"] = t.ionization_mode.str.lower().str.startswith("neg")
    g = t.groupby("inchikey14").agg(smiles=("normalized_smiles", "first"), neg=("neg", "max"), n=("neg", "size"),
                                     pos=("neg", lambda x: bool((~x).any())))
    return g


def held_out_keys():
    import pandas as pd  # noqa: PLC0415

    keys = set()
    for name in ("ans_np2b2", "ans_np3", "ans_nk2f", "ans_nkf", "ans_ev250", "ans_np2b"):
        p = Path.home() / "kg/casmi/work/chain" / f"{name}.parquet"
        if p.exists():
            for s in pd.read_parquet(p).smiles:
                k = raw_ik14(s)
                if k:
                    keys.add(k)
    return keys


def fit(out_dir):
    from multiprocessing import Pool  # noqa: PLC0415

    import lightgbm as lgb  # noqa: PLC0415
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415
    from sklearn.model_selection import KFold  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    g = labels(BASE / "in" / "ev250_comp" / "train.parquet")
    drop = held_out_keys()
    g = g[~g.index.isin(drop)]
    with Pool(24) as p:
        feats = p.map(features, list(g.smiles), chunksize=500)
    ok = np.array([f is not None for f in feats])
    X = np.stack([f for f in feats if f is not None])
    y = g.neg.to_numpy()[ok].astype(int)
    print("structures", len(g), "featurised", int(ok.sum()), "left out (box answers, ev250)", len(drop),
          "negative seen", float(y.mean()), flush=True)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=50, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=24)
    oof = np.zeros(len(y))
    for tr, va in KFold(5, shuffle=True, random_state=0).split(X):
        m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), num_boost_round=400)
        oof[va] = m.predict(X[va])
    auc = float(roc_auc_score(y, oof))
    m = lgb.train(params, lgb.Dataset(X, y), num_boost_round=400)
    m.save_model(str(out_dir / "ion_neg.txt"))
    res = dict(structures=int(ok.sum()), left_out=len(drop), neg_rate=float(y.mean()), auc_5fold=auc)
    (out_dir / "fit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def build_set(s, mols, okeys, path, ans, grp, model, out_dir):
    import pandas as pd  # noqa: PLC0415

    from neglib import read_lists  # noqa: PLC0415

    q = pd.read_parquet(BASE / "in" / f"{s}_comp" / "test.parquet", columns=["molecule_id", "ionization_mode"])
    neg = set(q.molecule_id[q.ionization_mode.astype(str).str.lower().str.startswith("neg")].astype(str))
    smi = read_lists(path)
    bad = [m for m in mols if len(smi.get(m, [])) != len(okeys.get(m, []))]
    if bad:
        raise SystemExit(f"{s}: {len(bad)} lists do not line up with their keys")
    uniq = sorted({x for m in mols for x in smi[m][:KMAX]})
    feats = [features(x) for x in uniq]
    ok = [i for i, f in enumerate(feats) if f is not None]
    pred = dict.fromkeys(uniq)
    if ok:
        pv = model.predict(np.stack([feats[i] for i in ok]))
        for i, v in zip(ok, pv, strict=True):
            pred[uniq[i]] = float(v)
    (out_dir / f"{s}.json").write_text(json.dumps(dict(
        mols=mols, okeys=[okeys[m] for m in mols], ans=[ans[m] for m in mols], grp=[grp.get(m, "ev") for m in mols],
        p=[[pred.get(x) for x in smi[m][:KMAX]] for m in mols], neg=[m in neg for m in mols])))
    print(s, "molecules", len(mols), "with a negative spectrum", sum(m in neg for m in mols), flush=True)


def build(out_dir, tag):
    import lightgbm as lgb  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from no7_judge import drop_multiplex  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    model = lgb.Booster(model_file=str(out_dir / "ion_neg.txt"))
    rows, lists = V.load([tag])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    clean = drop_multiplex(rows, dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)))
    for s in ("np2b2f", "np3", "nk2f", "nkf"):
        sub = [r for r in clean if r[0] == s]
        mols = [r[1] for r in sub]
        build_set(s, mols, {m: lists[tag][(s, m)] for m in mols}, E.sources(s)[tag], {r[1]: r[3] for r in sub},
                  {r[1]: r[2] for r in sub}, model, out_dir)
    ans = answers_of("ev250")
    mols = sorted(ans)
    path = BASE / "allnb/own" / f"{tag}@ev250" / "submission.csv"
    build_set("ev250", mols, E.key_lists(path, mols), path, ans, {}, model, out_dir)


def sim(out_dir, table):
    import fuse2 as F2  # noqa: PLC0415
    import netprop as NP  # noqa: PLC0415
    from neglib import half, rr_of  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415

    box_names = ("np2b2f", "np3", "nk2f", "nkf")
    box = {s: json.loads((out_dir / f"{s}.json").read_text()) for s in box_names}
    e = json.loads((out_dir / "ev250.json").read_text())
    ev = {"ev250": e}
    sh = NP.shields(table)
    bad = [(s, m) for s, d in box.items() for i, m in enumerate(d["mols"])
           if d["okeys"][i] and sh.get(s, {}).get(m, (False, d["okeys"][i][0]))[1] != d["okeys"][i][0]]
    if bad:
        raise SystemExit(f"the neglib table does not line up: {bad[:3]}")
    box_shield = {(s, m): v[0] for s in box_names for m, v in sh.get(s, {}).items()}
    rows = [(s, m, d["grp"][i], d["ans"][i]) for s, d in box.items() for i, m in enumerate(d["mols"])]
    tune = [r for r in rows if half(r[3]) == 0]
    hold = [r for r in rows if half(r[3]) == 1]
    base = {(s, m): d["okeys"][i] for s, d in box.items() for i, m in enumerate(d["mols"])}
    ev_base = {("ev250", m): e["okeys"][i] for i, m in enumerate(e["mols"])}

    def ev_cmp(rule, name):
        shield = {("ev250", m): v[0] for m, v in sh[name].items()}
        new = new_lists(ev, rule, shield=shield)
        out = paired([rr_of(new[("ev250", m)], e["ans"][i]) for i, m in enumerate(e["mols"])],
                     [rr_of(ev_base[("ev250", m)], e["ans"][i]) for i, m in enumerate(e["mols"])])
        out["first_moves"] = sum(1 for k in ev_base if (new[k] or [None])[0] != (ev_base[k] or [None])[0])
        return out

    res = dict(n_box=len(rows), n_tune=len(tune), n_hold=len(hold),
               with_negative={s: int(sum(d["neg"])) for s, d in box.items()}, grid={})
    for rule in grid():
        new = new_lists(box, rule, shield=box_shield)
        res["grid"][repr(rule)] = dict(tune=F2.compare(new, base, tune)["diff"])
    pick = choose({r: res["grid"][repr(r)]["tune"] for r in grid()})
    new = new_lists(box, pick, shield=box_shield)
    per_set = {}
    for s in box_names:
        ks = [r for r in rows if r[0] == s]
        per_set[s] = paired([rr_of(new[(r[0], r[1])], r[3]) for r in ks], [rr_of(base[(r[0], r[1])], r[3]) for r in ks])
        per_set[s]["first_moves"] = sum(1 for r in ks if (new[(r[0], r[1])] or [None])[0] != (base[(r[0], r[1])] or [None])[0])
    res["pick"] = dict(rule=list(pick), hold=F2.compare(new, base, hold), all_box_report=F2.compare(new, base, rows),
                       per_set=per_set, ev250x=ev_cmp(pick, "ev250x"), ev250xx=ev_cmp(pick, "ev250xx"))
    p = res["pick"]
    ok = p["hold"]["diff"] >= p["hold"]["se"]
    res["rule"] = dict(hold_d_ge_se=ok, ev250x_ok=p["ev250x"]["diff"] >= -p["ev250x"]["se"],
                       ev250xx_ok=p["ev250xx"]["diff"] >= -p["ev250xx"]["se"])
    res["rule"]["passed"] = bool(ok and res["rule"]["ev250x_ok"] and res["rule"]["ev250xx_ok"])
    return res


def main():
    if sys.argv[1] == "fit":
        fit(Path(sys.argv[2]))
        return 0
    if sys.argv[1] == "build":
        opt = dict(x.split("=", 1) for x in sys.argv[3:])
        build(Path(sys.argv[2]), opt.get("TAG", "s531neon"))
        return 0
    if sys.argv[1] == "sim":
        res = sim(Path(sys.argv[2]), Path(sys.argv[3]))
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(dict(with_negative=res["with_negative"], pick=res["pick"], rule=res["rule"]), indent=1, default=str))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
