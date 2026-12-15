#!/usr/bin/env python3
"""11-26 H-ADDUCTPRIOR (PLAN.md): isomers of one formula share the mass, but which of the 10 test adducts they show when a polarity is
measured depends on the structure (acids give [M-H]-, amines [M+H]+, sugars Na+ / -H2O). A multi-label MLP learns it from the train
timsTOF spectra (grouped by InChIKey14, every CV answer structure removed); a candidate gets the log-likelihood of the query's observed
adduct set (only adducts of the polarities the query measured); the chain's 25 are reordered only inside a formula:
score = -log(rank) + lam * ll, each formula keeps its slots. Tests: tests/test_adductprior.py.
usage: adductprior.py train --train TRAIN.parquet --out DIR --exclude ans1.parquet,...
       adductprior.py score --model DIR --sub SUB.csv --test TEST.parquet --answers ANS.parquet --tag NAME [--lams 0,0.1,...]"""

import argparse, os, sys, json, hashlib
import numpy as np, pandas as pd

ADDUCTS = [
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
]
POS = np.array([a.endswith("+") for a in ADDUCTS])
_IDX = {a: i for i, a in enumerate(ADDUCTS)}


def _obs(adducts, modes):
    y = np.full(len(ADDUCTS), np.nan)
    ms = {str(m).lower()[:3] for m in modes}
    if "pos" in ms:
        y[POS] = 0.0
    if "neg" in ms:
        y[~POS] = 0.0
    for a in adducts:
        if a in _IDX and not np.isnan(y[_IDX[a]]):
            y[_IDX[a]] = 1.0
    return y


def labels(df):
    """train rows (inchikey14, normalized_smiles, ionization_mode, adduct) -> one row per structure: ik14, smiles, y (NaN = polarity unmeasured)"""
    out = []
    for k, g in df.groupby("inchikey14", sort=False):
        out.append(
            dict(
                ik14=k,
                smiles=g.normalized_smiles.iloc[0],
                y=_obs(g.adduct, g.ionization_mode),
            )
        )
    return pd.DataFrame(out)


def query_obs(te):
    return {
        str(m): _obs(g.adduct, g.ionization_mode)
        for m, g in te.groupby("molecule_id", sort=False)
    }


def loglik(p, obs, eps=1e-4):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    w = ~np.isnan(obs)
    return float(np.sum(np.where(obs[w] > 0, np.log(p[w]), np.log(1 - p[w]))))


def rerank(L, ll, form, lam):
    if lam == 0:
        return list(L)
    sc = {
        t: -np.log(i + 1) + lam * (ll(t) if ll(t) is not None else 0.0)
        for i, t in enumerate(L)
    }
    slots = {}
    for i, t in enumerate(L):
        slots.setdefault(form(t), []).append(i)
    out = list(L)
    for f, ix in slots.items():
        if f is None or len(ix) < 2:
            continue
        mem = sorted((L[i] for i in ix), key=lambda t: -sc[t])
        for i, t in zip(ix, mem):
            out[i] = t
    return out


def feats(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors as R

    RDLogger.DisableLog("rdApp.*")
    acid = [
        Chem.MolFromSmarts(s)
        for s in ["C(=O)[OH]", "S(=O)(=O)[OH]", "P(=O)[OH]", "c[OH]"]
    ]
    base = [
        Chem.MolFromSmarts(s)
        for s in [
            "[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S(=O)=O)]",
            "n",
            "C(=N)N",
        ]
    ]
    X = np.zeros((len(smiles), 2048 + 13), np.float32)
    ok = np.zeros(len(smiles), bool)
    for j, s in enumerate(smiles):
        m = (
            Chem.MolFromSmiles(s)
            if isinstance(s, str) and len(s) < 2000
            else None
        )
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
        X[j, list(fp.GetOnBits())] = 1
        d = [
            Descriptors.MolWt(m) / 500,
            Descriptors.MolLogP(m) / 5,
            Descriptors.TPSA(m) / 100,
            R.CalcNumHBD(m) / 5,
            R.CalcNumHBA(m) / 5,
            R.CalcNumAromaticRings(m) / 3,
            R.CalcNumRotatableBonds(m) / 10,
            Chem.GetFormalCharge(m),
        ]
        d += [len(m.GetSubstructMatches(q)) / 2 for q in acid[:3]] + [
            len(m.GetSubstructMatches(acid[3])) / 3,
            sum(len(m.GetSubstructMatches(q)) for q in base) / 2,
        ]
        X[j, 2048:] = d
        ok[j] = True
    return X, ok


def _net(din):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(din, 1024),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, len(ADDUCTS)),
    )


def _auc(y, p):
    from sklearn.metrics import roc_auc_score

    w = ~np.isnan(y)
    return (
        float(roc_auc_score(y[w], p[w]))
        if w.sum() > 20 and 0 < y[w].mean() < 1
        else float("nan")
    )


def train(a):
    import pyarrow.parquet as pq, torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import metric as M

    excl = set()
    for f in a.exclude.split(","):
        if f:
            excl |= {M.ik14(s) for s in pd.read_parquet(f).smiles}
    t = pq.read_table(
        a.train,
        columns=[
            "inchikey14",
            "normalized_smiles",
            "ionization_mode",
            "adduct",
            "instrument_type",
        ],
    ).to_pandas()
    t = t[t.instrument_type == "timsTOF"]
    n0 = t.inchikey14.nunique()
    t = t[~t.inchikey14.isin(excl)]
    lab = labels(t)
    print(
        f"structures {n0} -> {len(lab)} (CV answers removed {len(excl)})",
        flush=True,
    )
    X, ok = feats(lab.smiles.tolist())
    lab = lab[ok].reset_index(drop=True)
    X = X[ok]
    Y = np.stack(lab.y.to_numpy())
    va = np.array(
        [
            int(hashlib.md5(k.encode()).hexdigest(), 16) % 10 == 0
            for k in lab.ik14
        ]
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = _net(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(X[~va])
    Yt = torch.tensor(Y[~va])
    Xv = torch.tensor(X[va]).to(dev)
    best, keep = -1, None
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 512):
            i = perm[b : b + 512]
            x = Xt[i].to(dev)
            y = Yt[i].to(dev)
            w = ~torch.isnan(y)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(x)[w], y[w]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(Xv)).cpu().numpy()
        aucs = [_auc(Y[va][:, j], pv[:, j]) for j in range(len(ADDUCTS))]
        m = float(np.nanmean(aucs))
        print(
            f"ep {ep} val mean AUC {m:.4f}",
            {ADDUCTS[j]: round(x, 3) for j, x in enumerate(aucs)},
            flush=True,
        )
        if m > best:
            best, keep = (
                m,
                {
                    k: v.detach().cpu().clone()
                    for k, v in net.state_dict().items()
                },
            )
            best_aucs = aucs
    os.makedirs(a.out, exist_ok=True)
    torch.save(keep, os.path.join(a.out, "net.pt"))
    json.dump(
        dict(
            din=int(X.shape[1]),
            val_auc=best,
            aucs=dict(zip(ADDUCTS, best_aucs)),
            n=int(len(lab)),
            n_val=int(va.sum()),
        ),
        open(os.path.join(a.out, "meta.json"), "w"),
        indent=1,
    )
    print("BEST val mean AUC", round(best, 4))


def predict(model, smiles):
    import torch

    meta = json.load(open(os.path.join(model, "meta.json")))
    net = _net(meta["din"])
    net.load_state_dict(torch.load(os.path.join(model, "net.pt")))
    net.eval()
    X, ok = feats(smiles)
    with torch.no_grad():
        p = torch.sigmoid(net(torch.tensor(X))).numpy()
    return {s: p[j] for j, s in enumerate(smiles) if ok[j]}


def score(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cvtest as T, stackfeat as F

    sub = F.lists(a.sub)
    obs = query_obs(
        pd.read_parquet(
            a.test, columns=["molecule_id", "adduct", "ionization_mode"]
        )
    )
    ans = pd.read_parquet(a.answers)
    uniq = sorted({t for L in sub.values() for t in L})
    P = predict(a.model, uniq)
    fm = {t: F.formula(t) for t in uniq}
    os.makedirs(a.tmp, exist_ok=True)
    res = []
    for lam in [float(x) for x in a.lams.split(",")]:
        rows = []
        for m, L in sub.items():
            o = obs.get(m)
            ll = lambda t, o=o: (
                loglik(P[t], o) if (o is not None and t in P) else None
            )
            rows.append((m, ";".join(rerank(L, ll, fm.get, lam))))
        f = os.path.join(a.tmp, f"adp_{a.tag}_{lam}.csv")
        pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(
            f, index=False
        )
        d = T.score(f, ans).assign(lam=lam)
        res.append(d)
        print(
            f"SCORED {a.tag} lam={lam} {d.rr.mean():.4f}",
            d.groupby("set").rr.mean().round(4).to_dict(),
            flush=True,
        )
    pd.concat(res).to_parquet(
        os.path.join("oof", f"adp_{a.tag}.parquet"), index=False
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--train", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--exclude", default="")
    t.add_argument("--epochs", type=int, default=12)
    s = sp.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--sub", required=True)
    s.add_argument("--test", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--lams", default="0,0.1,0.2,0.5,1")
    s.add_argument("--tmp", default="/tmp/adp")
    a = ap.parse_args(argv)
    (train if a.cmd == "train" else score)(a)


if __name__ == "__main__":
    main()
