#!/usr/bin/env python3
"""11-24 H-STACK (PLAN.md): features of the 0.505 chain's final 25 candidates per molecule from its own evidence, then tools/stack.py.
usage: stack505.py [--flare] -> oof/stack505_<mode>.parquet (molecule_id, set, cv, rr_chain, rr_stack) and a table."""

import glob, os, sys
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, "/mnt/c/Users/xlq/large/kg/casmi/tools")
import metric as M, stack as ST

RDLogger.DisableLog("rdApp.*")
C = "/home/yuma/kg/casmi/work/chain"
EV = f"{C}/ev"
FLARE = ["fl_big_pcm_e12", "fg_big_e12", "fl_d384_pcm_e8"]
FL1 = os.environ.get(
    "STACK_FL"
)  # 11-25 H-PC3D-2: ONE FLARE tag, only its within-molecule z and rank (2 features, registered)
if FL1:
    FLARE = [FL1]
rng = np.random.default_rng(0)


def formula(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) and len(s) < 2000 else None
    return CalcMolFormula(m) if m is not None else None


def key(s):
    try:
        return M.ik14(s) if isinstance(s, str) and len(s) < 2000 else None
    except Exception:
        return None


def lists(path):
    s = pd.read_csv(path)
    return {
        str(m): [t.strip() for t in str(v).split(";")[:25] if t.strip()]
        for m, v in zip(s.iloc[:, 0], s.iloc[:, 1].fillna(""))
    }


TAG = os.environ.get(
    "STACK_CHAIN", "505"
)  # 11-28 H-STACK-LF: the chain run whose files are read (505lf3 = the leak-free cv2 runs)


def build(cv):
    ans = pd.read_parquet(
        f"{C}/ans_{'np2b2' if cv.startswith('np2b2') else cv}.parquet"
    )
    fin = lists(f"{C}/sub_{TAG}_{cv}.csv")
    w = f"{EV}/w{TAG}_{cv}"
    ev = pd.read_parquet(f"{w}/neural_ours.parquet")
    pub = pd.read_parquet(f"{w}/neural_public.parquet")
    ev = ev.merge(
        pub[
            [
                "molecule_id",
                "metric_key",
                "neural_cos",
                "neural_fp",
                "neural_score",
                "neural_std",
            ]
        ],
        on=["molecule_id", "metric_key"],
        how="left",
        suffixes=("", "_pub"),
    )
    ev = ev.drop_duplicates(["molecule_id", "metric_key"]).set_index(
        ["molecule_id", "metric_key"]
    )
    var = {}
    for f in sorted(glob.glob(f"{EV}/var_{TAG}_{cv}/submission_*.csv")):
        v = os.path.basename(f)[11:-4]
        var[v] = {
            m: {key(t): i + 1 for i, t in enumerate(l)}
            for m, l in lists(f).items()
        }
    fl = {}
    for t in [] if os.environ.get("STACK_NOFL") else FLARE:
        p = f"oof/flarechain_cand_{t}_505_{cv}.parquet"
        if os.path.exists(p):
            d = pd.read_parquet(p)
            fl[t] = {
                (str(m), int(q)): float(s)
                for m, q, s in zip(d.molecule_id, d.pos, d.s2)
            }
    rows = []
    for m, st, smi in zip(ans.molecule_id.astype(str), ans.set, ans.smiles):
        k = key(smi)
        L = fin.get(m, [])
        keys = [key(t) for t in L]
        fs = [formula(t) for t in L]
        f1 = fs[0] if fs else None
        for i, (t, kk, ff) in enumerate(zip(L, keys, fs)):
            r = dict(
                mol=f"{cv}:{m}",
                molecule_id=m,
                cv=cv,
                set=st,
                group=k,
                cand=t,
                rank=i + 1,
                log_rank=np.log(i + 1),
                y=int(kk is not None and kk == k),
                top1_formula=bool(ff is not None and ff == f1),
                n_same_formula=sum(1 for x in fs if x == ff),
            )
            e = ev.loc[(m, kk)] if (m, kk) in ev.index else None
            r["in_ev"] = int(e is not None)
            for c in [
                "baseline_rank",
                "main_rank",
                "prefusion_rank",
                "engine2_rank",
                "pubchem_rank",
                "library_max",
                "ice",
                "gl",
                "neural_cos",
                "neural_fp",
                "neural_score",
                "neural_std",
                "neural_cos_pub",
                "neural_fp_pub",
                "neural_score_pub",
                "neural_std_pub",
                "n_spectra",
                "n_adducts",
            ]:
                v = e[c] if e is not None and c in e.index else np.nan
                r[c] = (
                    float(v)
                    if v is not None
                    and not (isinstance(v, float) and np.isnan(v))
                    else np.nan
                )
            for v, d in var.items():
                r[f"var_{v}"] = np.log(d.get(m, {}).get(kk, 30))
            for t2, d in fl.items():
                r[f"fl_{t2}"] = d.get((m, i), np.nan)
            rows.append(r)
    d = pd.DataFrame(rows)
    for c in ["ice", "gl", "neural_score", "neural_score_pub"] + [
        f"fl_{t}" for t in fl
    ]:  # within-molecule standardised copies
        g = d.groupby("mol")[c]
        d[f"{c}_z"] = (d[c] - g.transform("mean")) / (
            g.transform("std") + 1e-9
        )
        d[f"{c}_r"] = g.rank(ascending=False)
    if FL1:
        d = d.drop(columns=[f"fl_{t}" for t in fl])
    for c in [
        "baseline_rank",
        "main_rank",
        "prefusion_rank",
        "engine2_rank",
        "pubchem_rank",
    ]:
        d[c] = np.log(d[c].where(d[c] > 0, 30).fillna(30))
    return d


def bs(x):
    x = np.asarray(x)
    return x.mean(), np.std(
        [rng.choice(x, len(x)).mean() for _ in range(2000)]
    )


if __name__ == "__main__":
    d = pd.concat([build("cv2a"), build("cv2b")], ignore_index=True)
    skip = {
        "mol",
        "molecule_id",
        "cv",
        "set",
        "group",
        "cand",
        "y",
        "rank",
        "top1_formula",
    }
    feats = [c for c in d.columns if c not in skip and d[c].dtype != object]
    d[feats] = d[feats].astype(float)
    miss = [c for c in feats if d[c].isna().any()]
    for c in miss:
        d[f"{c}_na"] = d[c].isna().astype(float)
    feats += [f"{c}_na" for c in miss]
    EXT = os.environ.get(
        "STACK_EXT"
    )  # 11-25: fit on all of cv2a+cv2b, score the external set (np2b2f) once, NS seeds averaged
    if EXT:
        e = build(EXT)
        for c in feats:
            if c not in e.columns:
                e[c] = (
                    1.0
                    if c.endswith("_na") and c[:-3] not in e.columns
                    else np.nan
                )
        for c in [c for c in feats if c.endswith("_na")]:
            e[c] = (
                e[c[:-3]].isna().astype(float) if c[:-3] in e.columns else 1.0
            )
        e[feats] = e[feats].astype(float)
        NS = int(os.environ.get("STACK_NSEED", "5"))
        SEED = int(os.environ.get("STACK_SEED", "10"))
        zs = []
        for k in range(NS):
            x = pd.Series(
                ST.fit_apply(d, e, feats, epochs=300, seed=SEED + k),
                index=e.index,
            )
            g = x.groupby(e["mol"])
            zs.append((x - g.transform("mean")) / (g.transform("std") + 1e-9))
        e["s"] = sum(zs) / NS
        e["s_chain"] = -e["rank"]
        chain = ST.rr(e, "s_chain")
        for mode in ("formula", "keep1", "free"):
            o = ST.order(e, "s", mode)
            rr = {}
            for m, g in e.groupby("mol", sort=False):
                y = g["y"].to_numpy()[o[m]][:25]
                h = np.flatnonzero(y)
                rr[m] = 1.0 / (h[0] + 1) if len(h) else 0.0
            t = (
                e.drop_duplicates("mol")
                .set_index("mol")[["molecule_id", "cv", "set"]]
                .assign(rr_chain=pd.Series(chain), rr_stack=pd.Series(rr))
            )
            t.reset_index().to_parquet(
                f"oof/stack505ext_{EXT}_{mode}.parquet", index=False
            )
            x = t.rr_stack - t.rr_chain
            print(
                f"EXT {EXT} {mode:8s} n {len(t)} chain {t.rr_chain.mean():.4f} stack {t.rr_stack.mean():.4f} | d {bs(x)[0]:+.4f} se {bs(x)[1]:.4f} up {(x > 0).sum()} down {(x < 0).sum()} | "
                + " ".join(
                    f"{s} {bs(x[t.set == s])[0]:+.4f}±{bs(x[t.set == s])[1]:.4f}"
                    for s in sorted(t.set.unique())
                )
            )
        ref = (
            pd.read_parquet(f"oof/base_{EXT}_ma1g1_base.parquet")
            if os.path.exists(f"oof/base_{EXT}_ma1g1_base.parquet")
            else None
        )
        if ref is not None:
            print(
                "chain rr matches oof/base_EXT_ma1g1_base:",
                np.isclose(
                    ref.rr.mean(), np.mean(list(chain.values())), atol=1e-4
                ),
                round(ref.rr.mean(), 4),
            )
        sys.exit(0)
    print(
        len(d),
        "rows",
        d.mol.nunique(),
        "molecules",
        len(feats),
        "features",
        "| answer in the 25:",
        round(d.groupby("mol").y.max().mean(), 4),
    )
    SEED = int(os.environ.get("STACK_SEED", "0"))
    NS = int(
        os.environ.get("STACK_NSEED", "1")
    )  # 11-25: NS>1 averages the within-molecule z of NS crossfits (seeds SEED..SEED+NS-1)
    zs = []
    for k in range(NS):
        x = pd.Series(
            ST.crossfit(d, feats, folds=5, epochs=300, seed=SEED + k),
            index=d.index,
        )
        g = x.groupby(d["mol"])
        zs.append((x - g.transform("mean")) / (g.transform("std") + 1e-9))
    d["s"] = sum(zs) / NS
    d["s_chain"] = -d["rank"]
    chain = ST.rr(d, "s_chain")
    out = []
    for mode in ("formula", "keep1", "free"):
        o = ST.order(d, "s", mode)
        rr = {}
        for m, g in d.groupby("mol", sort=False):
            y = g["y"].to_numpy()[o[m]][:25]
            h = np.flatnonzero(y)
            rr[m] = 1.0 / (h[0] + 1) if len(h) else 0.0
        t = (
            d.drop_duplicates("mol")
            .set_index("mol")[["molecule_id", "cv", "set"]]
            .assign(rr_chain=pd.Series(chain), rr_stack=pd.Series(rr))
        )
        t.reset_index().to_parquet(
            f"oof/stack505_{mode}_s{SEED}{os.environ.get('STACK_TAG', '')}.parquet",
            index=False,
        )
        x = t.rr_stack - t.rr_chain
        print(
            f"{mode:8s} chain {t.rr_chain.mean():.4f} stack {t.rr_stack.mean():.4f} | d {bs(x)[0]:+.4f} se {bs(x)[1]:.4f} up {(x > 0).sum()} down {(x < 0).sum()} | "
            + " ".join(
                f"{s} {bs(x[t.set == s])[0]:+.4f}±{bs(x[t.set == s])[1]:.4f}"
                for s in sorted(t.set.unique())
            )
        )
    # check: the chain's own RR here equals the official scoring of the final submission
    ref = pd.concat(
        [
            pd.read_parquet(f"oof/base_{cv}_r505.parquet").assign(cv=cv)
            for cv in ("cv2a", "cv2b")
        ]
    )
    print(
        "chain rr matches oof/base_*_r505:",
        np.isclose(ref.rr.mean(), np.mean(list(chain.values())), atol=1e-4),
        round(ref.rr.mean(), 4),
    )
