#!/usr/bin/env python3
"""MIST as a second stage (11-18, user: 「C-4 の MIST の実装も進めてください」; research R-006 C-4: MIST, Goldman et al. Nat Mach Intell 2023;
weights coleygroup/MIST on Zenodo 23303289, MIT: mist_msg_aug / mist_msg_noaug, trained on MassSpecGym).

MIST reads a spectrum as the subformulae of its peaks given the precursor formula. The released code builds that input only for its own
datasets, so this file does it for ours, following the released rules (src/mist/data/featurizers.py, read as text 11-18):
  peaks = sqrt(I / Imax), m/z <= precursor + 1, > 0.001, the 60 most intense; each peak gets the subformula of the candidate's formula whose
  mass + the ion's mass is nearest (heavy-atom counts enumerated, H limited by RDBE), kept if within 20 ppm (of max(m/z, 200));
  the 10 most intense assigned peaks + a CLS token (the precursor formula, intensity 1, type 3); 18 elements C H As B Br Cl Co F Fe I K N Na
  O P S Se Si. Ions: MIST's 7 positive ones (ours: [M+H]+ [M+NH4]+ [M-H2O+H]+ [M-2H2O+H]+ [M+Na]+ [M+K]+); negative spectra get no MIST score.
Three steps, the untrusted part (MIST's code and its pickled checkpoint) only in the keyless box:
  mist_rr.py prep  --first FIRST [--first_work DIR] [--top 64 --max_spec 8] -> $CASMI_WORK/mist_in/{A,B,C}.npz   (our code, CPU)
  tools/mist_box.py inside tools/dbox.sh: the 4096-bit probabilities of every (spectrum, candidate formula) row  -> mist_out_{set}.npz
  mist_rr.py score --first FIRST --probs DIR [--msg_labels labels.tsv --msg_split split.tsv]
        candidate score = mean over the molecule's spectra of cos(probabilities for the candidate's formula, the candidate's Morgan r2 4096
        fingerprint, no chirality); first-stage z + lam * MIST z over the top candidates (window members first), lam chosen on B, judged on
        A u C against lam 0 -> oof/mist_<FIRST>_<set>.parquet. With the MassSpecGym tables, also the molecules whose structure MIST's
        training split does NOT contain (leak check, research C-23).
Tests: tests/test_mist_rr.py."""

import argparse, math, os, re, sys
from functools import lru_cache
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F, cv2 as V, flare as FL

D = F.D
ELEMENTS = [
    "C",
    "H",
    "As",
    "B",
    "Br",
    "Cl",
    "Co",
    "F",
    "Fe",
    "I",
    "K",
    "N",
    "Na",
    "O",
    "P",
    "S",
    "Se",
    "Si",
]
E2I = {e: i for i, e in enumerate(ELEMENTS)}
MONO = np.array(
    [
        12.0,
        1.00782503207,
        74.9215964,
        11.0093054,
        78.9183371,
        34.96885268,
        58.933195,
        18.99840322,
        55.9349375,
        126.904473,
        38.96370668,
        14.0030740048,
        22.9897692809,
        15.99491461956,
        30.97376163,
        31.97207100,
        79.9165213,
        27.9769265325,
    ]
)
E_MASS = 0.00054858
ION_LST = [
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M+H3N+H]+",
    "[M]+",
    "[M-H4O2+H]+",
]
ION_MASS = {
    "[M+H]+": MONO[1] - E_MASS,
    "[M+Na]+": MONO[12] - E_MASS,
    "[M+K]+": MONO[10] - E_MASS,
    "[M-H2O+H]+": -MONO[13] - MONO[1] - E_MASS,
    "[M+H3N+H]+": MONO[11] + 4 * MONO[1] - E_MASS,
    "[M]+": -E_MASS,
    "[M-H4O2+H]+": -2 * MONO[13] - 3 * MONO[1] - E_MASS,
}
OURS2MIST = {
    "[M+H]+": "[M+H]+",
    "[M+NH4]+": "[M+H3N+H]+",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M+Na]+": "[M+Na]+",
    "[M+K]+": "[M+K]+",
}
RDBE = np.zeros(len(ELEMENTS))
RDBE[[E2I[e] for e in ("C", "N", "P", "H", "Cl", "Br", "I", "F")]] = (
    2,
    1,
    1,
    -1,
    -1,
    -1,
    -1,
    -1,
)
INSTR_QTOF, INSTR_UNKNOWN = (
    3,
    4,
)  # sorted(["fticr", "iontrap", "orbitrap", "qtof", "unknown"])
W = 11  # 10 peaks + CLS
PAT = re.compile(r"([A-Z][a-z]*)([0-9]*)")


def formula_vec(f):
    """'C6H12O6' -> int vector over ELEMENTS, or None (charge, isotopes, an element MIST does not know)"""
    if (
        not isinstance(f, str)
        or not f
        or not re.fullmatch(r"(?:[A-Z][a-z]?[0-9]*)+", f)
    ):
        return None
    v = np.zeros(len(ELEMENTS), np.int64)
    for e, n in PAT.findall(f):
        if e not in E2I:
            return None
        v[E2I[e]] += int(n) if n else 1
    return v


@lru_cache(maxsize=4096)
def heavy_space(f, cap=2_000_000):
    root = formula_vec(f)
    hi = np.flatnonzero(root > 0)
    hi = hi[hi != 1]
    shape = tuple(int(root[i]) + 1 for i in hi)
    if int(np.prod(shape, dtype=np.float64)) > cap:
        return None
    cnt = (
        np.indices(shape, dtype=np.int16).reshape(len(shape), -1).T
        if len(hi)
        else np.zeros((1, 0), np.int16)
    )
    heavy = np.zeros((len(cnt), len(ELEMENTS)), np.int16)
    heavy[:, hi] = cnt
    hm = heavy.astype(np.float64) @ MONO
    maxh = np.minimum(
        np.floor(
            2.0 * (1.0 + 0.5 * (heavy.astype(np.float64) @ RDBE)) + 1e-12
        ).astype(np.int64),
        int(root[1]),
    )
    ok = maxh >= 0
    return heavy[ok], hm[ok], maxh[ok]


def assign(mz, inten, f, ion, ppm=20.0):
    """peaks -> list of (intensity, subformula vector) of the assigned ones (featurizers.assign_subformulae's rule)"""
    sp = heavy_space(f)
    if sp is None:
        return []
    heavy, hm, maxh = sp
    im = ION_MASS[ion]
    out = []
    for m, it in zip(mz, inten):
        h = np.clip(
            np.floor((m - im - hm) / MONO[1] + 0.5).astype(np.int64), 0, maxh
        )
        rep = hm + h * MONO[1] + im
        err = np.abs(m - rep)
        b = int(np.argmin(err))
        if err[b] / max(float(m), 200.0) * 1e6 >= ppm:
            continue
        v = heavy[b].astype(np.int64).copy()
        v[1] = h[b]
        out.append((float(it), v))
    return out


def featurize(mz, it, neutral_mass, f, ion, instr):
    """one spectrum (stored form: m/z, sqrt-intensity) and one candidate formula -> (form_vec [W, 18], ion [W], intens [W], types [W], length, instr)"""
    ok = (mz > 0) & (it > 0)
    mz, it = mz[ok].astype(np.float64), it[ok].astype(np.float64)
    fv = np.zeros((W, len(ELEMENTS)), np.int16)
    io = np.zeros(W, np.uint8)
    iv = np.zeros(W, np.float32)
    ty = np.zeros(W, np.uint8)
    peaks = []
    if len(mz):
        rel = it / it.max()
        keep = (mz <= neutral_mass + ION_MASS[ion] + 1.0) & (rel > 0.001)
        mz, rel = mz[keep], rel[keep]
        o = np.argsort(-rel, kind="stable")[:60]
        peaks = sorted(assign(mz[o], rel[o], f, ion), key=lambda t: -t[0])[
            : W - 1
        ]
    for j, (r, v) in enumerate(peaks):
        fv[j] = v
        io[j] = ION_LST.index(ion)
        iv[j] = r
    n = len(peaks)
    fv[n] = formula_vec(f)
    io[n] = ION_LST.index(ion)
    iv[n] = 1.0
    ty[n] = 3
    return fv, io, iv, ty, n + 1, instr


def candidate_formulas(keys, smiles):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    out = {}
    for k in keys:
        m = Chem.MolFromSmiles(smiles.get(k, "") or "")
        f = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
        out[k] = f if (f and formula_vec(f) is not None) else None
    return out


def smiles_map(paths):
    smi = {}
    for p in paths:
        if os.path.exists(p):
            t = pd.read_parquet(p)
            kc = "key" if "key" in t.columns else "ik14c"
            smi.update(
                {
                    k: s
                    for k, s in zip(t[kc].astype(str), t.smiles)
                    if k not in smi
                }
            )
    return smi


def prep(a):
    import clmodel as C

    data = F.Data(fp="morgan2")
    win = __import__("json").load(open("oof/tims_window.json"))
    window = (win["b"], win["W"])
    fw = a.first_work or D
    smi = smiles_map(
        a.smiles
        or [
            f"{D}/pool/db_v2_structs.parquet",
            f"{D}/structs.parquet",
            f"{D}/cv/structs_C.parquet",
        ]
    )
    os.makedirs(f"{D}/mist_in", exist_ok=True)
    for name in ("A", "B", "C"):
        if name == "C" and not os.path.exists(f"{D}/cv/queries_C.npz"):
            continue
        db = V.load_db(D, with_c=(name == "C"))
        o = np.argsort(db["mass"], kind="stable")
        ms = db["mass"][o]
        z = np.load(f"{fw}/fp/{a.first}/pred_{name}.npz", allow_pickle=False)
        x, qmol, qkey, M, okq = C.query_arrays(data, name, D)
        by = (
            pd.Series(np.arange(len(qmol)))
            .groupby(np.asarray(qmol))
            .apply(list)
            .to_dict()
        )
        J = len(z["mol"])
        T = a.top
        cand = np.full((J, T), -1, np.int64)
        s1 = np.full((J, T), np.nan, np.float32)
        inw = np.zeros((J, T), bool)
        forms = []
        fid = {}
        cf = np.full((J, T), -1, np.int64)
        rows = []
        feats = []
        for j in range(J):
            fs = FL.first_stage(z, j, db, o, ms, window)
            if fs is None:
                continue
            c, s, w = (v[:T] for v in fs)
            cand[j, : len(c)] = c
            s1[j, : len(c)] = s
            inw[j, : len(c)] = w
            ff = candidate_formulas(db["key"][c].tolist(), smi)
            for t, k in enumerate(db["key"][c]):
                f = ff[k]
                if f is None:
                    continue
                if f not in fid:
                    fid[f] = len(forms)
                    forms.append(f)
                cf[j, t] = fid[f]
            sp = [
                i
                for i in by.get(str(z["mol"][j]), [])
                if okq[i]
                and x[4][i] == 0
                and F.ADDUCT_LIST[int(x[3][i])] in OURS2MIST
            ]
            sp = sorted(sp, key=lambda i: -int((x[1][i] > 0).sum()))[
                : a.max_spec
            ]
            for i in sp:
                ion = OURS2MIST[F.ADDUCT_LIST[int(x[3][i])]]
                instr = INSTR_QTOF if int(x[5][i]) == 0 else INSTR_UNKNOWN
                for g in sorted({int(v) for v in cf[j] if v >= 0}):
                    feats.append(
                        featurize(
                            x[0][i], x[1][i], float(M[i]), forms[g], ion, instr
                        )
                    )
                    rows.append((j, i, g))
        R = np.array(rows, np.int64).reshape(-1, 3)
        np.savez(
            f"{D}/mist_in/{name}.npz",
            form_vec=np.stack([f[0] for f in feats])
            if feats
            else np.zeros((0, W, len(ELEMENTS)), np.int16),
            ion_vec=np.stack([f[1] for f in feats])
            if feats
            else np.zeros((0, W), np.uint8),
            intens=np.stack([f[2] for f in feats])
            if feats
            else np.zeros((0, W), np.float32),
            types=np.stack([f[3] for f in feats])
            if feats
            else np.zeros((0, W), np.uint8),
            lengths=np.array([f[4] for f in feats], np.uint8),
            instruments=np.array([f[5] for f in feats], np.uint8),
            rows=R,
            forms=np.array(forms, dtype=str),
            mol=np.asarray(z["mol"], dtype=str),
            key=np.asarray(z["key"], dtype=str),
            cand=cand,
            s1=s1,
            inw=inw,
            cform=cf,
            cand_key=np.where(
                cand >= 0, db["key"][np.maximum(cand, 0)], ""
            ).astype(str),
        )
        print(
            f"{name}: {J} molecules, {len(R)} (spectrum, formula) rows, {len(forms)} formulas, molecules with a MIST row {len(set(R[:, 0].tolist()))}",
            flush=True,
        )


def morgan4096(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.MolFromSmiles(smiles or "")
    if m is None:
        return np.zeros(4096, np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(
        m, 2, nBits=4096, useChirality=False
    )
    a = np.zeros(4096, np.float32)
    a[list(fp.GetOnBits())] = 1.0
    return a


def mist_scores(probs, rows, cform, cand_fp):
    """probs [N, 4096]; rows [N, 3] (molecule, spectrum, formula); cform [J, T]; cand_fp(j, t) -> vector. -> s2 [J, T] (nan = no MIST score)"""
    J, T = cform.shape
    s2 = np.full((J, T), np.nan, np.float32)
    pn = probs / np.maximum(np.linalg.norm(probs, axis=1, keepdims=True), 1e-9)
    for j in np.unique(rows[:, 0]):
        r = np.where(rows[:, 0] == j)[0]
        for t in range(T):
            g = cform[j, t]
            if g < 0:
                continue
            rr = r[rows[r, 2] == g]
            if not len(rr):
                continue
            v = cand_fp(j, t)
            n = np.linalg.norm(v)
            if n == 0:
                continue
            s2[j, t] = float((pn[rr] @ (v / n)).mean())
    return s2


def rr_grid(z, s2, lams):
    out = []
    for j in range(len(z["mol"])):
        c = z["cand"][j]
        ok = c >= 0
        if not ok.any():
            out.append([0.0] * len(lams))
            continue
        s1 = z["s1"][j][ok]
        w = z["inw"][j][ok]
        keys = z["cand_key"][j][ok]
        v = s2[j][ok]
        v = np.where(
            np.isnan(v), np.nanmean(v) if np.isfinite(v).any() else 0.0, v
        )
        r = []
        for lam in lams:
            if not np.isfinite(s2[j][ok]).any() and lam != 0:
                lam = 0.0  # no MIST score: the first stage
            h = np.where(
                keys[
                    FL.combine(s1, v, w, lam)
                    if not math.isinf(lam)
                    else FL.combine(s1, v, w, lam)
                ][:25]
                == z["key"][j]
            )[0]
            r.append(1.0 / (h[0] + 1) if len(h) else 0.0)
        out.append(r)
    return np.array(out)


def score(a):
    smi = smiles_map(
        a.smiles
        or [
            f"{D}/pool/db_v2_structs.parquet",
            f"{D}/structs.parquet",
            f"{D}/cv/structs_C.parquet",
        ]
    )
    fpc = {}
    train14 = None
    if a.msg_labels and a.msg_split:
        lab = pd.read_csv(a.msg_labels, sep="\t", dtype=str)
        spl = pd.read_csv(a.msg_split, sep="\t", dtype=str)
        tr = set(spl.loc[spl.split == "train", "name"])
        train14 = set(lab.loc[lab.spec.isin(tr), "inchikey"].str[:14])
    res = {}
    for name in ("A", "B", "C"):
        p = f"{D}/mist_in/{name}.npz"
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        pr = np.load(f"{a.probs}/mist_out_{name}.npz", allow_pickle=False)[
            "probs"
        ].astype(np.float32)

        def cand_fp(j, t, z=z):
            k = str(z["cand_key"][j, t])
            if k not in fpc:
                fpc[k] = morgan4096(smi.get(k))
            return fpc[k]

        s2 = mist_scores(pr, z["rows"], z["cform"], cand_fp)
        g = rr_grid(z, s2, FL.LAMS)
        df = pd.DataFrame(g, columns=[f"rr_{l}" for l in FL.LAMS])
        df.insert(0, "mol", z["mol"])
        df["has_mist"] = np.isfinite(s2).any(1)
        if train14 is not None:
            df["in_msg_train"] = pd.Series(z["key"]).isin(train14).values
        df.to_parquet(
            f"oof/mist_{a.tag}_{a.first}_{name}.parquet", index=False
        )
        res[name] = df
        print(
            name,
            len(df),
            f"with MIST {int(df.has_mist.sum())}",
            " ".join(f"lam {l}: {df[f'rr_{l}'].mean():.4f}" for l in FL.LAMS),
            flush=True,
        )
        if train14 is not None:
            cl = df[~df.in_msg_train]
            print(
                f"   not in MassSpecGym's train split: {len(cl)} molecules",
                " ".join(
                    f"lam {l}: {cl[f'rr_{l}'].mean():.4f}" for l in FL.LAMS
                ),
                flush=True,
            )
    if "B" in res:
        # 11-18 (PLAN.md H-MIST, the correction after the overlap count): lam is chosen on the B molecules MIST did not train on; judged on C
        # (MassSpecGym holds none of its structures) and on the A molecules MIST did not train on
        Bc = (
            res["B"][~res["B"].in_msg_train]
            if "in_msg_train" in res["B"]
            else res["B"]
        )
        best = max(FL.LAMS, key=lambda l: Bc[f"rr_{l}"].mean())
        for n in ("C", "A"):
            if n not in res:
                continue
            d = (
                res[n]
                if n == "C" or "in_msg_train" not in res[n]
                else res[n][~res[n].in_msg_train]
            )
            p = V.paired(
                d.set_index("mol")[f"rr_{best}"],
                d.set_index("mol")["rr_0.0"],
                tau=0.005,
            )
            print(
                f"H-MIST: lam chosen on the {len(Bc)} unseen B = {best}; {n} ({len(d)} molecules MIST did not train on) {d[f'rr_{best}'].mean():.4f} vs first stage "
                f"{d['rr_0.0'].mean():.4f}: d {p['d']:+.4f} se {p['se']:.4f} mu {p['mu']:+.4f}"
            )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "score"))
    ap.add_argument("--first", required=True)
    ap.add_argument("--first_work")
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--max_spec", type=int, default=8)
    ap.add_argument("--smiles", nargs="*")
    ap.add_argument("--probs")
    ap.add_argument("--tag", default="msg_aug")
    ap.add_argument("--msg_labels")
    ap.add_argument("--msg_split")
    a = ap.parse_args(argv)
    {"prep": prep, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
