#!/usr/bin/env python3
"""11-28 H-CONTRAST-SUB (PLAN.md): contrastive peak-cloud <-> atom-graph embeddings, used to re-rank the chain's final list.
The session's own rewrite of the research run's experiment contrast_rr / contrast_big (read as data, not run here): same features, model,
loss, training recipe and re-ranking rule, split into train / save / load / apply so that a Kaggle notebook can apply trained weights.
  features   spectrum: the 64 strongest peaks, each (m/z/1000, log10 rel. intensity, (precursor-m/z)/1000, m/z/precursor, mass defect)
             + adduct one-hot (10 test adducts) + precursor/1000 + negative flag; molecule: <= 64 heavy atoms, 32 atom features, adjacency
  model      SpecEnc = per-peak MLP + one self-attention block + max/mean pooling + adduct embedding; MolEnc = 4 dense message-passing
             layers + max/mean pooling; both L2-normalised, D = 192; symmetric InfoNCE, same-structure pairs in a batch masked
  training   train.parquet without enveda-np-examples, at most 8 spectra per structure per row group, 30 epochs, batch 256, AdamW 4e-4
  re-rank    per molecule: the mean of its spectra's embeddings (normalised) . candidate embedding = cos; z = (cos - mean) / std over the
             molecule's scored candidates; score = -log(chain rank, NaN -> 40) + lam * z; lam = 0.25 (the research run's rule)
  mode       "drop" = the research run's list (scored candidates only); "keep" = candidates the chain added after scoring stay at their
             chain positions (PLAN.md H-CONTRAST-SUB)
usage: contrast.py train TRAIN_PARQUET OUT_DIR [--epochs 30] [--device cuda] [--seed 0]
Tests: tests/test_contrast.py"""

import argparse, json, os, time
import numpy as np, pandas as pd

NPK, NA, D = 64, 64, 192
ELEM = {
    6: 0,
    7: 1,
    8: 2,
    16: 3,
    15: 4,
    9: 5,
    17: 6,
    35: 7,
    53: 8,
    5: 9,
    14: 10,
    34: 11,
}
ADDS = [
    "[M+H]+",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M-H]-",
    "[M+Cl]-",
    "[M+FA-H]-",
    "[M-H2O-H]-",
    "[M+Hac-H]-",
]
NAN_RANK = 40.0
LAM = 0.25


def mol_tensors(smi):
    from rdkit import Chem

    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() > NA or m.GetNumAtoms() == 0:
        return None
    f = np.zeros((NA, 32), np.float16)
    A = np.zeros((NA, NA), np.bool_)
    for a in m.GetAtoms():
        i = a.GetIdx()
        f[i, ELEM.get(a.GetAtomicNum(), 12)] = 1
        f[i, 13 + min(a.GetDegree(), 5)] = 1
        q = a.GetFormalCharge()
        f[i, 19 + (q + 1 if abs(q) <= 1 else 1)] = 1
        f[i, 22] = a.GetIsAromatic()
        f[i, 23 + min(a.GetTotalNumHs(), 4)] = 1
        f[i, 28] = a.IsInRing()
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        A[i, j] = A[j, i] = True
    return f, A


def cloud(mzs, its, prec, adduct):
    mz = np.asarray(mzs, np.float64)
    it = np.asarray(its, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) > NPK:
        k = np.argsort(-it)[:NPK]
        mz, it = mz[k], it[k]
    p = np.zeros((NPK, 5), np.float32)
    m = np.zeros(NPK, np.float32)
    n = len(mz)
    prec = float(prec) if prec is not None else np.nan
    pr = (
        prec
        if np.isfinite(prec) and prec > 0
        else (float(mz.max()) if n else 1.0)
    )
    if n:
        it = it / it.max()
        p[:n] = np.stack(
            [
                mz / 1000,
                np.log10(it + 1e-6),
                (pr - mz) / 1000,
                mz / pr,
                mz - np.floor(mz),
            ],
            1,
        )
        m[:n] = 1
    g = np.zeros(len(ADDS) + 2, np.float32)
    a = str(adduct)
    if a in ADDS:
        g[ADDS.index(a)] = 1
    g[-2] = pr / 1000
    g[-1] = float(a.endswith("-"))
    return p, m, g


def feat_spectra(df):
    r = [
        cloud(a, b, c, d)
        for a, b, c, d in zip(
            df.ms2_mzs,
            df.ms2_normalized_intensities,
            df.precursor_mz,
            df.adduct,
        )
    ]
    return (
        np.stack([x[0] for x in r]),
        np.stack([x[1] for x in r]),
        np.stack([x[2] for x in r]),
    )


def nets():
    import torch, torch.nn as nn, torch.nn.functional as F

    class SpecEnc(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = nn.Sequential(
                nn.Linear(5, D),
                nn.GELU(),
                nn.Linear(D, D),
                nn.GELU(),
                nn.Linear(D, D),
            )
            s.att = nn.MultiheadAttention(D, 4, batch_first=True)
            s.ln = nn.LayerNorm(D)
            s.g = nn.Linear(len(ADDS) + 2, D)
            s.o = nn.Sequential(
                nn.Linear(3 * D, D), nn.GELU(), nn.Linear(D, D)
            )

        def forward(s, p, m, g):
            z = s.f(p)
            pad = m < 0.5
            pad[:, 0] = False
            a, _ = s.att(z, z, z, key_padding_mask=pad)
            z = s.ln(z + a)
            mm = m.unsqueeze(-1)
            mx = (z + (mm - 1) * 1e4).max(1).values
            mean = (z * mm).sum(1) / mm.sum(1).clamp(min=1)
            return F.normalize(s.o(torch.cat([mx, mean, s.g(g)], 1)), dim=-1)

    class MolEnc(nn.Module):
        def __init__(s):
            super().__init__()
            s.i = nn.Linear(32, D)
            s.w1 = nn.ModuleList([nn.Linear(D, D) for _ in range(4)])
            s.w2 = nn.ModuleList([nn.Linear(D, D) for _ in range(4)])
            s.ln = nn.ModuleList([nn.LayerNorm(D) for _ in range(4)])
            s.o = nn.Sequential(
                nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, D)
            )

        def forward(s, f, A):
            at = f.abs().sum(-1) > 0
            h = s.i(f.float())
            Af = A.float()
            deg = Af.sum(-1, keepdim=True).clamp(min=1)
            for w1, w2, ln in zip(s.w1, s.w2, s.ln):
                h = ln(h + F.gelu(w1(h) + w2(Af @ h / deg))) * at.unsqueeze(-1)
            am = at.unsqueeze(-1)
            mx = (h + (am.float() - 1) * 1e4).max(1).values
            mean = h.sum(1) / am.sum(1).clamp(min=1)
            return F.normalize(s.o(torch.cat([mx, mean], 1)), dim=-1)

    return SpecEnc, MolEnc


def load_train(
    path, exclude_libs=("enveda-np-examples",), per_struct=8, log=print
):
    import pyarrow.parquet as pq

    cols = [
        "ingest_lib",
        "inchikey14",
        "normalized_smiles",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "precursor_mz",
        "adduct",
        "molecular_formula",
    ]
    f = pq.ParquetFile(path)
    parts = []
    cols = [
        c for c in cols if c in f.schema_arrow.names
    ]  # molecular_formula only where present
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=cols).to_pandas()
        t = t[~t.ingest_lib.isin(list(exclude_libs))]
        parts.append(t.groupby("inchikey14", sort=False).head(per_struct))
    t = pd.concat(parts, ignore_index=True)
    log("train spectra", len(t), "structures", t.inchikey14.nunique())
    return t


def iso_order(idx, formula, rng):
    """11-28 H-CONTRAST-ISO: the rows idx ordered as same-formula blocks in random block order (rows shuffled inside a block), so that
    consecutive batches hold isomers = the hard negatives of the chain's candidate lists"""
    idx = np.asarray(idx)
    codes, uniq = pd.factorize(pd.Series(np.asarray(formula)[idx]))
    block = rng.permutation(len(uniq))[codes]
    within = rng.random(len(idx))
    return idx[np.lexsort((within, block))]


def train(
    path,
    out,
    epochs=30,
    batch=256,
    lr=4e-4,
    device=None,
    exclude_libs=("enveda-np-examples",),
    seed=0,
    iso=False,
):
    import torch, torch.nn as nn, torch.nn.functional as F

    T0 = time.time()
    log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    t = load_train(path, exclude_libs, log=log)
    mt = {}
    for s in t.normalized_smiles.drop_duplicates().tolist():
        r = mol_tensors(s)
        if r is not None:
            mt[s] = r
    t = t[t.normalized_smiles.isin(mt)].reset_index(drop=True)
    log("featurised molecules", len(mt), "spectra", len(t))
    Pt, Mt, Gt = feat_spectra(t)
    smis = list(mt)
    sid = {s: i for i, s in enumerate(smis)}
    AF = torch.tensor(np.stack([mt[s][0] for s in smis]))
    AA = torch.tensor(np.stack([mt[s][1] for s in smis]))
    row_mol = t.normalized_smiles.map(sid).values
    grp = pd.factorize(t.inchikey14.astype(str))[0]
    form = t.molecular_formula.astype(str).values if iso else None
    hold = (pd.util.hash_array(t.inchikey14.astype(str).values) % 20) == 0
    SpecEnc, MolEnc = nets()
    se, me = SpecEnc().to(dev), MolEnc().to(dev)
    lt = nn.Parameter(torch.tensor(2.7, device=dev))
    opt = torch.optim.AdamW(
        list(se.parameters()) + list(me.parameters()) + [lt],
        lr=lr,
        weight_decay=1e-2,
    )
    Tn = lambda a: torch.as_tensor(a).to(dev)
    tr = np.where(~hold)[0]
    va = np.where(hold)[0]
    BS = batch
    rng = np.random.default_rng(seed)
    if len(tr) < BS:
        BS = max(2, len(tr) // 2)
    hist = []
    for e in range(epochs):
        se.train()
        me.train()
        tot = 0.0
        nb = 0
        if iso:
            tr = iso_order(tr, form, rng)
        else:
            rng.shuffle(tr)
        for i in range(0, len(tr) - BS + 1, BS):
            b = tr[i : i + BS]
            ms = row_mol[b]
            zs = se(Tn(Pt[b]), Tn(Mt[b]), Tn(Gt[b]))
            zm = me(AF[ms].to(dev), AA[ms].to(dev))
            lg = zs @ zm.T * lt.exp().clamp(max=100)
            same = torch.tensor(
                grp[b][:, None] == grp[b][None, :], device=dev
            ) & ~torch.eye(len(b), dtype=torch.bool, device=dev)
            lg = lg.masked_fill(same, -1e4)
            y = torch.arange(len(b), device=dev)
            l = (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2
            opt.zero_grad()
            l.backward()
            opt.step()
            tot += l.item()
            nb += 1
        se.eval()
        me.eval()
        acc = float("nan")
        if len(va) >= 64:
            v1 = pd.Series(va).groupby(grp[va]).first().values[:256]
            with torch.no_grad():
                zs = se(Tn(Pt[v1]), Tn(Mt[v1]), Tn(Gt[v1]))
                zm = me(AF[row_mol[v1]].to(dev), AA[row_mol[v1]].to(dev))
                acc = float(
                    (
                        (zs @ zm.T).argmax(1).cpu().numpy()
                        == np.arange(len(v1))
                    ).mean()
                )
        hist.append(
            dict(
                epoch=e,
                loss=round(tot / max(nb, 1), 4),
                val_top1_256=round(acc, 4),
            )
        )
        log("epoch", e, hist[-1])
    os.makedirs(out, exist_ok=True)
    torch.save(
        dict(se=se.state_dict(), me=me.state_dict()), f"{out}/model.pt.tmp"
    )
    os.replace(f"{out}/model.pt.tmp", f"{out}/model.pt")
    json.dump(
        dict(
            epochs=epochs,
            batch=BS,
            lr=lr,
            seed=seed,
            iso=iso,
            exclude_libs=list(exclude_libs),
            train=os.path.basename(path),
            spectra=len(t),
            molecules=len(mt),
            hist=hist,
            NPK=NPK,
            NA=NA,
            D=D,
            lam=LAM,
        ),
        open(f"{out}/config.json", "w"),
        indent=1,
    )
    log("saved", out)


def load(model_dir, device="cpu", name="model.pt"):
    import torch

    SpecEnc, MolEnc = nets()
    se, me = SpecEnc(), MolEnc()
    w = torch.load(
        f"{model_dir}/{name}", map_location="cpu", weights_only=True
    )
    se.load_state_dict(w["se"])
    me.load_state_dict(w["me"])
    return se.to(device).eval(), me.to(device).eval()


def load_all(model_dir, device="cpu"):
    """every model*.pt of a directory (sorted) -> a list of models (H-CONTRAST-ENS: the cosines are averaged)"""
    import glob

    fs = sorted(
        os.path.basename(f) for f in glob.glob(f"{model_dir}/model*.pt")
    )
    assert fs, f"no model*.pt in {model_dir}"
    return [load(model_dir, device, f) for f in fs]


def embed(model, queries, smiles, device="cpu"):
    """-> ({molecule_id: normalised mean spectrum embedding}, {smiles: embedding}) as numpy"""
    import torch, torch.nn.functional as F

    se, me = model
    T = lambda a: torch.as_tensor(a).to(device)
    P, M, G = feat_spectra(queries)
    with torch.no_grad():
        zs = torch.cat(
            [
                se(T(P[i : i + 512]), T(M[i : i + 512]), T(G[i : i + 512]))
                for i in range(0, len(P), 512)
            ]
        ).cpu()
    qm = queries.molecule_id.astype(str).values
    mol = {
        m: F.normalize(zs[qm == m].mean(0), dim=0).numpy()
        for m in pd.unique(qm)
    }
    tens = {s: mol_tensors(s) for s in dict.fromkeys(smiles)}
    ok = [s for s, v in tens.items() if v is not None]
    zc = {}
    if ok:
        f = torch.tensor(np.stack([tens[s][0] for s in ok]))
        a = torch.tensor(np.stack([tens[s][1] for s in ok]))
        with torch.no_grad():
            ze = (
                torch.cat(
                    [
                        me(
                            f[i : i + 1024].to(device),
                            a[i : i + 1024].to(device),
                        )
                        for i in range(0, len(ok), 1024)
                    ]
                )
                .cpu()
                .numpy()
            )
        zc = {s: ze[i] for i, s in enumerate(ok)}
    return mol, zc


def cosines(model, queries, c, device="cpu"):
    """cos(molecule's mean spectrum embedding, candidate embedding) per row of c (molecule_id, smiles); a list of models -> the mean
    of their cosines (H-CONTRAST-ENS); NaN where a molecule has no spectra or a SMILES cannot be featurised"""
    ms = model if isinstance(model, list) else [model]
    out = np.zeros(len(c))
    mid = c.molecule_id.astype(str).values
    smi = c.smiles.tolist()
    for mdl in ms:
        mol, zc = embed(mdl, queries, smi, device)
        out = out + np.array(
            [
                float(mol[m] @ zc[s]) if (m in mol and s in zc) else np.nan
                for m, s in zip(mid, smi)
            ]
        )
    return out / len(ms)


def order(c, lam):
    """c: molecule_id, smiles, final_rank (NaN = scored but not in the chain's list), cos (NaN = unscored) -> rows in the new order"""
    c = c.copy()
    c["_fr"] = c.final_rank.fillna(np.inf)
    c = c.sort_values(
        ["molecule_id", "_fr"], kind="stable"
    )  # the research run's frame order (pack: molecule, final rank)
    g = c.groupby("molecule_id").cos
    z = (
        (c.cos - g.transform("mean"))
        / (g.transform("std").fillna(1).clip(lower=1e-3))
    ).fillna(0.0)
    c["sc"] = -np.log(c.final_rank.fillna(NAN_RANK).clip(lower=1.0)) + lam * z
    return c.sort_values(
        ["molecule_id", "sc"], ascending=[True, False], kind="stable"
    ).drop(columns=["_fr"])


def merge_keep(chain, new, scored, k=25):
    """the chain's list with its unscored items at their positions; the other positions take the scored items in the new order"""
    it = iter([s for s in new])
    out = []
    for x in chain[:k]:
        out.append(x if x not in scored else next(it, None))
    out = [x for x in out if x is not None]
    used = set(out)
    for s in it:
        if len(out) >= k:
            break
        if s not in used:
            out.append(s)
            used.add(s)
    return out[:k]


def apply(sub, ours, queries, model, lam=LAM, device="cpu", mode="keep", k=25):
    """sub: molecule_id, smiles (';' list, best first); ours: the chain's scored candidates (molecule_id, smiles); queries: the test spectra.
    -> a new submission frame (same molecules, same order). Molecules without scored candidates or spectra are left as they are."""
    sub = sub.copy()
    sub["molecule_id"] = sub.molecule_id.astype(str)
    lists = {
        m: [x.strip() for x in str(v).split(";") if x.strip()]
        for m, v in zip(sub.molecule_id, sub.smiles.fillna(""))
    }
    c = ours[["molecule_id", "smiles"]].copy()
    c["molecule_id"] = c.molecule_id.astype(str)
    c = c[c.molecule_id.isin(lists)].drop_duplicates(["molecule_id", "smiles"])
    pos = {
        (m, s): i + 1 for m, L in lists.items() for i, s in enumerate(L[:k])
    }
    c["final_rank"] = [
        pos.get((m, s), np.nan) for m, s in zip(c.molecule_id, c.smiles)
    ]
    q = queries[queries.molecule_id.astype(str).isin(set(c.molecule_id))]
    c["cos"] = cosines(model, q, c, device)
    c = c[c.molecule_id.isin(set(q.molecule_id.astype(str)))]
    o = order(c, lam)
    new = {}
    for m, g in o.groupby("molecule_id", sort=False):
        S = g.smiles.tolist()
        new[m] = (
            S[:k] if mode == "drop" else merge_keep(lists[m], S, set(S), k)
        )
    sub["smiles"] = [
        ";".join(new[m]) if m in new and new[m] else v
        for m, v in zip(sub.molecule_id, sub.smiles)
    ]
    return sub


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("train_parquet")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iso", action="store_true")
    a = ap.parse_args(argv)
    train(
        a.train_parquet,
        a.out,
        epochs=a.epochs,
        device=a.device,
        seed=a.seed,
        iso=a.iso,
    )


if __name__ == "__main__":
    main()
