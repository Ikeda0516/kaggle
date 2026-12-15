#!/usr/bin/env python3
"""12-09 H-PCLOUD (PLAN.md): a point-cloud forward model. Each candidate molecule is a cloud of its heavy atoms (RDKit ETKDGv3
3D coordinates, 2D when the embedding fails), and attention runs only between neighbours: grouped vector attention of the Point
Transformer (Zhao et al., ICCV 2021), as Deep-A-UVI does with the satellites of the sky (pdfs/1571201652.pdf: a radius graph, r = 1
better than r = 0 and r = inf). Arms: "radius" (atoms within r Angstrom), "full" (every atom, the r = inf control) and "bond"
(atoms within `hop` bonds). Pair inputs are rotation-invariant: a Gaussian expansion of the distance and the bond distance (0, 1, 2,
3+). The pooled cloud (max and mean, as in the paper) and the conditions (adduct, ionization mode, instrument family, collision
energy, neutral mass) feed an MLP that predicts the binned spectrum (0.2 Da up to 1,250 Da, sqrt intensities, L2-normalised; a
forward and a reverse head aligned to the precursor with a gate, as NEIMS does). Loss: 1 - cosine.
Use: the chain's final 25 are re-ranked by the cosine between each candidate's predicted spectrum and the molecule's spectra
(exp/2026-12-09/pc_cv.py, the ISDB rule).
  pcfwd.py clouds --out CLOUDS.npz [--procs 24]              clouds of work/structs.parquet (row order kept)
  pcfwd.py train --tag T --clouds CLOUDS.npz --arm radius|full|bond [--r 3 --hop 2 --d 192 --layers 4 --hours 6.5 --steps N --exclude KEYS.json]
  pcfwd.py train ... --init MODEL.pt --iso 4 --iso_lam 0.5 --iso_tau 0.1 --iso_eval_n 2000
                                                             12-09 H-PCISO: fine-tune with a listwise loss that ranks the true
                                                             structure's predicted spectrum above those of up to k training
                                                             structures with the same formula (never val or excluded ones);
                                                             --iso_eval_n: the isomer test (top-1 and MRR of the true structure
                                                             among up to --iso_eval_m isomers) on val structures at every epoch
  pcfwd.py rstats --clouds CLOUDS.npz [--n 20000]            what each radius r covers: share of the 1-2 / 1-3 / 1-4 / 1-5 / 6+ bond
                                                             pairs within r, neighbours per atom, share of the molecule
  pcfwd.py pick --tags T1,T2,... --out CHOICE.json           the radius from short pilots (PICK_RULE)
Data (work/): specs64.npz, train_meta.npz, structs.parquet (exp/2026-11-16/prep_*.py; the same rows as tools/fpmodel.py).
Tests: tests/test_pcfwd.py."""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np

D = os.environ.get("CASMI_WORK", "/home/yuma/kg/casmi/work")
ADDUCT_LIST = [
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
]
PROTON = 1.007276
ADDUCT_SHIFT = [PROTON, 18.033823, PROTON - 18.010565, PROTON - 36.021129, 22.989218, 38.963158,
                -PROTON, -PROTON - 18.010565, 46.005479 - PROTON, 34.969402]  # m/z = M + shift (tools/libsearch.py)
ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se", "Na", "K"]
NFEAT = (len(ELEMENTS) + 1, 7, 5, 5, 2, 2, 6)  # element, degree, charge + 2, H count, aromatic, in a ring, hybridisation
N_MAX = 96  # heavy atoms
BIN, NB = 0.2, 6250
NRBF, HOPS = 16, 4
ARMS = ("radius", "full", "bond")
MIN_BATCH = 8
EMBED_TIMEOUT_S = 2


def log(msg):
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


def instr_family(instruments):
    """0 timsTOF, 1 other TOF, 2 Orbitrap / FT, 3 other (as tools/fpmodel.py)."""
    out = []
    for s in instruments:
        s = s.lower() if isinstance(s, str) else ""
        out.append(0 if "tims" in s else 1 if "tof" in s else
                   2 if any(x in s for x in ("orbitrap", "ft", "q exactive", "exploris")) else 3)
    return np.array(out, np.int8)


def neutral_mass(prec, adduct_id):
    """Neutral mass from the precursor m/z and the adduct index (NaN for an unknown adduct)."""
    shift = np.array(ADDUCT_SHIFT + [np.nan])
    a = np.asarray(adduct_id, np.int64)
    a = np.where((a < 0) | (a >= len(ADDUCT_LIST)), len(ADDUCT_LIST), a)
    return np.asarray(prec, np.float64) - shift[a]


def val_struct(keys, frac=0.02):
    return np.array([int(hashlib.md5(k.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac for k in keys])


# ---------------------------------------------------------------- clouds (no torch)
def atom_feats(mol):
    from rdkit import Chem

    hyb = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1, Chem.HybridizationType.SP3: 2,
           Chem.HybridizationType.SP3D: 3, Chem.HybridizationType.SP3D2: 4}
    out = np.zeros((mol.GetNumAtoms(), 7), np.int8)
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        out[a.GetIdx()] = (ELEMENTS.index(s) if s in ELEMENTS else len(ELEMENTS), min(a.GetDegree(), 6),
                           min(max(a.GetFormalCharge(), -2), 2) + 2, min(a.GetTotalNumHs(), 4), int(a.GetIsAromatic()),
                           int(a.IsInRing()), hyb.get(a.GetHybridization(), 5))
    return out


def cloud(smiles, seed=42):
    """Return (atom features int8 [n, 7], centred coordinates float32 [n, 3], bonds int16 [m, 2], is 3D) or None."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles or len(smiles) > 2000:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n == 0 or n > N_MAX:
        return None
    feats = atom_feats(mol)
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int16).reshape(-1, 2)
    xyz, is3d = None, False
    try:
        mh = Chem.AddHs(mol)
        ps = AllChem.ETKDGv3()
        ps.randomSeed = seed
        ps.useRandomCoords = True
        ps.timeout = EMBED_TIMEOUT_S
        if AllChem.EmbedMolecule(mh, ps) == 0:
            xyz, is3d = mh.GetConformer().GetPositions()[:n], True
    except Exception:  # noqa: BLE001 (RDKit raises many kinds)
        xyz = None
    if xyz is None:
        m2 = Chem.Mol(mol)
        AllChem.Compute2DCoords(m2)
        xyz = m2.GetConformer().GetPositions()[:n].copy()
        xyz[:, 2] = 0.0
    xyz = np.asarray(xyz, np.float64)
    return feats, (xyz - xyz.mean(0)).astype(np.float32), bonds, is3d


def save_clouds(path, res):
    natoms = np.array([0 if r is None else len(r[0]) for r in res], np.int64)
    nbonds = np.array([0 if r is None else len(r[2]) for r in res], np.int64)
    good = [r for r in res if r is not None]
    np.savez(
        path,
        feats=np.concatenate([r[0] for r in good]) if good else np.zeros((0, 7), np.int8),
        xyz=(np.concatenate([r[1] for r in good]) if good else np.zeros((0, 3))).astype(np.float16),
        bonds=(np.concatenate([r[2] for r in good]) if good else np.zeros((0, 2))).astype(np.int16),
        offs=np.concatenate([[0], np.cumsum(natoms)]), boffs=np.concatenate([[0], np.cumsum(nbonds)]),
        ok=np.array([r is not None for r in res]), is3d=np.array([r is not None and bool(r[3]) for r in res]))


def load_clouds(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def cloud_of(C, i):
    a0, a1, b0, b1 = C["offs"][i], C["offs"][i + 1], C["boffs"][i], C["boffs"][i + 1]
    return C["feats"][a0:a1], C["xyz"][a0:a1].astype(np.float32), C["bonds"][b0:b1]


def pad(clouds):
    """Return padded numpy arrays (feats int64 [B, N, 7], xyz [B, N, 3], adjacency bool [B, N, N], atom mask [B, N])."""
    B = len(clouds)
    N = max(1, max(len(c[0]) for c in clouds))
    feats = np.zeros((B, N, 7), np.int64)
    xyz = np.zeros((B, N, 3), np.float32)
    adj = np.zeros((B, N, N), bool)
    amask = np.zeros((B, N), bool)
    for b, c in enumerate(clouds):
        k = len(c[0])
        feats[b, :k], xyz[b, :k], amask[b, :k] = c[0], c[1], True
        e = np.asarray(c[2], np.int64).reshape(-1, 2)
        if len(e):
            adj[b, e[:, 0], e[:, 1]] = True
            adj[b, e[:, 1], e[:, 0]] = True
    return feats, xyz, adj, amask


def bin_vec(mz, it):
    """Binned (sum within a bin), L2-normalised vector of a peak list."""
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = (mz > 0) & (mz < NB * BIN) & (it > 0)
    v = np.zeros(NB, np.float64)
    np.add.at(v, (mz[ok] / BIN).astype(np.int64), it[ok])
    n = np.linalg.norm(v)
    return (v / n if n > 0 else v).astype(np.float32)


def make_batches(idx, natoms, bs, budget, rng):
    """Batches of similar size: rows sorted by atom count, each batch at most bs rows and bs * N^2 <= budget (>= MIN_BATCH rows)."""
    idx = np.asarray(idx)
    natoms = np.asarray(natoms)
    perm = rng.permutation(len(idx))
    o = perm[np.argsort(natoms[perm], kind="stable")]
    out, i = [], 0
    while i < len(o):
        hi = max(1, int(natoms[o[min(i + bs, len(o)) - 1]]))
        b = max(MIN_BATCH, min(bs, budget // (hi * hi)))
        out.append(idx[o[i:i + b]])
        i += b
    order = rng.permutation(len(out))
    return [out[j] for j in order]


# ---------------------------------------------------------------- isomers (12-09 H-PCISO)
def iso_groups(fid, pool):
    """Index of the pool structures by formula id: (structures sorted by formula, {formula id: (start, end)})."""
    fid = np.asarray(fid)
    idx = np.where(np.asarray(pool, bool))[0]
    order = idx[np.argsort(fid[idx], kind="stable")]
    uniq, start = np.unique(fid[order], return_index=True)
    end = np.r_[start[1:], len(order)].astype(np.int64)
    return order, {int(u): (int(s), int(e)) for u, s, e in zip(uniq, start, end, strict=True)}


def sample_decoys(structs, fid, groups, k, rng):
    """Up to k other pool structures with each structure's formula, without replacement. Returns (row, decoy) int64 arrays."""
    order, lut = groups
    rows, dec = [], []
    for i, s in enumerate(structs):
        se = lut.get(int(fid[s]))
        if se is None:
            continue
        cand = order[se[0]:se[1]]
        cand = cand[cand != s]
        if len(cand) == 0:
            continue
        pick = cand if len(cand) <= k else rng.choice(cand, k, replace=False)
        rows += [i] * len(pick)
        dec += [int(x) for x in pick]
    return np.asarray(rows, np.int64), np.asarray(dec, np.int64)


def iso_loss(c_true, c_dec, d_row, tau):
    """Listwise softmax cross-entropy of each row's true cosine against its decoys' cosines (temperature tau).
    Rows without decoys are left out; 0 (with a graph) when no row has one. Cosines lie in [-1, 1], so exp(c / tau) is safe."""
    import torch

    if d_row.numel() == 0:
        return c_true.sum() * 0.0
    z_true, z_dec = c_true / tau, c_dec / tau
    s = torch.exp(z_true).index_add(0, d_row, torch.exp(z_dec))
    has = torch.zeros_like(c_true, dtype=torch.bool).index_fill(0, d_row, True)
    return (torch.log(s) - z_true)[has].mean()


def iso_ranks(cos, sizes):
    """Rank of the first (true) candidate in each consecutive group of `sizes` cosines (ties counted in its favour)."""
    out, pos = [], 0
    for n in sizes:
        c = cos[pos:pos + n]
        out.append(1 + int((c[1:] > c[0]).sum()))
        pos += n
    return np.asarray(out, np.int64)


def iso_sample(rows, struct, fid, groups, n, m, seed=7):
    """A fixed isomer test: up to n rows (one per structure, at least one isomer in the pool), each with the true structure first
    and up to m pool isomers. Returns (rows, [candidate arrays])."""
    rng = np.random.default_rng(seed)
    order, lut = groups
    seen, keep, cands = set(), [], []
    for i in rng.permutation(np.asarray(rows)):
        s = int(struct[i])
        if s in seen:
            continue
        se = lut.get(int(fid[s]))
        if se is None:
            continue
        cand = order[se[0]:se[1]]
        cand = cand[cand != s]
        if len(cand) == 0:
            continue
        seen.add(s)
        pick = cand if len(cand) <= m else rng.choice(cand, m, replace=False)
        keep.append(int(i))
        cands.append(np.r_[s, pick].astype(np.int64))
        if len(keep) >= n:
            break
    return np.asarray(keep, np.int64), cands


def iso_eval(model, C, rows, cands, query_of, dev="cuda", bs=256):
    """Top-1 share and MRR of the true structure among its isomers, by the cosine of the predicted spectra with the row's spectrum."""
    clouds, queries, sizes = [], [], []
    for i, cs in zip(rows, cands, strict=True):
        q = query_of(int(i))
        clouds += [cloud_of(C, int(s)) for s in cs]
        queries += [q] * len(cs)
        sizes.append(len(cs))
    if not sizes:
        return dict(n=0, top1=float("nan"), mrr=float("nan"), cands=0.0)
    r = iso_ranks(predict_cos(model, clouds, queries, dev=dev, bs=bs), sizes)
    return dict(n=len(r), top1=float((r == 1).mean()), mrr=float((1.0 / r).mean()), cands=float(np.mean(sizes)))


def hop_matrix(n, bonds, maxhop=4):
    """Bond distances of a molecule's heavy atoms (0 on the diagonal; maxhop + 1 for farther or unconnected pairs)."""
    A = np.zeros((n, n), np.int32)
    b = np.asarray(bonds, np.int64).reshape(-1, 2)
    A[b[:, 0], b[:, 1]] = A[b[:, 1], b[:, 0]] = 1
    H = np.full((n, n), maxhop + 1, np.int16)
    reach = np.eye(n, dtype=bool)
    frontier = reach.copy()
    np.fill_diagonal(H, 0)
    for h in range(1, maxhop + 1):
        new = ((frontier.astype(np.int32) @ A) > 0) & ~reach
        H[new] = h
        reach |= new
        frontier = new
    return H


def rstats(C, rs, n_sample=20000, seed=0, maxhop=4):
    """What each radius covers on 3D clouds: share of pairs within r by bond distance, neighbours per atom, share of the molecule."""
    rng = np.random.default_rng(seed)
    idx = np.where(C["ok"] & C["is3d"])[0]
    idx = rng.choice(idx, min(n_sample, len(idx)), replace=False) if len(idx) else idx
    tot = np.zeros(maxhop + 2)
    within = {r: np.zeros(maxhop + 2) for r in rs}
    nb = {r: 0.0 for r in rs}
    frac = {r: 0.0 for r in rs}
    atoms = 0
    for i in idx:
        _, x, b = cloud_of(C, i)
        n = len(x)
        if n < 2:
            continue
        dm = np.linalg.norm(x[:, None] - x[None], axis=-1)
        H = hop_matrix(n, b, maxhop)
        off = ~np.eye(n, dtype=bool)
        hs = [(H == h) & off for h in range(1, maxhop + 2)]
        for h, m in enumerate(hs, 1):
            tot[h] += m.sum()
        for r in rs:
            w = (dm <= r) & off
            for h, m in enumerate(hs, 1):
                within[r][h] += (w & m).sum()
            nb[r] += w.sum()
            frac[r] += (w.sum(1) / (n - 1)).sum()
        atoms += n
    return {float(r): dict(neighbours=nb[r] / max(atoms, 1), share_of_molecule=frac[r] / max(atoms, 1),
                           bond_pairs={f"{h}" if h <= maxhop else f"{maxhop + 1}+": float(within[r][h] / max(tot[h], 1))
                                       for h in range(1, maxhop + 2)}) for r in rs} | {"structures": int(len(idx)), "atoms": int(atoms)}


PICK_RULE = ("short pilots (same data, seed, size and steps; val = held-out training structures, never the box sets): r* = the "
             "smallest r whose val cosine is within TOL of the best (r = inf is the full arm); if r* = inf, the radius arm takes the "
             "finite r with the best val cosine")
PICK_TOL = 0.002


def pick_r(results, tol=PICK_TOL):
    """results {r: val cosine} (math.inf for the full arm) -> (r*, the radius of the radius arm)."""
    best = max(results.values())
    star = min(r for r, v in results.items() if v >= best - tol)
    finite = {r: v for r, v in results.items() if math.isfinite(r)}
    return star, (star if math.isfinite(star) else max(finite, key=finite.get))


# ---------------------------------------------------------------- model
def build_model(d=192, layers=4, groups=8, arm="radius", r=3.0, hidden=1024, hop=2, drop=0.1):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    assert arm in ARMS and d % groups == 0

    class PTLayer(nn.Module):
        def __init__(s):
            super().__init__()
            s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4))
            s.pos = nn.Sequential(nn.Linear(NRBF + HOPS, d), nn.GELU(), nn.Linear(d, d))
            s.att = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, groups))
            s.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

        def forward(s, x, rel, mask):
            B, N, _ = x.shape
            h = s.ln1(x)
            q, k, v = s.q(h), s.k(h), s.v(h)
            dl = s.pos(rel)
            lg = s.att(q[:, :, None] - k[:, None] + dl).float().masked_fill(~mask[..., None], float("-inf"))
            w = torch.nan_to_num(torch.softmax(lg, dim=2), nan=0.0).to(v.dtype)  # rows of padding have no neighbour
            val = (v[:, None] + dl).view(B, N, N, groups, d // groups)
            y = (w[..., None] * val).sum(2).reshape(B, N, d)
            x = x + s.o(y)
            return x + s.ffn(s.ln2(x))

    class PCFwd(nn.Module):
        def __init__(s):
            super().__init__()
            s.cfg = dict(d=d, layers=layers, groups=groups, arm=arm, r=r, hidden=hidden, hop=hop, drop=drop)
            s.emb = nn.ModuleList(nn.Embedding(k, d) for k in NFEAT)
            s.add = nn.Embedding(len(ADDUCT_LIST) + 1, d)
            s.mode = nn.Embedding(2, d)
            s.inst = nn.Embedding(4, d)
            s.cond = nn.Linear(3, d)
            s.layers = nn.ModuleList(PTLayer() for _ in range(layers))
            s.ln = nn.LayerNorm(d)
            s.head = nn.Sequential(nn.Linear(3 * d, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden), nn.GELU())
            s.fwd, s.rev, s.gate = nn.Linear(hidden, NB), nn.Linear(hidden, NB), nn.Linear(hidden, NB)
            s.register_buffer("centers", torch.linspace(0.0, 8.0, NRBF), persistent=False)
            s.register_buffer("bins", torch.arange(NB), persistent=False)

        def geometry(s, xyz, adj, amask):
            B, N, _ = xyz.shape
            dist = torch.cdist(xyz.float(), xyz.float())
            rbf = torch.exp(-((dist[..., None] - s.centers) ** 2) / 0.5)
            eye = torch.eye(N, dtype=torch.bool, device=xyz.device).unsqueeze(0).expand(B, N, N)
            a1 = (adj | eye).float()
            two = torch.bmm(a1, a1) > 0
            hops = torch.where(eye, 0, torch.where(adj, 1, torch.where(two, 2, 3)))
            rel = torch.cat([rbf, F.one_hot(hops, HOPS).float()], -1)
            pair = amask[:, :, None] & amask[:, None, :]
            mask = pair & (dist <= r) if arm == "radius" else pair & (hops <= hop) if arm == "bond" else pair
            return rel, mask | (eye & amask[:, :, None])

        def forward(s, feats, xyz, adj, amask, adduct, mode, instr, ce, nm, pbin):
            x = sum(e(feats[..., i].long()) for i, e in enumerate(s.emb))
            a = torch.where((adduct < 0) | (adduct >= len(ADDUCT_LIST)), torch.full_like(adduct, len(ADDUCT_LIST)), adduct)
            c = torch.stack([torch.nan_to_num(ce.float() / 100.0, nan=0.0), torch.isnan(ce).float(),
                             torch.nan_to_num(nm.float(), nan=0.0) / 1000.0], -1)
            g = s.add(a) + s.mode(mode.long()) + s.inst(instr.long()) + s.cond(c)
            x = x + g[:, None]
            rel, mask = s.geometry(xyz, adj, amask)
            for layer in s.layers:
                x = layer(x, rel, mask)
            x = s.ln(x)
            am = amask[..., None]
            xmax = x.masked_fill(~am, -1e4).max(1).values
            xmean = (x * am).sum(1) / am.sum(1).clamp(min=1)
            h = s.head(torch.cat([xmax, xmean, g.to(x.dtype)], -1))
            f, rv, gt = F.relu(s.fwd(h)), F.relu(s.rev(h)), torch.sigmoid(s.gate(h))
            idx = pbin.long()[:, None] - s.bins[None]
            rv = rv.gather(1, idx.clamp(0, NB - 1)) * ((idx >= 0) & (idx < NB))
            out = gt * f + (1 - gt) * rv
            return out * (s.bins[None] <= pbin.long()[:, None] + 5)

    return PCFwd()


def target_dense(mz, it):
    """Torch version of bin_vec for a batch of padded peak lists (padding has it == 0)."""
    import torch

    ok = (mz > 0) & (mz < NB * BIN) & (it > 0)
    idx = torch.clamp((mz / BIN).long(), 0, NB - 1)
    t = torch.zeros(mz.shape[0], NB, device=mz.device).scatter_add_(1, idx, torch.where(ok, it.float(), 0.0))
    return t / t.norm(dim=1, keepdim=True).clamp(min=1e-12)


def cos_rows(pred, target):
    return (pred * target).sum(1) / (pred.norm(dim=1) * target.norm(dim=1)).clamp(min=1e-12)


def cos_loss(pred, target):
    return 1.0 - cos_rows(pred, target).mean()


def load_model(path, dev="cpu"):
    import torch

    ck = torch.load(path, map_location=dev, weights_only=True)
    m = build_model(**ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.to(dev).eval()


def predict_cos(model, clouds, queries, dev="cuda", bs=256, amp=True):
    """Cosine between the predicted spectrum of clouds[i] under queries[i] = (mz, it, prec, adduct id, mode, instr, ce) and its peaks."""
    import torch

    out = np.zeros(len(clouds), np.float32)
    order = np.argsort([len(c[0]) for c in clouds], kind="stable")
    model.eval()
    with torch.no_grad():
        for i in range(0, len(order), bs):
            sel = order[i:i + bs]
            feats, xyz, adj, amask = (torch.from_numpy(a).to(dev) for a in pad([clouds[j] for j in sel]))
            q = [queries[j] for j in sel]
            K = max(1, max(len(x[0]) for x in q))
            mz, it = np.zeros((len(sel), K), np.float32), np.zeros((len(sel), K), np.float32)
            for b, x in enumerate(q):
                mz[b, :len(x[0])], it[b, :len(x[1])] = x[0], x[1]
            prec = np.array([x[2] for x in q], np.float32)
            add = np.array([x[3] for x in q], np.int64)
            T = lambda a, dt=None: torch.as_tensor(a, device=dev, dtype=dt)  # noqa: E731
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bool(amp) and str(dev).startswith("cuda")):
                pred = model(feats, xyz, adj, amask, T(add), T(np.array([x[4] for x in q], np.int64)),
                             T(np.array([x[5] for x in q], np.int64)), T(np.array([x[6] for x in q], np.float32)),
                             T(neutral_mass(prec, add).astype(np.float32)), T((prec / BIN).astype(np.int64)))
            t = target_dense(T(mz), T(it))
            out[sel] = cos_rows(pred.float(), t).cpu().numpy()
    return out


# ---------------------------------------------------------------- commands
def clouds_cmd(a):
    import pandas as pd

    smi = pd.read_parquet(a.structs or f"{D}/structs.parquet", columns=["smiles"]).smiles.tolist()
    if a.limit:
        smi = smi[: a.limit]
    t0, res = time.time(), []
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for n, r in enumerate(pool.imap(cloud, smi, chunksize=64)):
            res.append(r)
            if n % 20000 == 0:
                log(f"clouds {n}/{len(smi)} {time.time() - t0:.0f} s")
    save_clouds(a.out, res)
    ok = sum(r is not None for r in res)
    log(f"clouds {len(res)}: ok {ok}, 3D {sum(r is not None and r[3] for r in res)}, {time.time() - t0:.0f} s -> {a.out}")


def rstats_cmd(a):
    C = load_clouds(a.clouds)
    rs = [float(x) for x in a.rs.split(",")]
    res = rstats(C, rs, a.n)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def pick_cmd(a):
    table = {}
    for tag in a.tags.split(","):
        d = Path(a.root or f"{D}/pc") / tag
        if not (d / "result.json").exists():
            log(f"pick: {tag} has no result, left out")
            continue
        args = json.loads((d / "args.json").read_text())
        r = math.inf if args["arm"] == "full" else float(args["r"])
        table[r] = json.loads((d / "result.json").read_text())["hist"][-1]["val_cos"]
    star, r_radius = pick_r(table)
    out = dict(rule=PICK_RULE, tol=PICK_TOL, table={str(k): v for k, v in sorted(table.items())}, r_star=str(star),
               r_final=r_radius)
    Path(a.out).write_text(json.dumps(out, indent=1))
    log(f"pick: {out}")


def prefetch(gen, n=6):
    q, end = queue.Queue(n), object()

    def run():
        try:
            for x in gen:
                q.put(x)
        except BaseException as e:  # noqa: BLE001 (handed to the main thread)
            q.put(e)
        q.put(end)

    threading.Thread(target=run, daemon=True).start()
    while True:
        x = q.get()
        if x is end:
            return
        if isinstance(x, BaseException):
            raise x
        yield x


def train(a):
    import pandas as pd
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out or f"{D}/pc/{a.tag}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a)))
    t_start = time.time()
    Z = np.load(f"{D}/specs64.npz")
    MZ, IT, PREC, NPK = Z["mz"], Z["it"], Z["prec"], Z["npk"]
    M = np.load(f"{D}/train_meta.npz")
    struct, adduct, mode, instr, ce = (M[k] for k in ("struct", "adduct", "mode", "instr", "ce"))
    key = pd.read_parquet(f"{D}/structs.parquet", columns=["ik14c"]).ik14c.values
    C = load_clouds(a.clouds)
    assert len(C["ok"]) <= len(key), "clouds and structs.parquet differ"
    has_cloud = np.zeros(len(key), bool)
    has_cloud[: len(C["ok"])] = C["ok"]  # a smoke test may build the clouds of the first rows only
    excl = set(json.loads(Path(a.exclude).read_text())) if a.exclude else set()
    ex = np.isin(key, list(excl))
    va = val_struct(key, a.val_frac) & ~ex
    nm = neutral_mass(PREC, adduct).astype(np.float32)
    ok = (adduct >= 0) & (NPK > 0) & has_cloud[struct] & ~ex[struct] & np.isfinite(nm) & (PREC > 0) & (PREC < NB * BIN - 2)
    tr, vl = np.where(ok & ~va[struct])[0], np.where(ok & va[struct])[0]
    if a.limit:
        tr = rng.choice(tr, min(a.limit, len(tr)), replace=False)
        vl = vl[: max(64, a.limit // 50)]
    if len(vl) > a.val_n:
        vl = np.sort(rng.choice(vl, a.val_n, replace=False))
    base = np.concatenate([tr] + [tr[instr[tr] == 0]] * (a.tims_w - 1)) if a.tims_w > 1 else tr
    natoms = np.diff(C["offs"])
    log(f"train {len(tr)} spectra ({len(base)} with timsTOF x{a.tims_w}), val {len(vl)} (timsTOF {int((instr[vl] == 0).sum())}), "
        f"excluded structures {int(ex.sum())} of {len(excl)} keys, device {dev}")
    groups = iso_rows = iso_cands = None
    if a.iso or a.iso_eval_n:  # 12-09 H-PCISO: isomers = other structures with the same formula (never a val or excluded one)
        fid = pd.factorize(pd.read_parquet(f"{D}/structs.parquet", columns=["formula"]).formula.values)[0]
        groups = iso_groups(fid, has_cloud & ~ex & ~va)
        if a.iso_eval_n:
            iso_rows, iso_cands = iso_sample(vl, struct, fid, groups, a.iso_eval_n, a.iso_eval_m)
            log(f"isomer test: {len(iso_rows)} val structures, {np.mean([len(c) for c in iso_cands]):.1f} candidates each")
    if a.init:  # fine-tune: the architecture comes from the checkpoint
        ck = torch.load(a.init, map_location="cpu", weights_only=True)
        model = build_model(**ck["cfg"])
        model.load_state_dict(ck["state"])
        model = model.to(dev)
        log(f"init from {a.init}: {ck['cfg']}")
    else:
        model = build_model(a.d, a.layers, a.groups, a.arm, a.r, a.hidden, a.hop, a.drop).to(dev)
    log(f"parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M, arm {model.cfg['arm']} r {model.cfg['r']} "
        f"hop {model.cfg['hop']}, isomer loss k {a.iso} lambda {a.iso_lam} tau {a.iso_tau}")
    drng = np.random.default_rng(a.seed + 1)  # decoys (used by the prefetch thread only)
    budget = a.budget // (1 + a.iso) if a.iso else a.budget  # the decoys have the same atom count as their row
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    ac = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")

    def batch_np(idx, decoys=False):
        feats, xyz, adj, amask = pad([cloud_of(C, k) for k in struct[idx]])
        b = dict(feats=feats, xyz=xyz, adj=adj, amask=amask, adduct=adduct[idx].astype(np.int64),
                 mode=mode[idx].astype(np.int64), instr=instr[idx].astype(np.int64), ce=ce[idx].astype(np.float32),
                 nm=nm[idx], pbin=(PREC[idx] / BIN).astype(np.int64), mz=MZ[idx], it=IT[idx])
        if decoys:
            d_row, d_struct = sample_decoys(struct[idx], fid, groups, a.iso, drng)
            b["d_row"] = d_row
            if len(d_row):
                b["d_feats"], b["d_xyz"], b["d_adj"], b["d_amask"] = pad([cloud_of(C, k) for k in d_struct])
        return b

    def query_of(i):
        k = IT[i] > 0
        return (MZ[i][k], IT[i][k], float(PREC[i]), int(adduct[i]), int(mode[i]), int(instr[i]), float(ce[i]))

    def to_dev(b):
        return {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev, non_blocking=True) for k, v in b.items()}

    def forward(b):
        with torch.autocast(**ac):
            return model(b["feats"], b["xyz"], b["adj"], b["amask"], b["adduct"], b["mode"], b["instr"], b["ce"], b["nm"], b["pbin"])

    def forward_decoys(b):
        r = b["d_row"]
        with torch.autocast(**ac):
            return model(b["d_feats"], b["d_xyz"], b["d_adj"], b["d_amask"], b["adduct"][r], b["mode"][r], b["instr"][r], b["ce"][r],
                         b["nm"][r], b["pbin"][r])

    def evaluate():
        model.eval()
        cs, tims = [], []
        with torch.no_grad():
            for bi in make_batches(vl, natoms[struct[vl]], a.bs, a.budget, np.random.default_rng(0)):
                b = to_dev(batch_np(bi))
                c = cos_rows(forward(b).float(), target_dense(b["mz"], b["it"])).cpu().numpy()
                cs.append(c)
                tims.append(instr[bi] == 0)
        iso = iso_eval(model, C, iso_rows, iso_cands, query_of, dev=dev, bs=64) if iso_rows is not None else {}
        model.train()
        cs, tims = np.concatenate(cs), np.concatenate(tims)
        return float(cs.mean()), float(cs[tims].mean()) if tims.any() else float("nan"), iso

    spe = len(make_batches(base, natoms[struct[base]], a.bs, budget, np.random.default_rng(1)))
    total, warm, step, bad, hist = a.epochs * spe, a.warm, 0, 0, []
    if a.init and a.iso_eval_n:
        vc, vt, iso = evaluate()
        hist.append(dict(epoch=-1, step=0, val_cos=vc, val_cos_tims=vt, iso=iso, hours=(time.time() - t_start) / 3600))
        log(f"start: val cos {vc:.4f}, timsTOF {vt:.4f}, isomers {json.dumps(iso)}")
    if a.steps:
        total = min(total, a.steps)  # a pilot: the same number of steps for every arm
    log(f"{spe} steps an epoch, plan {total} steps")
    model.train()
    t_loop, stop = time.time(), False
    for ep in range(a.epochs):
        batches = make_batches(base, natoms[struct[base]], a.bs, budget, rng)
        run_loss, run_n, run_iso = 0.0, 0, 0.0
        for bnp in prefetch(batch_np(bi, decoys=a.iso > 0) for bi in batches):
            b = to_dev(bnp)
            lr = a.lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total))))
            for gr in opt.param_groups:
                gr["lr"] = lr
            t = target_dense(b["mz"], b["it"])
            c_true = cos_rows(forward(b).float(), t)
            loss = 1.0 - c_true.mean()
            if a.iso and b["d_row"].numel():
                li = iso_loss(c_true, cos_rows(forward_decoys(b).float(), t[b["d_row"]]), b["d_row"], a.iso_tau)
                run_iso += float(li.detach())
                loss = loss + a.iso_lam * li
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                bad += 1
                if bad > 50:
                    raise RuntimeError("too many non-finite losses")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run_loss, run_n = run_loss + loss.item(), run_n + 1
            if step == 300:  # fit the plan into the hours: the cosine schedule ends when the time does
                sps = (time.time() - t_loop) / 300
                left = a.hours * 3600 - (time.time() - t_start) - 300
                total = min(total, step + int(left / sps / 1.03))
                log(f"{sps:.3f} s a step -> plan {total} steps ({total / spe:.2f} epochs)")
            if step % 1000 == 0:
                log(f"ep {ep} step {step}/{total} loss {run_loss / max(1, run_n):.4f} isomer {run_iso / max(1, run_n):.4f} lr {lr:.2e}")
                run_loss, run_n, run_iso = 0.0, 0, 0.0
            if step >= total or time.time() - t_start > a.hours * 3600:
                stop = True
                break
        vc, vt, iso = evaluate()
        hist.append(dict(epoch=ep, step=step, val_cos=vc, val_cos_tims=vt, iso=iso, hours=(time.time() - t_start) / 3600))
        log(f"epoch {ep}: val cos {vc:.4f}, timsTOF {vt:.4f}" + (f", isomers {json.dumps(iso)}" if iso else ""))
        torch.save(dict(cfg=model.cfg, state=model.state_dict()), out / "model.pt")
        (out / "result.json").write_text(json.dumps(dict(hist=hist, steps=step, bad=bad, n_train=len(tr), n_val=len(vl),
                                                         excluded=int(ex.sum())), indent=1))
        if stop:
            break
    log(f"done: {step} steps, val cos {hist[-1]['val_cos']:.4f}")


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clouds")
    c.add_argument("--out", required=True)
    c.add_argument("--procs", type=int, default=24)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--structs", default="")
    t = sub.add_parser("train")
    t.add_argument("--tag", required=True)
    t.add_argument("--clouds", required=True)
    t.add_argument("--arm", choices=ARMS, default="radius")
    for k, v in dict(r=3.0, lr=5e-4, drop=0.1, hours=6.5, val_frac=0.02).items():
        t.add_argument(f"--{k}", type=float, default=v)
    for k, v in dict(hop=2, d=192, layers=4, groups=8, hidden=1024, epochs=12, bs=256, budget=600_000, tims_w=3,
                     val_n=20_000, limit=0, seed=0).items():
        t.add_argument(f"--{k}", type=int, default=v)
    t.add_argument("--exclude", default="")
    t.add_argument("--out", default="")
    t.add_argument("--steps", type=int, default=0)
    t.add_argument("--init", default="")  # fine-tune from this model.pt (its cfg wins over --d/--layers/--arm/...)
    t.add_argument("--warm", type=int, default=500)
    t.add_argument("--iso", type=int, default=0)  # 12-09 H-PCISO: decoys per row (same formula), 0 = the plain cosine loss
    t.add_argument("--iso_lam", type=float, default=0.5)
    t.add_argument("--iso_tau", type=float, default=0.1)
    t.add_argument("--iso_eval_n", type=int, default=0)  # isomer test on this many val structures at every evaluation
    t.add_argument("--iso_eval_m", type=int, default=20)
    q = sub.add_parser("rstats")
    q.add_argument("--clouds", required=True)
    q.add_argument("--rs", default="1.6,2,2.5,3,3.5,4,5,6,8")
    q.add_argument("--n", type=int, default=20000)
    q.add_argument("--out", default="")
    k = sub.add_parser("pick")
    k.add_argument("--tags", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--root", default="")
    a = p.parse_args(argv)
    return dict(clouds=clouds_cmd, train=train, rstats=rstats_cmd, pick=pick_cmd)[a.cmd](a)


if __name__ == "__main__":
    main()
