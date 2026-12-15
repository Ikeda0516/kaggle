#!/usr/bin/env python3
"""FLARE-type second stage (11-18, user: 「C-1 の FLARE 型の第 2 段の実装を進めてください」; research R-006 C-1, Chen, Rushing & Hassoun,
bioRxiv 2026.01.27.702086: MassSpecGym formula-known HR@1 22.7 vs MIST 9.6 / JESTR 11.8 / MVP 14.0).

A spectrum and a candidate structure are compared at the level of their parts: the spectrum's peaks (a Transformer over the peaks, each
peak = Fourier features of its m/z and of its neutral loss + its intensity, plus a precursor token) and the molecule's atoms (a graph network
over RDKit atom features). With cosine similarities between every peak and every atom,
    score = 1/2 (mean over peaks of the max over atoms + mean over atoms of the max over peaks)          (FILIP / FLARE)
Training: listwise cross-entropy over the true structure and K negatives of the same mass window (a share of them from a 0.5 ppm window,
i.e. isomers: research C-2), temperature tau. The paper's hyperparameters are in its supplement (not read); ours follow tools/fprank.py.
Not in this version: the peaks' subformula annotation (FLARE uses MIST's enumeration given the candidate's formula).

  flare.py graphs  [--smiles PARQUET ...]      RDKit atom graphs of every DB row (+ the C structures) -> $CASMI_WORK/graphs.npz (CPU)
  flare.py train   --tag T [--d 256 --slayers 4 --mlayers 4 --k 15 --iso_frac 0.5 --tau 0.05 --bs 64 --epochs 3 --lr 3e-4]
        [--gen_k N]: N of the random negatives become same-formula edits of the true structure (tools/gen_negs.py, H-FLARE-GN)
  flare.py rerank  --tag T --first FIRST [--first_work DIR] [--top 64]
        rerank the first stage's top candidates (the window order of tools/cv2.py) with score_1 z-scored + lam * score_2 z-scored, for a
        grid of lam (0 = the first stage; inf = the second stage alone) -> oof/flare_<T>__<FIRST>_<set>.parquet and a table.
        H-FLARE (PLAN.md): lam is chosen on B (own first stage, B held out), then judged on A u C against lam 0.
Tests: tests/test_flare.py."""

import argparse, json, math, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F, cv2 as V, fprank as R

D = F.D
ATOMS = [
    6,
    7,
    8,
    16,
    15,
    9,
    17,
    35,
    53,
    5,
    14,
    34,
    33,
    1,
    11,
    19,
]  # index 0 = any other element
HYB = ["UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2"]
CARD = [
    len(ATOMS) + 1,
    6,
    5,
    5,
    2,
    2,
    len(HYB) + 1,
]  # atom, degree, total H, charge + 2, aromatic, ring, hybridization
LAMS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, float("inf")]


# ---------------------------------------------------------------- graphs (CPU)
def graph_of(smiles):
    """-> (x int8 [n, 7], e int16 [m, 2] both directions); an unreadable SMILES gives one blank atom"""
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None or m.GetNumAtoms() == 0:
        return np.zeros((1, 7), np.int8), np.zeros((0, 2), np.int16)
    x = np.zeros((m.GetNumAtoms(), 7), np.int8)
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        h = str(a.GetHybridization())
        x[a.GetIdx()] = (
            ATOMS.index(z) + 1 if z in ATOMS else 0,
            min(a.GetDegree(), 5),
            min(a.GetTotalNumHs(), 4),
            min(max(a.GetFormalCharge(), -2), 2) + 2,
            int(a.GetIsAromatic()),
            int(a.IsInRing()),
            HYB.index(h) + 1 if h in HYB else 0,
        )
    e = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    e = np.array(e + [(j, i) for i, j in e], np.int16).reshape(-1, 2)
    return x, e


def coords_of(smiles, max_heavy=120, seed=0xF00D):
    """11-24 H-PC3D: heavy-atom 3D coordinates in graph_of's atom order (ETKDGv3 with hydrogens, then only the heavy atoms), centred.
    -> (xyz float16 [n, 3], True if 3D); 2D coordinates when the embedding fails or n > max_heavy; one zero point for an unreadable SMILES"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None or m.GetNumAtoms() == 0:
        return np.zeros((1, 3), np.float16), False
    n = m.GetNumAtoms()
    xyz = None
    if n <= max_heavy:
        try:
            mh = Chem.AddHs(m)
            p = AllChem.ETKDGv3()
            p.randomSeed = seed
            p.timeout = 10
            if AllChem.EmbedMolecule(mh, p) == 0:
                xyz = np.asarray(mh.GetConformer().GetPositions())[:n]
        except Exception:
            xyz = None
    ok = xyz is not None
    if not ok:
        AllChem.Compute2DCoords(m)
        xyz = np.asarray(m.GetConformer().GetPositions())
    xyz = xyz - xyz.mean(0)
    return xyz.astype(np.float16), ok


def mol3d_of(smiles):
    """11-24 H-PC3D: (x, e, xyz): graph_of's atoms and bonds + coords_of's coordinates"""
    x, e = graph_of(smiles)
    xyz, _ = coords_of(smiles)
    if len(xyz) != len(x):
        xyz = np.zeros((len(x), 3), np.float16)
    return x, e, xyz


def pack(graphs):
    """graphs: (x, e) or (x, e, xyz) per molecule (11-24 H-PC3D: xyz is packed too)"""
    na = np.array([len(g[0]) for g in graphs], np.int64)
    ne = np.array([len(g[1]) for g in graphs], np.int64)
    out = dict(
        ptr=np.concatenate([[0], np.cumsum(na)]),
        x=np.concatenate([g[0] for g in graphs]),
        eptr=np.concatenate([[0], np.cumsum(ne)]),
        e=np.concatenate([g[1] for g in graphs])
        if ne.sum()
        else np.zeros((0, 2), np.int16),
    )
    if graphs and len(graphs[0]) == 3:
        out["xyz"] = np.concatenate([g[2] for g in graphs]).astype(np.float16)
    return out


def _coord_row(args):
    s, n = args
    xyz, ok = coords_of(s)
    return (
        (xyz, ok) if len(xyz) == n else (np.zeros((n, 3), np.float16), False)
    )


def build_coords(a):
    """11-24 H-PC3D: coordinates for every row of graphs.npz -> $CASMI_WORK/coords.npz (key, ptr, xyz, ok), aligned with graphs.npz"""
    gz = np.load(f"{D}/graphs.npz", allow_pickle=False)
    keys = gz["key"].astype(str)
    na = np.diff(gz["ptr"])
    smi = _smiles_map(a)
    from multiprocessing import Pool

    with Pool(a.nproc) as p:
        r = p.map(
            _coord_row,
            [(smi.get(k), int(n)) for k, n in zip(keys, na)],
            chunksize=500,
        )
    xyz = np.concatenate([v for v, _ in r]).astype(np.float16)
    ok = np.array([o for _, o in r], bool)
    np.savez(f"{D}/coords.npz", key=gz["key"], ptr=gz["ptr"], xyz=xyz, ok=ok)
    print(
        f"coords: {len(keys)} molecules, {len(xyz)} atoms, 3D {ok.mean():.4f}",
        flush=True,
    )


def load_graphs(pc):
    """graphs.npz as a dict; with pc (H-PC3D) the coordinates of coords.npz are added (aligned row by row)"""
    g = dict(np.load(f"{D}/graphs.npz", allow_pickle=False))
    if pc:
        c = np.load(f"{D}/coords.npz", allow_pickle=False)
        assert (c["ptr"] == g["ptr"]).all(), (
            "coords.npz does not follow graphs.npz (run: flare.py coords)"
        )
        g["xyz"] = c["xyz"]
    return g


def _smiles_map(a):
    smi = {}
    for p in a.smiles or [
        f"{D}/pool/db_v2_structs.parquet",
        f"{D}/structs.parquet",
        f"{D}/cv/structs_C.parquet",
    ]:
        if not os.path.exists(p):
            continue
        t = pd.read_parquet(p)
        kc = "key" if "key" in t.columns else "ik14c"
        smi.update(
            {k: s for k, s in zip(t[kc].astype(str), t.smiles) if k not in smi}
        )
    return smi


def build_graphs(a):
    db = V.load_db(D, with_c=os.path.exists(f"{D}/cv/structs_C.parquet"))
    keys = db["key"].astype(str)
    smi = _smiles_map(a)
    miss = [k for k in keys if k not in smi]
    print(
        f"{len(keys)} DB rows, {len(miss)} without SMILES (blank graphs)",
        flush=True,
    )
    from multiprocessing import Pool

    with Pool(a.nproc) as p:
        g = p.map(graph_of, [smi.get(k) for k in keys], chunksize=2000)
    out = pack(g)
    np.savez(f"{D}/graphs.npz", key=keys, **out)
    print(
        f"graphs: {len(keys)} molecules, {len(out['x'])} atoms, {len(out['e'])} directed bonds, max atoms {int(np.diff(out['ptr']).max())}",
        flush=True,
    )


# ---------------------------------------------------------------- model
class GpuGraphs:
    def __init__(s, z, dev):
        import torch

        T = lambda v: torch.as_tensor(
            np.asarray(v).astype(np.int64), device=dev
        )
        s.ptr, s.x, s.eptr, s.e = (
            T(z["ptr"]),
            T(z["x"]),
            T(z["eptr"]),
            T(z["e"]),
        )
        s.dev = dev
        s.xyz = (
            torch.as_tensor(
                np.asarray(z["xyz"]).astype(np.float32), device=dev
            )
            if "xyz" in (z.files if hasattr(z, "files") else z)
            else None
        )

    def batch(s, ids):
        """ids LongTensor [M] -> (x [N, 7], edges [E, 2] batch node indices, node_mol [N], node_pos [N], natoms [M][, xyz [N, 3] when packed])"""
        import torch

        a0 = s.ptr[ids]
        na = s.ptr[ids + 1] - a0
        e0 = s.eptr[ids]
        ne = s.eptr[ids + 1] - e0
        M = len(ids)
        ar = torch.arange(M, device=s.dev)
        off = torch.cumsum(na, 0) - na
        node_mol = torch.repeat_interleave(ar, na)
        pos = torch.arange(int(na.sum()), device=s.dev) - off[node_mol]
        eoff = torch.cumsum(ne, 0) - ne
        edge_mol = torch.repeat_interleave(ar, ne)
        el = torch.arange(int(ne.sum()), device=s.dev) - eoff[edge_mol]
        E = s.e[e0[edge_mol] + el] + off[edge_mol][:, None]
        if s.xyz is not None:
            return (
                s.x[a0[node_mol] + pos],
                E,
                node_mol,
                pos,
                na,
                s.xyz[a0[node_mol] + pos],
            )
        return s.x[a0[node_mol] + pos], E, node_mol, pos, na


def fourier(v, n=16, lo=0.01, hi=1000.0):
    import torch

    per = torch.logspace(math.log10(lo), math.log10(hi), n, device=v.device)
    w = 2 * math.pi / per
    a = v.unsqueeze(-1) * w
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


def make_model(
    d=256,
    slayers=4,
    mlayers=4,
    heads=8,
    mol="graph",
    pc_elem=False,
    pc_max_atoms=128,
    drop3d=0.0,
    xyz_noise=0.0,
    knn=12,
):
    import torch, torch.nn as nn

    class Spec(nn.Module):
        def __init__(s):
            super().__init__()
            s.peak = nn.Sequential(
                nn.Linear(4 * 16 + 1, d), nn.GELU(), nn.Linear(d, d)
            )
            s.prec = nn.Linear(2 * 16 + 1, d)
            s.ad = nn.Embedding(len(F.ADDUCT_LIST) + 1, d)
            s.md = nn.Embedding(3, d)
            s.ins = nn.Embedding(3, d)
            s.enc = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d, heads, 4 * d, 0.1, batch_first=True, norm_first=True
                ),
                slayers,
            )
            s.out = nn.Linear(d, d)

        def forward(s, mz, it, M, adduct, mode, instr, ce):
            real = it > 0
            f = torch.cat(
                [
                    fourier(mz),
                    fourier((M.unsqueeze(1) - mz).clamp(min=0)),
                    it.unsqueeze(-1),
                ],
                -1,
            )
            p = s.peak(f) * real.unsqueeze(-1)
            cen = torch.nan_to_num(ce, nan=0.0).unsqueeze(-1) / 100.0
            t = (
                s.prec(torch.cat([fourier(M), cen], -1))
                + s.ad(adduct.clamp(0, len(F.ADDUCT_LIST)))
                + s.md(mode.clamp(0, 2))
                + s.ins(instr.clamp(0, 2))
            )
            h = s.enc(
                torch.cat([t.unsqueeze(1), p], 1),
                src_key_padding_mask=torch.cat(
                    [torch.zeros_like(real[:, :1]), ~real], 1
                ),
            )
            return nn.functional.normalize(s.out(h), dim=-1), torch.cat(
                [torch.ones_like(real[:, :1]), real], 1
            )

    class Mol(nn.Module):
        def __init__(s):
            super().__init__()
            s.emb = nn.ModuleList([nn.Embedding(c, d) for c in CARD])
            s.mlp = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d),
                        nn.Linear(d, 2 * d),
                        nn.GELU(),
                        nn.Linear(2 * d, d),
                    )
                    for _ in range(mlayers)
                ]
            )
            s.out = nn.Linear(d, d)

        def forward(s, x, E, node_mol, pos, na, xyz=None):
            h = sum(e(x[:, i]) for i, e in enumerate(s.emb))
            deg = (
                torch.zeros(len(h), device=h.device)
                .index_add_(0, E[:, 1], torch.ones(len(E), device=h.device))
                .clamp(min=1)
                .unsqueeze(-1)
            )
            for m in s.mlp:  # GIN-like: own state + mean of the neighbours
                agg = (
                    torch.zeros_like(h).index_add_(0, E[:, 1], h[E[:, 0]])
                    / deg
                )
                h = h + m(h + agg)
            h = nn.functional.normalize(s.out(h), dim=-1)
            A = int(na.max())
            out = h.new_zeros(len(na), A, h.shape[1])
            mask = torch.zeros(len(na), A, dtype=torch.bool, device=h.device)
            out[node_mol, pos] = h
            mask[node_mol, pos] = True
            return out, mask

    class Mol3D(nn.Module):
        """11-24 H-PC3D: the molecule as a point cloud of its heavy atoms: a Transformer over all atoms of a molecule whose attention gets a
        per-head bias from Gaussian RBFs of the interatomic distances (Uni-Mol type). Bonds are not used; invariant to rotation and translation."""

        def __init__(s, nrbf=16, rmax=12.0):
            super().__init__()
            s.emb = nn.ModuleList([nn.Embedding(c, d) for c in CARD])
            s.register_buffer(
                "mu", torch.linspace(0.0, rmax, nrbf), persistent=False
            )
            s.gamma = 1.0 / (rmax / (nrbf - 1)) ** 2
            s.h = heads
            s.bias = nn.ModuleList(
                [nn.Linear(nrbf, heads) for _ in range(mlayers)]
            )
            s.ln1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(mlayers)])
            s.qkv = nn.ModuleList(
                [nn.Linear(d, 3 * d) for _ in range(mlayers)]
            )
            s.o = nn.ModuleList([nn.Linear(d, d) for _ in range(mlayers)])
            s.ff = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d),
                        nn.Linear(d, 2 * d),
                        nn.GELU(),
                        nn.Linear(2 * d, d),
                    )
                    for _ in range(mlayers)
                ]
            )
            s.out = nn.Linear(d, d)

        def forward(s, x, E, node_mol, pos, na, xyz=None):
            keep = (
                pos < pc_max_atoms
            )  # 11-25: O(A^2) attention ran out of 47 GB
            x, node_mol, pos, xyz = (
                x[keep],
                node_mol[keep],
                pos[keep],
                xyz[keep],
            )
            h0 = (
                s.emb[0](x[:, 0])
                if pc_elem
                else sum(e(x[:, i]) for i, e in enumerate(s.emb))
            )  # pc_elem: the element only (H-PC3D-E)
            M = len(na)
            A = int(min(int(na.max()), pc_max_atoms))
            H = h0.new_zeros(M, A, h0.shape[1])
            H[node_mol, pos] = h0
            P = xyz.new_zeros(M, A, 3)
            P[node_mol, pos] = xyz.float()
            mask = torch.zeros(M, A, dtype=torch.bool, device=h0.device)
            mask[node_mol, pos] = True
            dist = torch.cdist(P, P)
            rbf = torch.exp(
                -s.gamma * (dist.unsqueeze(-1) - s.mu) ** 2
            )  # [M, A, A, nrbf]
            if torch.is_autocast_enabled():
                rbf = rbf.to(torch.bfloat16)
            keyneg = (~mask)[:, None, None, :].float() * -1e4
            dh = H.shape[-1] // s.h

            def layer(i, H, rbf):
                q, k, v = (
                    s.qkv[i](s.ln1[i](H))
                    .view(M, A, 3, s.h, dh)
                    .permute(2, 0, 3, 1, 4)
                )
                b = (s.bias[i](rbf).permute(0, 3, 1, 2) + keyneg).to(q.dtype)
                y = (
                    nn.functional.scaled_dot_product_attention(
                        q, k, v, attn_mask=b
                    )
                    .transpose(1, 2)
                    .reshape(M, A, -1)
                )
                H = H + s.o[i](y)
                return H + s.ff[i](H)

            from torch.utils.checkpoint import checkpoint

            for i in range(
                len(s.qkv)
            ):  # 11-25: recompute each layer in the backward pass
                H = (
                    checkpoint(layer, i, H, rbf, use_reentrant=False)
                    if torch.is_grad_enabled()
                    else layer(i, H, rbf)
                )
            return nn.functional.normalize(s.out(H), dim=-1), mask

    class MolHyb(nn.Module):
        """11-25 H-PC3D-2: the graph model (same module names: a graph checkpoint loads into it) + after each GIN step a gated 3D residual,
        a SchNet-type continuous-filter message from the knn nearest atoms (RBFs of the distance, cosine cutoff at rmax). The gates start
        at 0 (ReZero), so at init it is exactly the graph model; in training the 3D branch is dropped per molecule with p = drop3d
        (Transformer-M's channel switching) and the coordinates get Gaussian noise xyz_noise (coordinate-denoising papers), so the model
        cannot lean on one ETKDG conformer. Invariant to rotation and translation; cost ~ the graph model (knn, not all pairs)."""

        def __init__(s, nrbf=16, rmax=6.0):
            super().__init__()
            s.emb = nn.ModuleList([nn.Embedding(c, d) for c in CARD])
            s.mlp = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d),
                        nn.Linear(d, 2 * d),
                        nn.GELU(),
                        nn.Linear(2 * d, d),
                    )
                    for _ in range(mlayers)
                ]
            )
            s.out = nn.Linear(d, d)
            s.register_buffer(
                "mu", torch.linspace(0.0, rmax, nrbf), persistent=False
            )
            s.gamma = 1.0 / (rmax / (nrbf - 1)) ** 2
            s.rmax = rmax
            s.filt = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(nrbf, d), nn.SiLU(), nn.Linear(d, d)
                    )
                    for _ in range(mlayers)
                ]
            )
            s.val = nn.ModuleList(
                [nn.Linear(d, d, bias=False) for _ in range(mlayers)]
            )
            s.ln3 = nn.ModuleList([nn.LayerNorm(d) for _ in range(mlayers)])
            s.gate = nn.ParameterList(
                [nn.Parameter(torch.zeros(1)) for _ in range(mlayers)]
            )

        def forward(s, x, E, node_mol, pos, na, xyz=None):
            h = sum(e(x[:, i]) for i, e in enumerate(s.emb))
            N = len(h)
            deg = (
                torch.zeros(N, device=h.device)
                .index_add_(0, E[:, 1], torch.ones(len(E), device=h.device))
                .clamp(min=1)
                .unsqueeze(-1)
            )
            M = len(na)
            A = int(na.max())
            k = max(1, min(knn, A - 1))
            P = h.new_zeros(M, A, 3, dtype=torch.float32)
            P[node_mol, pos] = xyz.float()
            if s.training and xyz_noise > 0:
                P = P + torch.randn_like(P) * xyz_noise
            idx = torch.full((M, A), -1, dtype=torch.long, device=h.device)
            idx[node_mol, pos] = torch.arange(N, device=h.device)
            D = torch.cdist(P, P)
            bad = (idx < 0)[:, None, :] | torch.eye(
                A, dtype=torch.bool, device=h.device
            )[None]
            dk, jk = D.masked_fill(bad, float("inf")).topk(
                k, dim=-1, largest=False
            )  # [M, A, k]
            nb = torch.gather(idx, 1, jk.reshape(M, -1)).view(M, A, k)[
                node_mol, pos
            ]
            dd = dk[node_mol, pos]  # [N, k]
            ok = (nb >= 0) & (dd < s.rmax)
            dd = torch.where(ok, dd, torch.full_like(dd, s.rmax))
            env = (
                0.5 * (torch.cos(math.pi * dd / s.rmax) + 1.0) * ok
            ).unsqueeze(-1)
            rbf = (
                torch.exp(-s.gamma * (dd.unsqueeze(-1) - s.mu) ** 2) * env
            )  # [N, k, nrbf]
            on = torch.ones(M, device=h.device)
            if s.training and drop3d > 0:
                on = (torch.rand(M, device=h.device) >= drop3d).float()
            on = on[node_mol].unsqueeze(-1)
            nb = nb.clamp(min=0)
            for l, m in enumerate(s.mlp):
                agg = (
                    torch.zeros_like(h).index_add_(0, E[:, 1], h[E[:, 0]])
                    / deg
                )
                h = h + m(h + agg)
                v = s.val[l](s.ln3[l](h))
                w = s.filt[l](rbf.to(v.dtype))
                msg = (w * v[nb]).sum(1) / k
                h = h + s.gate[l].to(h.dtype) * msg * on.to(h.dtype)
            h = nn.functional.normalize(s.out(h), dim=-1)
            out = h.new_zeros(M, A, h.shape[1])
            mask = torch.zeros(M, A, dtype=torch.bool, device=h.device)
            out[node_mol, pos] = h
            mask[node_mol, pos] = True
            return out, mask

    class Flare(nn.Module):
        def __init__(s):
            super().__init__()
            s.spec = Spec()
            s.mol = (
                Mol3D()
                if mol == "pc"
                else (MolHyb() if mol == "hyb" else Mol())
            )

    return Flare()


def fine_score(P, pm, A, am):
    """P [B, p, d] unit peak embeddings, pm [B, p] mask; A [B, C, a, d] unit atom embeddings, am [B, C, a] -> [B, C] (FILIP / FLARE)"""
    import torch

    S = torch.einsum("bpd,bcad->bcpa", P, A)
    s_pa = S.masked_fill(~am[:, :, None, :], -1e4).amax(
        -1
    )  # each peak: its best atom
    s2m = (s_pa * pm[:, None, :]).sum(-1) / pm.sum(-1, keepdim=True).clamp(
        min=1
    )
    s_ap = S.masked_fill(~pm[:, None, :, None], -1e4).amax(
        -2
    )  # each atom: its best peak
    m2s = (s_ap * am).sum(-1) / am.sum(-1).clamp(min=1)
    return (s2m + m2s) / 2


def score_pairs(model, G, x, rows, amp):
    """x: spectrum inputs for B spectra; rows LongTensor [B, C] graph ids -> scores [B, C]"""
    import torch

    with torch.autocast(**amp):
        P, pm = model.spec(*x)
        A, am = model.mol(*G.batch(rows.reshape(-1)))
    B, C = rows.shape
    return fine_score(
        P.float(), pm, A.float().view(B, C, *A.shape[1:]), am.view(B, C, -1)
    )


# ---------------------------------------------------------------- train
def train(a):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    out = f"{D}/fp/{a.tag}"
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(f"{out}/args.json", "w"))
    data = F.Data(limit=a.limit, fp="morgan2", all_structs=a.all)
    db = V.load_db(D)
    gz = load_graphs(a.mol in ("pc", "hyb"))
    assert a.mol not in ("pc", "hyb") or not (a.gen_k or a.pc_k), (
        "H-PC3D: --mol pc/hyb has no coordinates for the generated / PubChem negatives"
    )
    assert (gz["key"][: len(db["key"])] == db["key"]).all(), (
        "graphs.npz does not follow the DB rows (run: flare.py graphs)"
    )
    gen = pcn = None
    gall = dict(gz)
    if (
        a.gen_k
    ):  # 11-18 H-FLARE-GN: generated same-formula edits (tools/gen_negs.py)
        import gen_negs as GN

        gn = np.load(a.gen_file or f"{D}/gen_negs.npz", allow_pickle=False)
        gen = (gn["off"], len(gall["ptr"]) - 1)
        gall = GN.merge_graphs(gall, gn)
    if a.pc_k:  # 11-18 H-FLARE-PC: a PubChem sample (tools/pc_negs.py)
        import gen_negs as GN, pc_negs as PN

        pz = np.load(f"{D}/pc_negs.npz", allow_pickle=False)
        stk = np.load(f"{D}/st_pkey.npy", allow_pickle=False)
        pcn = (pz["mass"], pz["key"], stk, len(gall["ptr"]) - 1)
        gall = GN.merge_graphs(gall, pz)
    G = GpuGraphs(gall, dev)
    k2r = {k: i for i, k in enumerate(db["key"].tolist())}
    st2db = np.array(
        [k2r[str(k).split("#")[0]] for k in data.st.ik14c.values], np.int64
    )
    ok = R.allowed_rows(data, db)
    n_iso = int(round(a.k * a.iso_frac))
    assert a.gen_k + a.pc_k <= a.k - n_iso, (
        "--gen_k / --pc_k take the place of random negatives: gen_k + pc_k <= k - k * iso_frac"
    )
    S = R.NegSampler(db["mass"], ok, a.k - n_iso, seed=a.seed)
    SI = (
        R.NegSampler(db["mass"], ok, n_iso, seed=13 + a.seed, ppm=0.5, small=1)
        if n_iso
        else None
    )
    model = make_model(
        a.d,
        a.slayers,
        a.mlayers,
        a.heads,
        mol=a.mol,
        pc_elem=a.pc_elem,
        drop3d=a.drop3d,
        xyz_noise=a.xyz_noise,
        knn=a.knn,
    ).to(dev)
    if a.init:  # 11-25 H-PC3D-2: warm start from a trained tag (same sizes)
        ci = torch.load(
            f"{D}/fp/{a.init}/model.pt", map_location=dev, weights_only=False
        )
        ai = ci["args"]
        assert all(
            ai[k] == getattr(a, k)
            for k in ("d", "slayers", "mlayers", "heads")
        ), f"--init {a.init}: sizes differ"
        mi = model.load_state_dict(ci["model"], strict=False)
        assert not mi.unexpected_keys, mi.unexpected_keys
        print(
            f"init from {a.init}: new parameters {len(mi.missing_keys)}",
            flush=True,
        )
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    base = data.train_idx
    steps = a.epochs * math.ceil(len(base) / a.bs)
    warm = min(1000, steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda t: (
            min(1, (t + 1) / warm)
            * 0.5
            * (1 + math.cos(math.pi * min(t, steps) / steps))
        ),
    )
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    print(
        f"train {len(base)} spectra, {steps} steps, K {a.k} ({n_iso} isomers), device {dev}, params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M",
        flush=True,
    )

    first = PFP = None
    if (
        a.pc_mine
    ):  # 11-18 H-FLARE-PCM: the first stage picks the hardest PubChem rows
        assert a.pc_k, "--pc_mine needs --pc_k"
        ckf = torch.load(
            f"{D}/fp/{a.pc_mine}/model.pt",
            map_location=dev,
            weights_only=False,
        )
        arf = ckf["args"]
        first = F.build_model(
            arf["d"], arf["layers"], arf["heads"], arf["nbits"]
        ).to(dev)
        first.load_state_dict(ckf["model"])
        first.eval()
        PFP = torch.as_tensor(
            np.load(f"{D}/pc_negs_fp.npy", allow_pickle=False), device=dev
        )
        shb = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)

    def cands(idx, x=None):
        pos = st2db[data.struct[idx]]
        rnd = S.draw(pos)
        if gen is not None:
            rnd[:, rnd.shape[1] - a.gen_k :] = GN.draw(
                data.struct[idx],
                gen[0],
                gen[1],
                a.gen_k,
                rnd[:, rnd.shape[1] - a.gen_k :],
                grng,
            )
        if pcn is not None:  # columns before the generated ones
            pm, pkey, stk, base = pcn
            si = data.struct[idx]
            d = PN.draw_by_mass(
                db["mass"][pos].astype(np.float64),
                pm,
                a.pc_pool if first is not None and x is not None else a.pc_k,
                grng,
            )
            same = pkey[d] == stk[si][:, None]
            d[same] = (d[same] + 1) % len(pm)  # never the positive itself
            if (
                first is not None and x is not None
            ):  # keep the pc_k rows the first stage scores highest
                with torch.no_grad(), torch.autocast(**amp):
                    z = first(*x).float()
                dt = torch.as_tensor(d, device=dev)
                bits = (
                    ((PFP[dt].unsqueeze(-1) >> shb) & 1)
                    .flatten(-2)[..., : z.shape[1]]
                    .float()
                )
                top = (
                    torch.einsum("bkn,bn->bk", bits, z)
                    .topk(a.pc_k, dim=1)
                    .indices.cpu()
                    .numpy()
                )
                d = np.take_along_axis(d, top, 1)
            rnd[
                :, rnd.shape[1] - a.gen_k - a.pc_k : rnd.shape[1] - a.gen_k
            ] = base + d
        parts = (
            [pos[:, None]] + ([SI.draw(pos)] if SI is not None else []) + [rnd]
        )
        return torch.as_tensor(np.concatenate(parts, 1), device=dev)

    grng = np.random.default_rng(1000 + a.seed)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    step = 0
    hist = []
    vidx = data.val_idx[:2000]
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(base)
        tot = 0.0
        acc = 0.0
        for i in range(0, len(perm), a.bs):
            idx = np.sort(perm[i : i + a.bs])
            x = data.batch(idx, dev)[0]
            c = cands(idx, x)
            sc = score_pairs(model, G, x, c, amp) / a.tau
            loss = torch.nn.functional.cross_entropy(
                sc, torch.zeros(len(idx), dtype=torch.long, device=dev)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tot += loss.item() * len(idx)
            acc += float((sc.argmax(1) == 0).float().sum())
            if step % 500 == 0:
                print(
                    f"  step {step}/{steps} loss {loss.item():.4f} acc {acc / min(len(perm), i + len(idx)):.3f} {time.time() - t0:.0f} s",
                    flush=True,
                )
        model.eval()
        va = 0.0
        with torch.no_grad():
            for i in range(0, len(vidx), a.bs):
                idx = vidx[i : i + a.bs]
                xv = data.batch(idx, dev)[0]
                va += float(
                    (
                        score_pairs(model, G, xv, cands(idx, xv), amp).argmax(
                            1
                        )
                        == 0
                    )
                    .float()
                    .sum()
                )
        hist.append(
            dict(
                epoch=ep,
                train=tot / len(perm),
                train_acc=acc / len(perm),
                val_acc=va / max(len(vidx), 1),
                s=time.time() - t0,
            )
        )
        print(
            f"epoch {ep}: loss {tot / len(perm):.4f} acc {acc / len(perm):.3f} val acc {va / max(len(vidx), 1):.3f} {time.time() - t0:.0f} s",
            flush=True,
        )
        torch.save(
            dict(model=model.state_dict(), args=vars(a), hist=hist),
            f"{out}/model.pt.tmp",
        )
        os.replace(f"{out}/model.pt.tmp", f"{out}/model.pt")
    json.dump(
        dict(hist=hist, minutes=(time.time() - t0) / 60, args=vars(a)),
        open(f"{out}/result.json", "w"),
        indent=1,
    )
    print("FLARE_TRAINED", a.tag, flush=True)


# ---------------------------------------------------------------- rerank (CV)
def zs(v):
    v = np.asarray(v, np.float64)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0.0


def combine(s1, s2, inwin, lam):
    """first-stage and second-stage scores of the top candidates -> order (window members first, as tools/cv2.order)"""
    f = zs(s2) if math.isinf(lam) else zs(s1) + lam * zs(s2)
    return np.lexsort((-f, ~inwin))


def first_stage(z, j, db, o, ms, window):
    """tools/cv2.eval_tag's candidates and scores for molecule j -> (rows in window order, scores, in-window flags) or None"""
    M = float(z["mass"][j])
    if not np.isfinite(M):
        return None
    tol = max(M * 1e-5, 0.003)
    lo, hi = np.searchsorted(ms, [M - tol, M + tol])
    c = o[lo:hi]
    if len(c) == 0:
        return None
    bits = np.unpackbits(db["fp"][c], axis=1).astype(np.float32)
    lg = z["logit"] if "logit" in z.files else None
    if lg is not None and lg.ndim == 3:
        s = np.nanmax(bits @ lg[j].astype(np.float32).T, axis=1)
    elif lg is not None:
        s = bits @ lg[j].astype(np.float32)[: bits.shape[1]]
    else:
        s = F.loglik_scores(z["prob"][j], bits)
    ppm = (db["mass"][c] - M) / M * 1e6
    od = V.order(s, ppm, window)
    return c[od], s[od], (np.abs(ppm - window[0]) <= window[1])[od]


def rerank(a):
    import torch, clmodel as C

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    ck = torch.load(
        f"{D}/fp/{a.tag}/model.pt", map_location=dev, weights_only=False
    )
    ar = ck["args"]
    model = make_model(
        ar["d"],
        ar["slayers"],
        ar["mlayers"],
        ar["heads"],
        mol=ar.get("mol", "graph"),
        pc_elem=ar.get("pc_elem", False),
        knn=ar.get("knn", 12),
    ).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    gz = load_graphs(ar.get("mol", "graph") in ("pc", "hyb"))
    G = GpuGraphs(gz, dev)
    data = F.Data(fp="morgan2")
    win = json.load(open("oof/tims_window.json"))
    window = (win["b"], win["W"])
    fw = a.first_work or D
    res = {}
    for name in ("A", "B", "C"):
        if name == "C" and not os.path.exists(f"{D}/cv/queries_C.npz"):
            continue
        db = V.load_db(D, with_c=(name == "C"))
        assert (gz["key"][: len(db["key"])] == db["key"]).all()
        o = np.argsort(db["mass"], kind="stable")
        ms = db["mass"][o]
        z = np.load(f"{fw}/fp/{a.first}/pred_{name}.npz", allow_pickle=False)
        x, qmol, qkey, _, okq = C.query_arrays(data, name, D)
        by = (
            pd.Series(np.arange(len(qmol)))
            .groupby(np.asarray(qmol))
            .apply(list)
            .to_dict()
        )
        rows = []
        for j, (m, k) in enumerate(zip(z["mol"], z["key"])):
            fs = first_stage(z, j, db, o, ms, window)
            sp = [i for i in by.get(str(m), []) if okq[i]]
            if fs is None or not sp:
                rows.append([m] + [0.0] * len(LAMS))
                continue
            c, s1, inw = (v[: a.top] for v in fs)
            with torch.no_grad():
                xb = tuple(
                    torch.as_tensor(v[sp], device=dev)
                    if v.dtype.kind == "f"
                    else torch.as_tensor(v[sp].astype(np.int64), device=dev)
                    for v in x
                )
                xb = (
                    xb[0].float(),
                    xb[1].float(),
                    xb[2].float(),
                    xb[3],
                    xb[4],
                    xb[5],
                    xb[6].float(),
                )
                cc = torch.as_tensor(
                    np.tile(c[None, :], (len(sp), 1)), device=dev
                )
                s2 = score_pairs(model, G, xb, cc, amp).mean(0).cpu().numpy()
            rr = []
            for lam in LAMS:
                h = np.where(
                    db["key"][c[combine(s1, s2, inw, lam)]][:25] == k
                )[0]
                rr.append(1.0 / (h[0] + 1) if len(h) else 0.0)
            rows.append([m] + rr)
        df = pd.DataFrame(rows, columns=["mol"] + [f"rr_{l}" for l in LAMS])
        df.to_parquet(
            f"oof/flare_{a.tag}__{a.first}_{name}.parquet", index=False
        )
        res[name] = df
        print(
            name,
            len(df),
            " ".join(f"lam {l}: {df[f'rr_{l}'].mean():.4f}" for l in LAMS),
            flush=True,
        )
    if "B" in res:
        best = max(LAMS, key=lambda l: res["B"][f"rr_{l}"].mean())
        AC = pd.concat([res[n] for n in ("A", "C") if n in res]).set_index(
            "mol"
        )
        p = V.paired(AC[f"rr_{best}"], AC["rr_0.0"], tau=0.005)
        print(
            f"H-FLARE: lam chosen on B = {best}; A u C {AC[f'rr_{best}'].mean():.4f} vs first stage {AC['rr_0.0'].mean():.4f}: d {p['d']:+.4f} se {p['se']:.4f} mu {p['mu']:+.4f}"
            + "".join(
                f" | {n} {res[n][f'rr_{best}'].mean():.4f} (first {res[n]['rr_0.0'].mean():.4f})"
                for n in res
            )
        )


def product_rr(s1, s2, ppm, isans, window, lams):
    """11-18 H-GEN3b: one molecule's derivatives (fingerprint LL s1, FLARE s2) -> rr@25 for each lambda (window members first)"""
    if not len(s1):
        return [0.0] * len(lams)
    inw = np.abs(np.asarray(ppm) - window[0]) <= window[1]
    out = []
    for lam in lams:
        h = np.where(np.asarray(isans)[combine(s1, s2, inw, lam)][:25])[0]
        out.append(1.0 / (h[0] + 1) if len(h) else 0.0)
    return out


def genrank(a):
    """11-18 H-GEN3b (PLAN.md): re-order the derivatives of exp/2026-11-16/gen1.py (fp/<first>/gen1_<set>_<mode>.npz, the best 60 per molecule by
    the fingerprint LL) by z(LL) + lambda z(FLARE). lambda is chosen on B; judged on A (S3 = class 3: the answer is not in the DB)."""
    import torch, clmodel as C

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    ck = torch.load(
        f"{D}/fp/{a.tag}/model.pt", map_location=dev, weights_only=False
    )
    ar = ck["args"]
    model = make_model(
        ar["d"],
        ar["slayers"],
        ar["mlayers"],
        ar["heads"],
        mol=ar.get("mol", "graph"),
        pc_elem=ar.get("pc_elem", False),
        knn=ar.get("knn", 12),
    ).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    data = F.Data(fp="morgan2")
    win = json.load(open("oof/tims_window.json"))
    window = (win["b"], win["W"])
    fw = a.first_work or D
    res = {}
    trng = np.random.default_rng(7)
    otag = a.tag + (f"_tta{a.tta}" if a.tta else "")
    for name in ("A", "B", "C"):
        gp = f"{fw}/fp/{a.first}/gen1_{name}_{a.mode}.npz"
        if not os.path.exists(gp):
            continue
        g = np.load(gp, allow_pickle=False)
        gi = {str(m): i for i, m in enumerate(g["mol"])}
        x, qmol, qkey, _, okq = C.query_arrays(data, name, D)
        by = (
            pd.Series(np.arange(len(qmol)))
            .groupby(np.asarray(qmol))
            .apply(list)
            .to_dict()
        )
        rows = []
        S2 = np.zeros(
            len(g["score"]), np.float32
        )  # 11-18 H-C2MIX: FLARE's score of every row of the npz
        for m, i in gi.items():
            sl = slice(int(g["off"][i]), int(g["off"][i + 1]))
            sp = [j for j in by.get(m, []) if okq[j]]
            n = sl.stop - sl.start
            s1 = g["score"][sl].astype(np.float64)
            s2 = np.zeros(n)
            if n and sp:
                G = GpuGraphs(
                    pack(
                        [
                            (
                                mol3d_of
                                if ar.get("mol") in ("pc", "hyb")
                                else graph_of
                            )(str(t))
                            for t in g["smiles"][sl]
                        ]
                    ),
                    dev,
                )
                with torch.no_grad():
                    xb = tuple(
                        torch.as_tensor(v[sp], device=dev)
                        if v.dtype.kind == "f"
                        else torch.as_tensor(
                            v[sp].astype(np.int64), device=dev
                        )
                        for v in x
                    )
                    xb = (
                        xb[0].float(),
                        xb[1].float(),
                        xb[2].float(),
                        xb[3],
                        xb[4],
                        xb[5],
                        xb[6].float(),
                    )
                    cc = torch.as_tensor(
                        np.tile(np.arange(n)[None, :], (len(sp), 1)),
                        device=dev,
                    )
                    s2 = score_pairs(model, G, xb, cc, amp).mean(0).float()
                    for _ in range(
                        a.tta
                    ):  # 11-19 H-TTA (past_comp E-12): mean over augmented copies
                        xa = R.augment(
                            xb, trng, a.tta_drop, a.tta_it, a.tta_ppm
                        )
                        s2 = (
                            s2
                            + score_pairs(model, G, xa, cc, amp)
                            .mean(0)
                            .float()
                        )
                    s2 = (s2 / (1 + a.tta)).cpu().numpy().astype(np.float64)
            S2[sl] = s2
            rows.append(
                [m]
                + product_rr(
                    s1, s2, g["ppm"][sl], g["isans"][sl], window, LAMS
                )
            )
        df = pd.DataFrame(rows, columns=["mol"] + [f"rr_{l}" for l in LAMS])
        df.to_parquet(
            f"oof/flaregen_{otag}__{a.first}_{name}_{a.mode}.parquet",
            index=False,
        )
        res[name] = df
        np.save(
            f"{fw}/fp/{a.first}/flare_{otag}_{name}_{a.mode}.npy", S2
        )  # aligned with the rows of gp
        print(
            name,
            a.mode,
            len(df),
            " ".join(f"lam {l}: {df[f'rr_{l}'].mean():.4f}" for l in LAMS),
            flush=True,
        )
    if "B" in res and "A" in res:
        best = max(LAMS, key=lambda l: res["B"][f"rr_{l}"].mean())
        A_ = res["A"].set_index("mol")
        p = V.paired(A_[f"rr_{best}"], A_["rr_0.0"], tau=0.005)
        print(
            f"H-GEN3b: lam chosen on B = {best}; A {a.mode} {A_[f'rr_{best}'].mean():.4f} vs LL only {A_['rr_0.0'].mean():.4f}: d {p['d']:+.4f} se {p['se']:.4f} mu {p['mu']:+.4f}"
            + "".join(
                f" | {n} {res[n][f'rr_{best}'].mean():.4f} (LL {res[n]['rr_0.0'].mean():.4f})"
                for n in res
            ),
            flush=True,
        )


def chainrank(a):
    """11-18 H-CHAIN-FLARE (PLAN.md): re-order a whole pipeline's guesses (a submission.csv of the chain CV, tools/cvtest.py) by
    z(-rank) + lambda z(FLARE). The molecule's spectra are the query sets' own (A for A1/A2, C for C3; matched by ik14c).
    -> oof/flarechain_<tag>_<out>.parquet (molecule_id, set, rr_<lambda>); lambda is cross-fitted between cv2a and cv2b (chainjudge)."""
    import torch, clmodel as C, cvtest as T, metric as M

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    ck = torch.load(
        f"{D}/fp/{a.tag}/model.pt", map_location=dev, weights_only=False
    )
    ar = ck["args"]
    model = make_model(
        ar["d"],
        ar["slayers"],
        ar["mlayers"],
        ar["heads"],
        mol=ar.get("mol", "graph"),
        pc_elem=ar.get("pc_elem", False),
        knn=ar.get("knn", 12),
    ).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    ans = pd.read_parquet(a.answers)
    data = F.Data(fp="morgan2")
    Q = {}
    for name in ("A", "C"):
        if not ans.set.astype(str).str.startswith(name).any() and not (
            name == "C" and ans.set.astype(str).str.startswith("N").any()
        ):
            continue
        if name == "C" and not os.path.exists(f"{D}/cv/queries_C.npz"):
            print(
                "no queries_C.npz: C molecules keep the chain's order",
                flush=True,
            )
            continue
        x, qmol, qkey, _, okq = C.query_arrays(data, name, D)
        Q[name] = (
            x,
            pd.Series(np.arange(len(qkey)))
            .groupby(np.asarray(qkey).astype(str))
            .apply(list)
            .to_dict(),
            okq,
        )
    guess = {}
    sc = T.score(
        a.sub, ans.assign(smiles=ans.smiles)
    )  # the same reader as the chain CV's score (counts guesses)
    import csv

    csv.field_size_limit(50 << 20)
    with open(a.sub, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            m = row.get("molecule_id")
            g = row.get("smiles")
            if m not in guess and isinstance(g, str):
                guess[m] = [
                    t.strip()
                    for t in g.split(";")[:25]
                    if t.strip() and len(t.strip()) < 2000
                ]
    rows = []
    cand = []
    for m, st, key, smi in zip(
        ans.molecule_id, ans.set.astype(str), ans.ik14c.astype(str), ans.smiles
    ):
        g = guess.get(m, [])
        n = len(g)
        k = M.ik14(smi)
        isans = np.array([M.ik14(t) == k for t in g], bool)
        s1 = -np.arange(n, dtype=np.float64)
        s2 = np.zeros(n)
        q = Q.get("C" if st[0] == "N" else st[0])
        sp = [j for j in (q[1].get(key, []) if q else []) if q[2][j]][:8]
        if n and sp:
            G = GpuGraphs(
                pack(
                    [
                        (
                            mol3d_of
                            if ar.get("mol") in ("pc", "hyb")
                            else graph_of
                        )(t)
                        for t in g
                    ]
                ),
                dev,
            )
            x = q[0]
            with torch.no_grad():
                xb = tuple(
                    torch.as_tensor(v[sp], device=dev)
                    if v.dtype.kind == "f"
                    else torch.as_tensor(v[sp].astype(np.int64), device=dev)
                    for v in x
                )
                xb = (
                    xb[0].float(),
                    xb[1].float(),
                    xb[2].float(),
                    xb[3],
                    xb[4],
                    xb[5],
                    xb[6].float(),
                )
                cc = torch.as_tensor(
                    np.tile(np.arange(n)[None, :], (len(sp), 1)), device=dev
                )
                s2 = (
                    score_pairs(model, G, xb, cc, amp)
                    .mean(0)
                    .float()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
        rr = []
        for lam in LAMS:
            if not isans.any() or not sp:
                rr.append(
                    float(1.0 / (np.argmax(isans) + 1)) if isans.any() else 0.0
                )
                continue
            o = combine(s1, s2, np.ones(n, bool), lam)
            pos = int(np.where(isans[o])[0][0]) + 1
            rr.append(1.0 / pos if pos <= 25 else 0.0)
        rows.append([m, st, len(sp)] + rr)
        for pos_, (t_, v_) in enumerate(zip(g, s2)):
            cand.append(
                (m, st, pos_, t_, float(v_), bool(isans[pos_]), len(sp))
            )  # 11-20 H-TOP2
    pd.DataFrame(
        cand,
        columns=[
            "molecule_id",
            "set",
            "pos",
            "smiles",
            "s2",
            "isans",
            "n_spec",
        ],
    ).to_parquet(f"oof/flarechain_cand_{a.tag}_{a.out}.parquet", index=False)
    df = pd.DataFrame(
        rows,
        columns=["molecule_id", "set", "n_spec"] + [f"rr_{l}" for l in LAMS],
    )
    assert np.allclose(
        df["rr_0.0"].values,
        sc.set_index("molecule_id").rr.reindex(df.molecule_id).values,
    ), "lambda 0 must equal the chain's own score"
    os.makedirs("oof", exist_ok=True)
    df.to_parquet(f"oof/flarechain_{a.tag}_{a.out}.parquet", index=False)
    for grp in sorted(df.set.unique()) + ["all"]:
        d = df if grp == "all" else df[df.set == grp]
        print(
            a.out,
            grp,
            len(d),
            " ".join(f"lam {l}: {d[f'rr_{l}'].mean():.4f}" for l in LAMS),
            flush=True,
        )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=(
            "graphs",
            "coords",
            "train",
            "rerank",
            "genrank",
            "chainrank",
        ),
    )
    ap.add_argument("--tag")
    ap.add_argument("--smiles", nargs="*")
    ap.add_argument("--nproc", type=int, default=14)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--slayers", type=int, default=4)
    ap.add_argument("--mlayers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--iso_frac", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--first")
    ap.add_argument("--first_work")
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--mode", default="S3")
    ap.add_argument(
        "--gen_k",
        type=int,
        default=0,
        help="11-18 H-FLARE-GN: negatives from tools/gen_negs.py per spectrum",
    )
    ap.add_argument("--gen_file")
    ap.add_argument(
        "--pc_k",
        type=int,
        default=0,
        help="11-18 H-FLARE-PC: negatives from tools/pc_negs.py per spectrum",
    )
    ap.add_argument(
        "--pc_mine",
        help="11-18 H-FLARE-PCM: a first-stage tag (fprank) that picks the pc_k hardest of --pc_pool window rows",
    )
    ap.add_argument("--pc_pool", type=int, default=64)
    ap.add_argument(
        "--mol",
        choices=("graph", "pc", "hyb"),
        default="graph",
        help="11-24 H-PC3D: the molecule side, the bond graph or the atoms' 3D point cloud",
    )
    ap.add_argument(
        "--pc_elem",
        action="store_true",
        help="11-24 H-PC3D-E: point features = the element only",
    )
    ap.add_argument(
        "--init",
        help="11-25 H-PC3D-2: warm-start from this tag's model.pt (same d/layers/heads; new modules start fresh)",
    )
    ap.add_argument("--drop3d", type=float, default=0.3)
    ap.add_argument("--xyz_noise", type=float, default=0.1)
    ap.add_argument("--knn", type=int, default=12)
    ap.add_argument(
        "--tta",
        type=int,
        default=0,
        help="11-19 H-TTA: genrank averages FLARE over this many augmented copies of each spectrum",
    )
    ap.add_argument("--tta_drop", type=float, default=0.1)
    ap.add_argument("--tta_it", type=float, default=0.2)
    ap.add_argument("--tta_ppm", type=float, default=0.0)
    ap.add_argument(
        "--all",
        action="store_true",
        help="train: also the A/B structures (H-DEPLOY-FLARE; CV numbers leaky)",
    )
    ap.add_argument("--sub")
    ap.add_argument("--answers")
    ap.add_argument(
        "--out", help="chainrank: name of the output (e.g. base_cv2a_final)"
    )
    a = ap.parse_args(argv)
    {
        "graphs": build_graphs,
        "coords": build_coords,
        "train": train,
        "rerank": rerank,
        "genrank": genrank,
        "chainrank": chainrank,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
