#!/usr/bin/env python3
"""12-12 H-OWN3 (PLAN.md): our own scorers re-order ranks 2-25 of a finished submission list; rank 1 never moves.

Scorers (each one a directory with model.pt, as tools/fprank.py or tools/flare.py writes it):
  fp  spectrum -> logits z of the public 10,226-bit fingerprint; a candidate with bits f scores f.z, averaged over the molecule's spectra
  fl  FLARE: peaks x atoms (graph or 3D), score_pairs averaged over the molecule's spectra
Spectra are prepared as in training (tools/specs.top_peaks) with the host's positive-mode shift of -0.000548 Da on the precursor and the peaks
(tools/clmodel.query_arrays). A candidate whose SMILES does not parse, or a molecule without a usable spectrum, has no score.
Order: z = each scorer standardised over the valid candidates, averaged with equal weights, standardised again;
sc = -log(1 + i) + w z for the list position i = 1.. (neon17's form); position 0 stays. Same candidates, same length, always.
The same functions run in the boxes (exp/2026-12-12/own3_box.py) and in the Kaggle cell. Tests: tests/test_own3.py."""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MCORR = 0.000548
MAX_SPEC = 16


def zscore(v, valid=None):
    """z over the finite valid entries, zeros elsewhere (neon17's _zscore)"""
    v = np.asarray(v, np.float64)
    ok = np.isfinite(v) if valid is None else np.isfinite(v) & np.asarray(valid, bool)
    out = np.zeros(len(v))
    if ok.sum() < 2:
        return out
    sd = float(v[ok].std())
    if sd < 1e-8:
        return out
    out[ok] = (v[ok] - float(v[ok].mean())) / sd
    return out


def signal(cols):
    """cols: one score vector per scorer (nan = no score) -> the standardised equal-weight mean of their z"""
    cols = [np.asarray(c, np.float64) for c in cols]
    valid = np.any([np.isfinite(c) for c in cols], axis=0)
    return zscore(np.mean([zscore(c) for c in cols], axis=0), valid)


def order(sig, w):
    """-> the new order of the list positions; position 0 stays first"""
    n = len(sig)
    if n == 0:
        return np.zeros(0, int)
    sc = -np.log1p(np.arange(n, dtype=np.float64)) + w * np.asarray(sig, np.float64)
    return np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")]).astype(int)


def prepare(test):
    """test: the competition's test table -> (inputs dict of arrays in the models' order, mol [n] str, ok [n] bool)"""
    import fpmodel as F
    from specs import top_peaks

    n = len(test)
    mz, it = np.zeros((n, 64), np.float32), np.zeros((n, 64), np.float32)
    prec = test.precursor_mz.to_numpy(np.float64)
    for i, (a, b, p) in enumerate(zip(test.ms2_mzs, test.ms2_normalized_intensities, prec, strict=True)):
        x, y = top_peaks(a, b, p, 64)
        mz[i, : len(x)], it[i, : len(y)] = x, y
    ad = F.adduct_ids(test.adduct.astype(str))
    mode = (test.ionization_mode.astype(str).str.lower() == "negative").to_numpy().astype(np.int8)
    M = F.neutral_masses(prec, ad).astype(np.float32)
    ce = np.array([np.mean(c) if c is not None and len(c) else np.nan for c in test.collision_energy_ev], np.float32)
    pos = mode == 0
    M[pos] -= MCORR
    mz[pos] = np.where(mz[pos] > 0, mz[pos] - MCORR, 0)
    x = dict(mz=mz, it=it, M=M, adduct=ad, mode=mode, inst=F.instr_family(test.instrument_type), ce=ce)
    return x, test.molecule_id.astype(str).to_numpy(), np.isfinite(M) & ((it > 0).sum(1) > 0)


def tensors(x, rows, dev):
    import torch

    f = lambda k: torch.as_tensor(x[k][rows], dtype=torch.float32, device=dev)
    g = lambda k: torch.as_tensor(x[k][rows].astype(np.int64), device=dev)
    return f("mz"), f("it"), f("M"), g("adduct"), g("mode"), g("inst"), f("ce")


def amp_of(dev):
    import torch

    return dict(device_type="cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev == "cuda" \
        else dict(device_type="cpu", enabled=False)


def rows_by_mol(mol, ok):
    out = {}
    for i in np.where(ok)[0]:
        out.setdefault(mol[i], []).append(int(i))
    return {m: r[:MAX_SPEC] for m, r in out.items()}


def score_fp(ckpt, lists, x, by, bits_of, dev):
    """lists: {mol: [smiles]}; bits_of(smiles) -> uint8 [nbits] or None -> {mol: scores [n]}"""
    import fpmodel as F
    import torch

    a = ckpt["args"]
    net = F.build_model(a["d"], a["layers"], a["heads"], a["nbits"]).to(dev).eval()
    net.load_state_dict(ckpt["model"])
    need = [m for m in lists if m in by]
    flat = np.array([r for m in need for r in by[m]], int)
    Z = []
    with torch.no_grad():
        for i in range(0, len(flat), 256):
            with torch.autocast(**amp_of(dev)):
                Z.append(net(*tensors(x, flat[i : i + 256], dev)).float().cpu().numpy())
    Z = np.concatenate(Z) if Z else np.zeros((0, a["nbits"]), np.float32)
    out, at = {}, 0
    for m in need:
        k = len(by[m])
        z = Z[at : at + k].mean(0)
        at += k
        b = [bits_of(s) for s in lists[m]]
        out[m] = np.array([float(v[: len(z)] @ z[: len(v)]) if v is not None else np.nan for v in b])
    return out


def score_fl(ckpt, lists, x, by, graph_of, dev):
    import flare as L
    import torch

    a = ckpt["args"]
    net = L.make_model(a["d"], a["slayers"], a["mlayers"], a["heads"], mol=a.get("mol", "graph"), pc_elem=a.get("pc_elem", False),
                       knn=a.get("knn", 12)).to(dev).eval()
    net.load_state_dict(ckpt["model"])
    out = {}
    for m, smi in lists.items():
        if m not in by:
            continue
        gs = [graph_of(s) for s in smi]
        ok = [i for i, g in enumerate(gs) if g is not None and len(g[0]) > 0]
        v = np.full(len(smi), np.nan)
        if ok:
            G = L.GpuGraphs(L.pack([gs[i] for i in ok]), dev)
            rows = by[m]
            cc = torch.arange(len(ok), device=dev)[None, :].expand(len(rows), -1)
            with torch.no_grad():
                v[ok] = L.score_pairs(net, G, tensors(x, rows, dev), cc, amp_of(dev)).float().mean(0).cpu().numpy()
        out[m] = v
    return out


def bits_fn(bits):
    """a cached SMILES -> the public fingerprint's kept bits (None when RDKit cannot read it)"""
    import fp10k

    mem = {}

    def f(s):
        if s not in mem:
            r = fp10k.raw_bits(s)
            mem[s] = None if r is None else r[bits].astype(np.float32)
        return mem[s]

    return f


def _graph(job):
    import flare as L
    from rdkit import Chem

    kind, s = job
    if Chem.MolFromSmiles(s) is None:
        return None
    return (L.mol3d_of if kind in ("pc", "hyb") else L.graph_of)(s)


def graph_fn(kind, procs=1):
    """a cached SMILES -> graph (None when RDKit cannot read it); .fill(smiles) computes many at once (3D coordinates take ~0.1 s each)"""
    mem = {}

    def f(s):
        if s not in mem:
            mem[s] = _graph((kind, s))
        return mem[s]

    def fill(smiles):
        todo = sorted(set(smiles) - set(mem))
        if procs > 1 and kind in ("pc", "hyb") and len(todo) > 50:
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(procs) as p:
                mem.update(zip(todo, p.imap(_graph, [(kind, s) for s in todo], chunksize=8), strict=True))

    f.fill = fill
    return f


def load_ckpt(d):
    import torch

    return torch.load(Path(d) / "model.pt", map_location="cpu", weights_only=True)


def score_all(dirs, lists, test, bits, dev, procs=1):
    """dirs: {name: directory with model.pt} -> {name: {mol: scores}}"""
    x, mol, ok = prepare(test)
    by = rows_by_mol(mol, ok)
    out, fp, gr = {}, bits_fn(bits), {}
    for name, d in dirs.items():
        c = load_ckpt(d)
        if "nbits" in c["args"]:
            out[name] = score_fp(c, lists, x, by, fp, dev)
        else:
            k = c["args"].get("mol", "graph")
            g = gr.setdefault(k, graph_fn(k, procs))
            g.fill([s for m in lists if m in by for s in lists[m]])
            out[name] = score_fl(c, lists, x, by, g, dev)
    return out


def rerank(lists, scores, w):
    """lists {mol: [smiles]}, scores {name: {mol: vector}} -> ({mol: new list}, how many lists changed)"""
    out, moved = {}, 0
    for m, smi in lists.items():
        cols = [s[m] for s in scores.values() if m in s]
        if len(smi) < 3 or not cols:
            out[m] = list(smi)
            continue
        o = order(signal(cols), w)
        out[m] = [smi[i] for i in o]
        moved += out[m] != list(smi)
    return out, moved
