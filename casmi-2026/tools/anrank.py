#!/usr/bin/env python3
"""12-12 H-ANALOG (PLAN.md): score a candidate structure for a spectrum while looking at an ANALOG, a library spectrum of another structure
that shares peaks with the query, directly or shifted by the precursor difference. Which peaks stay and which move says where the two
molecules differ; that is evidence no scorer of the chain uses.

  python tools/anrank.py mine --part I/N                analogs of the training and validation queries -> WORK/an/mine_I.npz (GPU)
  python tools/anrank.py train --tag T [--mode an|na] [--neg train|pool]     -> WORK/an/T/model.pt
WORK = $CASMI_WORK (work_sim10k_box: real spectra are the first N_REAL rows). Tests: tests/test_anrank.py. Boxes: exp/2026-12-12/an_box.py."""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D = os.environ.get("CASMI_WORK", "/home/yuma/kg/casmi/work")
N_REAL = 2539608
W_BIN, TOL = 0.02, 0.02
P, MINP, FLOOR, KEEP = 48, 6, 0.5, 8


# ---------------------------------------------------------------- spectra
def clean(mz, it, pmz, k=P):
    """padded [n, m] peaks -> the k strongest below precursor - 0.5, unit length, strongest first (zeros at the end)"""
    it = np.where((mz < pmz[:, None] - 0.5) & (it > 0), it, 0).astype(np.float32)
    o = np.argsort(-it, axis=1, kind="stable")[:, :k]
    it = np.take_along_axis(it, o, 1)
    mz = np.where(it > 0, np.take_along_axis(mz, o, 1), 0).astype(np.float32)
    s = np.linalg.norm(it, axis=1, keepdims=True)
    return mz, np.divide(it, s, out=np.zeros_like(it), where=s > 0)


def table(mz, w, size, dev):
    import torch

    t = torch.zeros(size, device=dev)
    b = torch.as_tensor(np.floor(mz / W_BIN).astype(np.int64), device=dev)
    v = torch.as_tensor(w, dtype=torch.float32, device=dev)
    for d in (-1, 0, 1):
        t = t.scatter_reduce(0, (b + d).clamp(0, size - 2), v, "amax")
    return t


class Finder:
    """the bound of the modified cosine (netlib_cell's) of one query against every library spectrum, on the GPU"""

    def __init__(s, mz, it, pmz, pos, dev, top=1300.0):
        import torch

        s.size, s.dev = int(top / W_BIN) + 3, dev
        s.b = torch.as_tensor(np.clip(np.floor(mz / W_BIN), 0, s.size - 1).astype(np.int64), device=dev)
        nl = np.where(it > 0, pmz[:, None] - mz, 0)
        s.n = torch.as_tensor(np.clip(np.floor(nl / W_BIN), 0, s.size - 1).astype(np.int64), device=dev)
        s.w = torch.as_tensor(it, device=dev)
        s.pos = torch.as_tensor(pos, device=dev)

    def top(s, mz, it, pmz, positive, ban, k=64):
        """ban: bool tensor of library rows that may not be used -> (rows, bounds), best first, bound >= FLOOR"""
        import torch

        r = it > 0
        a, c = table(mz[r], it[r], s.size, s.dev), table(pmz - mz[r], it[r], s.size, s.dev)
        h = torch.maximum(a[s.b], c[s.n]) * (s.w > 0)
        sc = (h * s.w).sum(1) * ((h > 0).sum(1) >= MINP) * (s.pos == positive) * ~ban
        v, i = sc.topk(min(k, len(sc)))
        ok = v >= FLOOR
        return i[ok].cpu().numpy(), v[ok].float().cpu().numpy()


def distinct(rows, val, sid, keep=KEEP):
    """the first spectrum of each structure, best first"""
    out, seen = [], set()
    for r, v in zip(rows, val, strict=True):
        if sid[r] not in seen:
            seen.add(sid[r])
            out.append((r, min(float(v), 1.0)))
            if len(out) == keep:
                break
    return out


# ---------------------------------------------------------------- data
class Base:
    def __init__(s):
        import fpmodel as F
        import fprank as R

        z, m = np.load(f"{D}/specs64.npz"), np.load(f"{D}/train_meta.npz")
        n = N_REAL
        s.mz, s.it, s.pmz = z["mz"][:n], z["it"][:n], z["prec"][:n].astype(np.float64)
        s.adduct, s.mode, s.instr, s.ce = m["adduct"][:n], m["mode"][:n], m["instr"][:n], m["ce"][:n]
        import pandas as pd

        key = pd.read_parquet(f"{D}/structs.parquet", columns=["ik14c"]).ik14c.astype(str).str.split("#").str[0].to_numpy()
        s.g = np.load(f"{D}/graphs.npz")
        k2r = {k: i for i, k in enumerate(s.g["key"].tolist())}
        s.sid = np.array([k2r[k] for k in key], np.int64)[m["struct"][:n]]  # the structure's row in graphs.npz / db_v2
        s.M = F.neutral_masses(s.pmz, s.adduct).astype(np.float32)
        db = np.load(f"{D}/pool/db_v2.npz")
        s.db_key, s.db_mass, s.db_fp = db["key"], db["mass"], db["fp"]

        class Q:
            queries = {x: pd.read_parquet(f"{D}/cv/queries_{x}.parquet") for x in ("A", "B")}

        s.ok_row = R.allowed_rows(Q, dict(key=s.db_key))
        s.val_row = F.val_struct(s.db_key) & ~np.isin(s.db_key, list(set(Q.queries["A"].ik14c) | set(Q.queries["B"].ik14c)))
        s.use = (s.adduct >= 0) & ((s.it > 0).sum(1) >= MINP) & np.isfinite(s.M) & (s.sid < len(s.db_key))
        real = np.zeros(len(s.db_key), bool)
        real[s.sid[s.use]] = True
        s.real = real


def cap_rows(sid, mode, use, cap, rng):
    """at most `cap` random rows of each (structure, ion mode)"""
    r = np.flatnonzero(use)
    r = r[rng.permutation(len(r))]
    g = sid[r] * 2 + mode[r]
    o = np.argsort(g, kind="stable")
    g = g[o]
    first = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    rank = np.arange(len(g)) - np.repeat(first, np.diff(np.r_[first, len(g)]))
    return np.sort(r[o[rank < cap]])


def plan(b):
    """the library rows (training structures only) and the query rows: one spectrum of every training structure, a second and third one of
    the structures outside the one big combinatorial library, and up to 4,000 validation queries"""
    rng = np.random.default_rng(7)
    tr = b.use & b.ok_row[np.minimum(b.sid, len(b.ok_row) - 1)]
    lib = cap_rows(b.sid, b.mode, tr, 3, rng)
    lib_name = np.load(f"{D}/train_meta.npz")["lib"][:N_REAL]
    big = np.bincount(lib_name[lib_name >= 0]).argmax()
    q1 = cap_rows(b.sid, np.zeros_like(b.mode), tr, 1, rng)
    q2 = cap_rows(b.sid, b.mode, tr & (lib_name != big), 2, rng)
    va = cap_rows(b.sid, np.zeros_like(b.mode), b.use & b.val_row[np.minimum(b.sid, len(b.val_row) - 1)], 1, rng)[:4000]
    q = np.union1d(q1, q2)
    return lib, np.concatenate([q[rng.permutation(len(q))], va]), len(va)


def mine(a):
    import torch

    i, n = (int(x) for x in a.part.split("/"))
    b = Base()
    lib, q, nv = plan(b)
    mz, it = clean(b.mz[lib], b.it[lib], b.pmz[lib], 64)
    dev = "cuda"
    S = Finder(mz, it, b.pmz[lib], b.mode[lib] == 0, dev)
    sid, M = b.sid[lib], torch.as_tensor(b.M[lib], device=dev)
    tsid = torch.as_tensor(sid, device=dev)
    mine_q = q[i::n]
    qm, qi = clean(b.mz[mine_q], b.it[mine_q], b.pmz[mine_q], 64)
    rows, val = np.full((len(mine_q), KEEP), -1, np.int32), np.zeros((len(mine_q), KEEP), np.float32)
    t0 = time.time()
    for j, r in enumerate(mine_q):
        if (qi[j] > 0).sum() < MINP:
            continue
        ban = (tsid == int(b.sid[r])) | ((M - float(b.M[r])).abs() < 0.5)
        x = distinct(*S.top(qm[j], qi[j], b.pmz[r], b.mode[r] == 0, ban), sid)
        for k, (c, v) in enumerate(x):
            rows[j, k], val[j, k] = lib[c], v
        if j % 5000 == 0:
            print(f"  {j}/{len(mine_q)} with an analog {(rows[: j + 1, 0] >= 0).mean():.3f} {time.time() - t0:.0f} s", flush=True)
    os.makedirs(f"{D}/an", exist_ok=True)
    np.savez(f"{D}/an/mine_{i}.npz", q=mine_q, rows=rows, val=val)
    print("MINED", i, n, len(mine_q), "library", len(lib), "validation", nv, flush=True)


# ---------------------------------------------------------------- model
def matches(mz, it, pmz, mz2, it2, pmz2):
    """for every peak of the first spectrum: the strongest peak of the second at the same m/z, and at the same neutral loss -> [B, P, 2]"""
    import torch

    d = mz[:, :, None] - mz2[:, None, :]
    w = it2[:, None, :] * (it[:, :, None] > 0)
    s = (pmz - pmz2)[:, None, None]
    return torch.stack([(w * (d.abs() <= TOL)).amax(2), (w * ((d - s).abs() <= TOL)).amax(2)], -1)


def build(d=256, enc=4, dec=3, gnn=4, heads=8):
    import fpmodel as F
    import flare as L
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.peak = nn.Sequential(nn.Linear(4 * 16 + 3, d), nn.GELU(), nn.Linear(d, d))
            s.side = nn.Embedding(4, d)  # 0 query peak, 1 analog peak, 2 analog atom, 3 head token
            s.glob = nn.Sequential(nn.Linear(4 * 16 + 3, d), nn.GELU(), nn.Linear(d, d))
            s.ad = nn.Embedding(len(F.ADDUCT_LIST) + 1, d)
            s.ins = nn.Embedding(4, d)
            s.mol = L.make_model(d, 1, gnn, heads).mol
            s.scale = nn.Parameter(torch.tensor(8.0))
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True), enc, enable_nested_tensor=False)
            s.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True), dec)
            s.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

        def atoms(s, g):
            h, m = s.mol(*g)
            return h * s.scale, m

        def forward(s, q, a, ag, cg, use):
            """q, a: dicts of [B, ...] (mz, it, pmz, M, adduct, inst, ce; a also val); ag: analog graphs (B), cg: candidate graphs (B * C);
            use [B] bool: False hides the analog -> scores [B, C]"""
            B = len(use)
            u = use[:, None]
            qa, aq = matches(q["mz"], q["it"], q["pmz"], a["mz"], a["it"], a["pmz"]), matches(a["mz"], a["it"], a["pmz"], q["mz"], q["it"], q["pmz"])

            def peaks(x, m, side):
                f = torch.cat([L.fourier(x["mz"]), L.fourier((x["pmz"][:, None] - x["mz"]).clamp(min=0)), x["it"][..., None], m], -1)
                return s.peak(f) + s.side.weight[side]

            dm = (q["M"] - a["M"]) * use
            g = torch.cat([L.fourier(q["M"]), L.fourier(dm.abs()), torch.sign(dm)[:, None], (a["val"] * use)[:, None],
                           torch.nan_to_num(q["ce"], nan=0.0)[:, None] / 100], -1)
            head = s.glob(g) + s.ad(torch.where(q["adduct"] < 0, len(F.ADDUCT_LIST), q["adduct"])) + s.ins(q["inst"].clamp(0, 3)) + s.side.weight[3]
            ah, am = s.atoms(ag)
            x = torch.cat([head[:, None], peaks(q, qa * u[..., None], 0), peaks(a, aq, 1), ah + s.side.weight[2]], 1)
            mask = torch.cat([torch.ones_like(u), q["it"] > 0, (a["it"] > 0) & u, am & u], 1)
            ctx = s.enc(x, src_key_padding_mask=~mask)
            ch, cm = s.atoms(cg)
            C = len(ch) // B
            t = torch.cat([s.q.expand(len(ch), -1, -1), ch], 1)
            tm = torch.cat([torch.ones_like(cm[:, :1]), cm], 1)
            y = s.dec(t, ctx.repeat_interleave(C, 0), tgt_key_padding_mask=~tm, memory_key_padding_mask=(~mask).repeat_interleave(C, 0))
            return s.out(y[:, 0]).view(B, C)

    return Net()


def side(b, rows, dev, mz=None, it=None):
    """the model's inputs of spectra rows of Base (or of given clean peaks)"""
    import torch

    if mz is None:
        mz, it = clean(b.mz[rows], b.it[rows], b.pmz[rows])
    f = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    g = lambda v: torch.as_tensor(np.asarray(v).astype(np.int64), device=dev)
    return dict(mz=f(mz), it=f(it), pmz=f(b.pmz[rows]), M=f(b.M[rows]), adduct=g(b.adduct[rows]), inst=g(b.instr[rows]), ce=f(b.ce[rows]))


# ---------------------------------------------------------------- training
class Negs:
    """same-formula rows (0.5 ppm, a few more from 10 ppm when there are not enough); half of them the closest to the positive out of a draw"""

    def __init__(s, mass, ok, fp, dev, k=11, pool=48, seed=0):
        import fprank as R
        import torch

        s.small = R.NegSampler(mass, ok, pool, seed=seed, ppm=0.5, small=1)
        s.fp = torch.as_tensor(fp[:, :256], device=dev)  # 2,048 bits are enough for a similarity
        s.cnt = torch.as_tensor([bin(i).count("1") for i in range(256)], dtype=torch.int32, device=dev)
        s.k, s.dev, s.rng = k, dev, np.random.default_rng(seed + 5)

    def draw(s, pos):
        import torch

        n = torch.as_tensor(s.small.draw(pos), device=s.dev)
        p = torch.as_tensor(pos, device=s.dev)
        a, c = s.fp[p][:, None], s.fp[n]
        both, any_ = s.cnt[(a & c).long()].sum(-1).float(), s.cnt[(a | c).long()].sum(-1).float()
        sim = both / any_.clamp(min=1)
        hard = sim.topk(s.k // 2 + 1, dim=1).indices
        return torch.cat([p[:, None], torch.gather(n, 1, hard), n[:, : s.k - hard.shape[1]]], 1)


def train(a):
    import flare as L
    import torch

    dev = "cuda"
    torch.manual_seed(a.seed)
    b = Base()
    z = [np.load(f"{D}/an/mine_{i}.npz") for i in range(a.parts)]
    q, rows, val = (np.concatenate([x[k] for x in z]) for k in ("q", "rows", "val"))
    has = rows[:, 0] >= 0
    q, rows, val = q[has], rows[has], val[has]
    isv = b.val_row[b.sid[q]]
    tr, va = np.flatnonzero(~isv), np.flatnonzero(isv)
    ok = b.ok_row & (b.real if a.neg == "train" else True)
    S = Negs(b.db_mass, ok, b.db_fp, dev, a.k, seed=a.seed)
    Sv = Negs(b.db_mass, ok, b.db_fp, dev, a.k, seed=99)
    G = L.GpuGraphs(b.g, dev)
    net = build(a.d, a.enc, a.dec).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(tr) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps)))
    out = f"{D}/an/{a.tag}"
    os.makedirs(out, exist_ok=True)
    print(f"{a.tag}: train {len(tr)} queries of {len(np.unique(b.sid[q[tr]]))} structures, val {len(va)}, with an analog {has.mean():.3f}, negatives from {int(ok.sum())} rows, "
          f"{steps} steps, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M", flush=True)
    rng = np.random.default_rng(a.seed)

    def batch(ix, S, training):
        n = (rows[ix] >= 0).sum(1)
        j = (rng.random(len(ix)) * n).astype(int) if training else np.zeros(len(ix), int)
        ar = rows[ix, j]
        x, y = side(b, q[ix], dev), side(b, ar, dev)
        y["val"] = torch.as_tensor(val[ix, j], device=dev)
        use = torch.full((len(ix),), a.mode == "an", device=dev)
        if training:
            use &= torch.as_tensor(rng.random(len(ix)) >= 0.15, device=dev)
            for t in (x, y):  # drop peaks and jitter the intensities, as tools/fprank.augment
                it = t["it"] * (torch.rand_like(t["it"]) >= 0.1) * torch.exp(torch.randn_like(t["it"]) * 0.2)
                t["it"] = it / it.norm(dim=1, keepdim=True).clamp_min(1e-6)
        c = S.draw(b.sid[q[ix]])
        return net(x, y, G.batch(torch.as_tensor(b.sid[ar], device=dev)), G.batch(c.reshape(-1)), use)

    amp = dict(device_type="cuda", dtype=torch.bfloat16)
    t0, step, hist = time.time(), 0, []
    for ep in range(a.epochs):
        net.train()
        perm, tot, acc, seen = rng.permutation(tr), 0.0, 0.0, 0
        for i in range(0, len(perm), a.bs):
            ix = perm[i : i + a.bs]
            with torch.autocast(**amp):
                sc = batch(ix, S, True)
            loss = torch.nn.functional.cross_entropy(sc.float(), torch.zeros(len(ix), dtype=torch.long, device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                tot, acc, seen = tot + loss.item() * len(ix), acc + float((sc.argmax(1) == 0).float().sum()), seen + len(ix)
            if step % 500 == 0:
                print(f"  step {step}/{steps} loss {tot / seen:.4f} acc {acc / seen:.3f} {time.time() - t0:.0f} s", flush=True)
        net.eval()
        hit = 0.0
        with torch.no_grad(), torch.autocast(**amp):
            for i in range(0, len(va), a.bs):
                hit += float((batch(va[i : i + a.bs], Sv, False).argmax(1) == 0).float().sum())
        hist.append(dict(epoch=ep, loss=tot / max(seen, 1), acc=acc / max(seen, 1), val=hit / max(len(va), 1), s=time.time() - t0))
        print(f"epoch {ep}: {json.dumps(hist[-1])}", flush=True)
        torch.save(dict(model=net.state_dict(), args=vars(a), hist=hist), f"{out}/model.pt.tmp")
        os.replace(f"{out}/model.pt.tmp", f"{out}/model.pt")
    json.dump(hist, open(f"{out}/result.json", "w"), indent=1)
    print("AN_TRAINED", a.tag, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["mine", "train"])
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--tag")
    ap.add_argument("--mode", choices=["an", "na"], default="an")
    ap.add_argument("--neg", choices=["train", "pool"], default="train")
    for k, v in dict(d=256, enc=4, dec=3, k=11, bs=64, epochs=8, seed=0).items():
        ap.add_argument(f"--{k}", type=int, default=v)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args(argv)
    {"mine": mine, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
