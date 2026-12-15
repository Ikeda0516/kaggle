#!/usr/bin/env python3
"""Spectrum -> fingerprint with a mass-window RANKING loss (11-16, H-RANK in PLAN.md; the public FPNet's objective, R-005).
The model and the data are tools/fpmodel.py's. A candidate with fingerprint bits f scores f.z under the logits z (the same order as the
Bernoulli log-likelihood of a BCE-trained model), so one softmax over [the true structure + K negatives] trains the ranking directly:
  loss = CE(f.z over 1 + K candidates) + w_bce * BCE(z, f_true)
Negatives: K rows of the v2 candidate DB (tools/cv2.py: train + the public pool, 710k structures) within 10 ppm of the true structure's
mass; a window with fewer than 8 allowed structures gets half of its draws from the whole DB (as the public trainer does). Never drawn:
the positive itself, the CV query structures (A, B) and the validation structures (they would otherwise be seen only as negatives).
After training: tools/fpmodel.py's query predictions and v1 scores (pred_*.npz, oof/fp_<tag>_*), the per-spectrum logits
(work/fp/<tag>/spec_{A,B,C}.npz: mol, logit float16) and the Trust CV v2 scores (oof/cv2_<tag>_*; result.json["v2"]).
  fprank.py train --tag T [--d 256 --layers 4 --heads 8 --epochs 8 --bs 512 --lr 3e-4 --k 31 --w_bce 1.0 --tims_w 1 --all --curve]
Tests: tests/test_fprank.py."""

import argparse, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F, cv2 as V

D = F.D


class NegSampler:
    """K negatives per positive row of the DB, from its 10 ppm window among the allowed rows"""

    def __init__(s, mass, allowed, k, seed=0, ppm=10.0, small=8):
        s.k = k
        s.ppm = ppm
        s.small = small
        s.rng = np.random.default_rng(seed)
        s.mass_all = mass
        s.rows = np.where(allowed)[0]
        o = np.argsort(mass[s.rows], kind="stable")
        s.rows = s.rows[o]
        s.m = mass[s.rows]

    def draw(s, pos):
        m = s.mass_all[pos]
        tol = m * s.ppm * 1e-6
        lo = np.searchsorted(s.m, m - tol, "left")
        hi = np.searchsorted(s.m, m + tol, "right")
        n = len(pos)
        width = np.maximum(hi - lo, 1)
        idx = lo[:, None] + np.floor(
            s.rng.random((n, s.k)) * width[:, None]
        ).astype(np.int64)
        out = s.rows[np.minimum(idx, len(s.rows) - 1)]
        # the positive itself: the next row of the window (wrapping), as long as the window has another structure
        hit = out == pos[:, None]
        if hit.any():
            r, c = np.where(hit)
            j = idx[r, c] + 1
            j = np.where(j < hi[r], j, lo[r])
            out[r, c] = s.rows[np.minimum(j, len(s.rows) - 1)]
        smallw = (hi - lo) < s.small
        h = s.k // 2
        if smallw.any():
            r = np.where(smallw)[0]
            out[r, h:] = s.rows[
                s.rng.integers(0, len(s.rows), (len(r), s.k - h))
            ]
        bad = (
            out == pos[:, None]
        )  # still the positive (a window of one, or a random hit)
        while bad.any():
            out[bad] = s.rows[s.rng.integers(0, len(s.rows), int(bad.sum()))]
            bad = out == pos[:, None]
        return out


def merge_peaks(mzs, its, k=64, tol=0.003):
    """spectra in the stored form (it = sqrt intensity, L2 norm 1; zero padded) -> one spectrum in the same form: intensities of peaks
    within tol Da are summed, the k most intense kept, sorted by m/z"""
    mz = np.concatenate(mzs).astype(np.float64)
    w = np.concatenate(its).astype(np.float64) ** 2
    ok = w > 0
    mz, w = mz[ok], w[ok]
    om = np.zeros(k, np.float32)
    oi = np.zeros(k, np.float32)
    if len(mz) == 0:
        return om, oi
    o = np.argsort(mz, kind="stable")
    mz, w = mz[o], w[o]
    g = np.concatenate([[0], np.cumsum(np.diff(mz) > tol)])
    ws = np.bincount(g, weights=w)
    ms = np.bincount(g, weights=mz * w) / np.maximum(ws, 1e-30)
    if len(ws) > k:
        t = np.argsort(-ws, kind="stable")[:k]
        t.sort()
        ms, ws = ms[t], ws[t]
    r = np.sqrt(ws)
    r /= max(np.linalg.norm(r), 1e-12)
    om[: len(ms)] = ms
    oi[: len(ms)] = r
    return om, oi


class Groups:
    """rows of the same (structure, ionization mode), for the merge augmentation"""

    def __init__(s, struct, mode, rows):
        key = struct[rows].astype(np.int64) * 2 + mode[rows]
        o = np.argsort(key, kind="stable")
        s.rows = rows[o]
        ks = key[o]
        b = np.flatnonzero(np.diff(ks)) + 1
        s.start = np.concatenate([[0], b])
        s.end = np.concatenate([b, [len(ks)]])
        s.g = dict(zip(ks[s.start].tolist(), range(len(s.start))))
        s.struct, s.mode = struct, mode

    def peers(s, i, rng, kmax=3):
        g = s.g.get(int(s.struct[i]) * 2 + int(s.mode[i]))
        if g is None:
            return []
        m = s.rows[s.start[g] : s.end[g]]
        m = m[m != i]
        return (
            []
            if len(m) == 0
            else list(
                rng.choice(
                    m,
                    size=min(len(m), int(rng.integers(1, kmax + 1))),
                    replace=False,
                )
            )
        )


def allowed_rows(data, db):
    """DB rows that may be negatives: not a CV query structure (A, B), not a validation structure"""
    key = db["key"]
    q = set(data.queries["A"].ik14c) | set(data.queries["B"].ik14c)
    # 12-12 H-OWN3: a work directory may name more structures that must never be drawn (the box sets' answers; one key per line)
    f = f"{D}/cv/excl_keys.txt"
    if os.path.exists(f):
        q |= set(open(f).read().split())
    return ~(np.isin(key, list(q)) | F.val_struct(key))


def rank_loss(z, FP, cand, temp=1.0):
    """z [B, nbits] logits; FP [n, nbits/8] packed uint8 tensor; cand [B, 1+K] DB rows (column 0 = the true structure) -> (CE, bits [B, 1+K, nbits])
    11-18 H-TEMP (research C-2): the scores are divided by temp before the softmax (1 = as before; the ranking at inference is unchanged)"""
    import torch

    sh = torch.arange(7, -1, -1, device=FP.device, dtype=torch.uint8)
    bits = ((FP[cand].unsqueeze(-1) >> sh) & 1).flatten(-2).float()
    sc = torch.einsum("bkn,bn->bk", bits, z.float()) / temp
    return torch.nn.functional.cross_entropy(
        sc, torch.zeros(len(z), dtype=torch.long, device=z.device)
    ), bits


def mine(z, FP, pos, neg, k, frac=0.5):
    """11-18 H-MINE (past_comp E-10; LECR 2nd: up to 128 mined negatives): from M*K drawn window negatives keep the round(frac*K) that the
    current model scores highest (the hard ones) and fill the rest with the first random ones not taken. z [B, nbits] logits (no grad
    needed), FP packed uint8 [n, nbits/8], pos [B] rows, neg [B, M*K] rows -> cand [B, 1+K] (column 0 = the positive)"""
    import torch

    with torch.no_grad():
        sh = torch.arange(7, -1, -1, device=FP.device, dtype=torch.uint8)
        n = torch.as_tensor(neg, device=FP.device)
        bits = (
            ((FP[n].unsqueeze(-1) >> sh) & 1)
            .flatten(-2)[..., : z.shape[1]]
            .to(torch.float16)
        )  # (the public FPNet has 10,226 of the 10,232 packed bits)
        sc = torch.einsum(
            "bkn,bn->bk", bits, z.detach().to(torch.float16)
        ).float()
        h = int(round(frac * k))
        hard = (
            sc.topk(h, dim=1).indices
            if h
            else torch.zeros((len(n), 0), dtype=torch.long, device=n.device)
        )
        taken = torch.zeros_like(sc, dtype=torch.bool)
        taken.scatter_(1, hard, True)
        rest = (~taken).float().cumsum(1)
        fill = (
            rest <= (k - h)
        ) & ~taken  # the first k - h columns not taken (draw order is random)
        sel = torch.cat([hard, fill.nonzero()[:, 1].view(len(n), k - h)], 1)
        out = torch.gather(n, 1, sel)
    p = torch.as_tensor(pos, device=FP.device).view(-1, 1)
    return torch.cat([p, out], 1)


def augment(x, rng, p_drop=0.1, it_sd=0.2, ppm_sd=3.0):
    """11-18 H-AUG (past_comp E-20; BMS 3rd/6th/15th: augment toward the test's domain): per training spectrum, drop each peak but the most
    intense with probability p_drop, multiply the (sqrt) intensities by exp(N(0, it_sd)), shift every m/z by N(0, ppm_sd) ppm; the
    intensities are L2-normalised again (the stored form). x = (mz, it, M, adduct, mode, instr, ce); padding (it == 0) stays padding."""
    import torch

    mz, it = x[0], x[1]
    g = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 31)))
    U = lambda shape: torch.rand(shape, generator=g).to(mz.device)
    Nn = lambda shape: torch.randn(shape, generator=g).to(mz.device)
    real = it > 0
    top = it == it.max(1, keepdim=True).values
    keep = real & ((U(it.shape) >= p_drop) | top)
    it2 = torch.where(
        keep, it * torch.exp(Nn(it.shape) * it_sd), torch.zeros_like(it)
    )
    it2 = it2 / it2.norm(dim=1, keepdim=True).clamp_min(1e-12)
    mz2 = torch.where(
        keep, mz * (1 + Nn((len(mz), 1)) * ppm_sd * 1e-6), torch.zeros_like(mz)
    )
    return (mz2, it2) + tuple(x[2:])


def train(a):
    import torch, pandas as pd

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    out = f"{D}/fp/{a.tag}"
    os.makedirs(out, exist_ok=True)
    json.dump(dict(vars(a), fp="morgan2"), open(f"{out}/args.json", "w"))
    data = F.Data(limit=a.limit, fp="morgan2", all_structs=a.all)
    db = V.load_db(D)
    nbits = data.FP.shape[1] * 8
    # the DB row of every structure row (11-16 H-SIM: a work directory may hold more structure rows than the train ones - pool structures with
    # simulated spectra, and "<key>#sim" copies of the CV query structures whose simulated spectra may be learned)
    k2r = {k: i for i, k in enumerate(db["key"].tolist())}
    st2db = np.array(
        [k2r[str(k).split("#")[0]] for k in data.st.ik14c.values], np.int64
    )
    ok = np.ones(len(db["key"]), bool) if a.all else allowed_rows(data, db)
    S = NegSampler(db["mass"], ok, a.k, seed=a.seed)
    FP = torch.as_tensor(db["fp"], device=dev)
    pcn = None
    if (
        a.pc_k
    ):  # 11-18 H-FR-PC: PubChem-sample negatives (tools/pc_negs.py build + fp)
        import pc_negs as PN

        pz = np.load(f"{D}/pc_negs.npz", allow_pickle=False)
        pf = np.load(f"{D}/pc_negs_fp.npy", allow_pickle=False)
        assert pf.shape == (len(pz["mass"]), db["fp"].shape[1])
        pcn = (
            pz["mass"],
            pz["key"],
            np.load(f"{D}/st_pkey.npy", allow_pickle=False),
            len(db["fp"]),
        )
        FP = torch.cat([FP, torch.as_tensor(pf, device=dev)])
        prng = np.random.default_rng(17 + a.seed)
    print(
        f"train {len(data.train_idx)} spectra, val {len(data.val_idx)}, DB {len(ok)} structures ({int(ok.sum())} may be negatives), device {dev}",
        flush=True,
    )
    base = (
        data.train_idx
        if a.tims_w <= 1
        else np.concatenate(
            [data.train_idx]
            + [data.train_idx[data.instr[data.train_idx] == 0]]
            * (a.tims_w - 1)
        )
    )
    model = F.build_model(a.d, a.layers, a.heads, nbits).to(dev)
    if a.fast:  # tools/fastdata.py: GPU-resident arrays, length buckets, fused AdamW, TF32
        import fastdata as FD

        assert a.merge_p == 0, "--fast and --merge_p are not combined yet"
        FD.setup()
        GA = FD.GpuArrays(data, dev)
        opt = FD.adamw(model.parameters(), a.lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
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
    bce = torch.nn.BCEWithLogitsLoss()

    groups = (
        Groups(data.struct, data.mode, data.train_idx)
        if a.merge_p > 0
        else None
    )
    mrng = np.random.default_rng(1 + a.seed)
    SM = (
        NegSampler(db["mass"], ok, a.k * a.mine, seed=7 + a.seed)
        if a.mine > 1
        else None
    )
    arng = np.random.default_rng(11 + a.seed)
    # 11-18 H-ISO (research C-2, De Waele et al. arXiv 2602.16507: negatives of the same mass): n_iso of the K negatives from a 0.5 ppm window
    # (in practice the same formula: isomers), the rest from the 10 ppm window as before
    n_iso = int(round(a.k * a.iso_frac))
    SI = (
        NegSampler(db["mass"], ok, n_iso, seed=13 + a.seed, ppm=0.5, small=1)
        if n_iso
        else None
    )
    S0 = S  # validation keeps the plain K window negatives
    if SI is not None:
        S = NegSampler(db["mass"], ok, a.k - n_iso, seed=a.seed)

    def losses(idx, merge=False):
        x = GA.batch(idx) if a.fast else data.batch(idx, dev)[0]
        if (
            merge and groups is not None
        ):  # H-MERGE: some inputs become the merge of 2-4 spectra of the structure
            pick = np.where(mrng.random(len(idx)) < a.merge_p)[0]
            if len(pick):
                mz = data.MZ[idx].copy()
                it = data.IT[idx].copy()
                ce = data.ce[idx].copy()
                for j in pick:
                    pe = groups.peers(int(idx[j]), mrng)
                    if pe:
                        r = [int(idx[j])] + [int(q) for q in pe]
                        mz[j], it[j] = merge_peaks(data.MZ[r], data.IT[r])
                        c = data.ce[r]
                        c = c[np.isfinite(c)]
                        ce[j] = c.mean() if len(c) else np.nan
                x = list(x)
                x[0] = torch.as_tensor(mz, device=dev)
                x[1] = torch.as_tensor(it, device=dev)
                x[6] = torch.as_tensor(ce, dtype=torch.float32, device=dev)
        if merge and a.aug:
            x = augment(
                tuple(x), arng, a.aug_drop, a.aug_it, a.aug_ppm
            )  # training batches only (merge=True marks them)
        pos = st2db[data.struct[idx]]
        with torch.autocast(**amp):
            z = model(*x).float()
        if merge and a.mine > 1:
            cand = mine(z, FP, pos, SM.draw(pos), a.k, a.mine_frac)
        elif SI is not None and merge:
            cand = np.concatenate([pos[:, None], SI.draw(pos), S.draw(pos)], 1)
        else:
            cand = np.concatenate(
                [pos[:, None], (S if SI is None else S0).draw(pos)], 1
            )
        if (
            merge and pcn is not None and not torch.is_tensor(cand)
        ):  # training batches: the last pc_k columns from the PubChem sample
            pm, pkey, stk, base = pcn
            d = PN.draw_by_mass(
                db["mass"][pos].astype(np.float64),
                pm,
                max(a.pc_k, a.pc_pool),
                prng,
            )
            same = pkey[d] == stk[data.struct[idx]][:, None]
            d[same] = (d[same] + 1) % len(pm)
            if (
                a.pc_pool > a.pc_k
            ):  # 11-19 H-FR-PCM: the current model's hardest pool rows (self-mining)
                with torch.no_grad():
                    sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
                    dt = torch.as_tensor(base + d, device=dev)
                    bits = (
                        ((FP[dt].unsqueeze(-1) >> sh) & 1)
                        .flatten(-2)[..., : z.shape[1]]
                        .to(torch.float16)
                    )
                    top = (
                        torch.einsum(
                            "bkn,bn->bk", bits, z.detach().to(torch.float16)
                        )
                        .float()
                        .topk(a.pc_k, dim=1)
                        .indices.cpu()
                        .numpy()
                    )
                d = np.take_along_axis(d, top, 1)
            cand[:, cand.shape[1] - a.pc_k :] = base + d
        if not torch.is_tensor(cand):
            cand = torch.as_tensor(cand, device=dev)
        lr_, bits = rank_loss(z, FP, cand, a.temp)
        return lr_, bce(z, bits[:, 0]), z, cand

    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    step = 0
    hist = []
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(base)
        tot = 0.0
        tr = 0.0
        for idx in (
            FD.bucketed(perm, GA.npk, a.bs, rng)
            if a.fast
            else [perm[i : i + a.bs] for i in range(0, len(perm), a.bs)]
        ):
            idx = np.sort(idx)
            l_rank, l_bce, _, _ = losses(idx, merge=True)
            loss = l_rank + a.w_bce * l_bce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            tr += l_rank.item() * len(idx)
            step += 1
            if step % 500 == 0:
                print(
                    f"  step {step}/{steps} loss {loss.item():.4f} rank {l_rank.item():.4f} bce {l_bce.item():.4f} {time.time() - t0:.0f} s",
                    flush=True,
                )
        model.eval()
        vt = 0.0
        vn = 0
        with torch.no_grad():
            for i in range(0, len(data.val_idx), a.bs):
                idx = data.val_idx[i : i + a.bs]
                l_rank, _, _, _ = losses(idx)
                vt += l_rank.item() * len(idx)
                vn += len(idx)
        hist.append(
            dict(
                epoch=ep,
                train=tot / len(perm),
                train_rank=tr / len(perm),
                val_rank=vt / max(vn, 1),
            )
        )
        print(
            f"epoch {ep}: train {tot / len(perm):.4f} (rank {tr / len(perm):.4f}) val rank {vt / max(vn, 1):.4f} {time.time() - t0:.0f} s",
            flush=True,
        )
        torch.save(
            dict(
                model=model.state_dict(),
                args=dict(vars(a), fp="morgan2", nbits=nbits),
                hist=hist,
            ),
            f"{out}/model.pt.tmp",
        )
        os.replace(f"{out}/model.pt.tmp", f"{out}/model.pt")
        if (
            a.curve
        ):  # H-CURVE: the Trust CV v2 scores of every epoch (per scene)
            F.predict_queries(model, data, dev, out, amp)
            hist[-1]["v2"] = v2_scores(a.tag)
            json.dump(hist, open(f"{out}/curve.json", "w"), indent=1)
    F.predict_queries(model, data, dev, out, amp)
    res = F.eval_s2(a.tag, data)
    spectrum_logits(model, data, dev, out, amp)
    res["v2"] = v2_scores(a.tag)
    if a.merge_p > 0:
        merged_predictions(model, data, dev, out, amp)
        res["v2_merged"] = v2_scores(a.tag + "__mg")
    res.update(hist=hist, minutes=(time.time() - t0) / 60, args=vars(a))
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "hist"}))


def spectrum_logits(model, data, dev, out, amp):
    """per-spectrum logits of the query sets (float16): the fusion of a molecule's spectra can then be compared without a GPU"""
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import clmodel as C

    T = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=dev)
    model.eval()
    for name in ("A", "B", "C"):
        if name == "C" and not os.path.exists(f"{D}/cv/queries_C.npz"):
            continue
        x, mol, key, M, ok = C.query_arrays(data, name, D)
        Z = np.zeros((len(M), data.FP.shape[1] * 8), np.float16)
        with torch.no_grad():
            idx = np.where(ok)[0]
            for i in range(0, len(idx), 512):
                ii = idx[i : i + 512]
                xb = (
                    T(x[0][ii]),
                    T(x[1][ii]),
                    T(x[2][ii]),
                    T(x[3][ii].astype(np.int64), torch.long),
                    T(x[4][ii].astype(np.int64), torch.long),
                    T(x[5][ii].astype(np.int64), torch.long),
                    T(x[6][ii]),
                )
                with torch.autocast(**amp):
                    Z[ii] = (
                        model(*xb)
                        .float()
                        .clamp(-30, 30)
                        .cpu()
                        .numpy()
                        .astype(np.float16)
                    )
        np.savez(
            f"{out}/spec_{name}.npz",
            mol=np.asarray(mol, dtype=str),
            key=np.asarray(key, dtype=str),
            mass=M.astype(np.float32),
            ok=ok,
            logit=Z,
        )


def merged_predictions(model, data, dev, out, amp, kmax=8):
    """H-MERGE inference: per molecule and ionization mode ONE input = the merge of up to kmax spectra (metadata of the first, mean CE);
    the molecule's logits = the mean over its modes -> work/fp/<tag>__mg/pred_{A,B,C}.npz (with `logit`, read by tools/cv2.py)"""
    import torch
    import clmodel as C

    T = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=dev)
    model.eval()
    o2 = out + "__mg"
    os.makedirs(o2, exist_ok=True)
    json.dump(
        json.load(open(f"{out}/args.json")), open(f"{o2}/args.json", "w")
    )
    for name in ("A", "B", "C"):
        if not os.path.exists(f"{out}/pred_{name}.npz"):
            continue
        x, mol, key, M, ok = C.query_arrays(data, name, D)
        p = np.load(f"{out}/pred_{name}.npz", allow_pickle=False)
        rows = []
        owner = []
        for i, m in enumerate(p["mol"]):
            for md in (0, 1):
                r = np.where((mol == m) & ok & (x[4] == md))[0][:kmax]
                if len(r) == 0:
                    continue
                mz, it = (
                    merge_peaks(x[0][r], x[1][r])
                    if len(r) > 1
                    else (x[0][r[0]], x[1][r[0]])
                )
                c = x[6][r]
                c = c[np.isfinite(c)]
                rows.append(
                    (
                        mz,
                        it,
                        x[2][r[0]],
                        x[3][r[0]],
                        md,
                        x[5][r[0]],
                        c.mean() if len(c) else np.nan,
                    )
                )
                owner.append(i)
        L = np.zeros((len(p["mol"]), data.FP.shape[1] * 8), np.float32)
        n = np.zeros(len(p["mol"]))
        with torch.no_grad():
            for b in range(0, len(rows), 512):
                rb = rows[b : b + 512]
                xb = (
                    T(np.stack([r[0] for r in rb])),
                    T(np.stack([r[1] for r in rb])),
                    T(np.array([r[2] for r in rb])),
                    T(np.array([r[3] for r in rb], np.int64), torch.long),
                    T(np.array([r[4] for r in rb], np.int64), torch.long),
                    T(np.array([r[5] for r in rb], np.int64), torch.long),
                    T(np.array([r[6] for r in rb], np.float32)),
                )
                with torch.autocast(**amp):
                    z = model(*xb).float().clamp(-30, 30).cpu().numpy()
                for j, zz in zip(owner[b : b + 512], z):
                    L[j] += zz
                    n[j] += 1
        L /= np.maximum(n, 1)[:, None]
        np.savez(
            f"{o2}/pred_{name}.npz",
            mol=p["mol"],
            key=p["key"],
            mass=p["mass"],
            prob=p["prob"],
            logit=L,
        )


def v2_scores(tag):
    win = json.load(open("oof/tims_window.json"))
    win = (win["b"], win["W"])
    res = {}
    for name in ("A", "B", "C"):
        if not os.path.exists(f"{D}/fp/{tag}/pred_{name}.npz"):
            continue
        df = V.eval_tag(
            tag, name, V.load_db(D, with_c=name == "C"), work=D, window=win
        )
        os.makedirs("oof", exist_ok=True)
        df.to_parquet(f"oof/cv2_{tag}_{name}_S2.parquet", index=False)
        res[name] = dict(
            mrr_wide=float(df.rr_wide.mean()),
            mrr_narrow=float(df.rr_narrow.mean()),
            hit1=float((df.rr_narrow == 1).mean()),
            n=len(df),
            n_cand=float(df.n_cand.median()),
        )
        print(
            f"{tag} v2 {name}: MRR {df.rr_narrow.mean():.4f} (10 ppm only {df.rr_wide.mean():.4f}) hit@1 {(df.rr_narrow == 1).mean():.3f} candidates {df.n_cand.median():.0f}",
            flush=True,
        )
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train",))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--k", type=int, default=31)
    ap.add_argument("--w_bce", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tims_w", type=int, default=1)
    ap.add_argument("--all", action="store_true")
    ap.add_argument(
        "--curve",
        action="store_true",
        help="score the query sets after every epoch (work/fp/<tag>/curve.json)",
    )
    ap.add_argument(
        "--pc_k",
        type=int,
        default=0,
        help="11-18 H-FR-PC: negatives from the PubChem sample (tools/pc_negs.py)",
    )
    ap.add_argument(
        "--pc_pool",
        type=int,
        default=0,
        help="11-19 H-FR-PCM: draw pc_pool window rows and keep the pc_k the current model scores highest",
    )
    ap.add_argument(
        "--mine",
        type=int,
        default=1,
        help="11-18 H-MINE: draw mine*k window negatives, keep the hardest mine_frac*k",
    )
    ap.add_argument("--mine_frac", type=float, default=0.5)
    ap.add_argument(
        "--aug",
        action="store_true",
        help="11-18 H-AUG: peak dropout / intensity and m/z jitter on training spectra",
    )
    ap.add_argument("--aug_drop", type=float, default=0.1)
    ap.add_argument("--aug_it", type=float, default=0.2)
    ap.add_argument("--aug_ppm", type=float, default=3.0)
    ap.add_argument(
        "--iso_frac",
        type=float,
        default=0.0,
        help="11-18 H-ISO: share of the K negatives from a 0.5 ppm window (isomers)",
    )
    ap.add_argument(
        "--temp",
        type=float,
        default=1.0,
        help="11-18 H-TEMP: softmax temperature of the ranking loss",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="11-17: weights init, negatives and batch order (0 = the runs before 11-17)",
    )
    ap.add_argument(
        "--fast",
        action="store_true",
        help="tools/fastdata.py: GPU-resident arrays, length-bucketed trimmed batches, fused AdamW, TF32",
    )
    ap.add_argument(
        "--merge_p",
        type=float,
        default=0.0,
        help="H-MERGE: the share of training inputs merged with 1-3 other spectra of the structure",
    )
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
