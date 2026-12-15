#!/usr/bin/env python3
"""Fine-tune the PUBLIC FPNet with our fast training loop (11-16, H-FT in PLAN.md). Runs INSIDE tools/dbox.sh's box: the model class and the
checkpoint are the public pipeline's (casmi26-v3-models/code/casmi/fpnet.py, a fold-safe .pt = an untrusted pickle).
  model   casmi.fpnet.load_model(--ckpt) (or a fresh FPNet with --d/--layers when no checkpoint is given)
  inputs  the public form, built from our arrays: sqrt intensities scaled to max 1, a padding mask, the precursor m/z, the adduct index
          (the test's 10 adducts have the same order in both code bases), CE in eV with a known-flag, (number of energies)/4, mode +-1
  loss    the mass-window ranking loss of tools/fprank.py (K negatives from the v2 DB, never the CV query / validation structures)
          + w_bce * BCE, on the public 10,226 bits
  data    --work DIR in tools/fpmodel.py's layout with the public fingerprint (exp/2026-11-16/build_work_p10k.py; 128 peaks: build_ft_work.py)
          plus train_cen.npy and cv/queries_C_cen.npy (exp/2026-11-16/prep_cen.py)
  after   the molecule logits (mean over a molecule's spectra) of the query sets -> OUT/<tag>/pred_{A,B,C}.npz (mol, key, mass, logit), scored
          on the keyed side by tools/cv2.py (CASMI_WORK = the 10k work directory); --epochs 0 scores the checkpoint as it is.
  fpft.py --tag T --work DIR [--ckpt FILE] [--epochs 1.0 --bs 256 --lr 5e-5 --k 63 --w_bce 1.0 --tims_w 1 --all] [--out DIR]
Tests: tests/test_fpft.py (a stand-in model; the public code is only in the box)."""

import argparse, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F, cv2 as V, fprank as R, clmodel as C

CODE = "/kaggle/input/v4g/casmi26-v3-models/code"


def make_model(a, nbits, dev):
    sys.path.insert(0, CODE)
    from casmi import fpnet

    return (
        fpnet.load_model(a.ckpt, dev)
        if a.ckpt
        else fpnet.FPNet(nbits, d=a.d, layers=a.layers).to(dev)
    )


def pub_inputs(mz, it, prec, adduct, ce, cen, mode, n_adduct, dev):
    """our arrays (it = sqrt intensity with L2 norm 1, zero padded) -> the public FPNet's input tuple"""
    import torch

    it = it / np.maximum(it.max(1, keepdims=True), 1e-12)
    pad = it <= 0
    pad[pad.all(1), 0] = False
    known = np.isfinite(ce)
    T = lambda x, dt=torch.float32: torch.as_tensor(
        np.asarray(x), dtype=dt, device=dev
    )
    return (
        T(mz),
        T(it),
        T(pad, torch.bool),
        T(prec),
        T(np.where(adduct < 0, n_adduct - 1, adduct), torch.long),
        T(np.where(known, ce, 0.0)),
        T(known.astype(np.float32)),
        T(np.clip(cen, 1, 8) / 4.0),
        T(np.where(mode == 0, 1.0, -1.0)),
    )


def pub_inputs_t(mz, it, prec, adduct, ce, cen, mode, n_adduct):
    """the same as pub_inputs, on tensors that already live on the GPU (tools/fastdata.py)"""
    import torch

    it = it / it.amax(1, keepdim=True).clamp_min(1e-12)
    pad = it <= 0
    pad[pad.all(1), 0] = False
    known = torch.isfinite(ce)
    return (
        mz,
        it,
        pad,
        prec,
        torch.where(adduct < 0, torch.full_like(adduct, n_adduct - 1), adduct),
        torch.where(known, ce, torch.zeros_like(ce)),
        known.float(),
        cen.clamp(1, 8).float() / 4.0,
        torch.where(mode == 0, 1.0, -1.0),
    )


def query_rows(data, name, work, cen):
    """-> (mz, it, prec, adduct, ce, cen, mode, mol, key, M, ok) of a query set, positive mode corrected as everywhere"""
    x, mol, key, M, ok = C.query_arrays(data, name, work)
    if name in ("A", "B"):
        rows = data.queries[name].row.values
        prec = data.PREC[rows].astype(np.float64).copy()
        cn = cen[rows]
    else:
        z = np.load(f"{work}/cv/queries_C.npz", allow_pickle=False)
        prec = z["prec"].astype(np.float64).copy()
        cn = np.load(f"{work}/cv/queries_C_cen.npy")
    prec[x[4] == 0] -= F.MCORR
    return (
        x[0],
        x[1],
        prec.astype(np.float32),
        x[3],
        x[6],
        cn,
        x[4],
        mol,
        key,
        M,
        ok,
    )


def predict(model, data, work, cen, n_adduct, nbits, dev, amp, out):
    import torch

    model.eval()
    width = data.FP.shape[1] * 8
    for name in ("A", "B", "C"):
        if name == "C" and not os.path.exists(f"{work}/cv/queries_C.npz"):
            continue
        mz, it, prec, ad, ce, cn, mode, mol, key, M, ok = query_rows(
            data, name, work, cen
        )
        Z = np.zeros((len(M), nbits), np.float32)
        with torch.no_grad():
            idx = np.where(ok)[0]
            for i in range(0, len(idx), 256):
                ii = idx[i : i + 256]
                with torch.autocast(**amp):
                    Z[ii] = (
                        model(
                            *pub_inputs(
                                mz[ii],
                                it[ii],
                                prec[ii],
                                ad[ii],
                                ce[ii],
                                cn[ii],
                                mode[ii],
                                n_adduct,
                                dev,
                            )
                        )[0]
                        .float()
                        .clamp(-30, 30)
                        .cpu()
                        .numpy()
                    )
        um = np.unique(mol)
        L = np.zeros((len(um), width), np.float32)
        mm = np.full(len(um), np.nan)
        kk = []
        for j, m in enumerate(um):
            sel = mol == m
            kk.append(key[sel][0])
            g = sel & ok
            if g.any():
                L[j, :nbits] = Z[g].mean(0)
                mm[j] = np.nanmedian(M[g])
        np.savez(
            f"{out}/pred_{name}.npz",
            mol=um.astype(str),
            key=np.array(kk, dtype=str),
            mass=mm,
            prob=np.zeros((len(um), 1), np.float16),
            logit=L.astype(np.float16),
        )
    model.train()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=".")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--k", type=int, default=63)
    ap.add_argument("--w_bce", type=float, default=1.0)
    ap.add_argument("--tims_w", type=int, default=1)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--nbits", type=int, default=10226)
    ap.add_argument("--mine", type=int, default=1)
    ap.add_argument("--mine_frac", type=float, default=0.5)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--aug_drop", type=float, default=0.1)
    ap.add_argument("--aug_it", type=float, default=0.2)
    ap.add_argument("--aug_ppm", type=float, default=3.0)
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="11-17: negatives and batch order (0 = the runs before 11-17)",
    )
    ap.add_argument(
        "--fast",
        action="store_true",
        help="tools/fastdata.py: GPU-resident arrays, length-bucketed trimmed batches, fused AdamW, TF32",
    )
    a = ap.parse_args(argv)
    import torch

    for mod in (F, V, R, C):
        mod.D = a.work
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    out = f"{a.out}/{a.tag}"
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(f"{out}/args.json", "w"))
    data = F.Data(work=a.work, limit=a.limit, fp="morgan2", all_structs=a.all)
    cen = np.load(f"{a.work}/train_cen.npy")
    db = V.load_db(a.work)
    nbits = min(a.nbits, data.FP.shape[1] * 8)
    model = make_model(a, nbits, dev)
    n_adduct = model.ad.num_embeddings
    k2r = {k: i for i, k in enumerate(db["key"].tolist())}
    st2db = np.array(
        [k2r[str(k).split("#")[0]] for k in data.st.ik14c.values], np.int64
    )
    okn = np.ones(len(db["key"]), bool) if a.all else R.allowed_rows(data, db)
    S = R.NegSampler(db["mass"], okn, a.k, seed=a.seed)
    FP = torch.as_tensor(db["fp"], device=dev)
    base = (
        data.train_idx
        if a.tims_w <= 1
        else np.concatenate(
            [data.train_idx]
            + [data.train_idx[data.instr[data.train_idx] == 0]]
            * (a.tims_w - 1)
        )
    )
    steps = int(a.epochs * math.ceil(len(base) / a.bs))
    warm = min(500, steps // 10 + 1)
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    print(
        f"train {len(data.train_idx)} spectra ({len(base)} with the timsTOF weight), {steps} steps of {a.bs}, nbits {nbits}, peaks {data.MZ.shape[1]}, device {dev}",
        flush=True,
    )
    if a.fast:
        import fastdata as FD

        FD.setup()
        GA = FD.GpuArrays(data, dev)
        CEN = torch.as_tensor(cen.astype(np.int64), device=dev)
        opt = FD.adamw(model.parameters(), a.lr, betas=(0.9, 0.98))
        queue = []
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98)
        )
    bce = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    hist = []
    assert not (a.aug and not a.fast), "--aug needs --fast"
    SM = (
        R.NegSampler(db["mass"], okn, a.k * a.mine, seed=7 + a.seed)
        if a.mine > 1
        else None
    )
    arng = np.random.default_rng(11 + a.seed)
    sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    model.train()
    perm = np.zeros(0, np.int64)
    ema = None
    for step in range(steps):
        if a.fast:
            if not queue:
                queue = FD.bucketed(rng.permutation(base), GA.npk, a.bs, rng)
            idx = np.sort(queue.pop())
        else:
            if len(perm) < a.bs:
                perm = np.concatenate([perm, rng.permutation(base)])
            idx = np.sort(perm[: a.bs])
            perm = perm[a.bs :]
        for g in opt.param_groups:
            g["lr"] = (
                a.lr
                * min(1.0, (step + 1) / warm)
                * (
                    0.02
                    + 0.98
                    * 0.5
                    * (1 + math.cos(math.pi * step / max(steps, 1)))
                )
            )
        if a.fast:
            xb = GA.batch(idx)
            ii = torch.as_tensor(idx, device=dev)
            if a.aug:
                xb = R.augment(
                    tuple(xb), arng, a.aug_drop, a.aug_it, a.aug_ppm
                )  # 11-18 H-AUG (tools/fprank.augment)
            x = pub_inputs_t(
                xb[0],
                xb[1],
                GA.prec[ii],
                xb[3],
                xb[6],
                CEN[ii],
                xb[4],
                n_adduct,
            )
        else:
            x = pub_inputs(
                data.MZ[idx],
                data.IT[idx],
                data.PREC[idx],
                data.adduct[idx],
                data.ce[idx],
                cen[idx],
                data.mode[idx],
                n_adduct,
                dev,
            )
        pos = st2db[data.struct[idx]]
        with torch.autocast(**amp):
            z = model(*x)[0].float()
        if a.mine > 1:
            cand = R.mine(
                z, FP, pos, SM.draw(pos), a.k, a.mine_frac
            )  # 11-18 H-MINE (tools/fprank.mine)
        else:
            cand = torch.as_tensor(
                np.concatenate([pos[:, None], S.draw(pos)], 1), device=dev
            )
        bits = (
            ((FP[cand].unsqueeze(-1) >> sh) & 1)
            .flatten(-2)[..., :nbits]
            .float()
        )
        sc = torch.einsum("bkn,bn->bk", bits, z)
        l_rank = torch.nn.functional.cross_entropy(
            sc, torch.zeros(len(z), dtype=torch.long, device=dev)
        )
        l_bce = bce(z, bits[:, 0])
        loss = l_rank + a.w_bce * l_bce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        v = np.array(
            [
                loss.item(),
                l_rank.item(),
                l_bce.item(),
                float((sc.argmax(1) == 0).float().mean()),
            ]
        )
        ema = v if ema is None else 0.98 * ema + 0.02 * v
        if (step + 1) % 500 == 0:
            hist.append(
                dict(
                    step=step + 1,
                    loss=float(ema[0]),
                    rank=float(ema[1]),
                    bce=float(ema[2]),
                    acc=float(ema[3]),
                    s=time.time() - t0,
                )
            )
            print(
                f"  step {step + 1}/{steps} loss {ema[0]:.4f} rank {ema[1]:.4f} bce {ema[2]:.4f} acc {ema[3]:.3f} {time.time() - t0:.0f} s",
                flush=True,
            )
    predict(model, data, a.work, cen, n_adduct, nbits, dev, amp, out)
    if steps:
        torch.save(
            dict(
                model=model.state_dict(),
                nbits=nbits,
                d=getattr(model, "d", a.d),
                layers=getattr(model, "layers", a.layers),
                heads=getattr(model, "heads", 8),
                step=steps,
                args=vars(a),
            ),
            f"{out}/model.pt",
        )
    json.dump(
        dict(
            hist=hist,
            minutes=(time.time() - t0) / 60,
            steps=steps,
            args=vars(a),
        ),
        open(f"{out}/result.json", "w"),
        indent=1,
    )
    print(
        "FPFT_DONE",
        a.tag,
        steps,
        "steps",
        round((time.time() - t0) / 60, 1),
        "min",
        flush=True,
    )


if __name__ == "__main__":
    main()
