#!/usr/bin/env python3
"""Spectrum <-> molecule contrastive embeddings for CASMI (11-16, H-CL in PLAN.md, registered before any result).
Two towers, both L2-normalised to --emb dimensions:
  - spectrum: tools/fpmodel.py's peak-set transformer (its head gives the embedding);
  - molecule: an MLP on the packed Morgan fingerprint (--fp, the files of tools/fpmodel.FPFILES).
Loss: InfoNCE from each spectrum over [the batch's molecules + K mass-window negatives per spectrum] plus the molecule -> spectrum direction
over the batch; columns holding the anchor's own structure (another spectrum of it, or a window draw that hit it) are masked.
Mass-window negatives: K structures drawn from the pool (structures WITH training spectra: never the CV queries' nor the validation
structures, which would otherwise be seen only as negatives) within max(10 ppm, 0.003 Da) of the anchor structure's mass; when the window
holds fewer than K+1 pool structures, from the 2K+1 nearest by mass rank.
After training (the same query sets, mass correction and candidate window as tools/fpmodel.py; S2 of Trust CV v1):
  work/fp/<tag>/cand_{A,B,C}.npz   mol, key, mass; off [n+1]; row (candidate rows of the DB: train structures, then C's for C), score (cosine)
  oof/fp_<tag>_{A,B,C}_S2.parquet and work/fp/<tag>/result.json (same layout as the fingerprint models: exp/2026-11-16/judge_fp.py reads both)
Fusion with a fingerprint model from saved files (no GPU): fused_rr(fp_tag, cl_tag, set) = z-scores within a query, summed 1:1.
  clmodel.py train --tag T [--d 256 --layers 4 --heads 8 --emb 256 --epochs 8 --bs 512 --lr 3e-4 --k 7 --fp morgan2|morgan3_4096 --tims_w 1 --all]
  clmodel.py score --tag T            (a saved model.pt scored again: after a crash in scoring, or for a query set that came later)
  clmodel.py fuse --tag CL --fp_tag FP  -> oof/fuse_<FP>__<CL>_<set>_S2.parquet (rr_fp, rr_cl, rr_fuse) and, for exp/2026-11-16/judge_fp.py,
                                           oof/fp_fuse_<FP>__<CL>_<set>_S2.parquet (mol, rr = rr_fuse): judge with --vs <FP> fuse_<FP>__<CL>
11-16 review: the candidate order is tools/fpmodel.py's (the same argsort call), so ties between identical fingerprints fall the same way;
a tie of the fused score goes to the fingerprint model; the cv files are checked before training; logit_scale has no weight decay.
Tests: tests/test_clmodel.py."""

import argparse, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F

D = F.D


# ---------------------------------------------------------------- pieces without torch
def check_cv_files(fpn, work=None):
    """before training: query set C is either complete (its spectra, structures and this fingerprint) or absent (said aloud)"""
    work = work or D
    f = [
        f"{work}/cv/queries_C.npz",
        f"{work}/cv/structs_C.parquet",
        f"{work}/cv/fp_C_{fpn}.npy",
    ]
    have = [os.path.exists(x) for x in f]
    if any(have) and not all(have):
        raise FileNotFoundError(
            "query set C is incomplete: missing "
            + ", ".join(x for x, h in zip(f, have) if not h)
        )
    if not any(have):
        print(
            "NOTE: no query set C in the work directory; only A and B are scored",
            flush=True,
        )
    return all(have)


def neg_pool(data):
    """structure rows that have a training spectrum, sorted by mass"""
    p = np.unique(data.struct[data.train_idx])
    return p[np.argsort(data.st.mass.values[p], kind="stable")]


def hard_negatives(mass, pool_mass, pool_rows, k, rng, ppm=10.0, abs_da=0.003):
    """mass [n] -> [n, k] rows of the pool (pool_mass sorted ascending) drawn from each mass window (see the module text)"""
    n = len(mass)
    if k <= 0 or len(pool_rows) == 0:
        return np.zeros((n, 0), np.int64)
    tol = np.maximum(mass * ppm * 1e-6, abs_da)
    a = np.searchsorted(pool_mass, mass - tol, "left")
    b = np.searchsorted(pool_mass, mass + tol, "right")
    few = (b - a) < k + 1
    if few.any():
        P = len(pool_rows)
        c = (a[few] + b[few]) // 2
        b2 = np.minimum(P, np.maximum(0, c - k) + 2 * k + 1)
        a2 = np.maximum(0, b2 - (2 * k + 1))
        a = a.copy()
        b = b.copy()
        a[few] = a2
        b[few] = b2
    idx = a[:, None] + np.floor(rng.random((n, k)) * (b - a)[:, None]).astype(
        np.int64
    )
    return pool_rows[np.minimum(idx, len(pool_rows) - 1)]


def false_negative_mask(pos_struct, col_struct):
    """[B] anchors' structures, [C] column structures (the first B columns are the anchors' own positives) -> [B, C] True where a column
    holds the anchor's structure but is not its own positive"""
    m = pos_struct[:, None] == col_struct[None, :]
    m[np.arange(len(pos_struct)), np.arange(len(pos_struct))] = False
    return m


def zfuse(scores, w=None):
    """scores of one query's candidates from several models -> the weighted sum of their z-scores (a constant score gives zeros)"""
    w = [1.0] * len(scores) if w is None else w
    out = np.zeros(len(scores[0]), np.float64)
    for s, wi in zip(scores, w):
        s = np.asarray(s, np.float64)
        sd = s.std() if len(s) > 1 else 0.0
        if sd > 0:
            out += wi * (s - s.mean()) / sd
    return out


def rr_of(order_keys, key):
    h = np.where(order_keys[:25] == key)[0]
    return 1.0 / (h[0] + 1) if len(h) else 0.0


# ---------------------------------------------------------------- model and loss
def nce_loss(zs, zm, pos_struct, col_struct, scale, both=True):
    """zs [B, d] spectra, zm [C, d] molecules (C >= B, column i = anchor i's molecule), structures as numpy ids; scale = 1/temperature"""
    import torch

    B = zs.shape[0]
    logits = scale * zs.float() @ zm.float().T
    mask = torch.as_tensor(
        false_negative_mask(pos_struct, col_struct), device=logits.device
    )
    logits = logits.masked_fill(mask, float("-inf"))
    tgt = torch.arange(B, device=logits.device)
    loss = torch.nn.functional.cross_entropy(logits, tgt)
    if both:
        loss = 0.5 * (
            loss + torch.nn.functional.cross_entropy(logits[:, :B].T, tgt)
        )  # the B x B block's mask is symmetric
    return loss


def build(d, layers, heads, emb, nbits, hidden=1024):
    import torch, torch.nn as nn

    class CLNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.spec = F.build_model(d, layers, heads, nbits=emb)
            s.mol = nn.Sequential(
                nn.Linear(nbits, hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, emb),
            )
            s.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        def spectra(s, *x):
            return nn.functional.normalize(s.spec(*x).float(), dim=-1)

        def molecules(s, bits):
            return nn.functional.normalize(s.mol(bits).float(), dim=-1)

        def scale(s):
            return s.logit_scale.clamp(max=math.log(100.0)).exp()

    return CLNet()


# ---------------------------------------------------------------- train
def train(a):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    out = f"{D}/fp/{a.tag}"
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(f"{out}/args.json", "w"))
    check_cv_files(a.fp)
    data = F.Data(work=D, limit=a.limit, fp=a.fp, all_structs=a.all)
    nbits = data.FP.shape[1] * 8
    pool = neg_pool(data)
    pool_mass = data.st.mass.values[pool]
    smass = data.st.mass.values
    print(
        f"train {len(data.train_idx)} spectra, val {len(data.val_idx)}, negative pool {len(pool)} structures, device {dev}",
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
    model = build(a.d, a.layers, a.heads, a.emb, nbits).to(dev)
    groups = [
        dict(
            params=[
                p for n, p in model.named_parameters() if n != "logit_scale"
            ],
            weight_decay=0.01,
        ),
        dict(params=[model.logit_scale], weight_decay=0.0),
    ]
    if a.fast:  # tools/fastdata.py
        import fastdata as FD

        FD.setup()
        GA = FD.GpuArrays(data, dev)
        opt = FD.adamw(groups, a.lr)
    else:
        opt = torch.optim.AdamW(groups, lr=a.lr)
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
    T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)

    if a.negdb:  # 11-16 H-CL2: negatives from the v2 candidate DB, as tools/fprank.py draws them
        import cv2 as V2, fprank as R2

        db = V2.load_db(D)
        k2r = {k: i for i, k in enumerate(db["key"].tolist())}
        st2db = np.array(
            [k2r[str(k).split("#")[0]] for k in data.st.ik14c.values], np.int64
        )
        okn = (
            np.ones(len(db["key"]), bool)
            if a.all
            else R2.allowed_rows(data, db)
        )
        NS = R2.NegSampler(db["mass"], okn, a.k, seed=0)
        DBFP = torch.as_tensor(db["fp"], device=dev)
        sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
        print(
            f"negatives from the v2 DB: {int(okn.sum())} of {len(okn)} structures",
            flush=True,
        )

    def step_loss(idx, rng):
        x = GA.batch(idx) if a.fast else data.batch(idx, dev)[0]
        if a.negdb:
            ps = st2db[data.struct[idx]]
            cols = np.concatenate([ps, NS.draw(ps).ravel()])
            bits = (
                (
                    (
                        DBFP[torch.as_tensor(cols, device=dev)].unsqueeze(-1)
                        >> sh
                    )
                    & 1
                )
                .flatten(-2)
                .float()
            )
        else:
            ps = data.struct[idx]
            neg = hard_negatives(smass[ps], pool_mass, pool, a.k, rng).ravel()
            cols = np.concatenate([ps, neg])
            bits = T(data.bits(cols))
        with torch.autocast(**amp):
            zs = model.spectra(*x)
            zm = model.molecules(bits)
        return nce_loss(zs, zm, ps, cols, model.scale())

    rng = np.random.default_rng(0)
    t0 = time.time()
    step = 0
    hist = []
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(base)
        tot = 0.0
        for idx in (
            FD.bucketed(perm, GA.npk, a.bs, rng)
            if a.fast
            else [perm[i : i + a.bs] for i in range(0, len(perm), a.bs)]
        ):
            idx = np.sort(idx)
            loss = step_loss(idx, rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            step += 1
            if step % 500 == 0:
                print(
                    f"  step {step}/{steps} loss {loss.item():.4f} scale {model.scale().item():.1f} {time.time() - t0:.0f} s",
                    flush=True,
                )
        model.eval()
        vr = np.random.default_rng(1)
        vt = 0.0
        vn = 0
        with torch.no_grad():
            for i in range(0, len(data.val_idx), a.bs):
                idx = data.val_idx[i : i + a.bs]
                vt += step_loss(idx, vr).item() * len(idx)
                vn += len(idx)
        hist.append(dict(epoch=ep, train=tot / len(perm), val=vt / max(vn, 1)))
        print(
            f"epoch {ep}: train {tot / len(perm):.4f} val {vt / max(vn, 1):.4f} {time.time() - t0:.0f} s",
            flush=True,
        )
        torch.save(
            dict(model=model.state_dict(), args=vars(a), hist=hist),
            f"{out}/model.pt.tmp",
        )
        os.replace(f"{out}/model.pt.tmp", f"{out}/model.pt")
    res = score_queries(model, data, dev, out, amp, a.tag)
    res.update(hist=hist, minutes=(time.time() - t0) / 60, args=vars(a))
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "hist"}))


# ---------------------------------------------------------------- queries: embeddings, candidates, scores
def query_arrays(data, name, work=None):
    """-> (inputs as numpy tuple for the spectrum tower, mol [n], key [n], M [n], ok [n]) with the hidden test's m/z correction on positive mode"""
    work = work or D
    if name in ("A", "B"):
        q = data.queries[name]
        rows = q.row.values
        mode = data.mode[rows]
        pos = mode == 0
        M = data.M[rows].copy()
        M[pos] -= F.MCORR
        mz = data.MZ[rows].copy()
        mz[pos] = np.where(mz[pos] > 0, mz[pos] - F.MCORR, 0)
        return (
            (
                mz,
                data.IT[rows],
                M,
                data.adduct[rows],
                mode,
                data.instr[rows],
                data.ce[rows],
            ),
            q.mol.values.astype(str),
            q.ik14c.values.astype(str),
            M,
            np.isfinite(M),
        )
    z = np.load(f"{work}/cv/queries_C.npz", allow_pickle=False)
    pos = z["mode"] == 0
    M = F.neutral_masses(z["prec"].astype(np.float64), z["adduct"]).astype(
        np.float32
    )
    M[pos] -= F.MCORR
    mz = z["mz"].copy()
    mz[pos] = np.where(mz[pos] > 0, mz[pos] - F.MCORR, 0)
    return (
        (
            mz,
            z["it"],
            M,
            z["adduct"],
            z["mode"],
            np.zeros(len(M), np.int8),
            z["ce"],
        ),
        z["mol"],
        z["ik14c"],
        M,
        np.isfinite(M),
    )


def embed_structs(model, FP, dev, amp, bs=8192):
    import torch

    out = np.zeros((len(FP), model.mol[-1].out_features), np.float32)
    with torch.no_grad():
        for i in range(0, len(FP), bs):
            b = torch.as_tensor(
                np.unpackbits(FP[i : i + bs], axis=1),
                dtype=torch.float32,
                device=dev,
            )
            with torch.autocast(**amp):
                out[i : i + bs] = model.molecules(b).cpu().numpy()
    return out


def score_queries(model, data, dev, out, amp, tag, work=None):
    import torch, pandas as pd

    work = work or D
    model.eval()
    res = {}
    fpn = json.load(open(f"{out}/args.json")).get("fp", "morgan2")
    keys = data.st.ik14c.values.astype(str)
    mass = data.st.mass.values
    E = embed_structs(model, data.FP, dev, amp)
    dbs = {"train": (keys, mass, E)}
    if check_cv_files(fpn, work):
        sc = pd.read_parquet(f"{work}/cv/structs_C.parquet")
        EC = embed_structs(
            model, np.load(f"{work}/cv/fp_C_{fpn}.npy"), dev, amp
        )
        dbs["C"] = (
            np.concatenate([keys, sc.ik14c.values.astype(str)]),
            np.concatenate([mass, sc.mass.values]),
            np.concatenate([E, EC]),
        )
    TT = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=dev)
    for name in [n for n in ("A", "B", "C") if n != "C" or "C" in dbs]:
        kk, mm, EE = dbs["C" if name == "C" else "train"]
        order = np.argsort(mm)
        ms = mm[order]  # fpmodel's call: the same tie order
        x, mol, key, M, ok = query_arrays(data, name, work)
        Z = np.full((len(M), EE.shape[1]), np.nan, np.float32)
        with torch.no_grad():
            idx = np.where(ok)[0]
            for i in range(0, len(idx), 512):
                ii = idx[i : i + 512]
                xb = (
                    TT(x[0][ii]),
                    TT(x[1][ii]),
                    TT(x[2][ii]),
                    TT(x[3][ii].astype(np.int64), torch.long),
                    TT(x[4][ii].astype(np.int64), torch.long),
                    TT(x[5][ii].astype(np.int64), torch.long),
                    TT(x[6][ii]),
                )
                with torch.autocast(**amp):
                    Z[ii] = model.spectra(*xb).cpu().numpy()
        um = np.unique(mol)
        off = [0]
        rows = []
        scores = []
        rr = []
        mk = []
        mmass = []
        for m in um:
            sel = mol == m
            k = key[sel][0]
            mk.append(k)
            good = sel & ok
            if not good.any():
                mmass.append(np.nan)
                off.append(off[-1])
                rr.append(0.0)
                continue
            Mm = float(np.nanmedian(M[good]))
            mmass.append(Mm)
            q = Z[good].mean(0)
            q /= max(np.linalg.norm(q), 1e-9)
            tol = max(Mm * 10e-6, 0.003)
            a, b = np.searchsorted(ms, [Mm - tol, Mm + tol])
            cand = order[a:b]
            s = EE[cand] @ q
            o = np.argsort(-s, kind="stable")
            rows.append(cand)
            scores.append(s.astype(np.float32))
            off.append(off[-1] + len(cand))
            rr.append(rr_of(kk[cand[o]], k))
        np.savez(
            f"{out}/cand_{name}.npz",
            mol=um.astype(str),
            key=np.array(mk, dtype=str),
            mass=np.array(mmass),
            off=np.array(off, np.int64),
            row=np.concatenate(rows).astype(np.int32)
            if rows
            else np.zeros(0, np.int32),
            score=np.concatenate(scores)
            if scores
            else np.zeros(0, np.float32),
        )
        df = pd.DataFrame({"mol": um, "rr": rr})
        os.makedirs("oof", exist_ok=True)
        df.to_parquet(f"oof/fp_{tag}_{name}_S2.parquet", index=False)
        rng = np.random.default_rng(0)
        v = df.rr.values
        se = float(
            np.std(
                [
                    v[rng.integers(0, len(v), len(v))].mean()
                    for _ in range(1000)
                ]
            )
        )
        res[f"{name}_S2"] = dict(
            mrr=float(v.mean()),
            se=se,
            hit1=float((v == 1).mean()),
            hit25=float((v > 0).mean()),
            n=len(v),
        )
        print(
            f"{tag} {name}-S2: MRR {v.mean():.4f} (SE {se:.4f}) hit@1 {(v == 1).mean():.3f} hit@25 {(v > 0).mean():.3f}",
            flush=True,
        )
    return res


# ---------------------------------------------------------------- fusion with a fingerprint model, from saved files
def fused_rr(fp_tag, cl_tag, name, work=None, w=(1.0, 1.0)):
    """per molecule: the reciprocal rank of the fingerprint log-likelihood, of the cosine, and of their z fusion, over the cosine model's
    saved candidates (the same window and DB as the fingerprint model's)"""
    import pandas as pd

    work = work or D
    try:
        fpn = json.load(open(f"{work}/fp/{fp_tag}/args.json")).get(
            "fp", "morgan2"
        )
    except (OSError, ValueError):
        fpn = "morgan2"
    st = pd.read_parquet(f"{work}/structs.parquet")
    keys = st.ik14c.values.astype(str)
    FP = np.load(f"{work}/{F.FPFILES[fpn]}")
    if name == "C":
        keys = np.concatenate(
            [
                keys,
                pd.read_parquet(
                    f"{work}/cv/structs_C.parquet"
                ).ik14c.values.astype(str),
            ]
        )
        FP = np.concatenate([FP, np.load(f"{work}/cv/fp_C_{fpn}.npy")])
    c = np.load(f"{work}/fp/{cl_tag}/cand_{name}.npz", allow_pickle=False)
    p = np.load(f"{work}/fp/{fp_tag}/pred_{name}.npz", allow_pickle=False)
    prob = dict(zip(p["mol"], p["prob"]))
    out = []
    off = c["off"]
    row = c["row"]
    score = c["score"]
    for i, (m, k) in enumerate(zip(c["mol"], c["key"])):
        cand = row[off[i] : off[i + 1]]
        s_cl = score[off[i] : off[i + 1]]
        if len(cand) == 0 or m not in prob:
            out.append((m, 0.0, 0.0, 0.0))
            continue
        s_fp = F.loglik_scores(
            prob[m], np.unpackbits(FP[cand], axis=1).astype(np.float32)
        )
        kc = keys[cand]
        fz = np.round(
            zfuse([s_fp, s_cl], list(w)), 9
        )  # a tie of the fusion (2 candidates that disagree) goes to the fp model
        r = [
            rr_of(kc[np.argsort(-s_fp, kind="stable")], k),
            rr_of(kc[np.argsort(-s_cl, kind="stable")], k),
            rr_of(kc[np.lexsort((-s_fp, -fz))], k),
        ]
        out.append((m, *r))
    return pd.DataFrame(out, columns=["mol", "rr_fp", "rr_cl", "rr_fuse"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "score", "fuse"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fp", choices=sorted(F.FPFILES), default="morgan2")
    ap.add_argument("--tims_w", type=int, default=1)
    ap.add_argument(
        "--all",
        action="store_true",
        help="train on every structure, the CV queries' too (the model for the test; never judged)",
    )
    ap.add_argument("--fp_tag", default=None)
    ap.add_argument(
        "--negdb",
        action="store_true",
        help="H-CL2: negatives from the v2 candidate DB (work/pool/db_v2.npz)",
    )
    ap.add_argument(
        "--fast",
        action="store_true",
        help="tools/fastdata.py: GPU-resident arrays, length-bucketed trimmed batches, fused AdamW, TF32",
    )
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a)
    elif a.cmd == "score":
        score_saved(a.tag)
    else:
        if not a.fp_tag:
            ap.error("fuse needs --fp_tag")
        done = 0
        for name in ("A", "B", "C"):
            miss = [
                f
                for f in (
                    f"{D}/fp/{a.tag}/cand_{name}.npz",
                    f"{D}/fp/{a.fp_tag}/pred_{name}.npz",
                )
                if not os.path.exists(f)
            ]
            if miss:
                print(f"{name}: skipped, missing {miss}")
                continue
            df = fused_rr(a.fp_tag, a.tag, name)
            os.makedirs("oof", exist_ok=True)
            df.to_parquet(
                f"oof/fuse_{a.fp_tag}__{a.tag}_{name}_S2.parquet", index=False
            )
            df[["mol"]].assign(rr=df.rr_fuse).to_parquet(
                f"oof/fp_fuse_{a.fp_tag}__{a.tag}_{name}_S2.parquet",
                index=False,
            )
            done += 1
            print(
                f"{name}-S2: fp {df.rr_fp.mean():.4f} cl {df.rr_cl.mean():.4f} fuse {df.rr_fuse.mean():.4f} (n {len(df)})"
            )
        if not done:
            sys.exit(1)


def score_saved(tag):
    """a saved model scored again (11-16 review: a crash in scoring must not cost the training)"""
    import torch

    out = f"{D}/fp/{tag}"
    ck = torch.load(f"{out}/model.pt", map_location="cpu", weights_only=False)
    g = ck["args"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = F.Data(
        work=D, fp=g.get("fp", "morgan2"), all_structs=g.get("all", False)
    )
    model = build(
        g["d"], g["layers"], g["heads"], g["emb"], data.FP.shape[1] * 8
    ).to(dev)
    model.load_state_dict(ck["model"])
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    res = score_queries(model, data, dev, out, amp, tag)
    r = (
        json.load(open(f"{out}/result.json"))
        if os.path.exists(f"{out}/result.json")
        else {}
    )
    r.update(res)
    r.setdefault("hist", ck.get("hist", []))
    json.dump(r, open(f"{out}/result.json", "w"), indent=1)
    print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main()
