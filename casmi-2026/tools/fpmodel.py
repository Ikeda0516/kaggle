#!/usr/bin/env python3
"""Spectrum -> molecular fingerprint models for CASMI (11-16; Trust CV v1 in PLAN.md, the class-2 scene S2 where a structure is in the
structure DB but has no library spectrum, so candidates must be ranked by what the spectrum says about the structure).
Model: a peak-set transformer.
  - each peak: sinusoidal features of its m/z and of the neutral loss (precursor neutral mass - m/z), plus intensity;
  - a [CLS] token from the precursor neutral mass, adduct, ionization mode, instrument family and collision energy;
  - output: logits of the 2048-bit Morgan fingerprint (radius 2); loss: BCE.
Training data: every train spectrum with a known adduct and >= 1 peak, EXCEPT the structures of the CV query sets A and B (work/cv/queries_*),
so their scores are honest for S2. 2% of the remaining structures (by a hash of the key) are the validation set.
After training:
  - molecule predictions for A and B (the mean probability over a molecule's spectra; positive-mode precursors corrected by -0.000548 Da,
    host D 748882) -> work/fp/<tag>/pred_{A,B}.npz;
  - the S2 ranking: candidates = structures within max(10 ppm, 0.003 Da) of the molecule's neutral mass, ordered by the Bernoulli
    log-likelihood of their bits -> oof/fp_<tag>_{A,B}_S2.parquet and the MRR in work/fp/<tag>/result.json.
  fpmodel.py train --tag T [--d 256 --layers 4 --epochs 8 --bs 512 --lr 3e-4 --fp morgan2|morgan3_4096 --tims_w 1 --limit N]
  fpmodel.py eval --tag T          (only the S2 ranking from saved predictions)
Data (work/): specs64.npz, train_meta.npz, structs.parquet, fp_morgan2.npy, cv/queries_{A,B}.parquet (exp/2026-11-16/prep_*.py).
Tests: tests/test_fpmodel.py."""

import argparse, hashlib, json, math, os, sys, time
import numpy as np

D = os.environ.get("CASMI_WORK", "/home/yuma/kg/casmi/work")
ADDUCT_LIST = [
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
]
LIBS = [
    "enveda-180",
    "pluskal_ms2",
    "riken",
    "gnps",
    "massbank",
    "mona",
    "spectraverse",
    "msdial",
    "drug_plus",
    "enveda-np-examples",
    "masaryk",
]
MCORR = 0.000548
FPFILES = {
    "morgan2": "fp_morgan2.npy",
    "morgan3_4096": "fp_morgan3_4096.npy",
}  # 11-16: --fp (exp/2026-11-16/prep_fp_meta.py, prep_fp3.py)


# ---------------------------------------------------------------- features (no torch needed)
def morgan_packed(smiles, nbits=2048, radius=2):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    out = np.zeros(nbits, np.uint8)
    if m is not None:
        fp = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nbits
        ).GetFingerprintAsNumPy(m)
        out[:] = fp > 0
    return np.packbits(out)


def adduct_ids(adducts):
    idx = {a: i for i, a in enumerate(ADDUCT_LIST)}
    return np.array([idx.get(a, -1) for a in adducts], np.int8)


def instr_family(instruments):
    out = []
    for s in instruments:
        s = s.lower() if isinstance(s, str) else ""  # null in train is NaN
        out.append(
            0
            if "tims" in s
            else 1
            if "tof" in s
            else 2
            if any(
                x in s for x in ("orbitrap", "ft", "q exactive", "exploris")
            )
            else 3
        )
    return np.array(out, np.int8)


def neutral_masses(prec, adduct_id):
    sys.path.insert(0, os.path.dirname(__file__))
    import libsearch as LS

    shift = np.array([LS.ADDUCTS[a][0] for a in ADDUCT_LIST] + [np.nan])
    mult = np.array([LS.ADDUCTS[a][1] for a in ADDUCT_LIST] + [1])
    a = np.where(adduct_id < 0, len(ADDUCT_LIST), adduct_id)
    return (prec - shift[a]) / mult[a]


def val_struct(keys, frac=0.02):
    return np.array(
        [
            int(hashlib.md5(k.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            < frac
            for k in keys
        ]
    )


def loglik_scores(prob, bits):
    """prob [nbits] in (0,1); bits [n, nbits] 0/1 -> [n] Bernoulli log-likelihood"""
    p = np.clip(prob.astype(np.float64), 1e-4, 1 - 1e-4)
    return bits @ np.log(p) + (1 - bits) @ np.log(1 - p)


def rank_s2(
    prob, M, masses_sorted, order, cand_bits_fn, ppm=10.0, abs_da=0.003, top=25
):
    tol = max(M * ppm * 1e-6, abs_da)
    a, b = np.searchsorted(masses_sorted, [M - tol, M + tol])
    cand = order[a:b]
    if len(cand) == 0:
        return cand
    s = loglik_scores(prob, cand_bits_fn(cand))
    return cand[np.argsort(-s, kind="stable")][:top]


# ---------------------------------------------------------------- model
def build_model(d=256, layers=4, heads=8, nbits=2048, nfreq=32, drop=0.1):
    import torch, torch.nn as nn

    class FPNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.register_buffer(
                "freq",
                2
                * math.pi
                / torch.logspace(math.log10(0.01), math.log10(1000.0), nfreq),
            )
            s.peak = nn.Linear(4 * nfreq + 2, d)
            s.mass = nn.Linear(2 * nfreq, d)
            s.add = nn.Embedding(len(ADDUCT_LIST) + 1, d)
            s.mode = nn.Embedding(2, d)
            s.inst = nn.Embedding(4, d)
            s.ce = nn.Linear(2, d)
            layer = nn.TransformerEncoderLayer(
                d, heads, 4 * d, drop, batch_first=True, norm_first=True
            )
            s.enc = nn.TransformerEncoder(
                layer, layers, enable_nested_tensor=False
            )
            s.head = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, 2 * d),
                nn.GELU(),
                nn.Linear(2 * d, nbits),
            )

        def sincos(s, x):
            a = x[..., None] * s.freq
            return torch.cat([torch.sin(a), torch.cos(a)], -1)

        def forward(s, mz, it, M, adduct, mode, inst, ce):
            pad = it <= 0
            pk = torch.cat(
                [
                    s.sincos(mz),
                    s.sincos(M[:, None] - mz),
                    it[..., None],
                    torch.log(it.clamp_min(1e-4))[..., None],
                ],
                -1,
            )
            x = s.peak(pk)
            cen = torch.nan_to_num(ce, nan=0.0) / 50.0
            cem = torch.isnan(ce).float()
            aid = torch.where(
                adduct < 0, torch.full_like(adduct, len(ADDUCT_LIST)), adduct
            )  # unknown adduct -> its own row
            cls = (
                s.mass(s.sincos(M))
                + s.add(aid)
                + s.mode(mode)
                + s.inst(inst)
                + s.ce(torch.stack([cen, cem], -1))
            )
            x = torch.cat([cls[:, None], x], 1)
            pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
            return s.head(s.enc(x, src_key_padding_mask=pad)[:, 0])

    return FPNet()


# ---------------------------------------------------------------- data
class Data:
    def __init__(s, work=None, limit=None, fp="morgan2", all_structs=False):
        import pandas as pd

        work = work or D
        Z = np.load(f"{work}/specs64.npz")
        s.MZ, s.IT, s.PREC = Z["mz"], Z["it"], Z["prec"]
        s.npk = Z["npk"]
        m = np.load(f"{work}/train_meta.npz")
        s.struct, s.adduct, s.mode, s.instr, s.ce = (
            m["struct"],
            m["adduct"],
            m["mode"],
            m["instr"],
            m["ce"],
        )
        s.st = pd.read_parquet(f"{work}/structs.parquet")
        s.FP = np.load(f"{work}/{FPFILES[fp]}")
        s.M = neutral_masses(s.PREC.astype(np.float64), s.adduct).astype(
            np.float32
        )
        q = [
            pd.read_parquet(f"{work}/cv/queries_{x}.parquet")
            for x in ("A", "B")
        ]
        s.queries = {"A": q[0], "B": q[1]}
        excl = (
            set() if all_structs else set(q[0].ik14c) | set(q[1].ik14c)
        )  # --all: the model for the test (its CV numbers are leaky)
        key = s.st.ik14c.values
        ex_struct = np.isin(key, list(excl))
        va_struct = val_struct(key) & ~ex_struct
        ok = (
            (s.adduct >= 0)
            & (s.npk > 0)
            & np.isfinite(s.M)
            & ~ex_struct[s.struct]
        )
        s.train_idx = np.where(ok & ~va_struct[s.struct])[0]
        s.val_idx = np.where(ok & va_struct[s.struct])[0]
        if limit:
            rng = np.random.default_rng(0)
            s.train_idx = rng.choice(
                s.train_idx, min(limit, len(s.train_idx)), replace=False
            )
            s.val_idx = s.val_idx[: max(1, limit // 50)]
        s.order = np.argsort(s.st.mass.values)
        s.msorted = s.st.mass.values[s.order]

    def bits(s, struct_rows):
        return np.unpackbits(s.FP[struct_rows], axis=1).astype(np.float32)

    def batch(s, idx, dev):
        import torch

        T = lambda a, dt=torch.float32: torch.as_tensor(
            a, dtype=dt, device=dev
        )
        return (
            T(s.MZ[idx]),
            T(s.IT[idx]),
            T(s.M[idx]),
            T(s.adduct[idx].astype(np.int64), torch.long),
            T(s.mode[idx].astype(np.int64), torch.long),
            T(s.instr[idx].astype(np.int64), torch.long),
            T(s.ce[idx]),
        ), T(s.bits(s.struct[idx]))


# ---------------------------------------------------------------- train / predict / eval
def train(a):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    out = f"{D}/fp/{a.tag}"
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(f"{out}/args.json", "w"))
    data = Data(limit=a.limit, fp=a.fp, all_structs=a.all)
    print(
        f"train {len(data.train_idx)} spectra, val {len(data.val_idx)}, device {dev}",
        flush=True,
    )
    a.nbits = data.FP.shape[1] * 8
    # 11-16 --tims_w W: each timsTOF training spectrum (the test's instrument family) appears W times an epoch
    base = (
        data.train_idx
        if a.tims_w <= 1
        else np.concatenate(
            [data.train_idx]
            + [data.train_idx[data.instr[data.train_idx] == 0]]
            * (a.tims_w - 1)
        )
    )
    model = build_model(a.d, a.layers, a.heads, a.nbits).to(dev)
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
    bce = torch.nn.BCEWithLogitsLoss()
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    rng = np.random.default_rng(0)
    t0 = time.time()
    step = 0
    hist = []
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(base)
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            x, y = data.batch(np.sort(perm[i : i + a.bs]), dev)
            with torch.autocast(**amp):
                loss = bce(model(*x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            step += 1
            if step % 500 == 0:
                print(
                    f"  step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f} s",
                    flush=True,
                )
        vl = evaluate_loss(model, data, dev, a.bs, amp)
        hist.append(dict(epoch=ep, train=tot / len(perm), val=vl))
        print(
            f"epoch {ep}: train {tot / len(perm):.4f} val {vl:.4f} {time.time() - t0:.0f} s",
            flush=True,
        )
        torch.save(
            dict(model=model.state_dict(), args=vars(a), hist=hist),
            f"{out}/model.pt.tmp",
        )
        os.replace(
            f"{out}/model.pt.tmp", f"{out}/model.pt"
        )  # 11-16 review: atomic
    predict_queries(model, data, dev, out, amp)
    res = eval_s2(a.tag, data)
    res.update(hist=hist, minutes=(time.time() - t0) / 60, args=vars(a))
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "hist"}))


def evaluate_loss(model, data, dev, bs, amp):
    import torch

    model.eval()
    tot = 0.0
    n = 0
    bce = torch.nn.BCEWithLogitsLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(data.val_idx), bs):
            x, y = data.batch(data.val_idx[i : i + bs], dev)
            with torch.autocast(**amp):
                tot += bce(model(*x).float(), y).item() / y.shape[1]
                n += len(y)
    return tot / max(n, 1)


def predict_queries(model, data, dev, out, amp):
    import torch

    model.eval()
    for name, q in data.queries.items():
        # positive mode: the hidden test's m/z correction (host, D 748882) on the precursor and the fragments (11-16 review: both);
        # spectra whose adduct gives no neutral mass are left out (a molecule with none keeps mass nan and scores 0)
        rows = q.row.values
        pos = data.mode[rows] == 0
        M = data.M[rows].copy()
        M[pos] -= MCORR
        mols_all = q.mol.values
        ok = np.isfinite(M)
        P = np.full((len(rows), data.FP.shape[1] * 8), np.nan, np.float32)
        with torch.no_grad():
            idx = np.where(ok)[0]
            for i in range(0, len(idx), 512):
                ii = idx[i : i + 512]
                r = rows[ii]
                x, _ = data.batch(r, dev)
                x = list(x)
                mz = data.MZ[r].copy()
                mz[pos[ii]] = np.where(mz[pos[ii]] > 0, mz[pos[ii]] - MCORR, 0)
                x[0] = torch.as_tensor(mz, device=dev)
                x[2] = torch.as_tensor(M[ii], device=dev)
                with torch.autocast(**amp):
                    P[ii] = torch.sigmoid(model(*x).float()).cpu().numpy()
        um = np.unique(mols_all)
        mp = np.stack(
            [
                np.nanmean(P[mols_all == m], 0)
                if ok[mols_all == m].any()
                else np.full(P.shape[1], 0.5, np.float32)
                for m in um
            ]
        )
        mm = np.array(
            [
                np.nanmedian(M[mols_all == m])
                if ok[mols_all == m].any()
                else np.nan
                for m in um
            ]
        )
        key = np.array([q.ik14c.values[mols_all == m][0] for m in um])
        # 11-16 review: float32 (float16 rounds confident bits), plain string arrays (loaded without pickle)
        np.savez(
            f"{out}/pred_{name}.npz",
            mol=um.astype(str),
            key=key.astype(str),
            mass=mm,
            prob=mp.astype(np.float32),
        )
    predict_c(model, data, dev, out, amp)


def predict_c(model, data, dev, out, amp, work=None):
    """11-16 Trust CV v1 query set C (exp/2026-11-16/build_c.py: Enveda-180 Zenodo structures not in train, timsTOF): its own arrays"""
    import torch

    work = work or D
    f = f"{work}/cv/queries_C.npz"
    if not os.path.exists(f):
        return
    z = np.load(f, allow_pickle=False)
    pos = z["mode"] == 0
    M = neutral_masses(z["prec"].astype(np.float64), z["adduct"]).astype(
        np.float32
    )
    M[pos] -= MCORR
    MZ = z["mz"].copy()
    MZ[pos] = np.where(MZ[pos] > 0, MZ[pos] - MCORR, 0)
    ok = np.isfinite(M)
    P = np.full((len(M), data.FP.shape[1] * 8), np.nan, np.float32)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
    with torch.no_grad():
        idx = np.where(ok)[0]
        for i in range(0, len(idx), 512):
            ii = idx[i : i + 512]
            x = (
                T(MZ[ii]),
                T(z["it"][ii]),
                T(M[ii]),
                T(z["adduct"][ii].astype(np.int64), torch.long),
                T(z["mode"][ii].astype(np.int64), torch.long),
                T(np.zeros(len(ii), np.int64), torch.long),
                T(z["ce"][ii]),
            )
            with torch.autocast(**amp):
                P[ii] = torch.sigmoid(model(*x).float()).cpu().numpy()
    mols = z["mol"]
    um = np.unique(mols)
    mp = np.stack(
        [
            np.nanmean(P[mols == m], 0)
            if ok[mols == m].any()
            else np.full(P.shape[1], 0.5, np.float32)
            for m in um
        ]
    )
    mm = np.array(
        [
            np.nanmedian(M[mols == m]) if ok[mols == m].any() else np.nan
            for m in um
        ]
    )
    key = np.array([z["ik14c"][mols == m][0] for m in um])
    np.savez(
        f"{out}/pred_C.npz",
        mol=um.astype(str),
        key=key.astype(str),
        mass=mm,
        prob=mp.astype(np.float32),
    )


def eval_s2(tag, data=None, work=None):
    import pandas as pd

    work = work or D
    try:
        fpn = json.load(open(f"{work}/fp/{tag}/args.json")).get(
            "fp", "morgan2"
        )
    except (OSError, ValueError):
        fpn = "morgan2"
    if data is None:

        class _D:
            pass

        data = _D()
        data.st = pd.read_parquet(f"{work}/structs.parquet")
        data.FP = np.load(f"{work}/{FPFILES[fpn]}")
        data.order = np.argsort(data.st.mass.values)
        data.msorted = data.st.mass.values[data.order]
        data.bits = lambda rows: np.unpackbits(data.FP[rows], axis=1).astype(
            np.float32
        )
    keys = data.st.ik14c.values
    res = {}
    # 11-16: C's structures are not train structures; when C is scored they join the candidate DB (S2: known structure, no spectra)
    db = {"train": (keys, data.msorted, data.order, data.bits)}
    if os.path.exists(f"{work}/fp/{tag}/pred_C.npz") and os.path.exists(
        f"{work}/cv/structs_C.parquet"
    ):
        sc = pd.read_parquet(f"{work}/cv/structs_C.parquet")
        FPC = np.load(f"{work}/cv/fp_C_{fpn}.npy")
        k2 = np.concatenate([keys, sc.ik14c.values])
        m2 = np.concatenate([data.st.mass.values, sc.mass.values])
        o2 = np.argsort(m2)
        FP2 = np.concatenate([data.FP, FPC])
        db["C"] = (
            k2,
            m2[o2],
            o2,
            lambda rows: np.unpackbits(FP2[rows], axis=1).astype(np.float32),
        )
    for name in [
        n
        for n in ("A", "B", "C")
        if os.path.exists(f"{work}/fp/{tag}/pred_{n}.npz")
        and (n != "C" or "C" in db)
    ]:
        kk, ms, oo, bf = db["C" if name == "C" else "train"]
        z = np.load(f"{work}/fp/{tag}/pred_{name}.npz", allow_pickle=False)
        rr = []
        for m, k, M, p in zip(z["mol"], z["key"], z["mass"], z["prob"]):
            r = (
                rank_s2(p.astype(np.float32), float(M), ms, oo, bf)
                if np.isfinite(M)
                else np.zeros(0, int)
            )
            h = np.where(kk[r] == k)[0]
            rr.append(1.0 / (h[0] + 1) if len(h) else 0.0)
        df = pd.DataFrame({"mol": z["mol"], "rr": rr})
        os.makedirs("oof", exist_ok=True)
        df.to_parquet(f"oof/fp_{tag}_{name}_S2.parquet", index=False)
        rng = np.random.default_rng(0)
        x = df.rr.values
        se = float(
            np.std(
                [
                    x[rng.integers(0, len(x), len(x))].mean()
                    for _ in range(1000)
                ]
            )
        )
        res[f"{name}_S2"] = dict(
            mrr=float(x.mean()),
            se=se,
            hit1=float((x == 1).mean()),
            hit25=float((x > 0).mean()),
            n=len(x),
        )
        print(
            f"{tag} {name}-S2: MRR {x.mean():.4f} (SE {se:.4f}) hit@1 {(x == 1).mean():.3f} hit@25 {(x > 0).mean():.3f}",
            flush=True,
        )
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "eval", "predict_c"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--nbits", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fp", choices=sorted(FPFILES), default="morgan2")
    ap.add_argument("--tims_w", type=int, default=1)
    ap.add_argument(
        "--all",
        action="store_true",
        help="train on every structure, the CV queries' too (the model for the test; never judged)",
    )
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a)
    elif a.cmd == "predict_c":
        predict_c_saved(a.tag)
    else:
        json.dump(eval_s2(a.tag), sys.stdout, indent=1)


def predict_c_saved(tag):
    """11-16: query set C for a model trained before C existed (loads work/fp/<tag>/model.pt), then the S2 scores again"""
    import torch

    out = f"{D}/fp/{tag}"
    ck = torch.load(f"{out}/model.pt", map_location="cpu", weights_only=False)
    g = ck["args"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class _D:
        pass

    data = _D()
    data.FP = np.load(f"{D}/{FPFILES[g.get('fp', 'morgan2')]}")
    model = build_model(
        g["d"], g["layers"], g["heads"], data.FP.shape[1] * 8
    ).to(dev)
    model.load_state_dict(ck["model"])
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    model.eval()
    predict_c(model, data, dev, out, amp)
    res = eval_s2(tag)
    r = (
        json.load(open(f"{out}/result.json"))
        if os.path.exists(f"{out}/result.json")
        else {}
    )
    r.update(res)
    json.dump(r, open(f"{out}/result.json", "w"), indent=1)
    print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main()
