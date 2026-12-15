"""11-21 H-TRAINRET2: the train-spectrum retrieval overlay that gloriachen0816/casmi26-0510-trainret INTENDED (its def _insert is swallowed
by a comment, so on Kaggle it never runs). Our own code, same constants. usage: trainret2.py TRAIN TEST SUB_IN SUB_OUT"""

import sys, json, time, numpy as np, pandas as pd, pyarrow.parquet as pq

CAP, BINS = 40, 200001


def insert(smis, new, idx):
    if not new or new in smis:
        return smis
    smis = list(smis)
    smis.insert(max(0, min(idx, len(smis))), new)
    return smis[:25]


def index(tp):
    pf = pq.ParquetFile(tp)
    n = pf.metadata.num_rows
    MZ = np.zeros((n, CAP), np.int32)
    W = np.zeros((n, CAP), np.float32)
    PREC = np.zeros(n, np.float32)
    MODE = np.zeros(n, np.int8)
    SIDX = np.zeros(n, np.int32)
    smi_list, s2i, pos = [], {}, 0
    for b in pf.iter_batches(
        batch_size=65536,
        columns=[
            "precursor_mz",
            "ionization_mode",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "normalized_smiles",
        ],
    ):
        d = b.to_pydict()
        for j in range(len(d["precursor_mz"])):
            prec, smi = d["precursor_mz"][j], d["normalized_smiles"][j]
            if prec is None or smi is None:
                continue
            mz = np.asarray(d["ms2_mzs"][j] or [], np.float64)
            it = np.asarray(
                d["ms2_normalized_intensities"][j] or [], np.float64
            )
            if len(mz) == 0 or len(mz) != len(it):
                continue
            k = (mz > 0) & (it > 0) & (mz <= prec + 0.5)
            mz, it = mz[k], it[k]
            if len(mz) < 3:
                continue
            o = np.argsort(-it)[:CAP]
            b_ = np.clip(np.round(mz[o] * 100).astype(np.int32), 0, BINS - 1)
            if smi not in s2i:
                s2i[smi] = len(smi_list)
                smi_list.append(smi)
            MZ[pos, : len(o)] = b_
            W[pos, : len(o)] = np.sqrt(it[o])
            PREC[pos] = prec
            MODE[pos] = (
                1 if "pos" in str(d["ionization_mode"][j]).lower() else -1
            )
            SIDX[pos] = s2i[smi]
            pos += 1
    MZ, W, PREC, MODE, SIDX = (
        MZ[:pos],
        W[:pos],
        PREC[:pos],
        MODE[:pos],
        SIDX[:pos],
    )
    RN = np.linalg.norm(W, axis=1) + 1e-9
    o = np.argsort(PREC, kind="stable")
    return dict(
        MZ=MZ[o], W=W[o], PREC=PREC[o], MODE=MODE[o], SIDX=SIDX[o], RN=RN[o]
    ), smi_list


def hits(I, smi_list, spectra):
    best = {}
    for qmz, qit, qprec, qmode in spectra:
        tol = qprec * 12e-6 + 0.003
        lo, hi = np.searchsorted(I["PREC"], [qprec - tol, qprec + tol])
        if hi <= lo:
            continue
        qmap = np.zeros(BINS, np.float32)
        np.maximum.at(
            qmap,
            np.clip(np.round(qmz * 100).astype(np.int32), 0, BINS - 1),
            np.sqrt(qit),
        )
        qn = float(np.linalg.norm(qmap)) + 1e-9
        sl = slice(lo, hi)
        keep = I["MODE"][sl] == qmode
        if not keep.any():
            continue
        R, Wt, Rn, S = (
            I["MZ"][sl][keep],
            I["W"][sl][keep],
            I["RN"][sl][keep],
            I["SIDX"][sl][keep],
        )
        m = qmap[R] * (R > 0)
        cos = (m * Wt).sum(1) / (Rn * qn + 1e-9)
        nm = (m > 0).sum(1)
        for ii in np.where((nm >= 6) & (cos >= 0.80))[0]:
            s = smi_list[int(S[ii])]
            c = float(cos[ii])
            if s not in best or c > best[s]:
                best[s] = c
    return best


def apply(L, best):
    for s, c in sorted(best.items(), key=lambda kv: -kv[1])[:3]:
        L = insert(L, s, 0 if c >= 0.97 else 1 if c >= 0.90 else 3)
    return L


def main(tp, testp, sin, sout):
    t0 = time.time()
    I, smi_list = index(tp)
    print(
        f"indexed {len(I['PREC'])} spectra, {len(smi_list)} structures, {time.time() - t0:.0f}s",
        flush=True,
    )
    te = pd.read_parquet(testp)
    Q = {}
    for r in te.itertuples(index=False):
        mz = np.asarray(r.ms2_mzs, np.float64)
        it = np.asarray(r.ms2_normalized_intensities, np.float64)
        prec = float(r.precursor_mz)
        k = (mz > 0) & (it > 0) & (mz <= prec + 0.5)
        if k.sum() < 3:
            continue
        Q.setdefault(str(r.molecule_id), []).append(
            (
                mz[k],
                it[k],
                prec,
                1 if "pos" in str(r.ionization_mode).lower() else -1,
            )
        )
    sub = pd.read_csv(sin, dtype=str, keep_default_na=False)
    out, nch, aud = [], 0, []
    for mid, s in zip(sub.molecule_id, sub.smiles):
        L = [x for x in s.split(";") if x]
        b = hits(I, smi_list, Q.get(mid, [])) if mid in Q else {}
        N = apply(L, b) if b else L
        nch += N != L
        out.append(";".join(N) if N else s)
        aud.append(
            dict(
                molecule_id=mid,
                n_hits=len(b),
                best=max(b.values()) if b else None,
            )
        )
    sub["smiles"] = out
    sub.to_csv(sout, index=False)
    pd.DataFrame(aud).to_parquet(sout + ".audit.parquet")
    print(
        f"changed {nch} of {len(sub)} lists, {time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    assert (
        insert(["a", "b", "c"], "x", 1) == ["a", "x", "b", "c"]
        and insert(["a", "b"], "a", 0) == ["a", "b"]
        and len(insert(list("abcdefghijklmnopqrstuvwxy"), "z", 0)) == 25
    )
    main(*sys.argv[1:5])
