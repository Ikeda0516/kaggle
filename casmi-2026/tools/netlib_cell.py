# ===== Ours (12-12, H-NET4): netprop_cell plus the library's analogs =====
# tools/netprop_cell.py with one more term inside the top 5: score = 1/rank + 2 * consensus(test neighbours) + 1 * consensus(analogs),
# analogs = the 5 closest library structures (train, MassBank, GNPS-full; greedy modified cosine >= 0.8, >= 6 matched peaks, same ion
# mode, neutral mass at least 0.5 Da apart: the same mass is the chain's own library match). Shielded lists stay as they are.
# Trust CV (PLAN.md H-NET4, exp/2026-12-12/netlib.py): hold +0.0005 +- 0.0004, all boxes +0.0008 +- 0.0006 (3 better, 0 worse), ev250 0.
# The library goes through in blocks; late in the session, or on any error in the search, the cell does exactly what netprop does.
import math as _math
import time as _time
from pathlib import Path as _Path

import numpy as _np

try:
    C  # the notebook passes netprop_cell in as C
except NameError:
    import netprop_cell as C

NL_TAU, NL_LAM, NL_TOP, NL_W, NL_SPECS, NL_MAX_S, NL_LATE_H = 0.8, 1.0, 5, 0.02, 400, 900, 8.4
_P = 1.00727646688
_SHIFT = {"[M+H]+": _P, "[M+NH4]+": 18.033823, "[M-H2O+H]+": _P - 18.010565, "[M-2H2O+H]+": _P - 36.021129, "[M+Na]+": 22.989218,
          "[M+K]+": 38.963158, "[M-H]-": -_P, "[M-H2O-H]-": -_P - 18.010565, "[M+CH2O2-H]-": 46.005479 - _P, "[M+Cl]-": 34.969402,
          "[M]+": -0.000549}


def neutral(pmz, adduct):
    return float(pmz) - _SHIFT[str(adduct)] if str(adduct) in _SHIFT else None


def pack(off, mz, it, pmz, k=60):
    """flat peaks with offsets -> (mz [n, k], w [n, k]) as netprop_cell.prep"""
    n = len(off) - 1
    row = _np.repeat(_np.arange(n), _np.diff(off))
    ok = (mz < pmz[row] - 0.5) & (it > 0)
    row, mz, it = row[ok], mz[ok], it[ok]
    o = _np.lexsort((-it, row))
    row, mz, it = row[o], mz[o], it[o]
    pos = _np.arange(len(row)) - _np.searchsorted(row, _np.arange(n))[row]
    ok = pos < k
    M, I = _np.zeros((n, k), _np.float32), _np.zeros((n, k), _np.float32)
    M[row[ok], pos[ok]], I[row[ok], pos[ok]] = mz[ok], _np.sqrt(it[ok])
    s = _np.linalg.norm(I, axis=1, keepdims=True)
    return M, _np.divide(I, s, out=_np.zeros_like(I), where=s > 0)


def _flat(col):
    a = col.combine_chunks()
    a = a.chunk(0) if hasattr(a, "chunk") else a
    off = _np.asarray(a.offsets)
    return off - off[0], _np.asarray(a.values, _np.float32)[off[0]:off[-1]]


def blocks(libs, drop=(), size=100_000):
    """(M, W, pmz, positive, key, smiles) of every library, a block at a time"""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(libs["train"]))
    cols = ["inchikey14", "normalized_smiles", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols + (["ingest_lib"] if drop else []))
        if drop:
            t = t.filter(_np.array([x not in drop for x in t.column("ingest_lib").to_pylist()]))
        if t.num_rows:
            off, mz = _flat(t.column("ms2_mzs"))
            p = t.column("precursor_mz").to_numpy().astype(float)
            yield (*pack(off, mz, _flat(t.column("ms2_normalized_intensities"))[1], p), p, t.column("ionization_mode").to_pylist(),
                   t.column("inchikey14").to_pylist(), t.column("normalized_smiles").to_pylist())
    t = pq.read_table(str(libs["mb"]), columns=["inchikey", "smiles", "ion_mode", "precursor_mz", "mzs", "intensities"])
    t = t.filter(pc.and_(pc.is_valid(t.column("precursor_mz")), pc.is_valid(t.column("mzs"))))
    off, mz = _flat(t.column("mzs"))
    p = t.column("precursor_mz").to_numpy().astype(float)
    yield (*pack(off, mz, _flat(t.column("intensities"))[1], p), p, t.column("ion_mode").to_pylist(),
           [str(x or "")[:14] for x in t.column("inchikey").to_pylist()], t.column("smiles").to_pylist())
    d = _Path(libs["gnps"])
    m = pq.read_table(d / "ext_meta.parquet", columns=["inchikey14", "normalized_smiles", "ionization_mode", "precursor_mz"]).to_pandas()
    mz, it = (_np.load(d / f, mmap_mode="r", allow_pickle=False) for f in ("ext_mz.npy", "ext_in.npy"))
    for i in range(0, len(m), size):
        x = m.iloc[i:i + size]
        p = x.precursor_mz.to_numpy(float)
        yield (*pack(_np.arange(len(x) + 1) * mz.shape[1], _np.asarray(mz[i:i + size], _np.float32).ravel(),
                     _np.asarray(it[i:i + size], _np.float32).ravel(), _np.nan_to_num(p)), p, x.ionization_mode.tolist(), x.inchikey14.tolist(),
               x.normalized_smiles.tolist())


def _device():
    import torch

    free = [(torch.cuda.mem_get_info(i)[0], i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    return f"cuda:{max(free)[1]}" if free and max(free)[0] > 3e9 else "cpu"


def analogs(libs, queries, mass, tau=NL_TAU, drop=(), dev=None, max_s=NL_MAX_S):
    """queries [(molecule, positive, prep())] -> {molecule: [(smiles, cosine)]}, the closest NL_TOP structures of another mass"""
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    t0, dev = _time.time(), dev or _device()
    queries = [q for q in queries if len(q[2][0]) >= C.NP_MIN_PEAKS]
    if not queries:
        return {}
    size = int((max(q[2][2] for q in queries) + 5) / NL_W) + 3  # the last cell is always empty

    def table(mz, w):
        t = torch.zeros(size, device=dev)
        b = torch.as_tensor(_np.floor(mz / NL_W).astype(_np.int64), device=dev)
        v = torch.as_tensor(w.astype(_np.float32), device=dev)
        for d in (-1, 0, 1):
            t = t.scatter_reduce(0, (b + d).clamp(0, size - 2), v, "amax")
        return t

    tabs = [(table(mz, w), table(p - mz, w)) for _, _, (mz, w, p) in queries]
    found, seen, at = [[] for _ in queries], {}, 0
    for M, W, pmz, mode, key, smi in blocks(libs, drop):
        ok = _np.array([bool(k) and bool(s) for k, s in zip(key, smi)]) & _np.isfinite(pmz) & ((W > 0).sum(1) >= C.NP_MIN_PEAKS)
        g = _np.flatnonzero(ok)
        if not len(g):
            continue
        for i in g:  # a structure is written as the first library spectrum writes it
            seen.setdefault(key[i], (len(seen), smi[i]))
        M, W, pmz = M[g], W[g], pmz[g].astype(_np.float32)
        pos = torch.as_tensor(_np.array([C._mode(mode[i]) == "positive" for i in g]), device=dev)
        w = torch.as_tensor(W, device=dev)
        b = torch.as_tensor(_np.clip(_np.floor(M / NL_W), 0, size - 1).astype(_np.int64), device=dev)
        n = torch.as_tensor(_np.clip(_np.floor(_np.where(W > 0, pmz[:, None] - M, 0) / NL_W), 0, size - 1).astype(_np.int64), device=dev)
        for q, (_, positive, _) in enumerate(queries):
            h = torch.maximum(tabs[q][0][b], tabs[q][1][n]) * (w > 0)
            sc = (h * w).sum(1)
            hit = torch.nonzero((sc >= tau) & ((h > 0).sum(1) >= C.NP_MIN_PEAKS) & (pos == positive))[:, 0]
            for i, v in zip(hit.tolist(), sc[hit].tolist()):
                keep = W[i] > 0
                found[q].append((-v, at + i, M[i][keep].astype(float), W[i][keep].astype(float), float(pmz[i]), key[g[i]]))
            if len(found[q]) > 4 * NL_SPECS:
                found[q] = sorted(found[q], key=lambda t: t[:2])[:NL_SPECS]
        at += len(g)
        if _time.time() - t0 > max_s:
            raise TimeoutError(f"the library search passed {max_s} s")
    best = {}
    for (m, _, q), rows in zip(queries, found):
        for r in sorted(rows, key=lambda t: t[:2])[:NL_SPECS]:
            c, k = C.modcos(q, r[2:5], with_n=True)
            if k >= C.NP_MIN_PEAKS and c >= tau:
                d = best.setdefault(m, {})
                d[r[5]] = max(d.get(r[5], 0.0), c)
    out = {}
    for m, d in best.items():
        for k, c in sorted(d.items(), key=lambda t: (-t[1], seen[t[0]][0])):
            x = Chem.MolFromSmiles(seen[k][1]) if len(seen[k][1]) < 2000 else None
            if x is not None and mass.get(m) is not None and abs(ExactMolWt(x) - mass[m]) >= 0.5:
                out.setdefault(m, []).append((seen[k][1], round(c, 5)))
                if len(out[m]) == NL_TOP:
                    break
    return out


def run(sub_path, test_path, libs, out_path, mols=None, drop=(), lam=NL_LAM, dev=None, late=False):
    """netprop_cell.run with the analogs' term; lam = 0 or late: exactly netprop_cell.run"""
    import csv

    import pandas as pd

    t0, why = _time.time(), None
    if lam == 0 or late:
        return dict(C.run(sub_path, test_path, libs, out_path, mols=mols, drop=drop), analogs="off")
    csv.field_size_limit(1 << 24)
    with open(sub_path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    m_at, s_at = head.index("molecule_id"), head.index("smiles")
    lists = {}
    for r in body:
        if r[m_at] not in lists:
            lists[r[m_at]] = [x for x in (y.strip() for y in r[s_at].split(";")[:C.NP_TOP]) if x]
    q = pd.read_parquet(test_path, columns=["molecule_id", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"])
    sp, qv, mass = {}, {}, {}
    for r in q.itertuples(index=False):
        m = str(r.molecule_id)
        sp.setdefault(m, []).append((str(r.ionization_mode)[:3].lower(), C.prep(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)))
        qv.setdefault(m, []).append((C._mode(r.ionization_mode), C._vec(r.ms2_mzs, r.ms2_normalized_intensities)))
        v = neutral(r.precursor_mz, r.adduct)
        if v is not None and _math.isfinite(v):
            mass.setdefault(m, []).append(v)
    mass = {m: float(_np.median(v)) for m, v in mass.items()}
    ids = [m for m in (mols if mols is not None else lists) if m in lists]
    keys, bits = C._keys_and_bits(sorted({x for m in ids for x in lists[m][:C.NP_K]}))
    refs = C.library_refs(libs, {keys[lists[m][0]] for m in ids if lists[m] and keys.get(lists[m][0])}, drop=drop)
    shielded = {m for m in ids if lists[m] and keys.get(lists[m][0])
                and any(a == b and C._cos(u, v) >= C.NP_SHIELD for a, v in refs.get(keys[lists[m][0]], []) for b, u in qv.get(m, []))}
    free = [m for m in ids if m not in shielded and len(lists[m]) > 1]
    try:
        near = analogs(libs, [(m, a == "pos", p) for m in free for a, p in sp.get(m, [])], mass, drop=drop, dev=dev)
    except Exception as e:  # noqa: BLE001
        near, why = {}, repr(e)[:200]
    _, more = C._keys_and_bits(sorted({x for v in near.values() for x, _ in v}))
    nb = {m: [] for m in ids}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            s = C.mol_sim(sp.get(a, []), sp.get(b, []), C.NP_MIN_PEAKS)
            if s >= C.NP_TAU:
                nb[a].append((b, s))
                nb[b].append((a, s))
    at = {m: i for i, m in enumerate(ids)}
    new, first = {}, 0
    for m in free:
        if not nb[m] and not near.get(m):
            continue
        cand = [bits.get(x) for x in lists[m][:C.NP_K]]
        a = C.consensus(cand, [(w, [bits.get(x) for x in lists[o][:1]]) for o, w in sorted(nb[m], key=lambda t: at[t[0]])], 1)
        b = C.consensus(cand, [(w, [more.get(x)]) for x, w in near.get(m, [])], 1)
        o = sorted(range(len(cand)), key=lambda p: (-(1.0 / (p + 1) + C.NP_LAM * a[p] + lam * b[p]), p)) + list(range(len(cand), len(lists[m])))
        if o != list(range(len(o))):
            new[m] = [lists[m][p] for p in o]
            first += o[0] != 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        done = set()
        for r in body:
            m = r[m_at]
            if m in new and m not in done:
                r = list(r)
                r[s_at] = ";".join(new[m])
            done.add(m)
            w.writerow(r)
    return dict(molecules=len(ids), shielded=len(shielded), with_neighbours=sum(1 for v in nb.values() if v), with_analogs=len(near),
                moved=len(new), first_moves=first, analogs=why or "on", seconds=round(_time.time() - t0, 1))


if _Path("/kaggle/working/submission.csv").is_file() and __name__ == "__main__":
    _nl_test, _nl_libs = C.kaggle_paths()
    print("H-NET4 inputs:", {"test": bool(_nl_test), **{k: bool(v) for k, v in _nl_libs.items()}}, flush=True)
    _nl_info = dict(error="an input is missing; submission.csv unchanged")
    if _nl_test and all(_nl_libs.values()):
        _nl_h = float(globals().get("SESSION_H", 0.0))
        for _nl_late in ([False, True] if _nl_h <= NL_LATE_H else [True]):  # if anything fails: plain netprop
            _nl_tmp = _Path("/kaggle/working/submission.csv.netlib.tmp")
            try:
                _nl_info = run("/kaggle/working/submission.csv", _nl_test, _nl_libs, _nl_tmp, late=_nl_late)
                import pandas as _pd

                _a, _b = _pd.read_csv("/kaggle/working/submission.csv"), _pd.read_csv(_nl_tmp)
                if len(_a) != len(_b) or list(_a.molecule_id) != list(_b.molecule_id):
                    raise RuntimeError("the rewritten file does not line up")
                _nl_tmp.replace("/kaggle/working/submission.csv")
                break
            except Exception as _e:  # noqa: BLE001
                _nl_tmp.unlink(missing_ok=True)
                _nl_info = dict(error=repr(_e)[:300], late=_nl_late)
                print("H-NET4:", _nl_info, flush=True)
    print("own post-processing netlib", _nl_info, flush=True)
    with open("/kaggle/working/own_post_netlib.txt", "w") as _nl_f:
        _nl_f.write(repr(_nl_info) + "\n")
