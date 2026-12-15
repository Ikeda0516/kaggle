# ===== Ours (12-11, H-NET3): rerank through the test's own spectral network (NAP / ZODIAC style) =====
# Questions whose spectra are close (greedy modified cosine >= 0.8 with >= 6 matched peaks, same ion mode) are
# neighbours. Inside the top 5: score = 1/rank + 2 * (weighted Tanimoto of the candidate to the neighbours' first
# guesses, Morgan r2 2048). A list whose first guess has a library spectrum at least 0.80 close (train, MassBank,
# GNPS-full; same ion mode) is left alone, as neon17 leaves its lib_max >= 0.80 lists alone.
# 12-11 15:14 (review): no extra dataset (another ext_meta.parquet would change the library the chain's Stage 7 and
# extd load); train.parquet is read one matching row group at a time (same rows, same order, ~2 GB instead of ~10 GB).
# Trust CV (PLAN.md H-NET3, exp/2026-12-11/netprop.py): hold +0.0034 +- 0.0020, ev250x/xx -0.0007 +- 0.0007.
# Any error: submission.csv stays exactly as it was.
import glob as _np_glob
import math as _np_math
import time as _np_time
from pathlib import Path as _NpPath

import numpy as _np_np

NP_TAU, NP_LAM, NP_K, NP_NREF, NP_MIN_PEAKS, NP_SHIELD, NP_PER_LIB, NP_BIN, NP_TOP = 0.8, 2.0, 5, 1, 6, 0.80, 60, 0.01, 25


def prep(mzs, ints, pmz, k=60):
    mz, it = _np_np.asarray(mzs, float), _np_np.asarray(ints, float)
    keep = (mz < float(pmz) - 0.5) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) > k:
        top = _np_np.argsort(-it, kind="stable")[:k]
        mz, it = mz[top], it[top]
    w = _np_np.sqrt(it)
    n = _np_np.linalg.norm(w)
    return mz, (w / n if n > 0 else w), float(pmz)


def modcos(a, b, tol=0.02, with_n=False):
    ma, wa, pa = a
    mb, wb, pb = b
    none = (0.0, 0) if with_n else 0.0
    if not len(ma) or not len(mb):
        return none
    d = ma[:, None] - mb[None, :]
    m = (_np_np.abs(d) <= tol) | (_np_np.abs(d - (pa - pb)) <= tol)
    ii, jj = _np_np.nonzero(m)
    if not len(ii):
        return none
    sc = wa[ii] * wb[jj]
    ua, ub, tot = set(), set(), 0.0
    for o in _np_np.argsort(-sc, kind="stable"):
        i, j = int(ii[o]), int(jj[o])
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        tot += float(sc[o])
    tot = min(tot, 1.0)
    return (tot, len(ua)) if with_n else tot


def mol_sim(sa, sb, min_peaks):
    v = [c for c, n in (modcos(x[1], y[1], with_n=True) for x in sa for y in sb if x[0] == y[0]) if n >= min_peaks]
    return max(v) if v else 0.0


def tanimoto(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def consensus(cands, refs, nref):
    out = [0.0] * len(cands)
    tot = sum(w for w, _ in refs)
    if tot <= 0:
        return out
    for i, c in enumerate(cands):
        if c is None:
            continue
        v = 0.0
        for w, guesses in refs:
            v += w * max((tanimoto(c, g) / (r + 1) for r, g in enumerate(guesses[:nref])), default=0.0)
        out[i] = v / tot
    return out


def rerank(n, cons, lam, k):
    k = min(k, n)
    if lam == 0 or k < 2:
        return list(range(n))
    head = sorted(range(k), key=lambda p: (-(1.0 / (p + 1) + lam * float(cons[p])), p))
    return head + list(range(k, n))


# ---------------------------------------------------------------- library evidence (as exp/2026-12-11/neglib.py)
def _mode(x):
    s = str(x).strip().lower()
    return "positive" if s.startswith("pos") else "negative" if s.startswith("neg") else s


def _vec(mzs, ints):
    out = {}
    if mzs is None or ints is None:
        return out
    for m, i in zip(mzs, ints):
        if i is None or m is None or not (i > 0) or not (m > 0):
            continue
        b = int(_np_math.floor(float(m) / NP_BIN + 0.5))
        v = _np_math.sqrt(float(i))
        if v > out.get(b, 0.0):
            out[b] = v
    return out


def _cos(a, b):
    if not a or not b:
        return 0.0
    na = _np_math.sqrt(sum(v * v for v in a.values()))
    nb = _np_math.sqrt(sum(v * v for v in b.values()))
    dot = sum(v * max(b.get(k - 1, 0.0), b.get(k, 0.0), b.get(k + 1, 0.0)) for k, v in a.items())
    return min(1.0, dot / (na * nb)) if na > 0 and nb > 0 else 0.0


def library_refs(libs, want, per_lib=NP_PER_LIB, drop=()):
    """{ik14: [(mode, vec)]} from train.parquet, MassBank spectra.parquet and the ext_* libraries (GNPS, extlib).

    drop: train.parquet ingest_lib values to ignore (only for the ev250x/xx checks; the notebook drops nothing)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    want = sorted(want)
    out, count = {}, {}
    if not want:
        return out

    def add(k, mode, v, lib):
        if not v or count.get((k, lib), 0) >= per_lib:
            return
        count[(k, lib)] = count.get((k, lib), 0) + 1
        out.setdefault(k, []).append((_mode(mode), v))

    if libs.get("train"):
        cols = ["inchikey14", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"] + (["ingest_lib"] if drop else [])
        pf = pq.ParquetFile(str(libs["train"]))
        vs = pa.array(want, type=pa.string())
        for g in range(pf.num_row_groups):
            hit = pc.fill_null(pc.is_in(pf.read_row_group(g, columns=["inchikey14"]).column(0), value_set=vs), False)
            if not hit.to_numpy(zero_copy_only=False).any():
                continue
            for r in pf.read_row_group(g, columns=cols).filter(hit).to_pylist():
                if drop and r["ingest_lib"] in drop:
                    continue
                add(r["inchikey14"], r["ionization_mode"], _vec(r["ms2_mzs"], r["ms2_normalized_intensities"]), "train")
    if libs.get("mb"):
        mb = pq.read_table(str(libs["mb"]), columns=["inchikey", "ion_mode", "mzs", "intensities"])
        k14 = pc.utf8_slice_codeunits(mb.column("inchikey"), 0, 14)
        mb = mb.append_column("k14", k14).filter(pc.is_in(k14, value_set=pa.array(want)))
        for r in mb.to_pylist():
            add(r["k14"], r["ion_mode"], _vec(r["mzs"], r["intensities"]), "mb")
    for lib in ("gnps", "extlib"):
        d = libs.get(lib)
        if not d:
            continue
        d = _NpPath(d)
        meta = pq.read_table(d / "ext_meta.parquet", columns=["inchikey14", "ionization_mode"]).to_pandas()
        idx = _np_np.flatnonzero(meta.inchikey14.isin(want).to_numpy())
        if not len(idx):
            continue
        mz = _np_np.load(d / "ext_mz.npy", mmap_mode="r", allow_pickle=False)
        it = _np_np.load(d / "ext_in.npy", mmap_mode="r", allow_pickle=False)
        for i in idx:
            r = meta.iloc[i]
            add(r.inchikey14, r.ionization_mode, _vec(mz[i], it[i]), lib)
    return out


# ---------------------------------------------------------------- the run
def _keys_and_bits(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    keys, bits = {}, {}
    for x in smiles:
        k = b = None
        if len(x) < 2000:
            try:
                m = Chem.MolFromSmiles(x)
                if m is not None:
                    b = frozenset(int(i) for i in gen.GetFingerprint(m).GetOnBits())
                    k = Chem.MolToInchiKey(m)[:14] or None
            except Exception:  # noqa: BLE001
                k = b = None
        keys[x], bits[x] = k, b
    return keys, bits


def run(sub_path, test_path, libs, out_path, mols=None, tau=NP_TAU, lam=NP_LAM, k=NP_K, nref=NP_NREF,
        min_peaks=NP_MIN_PEAKS, shield=NP_SHIELD, drop=()):
    import csv

    import pandas as pd

    t0 = _np_time.time()
    csv.field_size_limit(1 << 24)
    with open(sub_path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    m_at, s_at = head.index("molecule_id"), head.index("smiles")
    lists = {}
    for r in body:
        if r[m_at] not in lists:
            lists[r[m_at]] = [x for x in (y.strip() for y in r[s_at].split(";")[:NP_TOP]) if x]
    q = pd.read_parquet(test_path, columns=["molecule_id", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities",
                                            "precursor_mz"])
    sp, qv = {}, {}
    for r in q.itertuples(index=False):
        m = str(r.molecule_id)
        sp.setdefault(m, []).append((str(r.ionization_mode)[:3].lower(),
                                     prep(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)))
        qv.setdefault(m, []).append((_mode(r.ionization_mode), _vec(r.ms2_mzs, r.ms2_normalized_intensities)))
    ids = [m for m in (mols if mols is not None else lists) if m in lists]
    keys, bits = _keys_and_bits(sorted({x for m in ids for x in lists[m][:max(k, nref)]}))
    firsts = {keys[lists[m][0]] for m in ids if lists[m] and keys.get(lists[m][0])}
    refs = library_refs(libs, firsts, drop=drop) if shield is not None else {}
    shielded = set()
    for m in ids:
        if not lists[m] or not keys.get(lists[m][0]):
            continue
        best = 0.0
        for mode, v in refs.get(keys[lists[m][0]], []):
            for qm, u in qv.get(m, []):
                if qm == mode:
                    best = max(best, _cos(u, v))
        if best >= shield:
            shielded.add(m)
    specs = [sp.get(m, []) for m in ids]
    nb = {i: [] for i in range(len(ids))}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            s = mol_sim(specs[i], specs[j], min_peaks)
            if s >= tau:
                nb[i].append((j, s))
                nb[j].append((i, s))
    moved = first_moves = 0
    new = {}
    for i, m in enumerate(ids):
        if m in shielded or not nb[i]:
            continue
        ref = [(w, [bits.get(x) for x in lists[ids[j]][:nref]]) for j, w in sorted(nb[i])]
        cand = [bits.get(x) for x in lists[m][:k]]
        cons = consensus(cand, ref, nref) + [0.0] * max(0, len(lists[m]) - len(cand))
        order = rerank(len(lists[m]), cons, lam, k)
        if order != list(range(len(lists[m]))):
            new[m] = [lists[m][p] for p in order]
            moved += 1
            first_moves += new[m][0] != lists[m][0]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        done = set()
        for r in body:
            m = r[m_at]
            if m in new and m not in done:  # only the lists that moved are rewritten
                r = list(r)
                r[s_at] = ";".join(new[m])
            done.add(m)
            w.writerow(r)
    return dict(molecules=len(ids), shielded=len(shielded), with_neighbours=sum(1 for v in nb.values() if v),
                moved=moved, first_moves=first_moves, seconds=round(_np_time.time() - t0, 1))


def safe_run(sub_path, test_path, libs, **kw):
    """Run in place through a temporary file; on any error leave sub_path untouched."""
    sub_path = _NpPath(sub_path)
    tmp = sub_path.with_name(sub_path.name + ".netprop.tmp")
    try:
        info = run(sub_path, test_path, libs, tmp, **kw)
        import pandas as pd

        a, b = pd.read_csv(sub_path), pd.read_csv(tmp)
        if len(a) != len(b) or list(a.molecule_id) != list(b.molecule_id):
            raise RuntimeError("the rewritten file does not line up")
        tmp.replace(sub_path)
        return info
    except Exception as e:  # noqa: BLE001
        if tmp.exists():
            tmp.unlink()
        return dict(error=repr(e)[:300])


def kaggle_paths(root="/kaggle/input"):
    """(test.parquet, libs) found by name, as the pubex cell finds train.parquet (any case, shortest path)."""
    files = _np_glob.glob(f"{root}/**/*.parquet", recursive=True)

    def pick(name, ok):
        hit = sorted((p for p in files if p.endswith("/" + name) and ok(p.lower())), key=len)
        return hit[0] if hit else None

    comp = lambda p: "molecule-id-mass-spectra" in p  # noqa: E731
    test, train = pick("test.parquet", comp), pick("train.parquet", comp)
    mb = pick("spectra.parquet", lambda p: "massbankharmonized" in p)
    gn = pick("ext_meta.parquet", lambda p: "/casmi26-extlib-gnps-full/" in p)
    return test, dict(train=train, mb=mb, gnps=str(_NpPath(gn).parent) if gn else None)


if _NpPath("/kaggle/working/submission.csv").is_file() and __name__ == "__main__":
    _np_test, _np_libs = kaggle_paths()
    print("H-NET3 inputs:", {"test": bool(_np_test), **{k: bool(v) for k, v in _np_libs.items()}}, flush=True)
    if _np_test and all(_np_libs.values()):
        _np_info = safe_run("/kaggle/working/submission.csv", _np_test, _np_libs)
    else:
        _np_info = dict(error="an input is missing; submission.csv unchanged")
    print("own post-processing netprop", _np_info, flush=True)
    with open("/kaggle/working/own_post_netprop.txt", "w") as _np_f:
        _np_f.write(repr(_np_info) + "\n")
