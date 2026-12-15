"""12-09 H-PCLOUD (PLAN.md): the point-cloud post cell. The chain's final 25 of each molecule are re-ordered with the point-cloud
forward model (tools/pcfwd.py) exactly as the registered CV did (exp/2026-12-09/pc_cv.py): for each listed candidate with a cloud, the
cosine between the model's prediction under each of the molecule's spectra (its adduct, mode, instrument family, collision energy and
precursor; peaks as tools/specs.top_peaks keeps them, 64 at most) and that spectrum, best over the spectra; new score
-log(rank) + w * (cos - median cos of the list's candidates with a cosine); candidates without one are neutral; lists with fewer than
2 such candidates are left alone. Keys: InChIKey first block of the tautomer-canonical structure (as tools/isdb_post.py); SMILES
sharing a key share the best cosine.
Shipped in the private dataset ikeda0516/casmi-pcfwd next to pcfwd.py, model.pt and pc_choice.json ({"tag", "arm", "w"}); the
notebook cell (tools/mknb.py "pcfwd_ext") puts that folder on sys.path and calls run(). Tests: tests/test_pc_post.py."""

import glob
import json
import os

import numpy as np
import pandas as pd

TOP = 25


def _valid(p):
    return "sample_submission" not in p.replace("\\", "/").split("/")


def find_test(inp):
    """Return the competition's test.parquet, as the chain finds it."""
    ps = sorted((p for p in glob.glob(inp + "/**/test.parquet", recursive=True) if _valid(p)),
                key=lambda p: ("mass-spectra" not in p.lower(), len(p)))
    if not ps:
        raise FileNotFoundError("test.parquet")
    return ps[0]


def top_peaks(mz, it, precursor, k=64, floor=0.001, above=2.0):
    """tools/specs.top_peaks (the training spectra's preparation), copied so that the cell needs nothing else."""
    mz = np.asarray(mz if mz is not None else [], np.float64)
    it = np.asarray(it if it is not None else [], np.float64)
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = (it >= floor * it.max()) & (mz <= precursor + above) & np.isfinite(mz) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) > k:
        s = np.argpartition(-it, k - 1)[:k]
        mz, it = mz[s], it[s]
    o = np.argsort(mz)
    mz, it = mz[o], np.sqrt(it[o])
    n = np.linalg.norm(it)
    return mz.astype(np.float32), (it / n if n > 0 else it).astype(np.float32)


def queries_of_test(test, P):
    """{molecule: [(mz, it, prec, adduct id, mode, instr, ce)]}, as exp/2026-12-09/pc_cv.queries_of_test builds them."""
    out = {}
    fam = P.instr_family(test.instrument_type.tolist())
    for j, r in enumerate(test.itertuples(index=False)):
        prec = float(r.precursor_mz)
        mz, it = top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, prec, 64)
        a = P.ADDUCT_LIST.index(r.adduct) if r.adduct in P.ADDUCT_LIST else -1
        mode = 1 if "neg" in str(r.ionization_mode).lower() else 0
        ces = [float(x) for x in (r.collision_energy_ev if r.collision_energy_ev is not None else []) if x is not None]
        ce = float(np.mean(ces)) if ces else float("nan")
        out.setdefault(str(r.molecule_id), []).append((mz, it, prec, a, mode, int(fam[j]), ce))
    return out


def rerank_idx(keys, cos, w):
    """New order (indices) by -log(rank) + w * (cos - median); cos holds the keys with a cosine; the others are neutral."""
    present = [cos[k] for k in keys if k in cos]
    if len(present) < 2 or w == 0:
        return list(range(len(keys)))
    med = float(np.median(present))

    def score(i):
        k = keys[i]
        return -np.log(i + 1.0) + (w * (cos[k] - med) if k in cos else 0.0)

    return sorted(range(len(keys)), key=lambda i: (-score(i), i))


def clouds_of(smiles, P, procs):
    """{SMILES: cloud or None}; procs 0 = in this process (tests)."""
    if procs <= 0:
        return {s: P.cloud(s) for s in smiles}
    import multiprocessing as mp  # noqa: PLC0415

    with mp.get_context("spawn").Pool(procs) as pool:
        return dict(zip(smiles, pool.map(P.cloud, smiles, chunksize=16), strict=True))


def run(work="/kaggle/working", inp="/kaggle/input", ddir=None, dev=None, procs=None, bs=32):
    """Re-rank work/submission.csv; return a status line. Raises before writing anything when something is missing."""
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    import pcfwd as P

    RDLogger.DisableLog("rdApp.*")
    ddir = ddir or os.path.dirname(os.path.abspath(__file__))
    choice = json.load(open(os.path.join(ddir, "pc_choice.json")))
    w = float(choice["w"])
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8  # bf16 only where the GPU has it (not on a T4)
    procs = (os.cpu_count() or 1) if procs is None else procs
    taut = rdMolStandardize.TautomerEnumerator()
    memo = {}

    def k14(s):
        if s not in memo:
            try:
                m = Chem.MolFromSmiles(s)
                memo[s] = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if m is not None else ""
            except Exception:  # noqa: BLE001 (an unreadable SMILES has no key)
                memo[s] = ""
        return memo[s]

    sub_path = os.path.join(work, "submission.csv")
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    q = queries_of_test(pd.read_parquet(find_test(inp)), P)
    lists = [[x.strip() for x in s.split(";") if x.strip()][:TOP] for s in sub.smiles.astype(str)]
    keys = [[k14(x) for x in smis] for smis in lists]
    allsmi = sorted({x for mid, smis in zip(sub.molecule_id.astype(str), lists, strict=True) if mid in q for x in smis})
    clouds = clouds_of(allsmi, P, procs)
    model = P.load_model(os.path.join(ddir, "model.pt"), dev)
    items = [(i, s, qq) for i, (mid, smis) in enumerate(zip(sub.molecule_id.astype(str), lists, strict=True)) if mid in q
             for s in dict.fromkeys(smis) if clouds.get(s) is not None for qq in q[mid]]
    cos_pairs = P.predict_cos(model, [clouds[s] for _, s, _ in items], [qq for _, _, qq in items], dev=dev, bs=bs, amp=amp) \
        if items else []
    best = {}
    for (i, s, _), c in zip(items, cos_pairs, strict=True):
        d = best.setdefault(i, {})
        d[s] = max(d.get(s, -1.0), float(c))
    out, n2, moved, first = [], 0, 0, 0
    for i, (smis, ks) in enumerate(zip(lists, keys, strict=True)):
        cos = {}
        for s, k in zip(smis, ks, strict=True):
            if k and s in best.get(i, {}):
                cos[k] = max(cos.get(k, -1.0), best[i][s])
        n2 += sum(k in cos for k in ks) >= 2
        order = rerank_idx(ks, cos, w)
        new = [smis[j] for j in order]
        moved += new != smis
        first += bool(smis) and new[0] != smis[0]
        out.append(";".join(new))
    res = sub.copy()
    res["smiles"] = [o if o else s for o, s in zip(out, sub.smiles.astype(str), strict=True)]
    lens = res.smiles.str.split(";").map(len)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    assert ((lens >= 1) & (lens <= TOP)).all()
    assert all(sorted(a.split(";")) == sorted(b) for a, b in zip(res.smiles, lists, strict=True) if b)
    sub.to_csv(os.path.join(work, "submission_before_pcfwd.csv"), index=False)
    tmp = os.path.join(work, "submission.tmp.csv")
    res.to_csv(tmp, index=False)
    os.replace(tmp, sub_path)
    audit = dict(molecules=len(sub), candidates=len(allsmi), with_cloud=int(sum(v is not None for v in clouds.values())),
                 pairs=len(items), lists_with_2=int(n2), moved=int(moved), new_rank1=int(first), w=w, tag=choice.get("tag"),
                 dev=dev, amp=bool(amp))
    with open(os.path.join(work, "pcfwd_audit.json"), "w") as f:
        json.dump(audit, f)
    return "applied: " + json.dumps(audit)
