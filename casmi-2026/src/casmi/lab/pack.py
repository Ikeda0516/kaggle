"""Build the RankLab pack: molecules, training spectra, CV candidates.

base  the 0.7 M pool structures as graphs and the training spectra
      (every CV answer's structure removed; the "fresh" 20 % flagged)
cv    per CV set: the queries and the union of the candidates of the
      public and own lists with every rank and score
usage: python -m casmi.lab.pack base OUT
       python -m casmi.lab.pack cv OUT SRC SET [SET ...]
       python -m casmi.lab.pack new OUT CHAIN   (DL-BoxII: later sets)
"""

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi.lab import chem
from casmi.lab.names import CHAINS, LISTS, NUM, OWN, RANKS

K = Path("/home/yuma/kg/casmi")
CAP = 12
MAX_C = 80
NP_EXAMPLES = "enveda-np-examples"


def save(path, array):
    """Write an array whole or not at all."""
    part = Path(str(path) + ".part.npy")
    np.save(part, array)
    os.replace(part, path)


def graphs(smiles, procs=8):
    """Return (atoms, bonds, ok) of many structures."""
    n = len(smiles)
    at = np.zeros((n, chem.N_ATOM, 6), np.uint8)
    bo = np.zeros((n, chem.N_BOND, 3), np.uint8)
    ok = np.zeros(n, bool)
    if procs > 1 and n > 5000:
        with mp.get_context("spawn").Pool(procs) as pool:
            res = pool.imap(chem.mol_arrays, smiles, chunksize=2000)
            for i, r in enumerate(res):
                if r is not None:
                    at[i], bo[i], ok[i] = r[0], r[1], True
    else:
        for i, s in enumerate(smiles):
            r = chem.mol_arrays(s)
            if r is not None:
                at[i], bo[i], ok[i] = r[0], r[1], True
    return at, bo, ok


def answer_keys(folder):
    """Return the metric keys of every CV answer."""
    out = set()
    for f in sorted(Path(folder).glob("ans_*.parquet")):
        out |= set(pd.read_parquet(f, columns=["ik14c"]).ik14c.astype(str))
    return out


def train_spectra(path, key_of, drop, log=print):
    """Return the training spectra as arrays, without some keys."""
    cols = ["ingest_lib", "inchikey14", "adduct", "precursor_mz"]
    cols += ["ms2_mzs", "ms2_normalized_intensities", "num_peaks"]
    f, rng = pq.ParquetFile(path), np.random.default_rng(0)
    seen, parts, libs = {}, [], []
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=cols).to_pandas()
        t = t[t.adduct.isin(chem.ADDUCTS) & (t.num_peaks >= 3)]
        t["key"] = t.inchikey14.map(key_of)
        t = t[t.key.notna() & ~t.key.isin(drop)]
        t = t.iloc[rng.permutation(len(t))]
        keep = np.zeros(len(t), bool)
        for i, k in enumerate(t.key):
            c = seen.get(k, 0)
            if c < CAP:
                seen[k], keep[i] = c + 1, True
        t = t[keep]
        if not len(t):
            continue
        p = [
            chem.peaks(a, b)
            for a, b in zip(
                t.ms2_mzs, t.ms2_normalized_intensities, strict=True
            )
        ]
        for lib in t.ingest_lib.unique():
            if lib not in libs:
                libs.append(lib)
        parts.append(
            dict(
                mz=np.stack([x[0] for x in p]),
                it=np.stack([x[1] for x in p]),
                prec=t.precursor_mz.to_numpy(np.float32),
                add=np.array([chem.adduct_id(a) for a in t.adduct], np.int8),
                lib=np.array([libs.index(x) for x in t.ingest_lib], np.int8),
                key=t.key.to_numpy(str),
            )
        )
        log(f"group {g} rows {len(t)}", flush=True)
    out = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    return out, libs


def base(out):
    """Build the molecules and the training spectra."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(K / "work/pool/pool_meta.parquet")
    pool = pool.sort_values(["formula", "key"], kind="stable")
    pool = pool.reset_index(drop=True)
    at, bo, ok = graphs(pool.smiles.tolist())
    print("graphs", len(pool), "ok", int(ok.sum()), flush=True)
    pool, at, bo = pool[ok].reset_index(drop=True), at[ok], bo[ok]
    save(out / "mol_atoms.npy", at)
    save(out / "mol_bonds.npy", bo)
    formula = pd.factorize(pool.formula)[0].astype(np.int32)
    save(out / "mol_formula.npy", formula)
    save(out / "mol_mass.npy", pool.mass.to_numpy(np.float64))
    nat = pool.np_likeness.fillna(0).to_numpy(np.float32)
    save(out / "mol_nat.npy", nat)
    save(out / "mol_key.npy", pool.key.to_numpy("U14"))
    canon = pd.read_parquet(K / "work/canon_ik14.parquet")
    key_of = dict(zip(canon.inchikey14, canon.ik14c, strict=True))
    pid = {k: i for i, k in enumerate(pool.key)}
    ans = answer_keys(K / "work/labsrc/ans")
    spec, libs = train_spectra(K / "data/train.parquet", key_of, set())
    mol = np.array([pid.get(k, -1) for k in spec["key"]], np.int32)
    have = mol >= 0
    fresh = np.array([chem.is_fresh(k) for k in spec["key"]])
    cv = np.isin(spec["key"], list(ans))
    print(
        "spectra",
        len(mol),
        "in pool",
        int(have.sum()),
        "fresh",
        int(fresh.sum()),
        "cv answers",
        int(cv.sum()),
        flush=True,
    )
    for k in ("mz", "it", "prec", "add", "lib"):
        save(out / f"tr_{k}.npy", spec[k][have])
    save(out / "tr_mol.npy", mol[have])
    save(out / "tr_fresh.npy", fresh[have])
    save(out / "tr_cv.npy", cv[have])
    is_np = np.zeros(len(mol), bool)
    if NP_EXAMPLES in libs:
        is_np = spec["lib"] == libs.index(NP_EXAMPLES)
    save(out / "tr_np.npy", is_np[have])
    meta = dict(libs=libs, n_mol=len(pool), n_spec=int(have.sum()))
    (out / "base.json").write_text(json.dumps(meta, indent=1))
    print("base done", meta, flush=True)


def without_late(full, ours):
    """Return a list without the late candidates (tools/p5drop.py)."""
    scored = ours.drop_duplicates(["molecule_id", "smiles"])
    by_mol = {
        m: t.smiles.tolist()
        for m, t in scored.groupby("molecule_id", sort=False)
    }
    out = {}
    for m, items in full.items():
        have = by_mol.get(m)
        if not have:
            out[m] = items
            continue
        inside = set(have)
        keep = [x for x in items if x in inside]
        seen = set(keep)
        out[m] = (keep + [x for x in have if x not in seen])[:25]
    return out


def read_list(path):
    """Return {molecule: [smiles, ...]} of a submission file."""
    s = pd.read_csv(path)
    s.columns = ["molecule_id", "smiles"] + list(s.columns[2:])
    return {
        str(m): [x.strip() for x in str(v).split(";") if x.strip()][:25]
        for m, v in zip(s.molecule_id, s.smiles.fillna(""), strict=True)
    }


def paths(src, name):
    """Return the files of one CV set in the source directory."""
    src = Path(src)
    test = name.replace("lf3", "")
    ans = "np2b2" if test.startswith("np2b2") else test
    ours = src / f"ev/wma5_{name}/neural_ours.parquet"
    if not ours.exists():
        ours = src / f"ev/wma509_{name}/neural_ours.parquet"
    return dict(
        test=src / f"test/{test}.parquet",
        ans=src / f"ans/ans_{ans}.parquet",
        ours=ours,
        lists={x: src / f"ma/sub_{x}_{name}.csv" for x in CHAINS},
    )


def dlbox_paths(chain, inputs, name):
    """Return the files of one CV set where the chain leaves them."""
    test = name.replace("lf3", "")
    ours = chain / f"ev/wma5_{name}/neural_ours.parquet"
    return dict(
        test=inputs / f"{test}_comp/test.parquet",
        ans=chain / f"ans_{test}.parquet",
        ours=ours,
        lists={x: chain / f"ma/sub_{x}_{name}.csv" for x in CHAINS},
    )


def packed(path):
    """Tell whether a set is packed with every list."""
    try:
        with np.load(path) as z:
            return set(LISTS) <= set(z["have"].tolist())
    except Exception:  # noqa: BLE001
        return False


def new(out, src, inputs="/var/tmp/casmi_base/in"):
    """Pack the b1n sets whose two chains have finished."""
    chain, inputs = Path(src), Path(inputs)
    for f in sorted(chain.glob("ma/sub_ma509_kmax1_b1n*.csv")):
        name = f.stem.split("_")[-1]
        p = dlbox_paths(chain, inputs, name)
        need = [p["test"], p["ans"], p["ours"], p["lists"]["ma5_base"]]
        z = Path(out) / f"cv/{name}.npz"
        if all(x.exists() for x in need):
            if packed(z):
                continue
            try:
                cv(out, src, [name], p)
            except Exception as e:  # noqa: BLE001
                print(name, "not packed:", repr(e)[:200], flush=True)


def candidates(p, key):
    """Return one row per (molecule, candidate key): ranks, scores."""
    a = pd.read_parquet(p["ans"])
    a["molecule_id"] = a.molecule_id.astype(str)
    a = a.drop_duplicates("molecule_id").set_index("molecule_id")
    ours = pd.read_parquet(p["ours"])
    ours["molecule_id"] = ours.molecule_id.astype(str)
    lists = {n: read_list(f) for n, f in p["lists"].items() if f.exists()}
    if "ma5_base" not in lists:
        raise FileNotFoundError("no ma5_base list")
    for own, source in OWN.items():
        if source in lists:
            lists[own] = without_late(lists[source], ours)
    known = dict(zip(ours.smiles, ours.metric_key, strict=True))
    by_mol = dict(list(ours.groupby("molecule_id", sort=False)))
    rows = []
    for m in lists["ma5_base"]:
        if m not in a.index:
            continue
        cand = {}
        for n, full in lists.items():
            r = 0
            for s in full.get(m, []):
                k = known.get(s)
                k = k if isinstance(k, str) and len(k) == 14 else key(s)
                r += 1
                if k is None:
                    continue
                c = cand.setdefault(k, dict(smiles=s))
                c.setdefault(n, r)
        o = by_mol.get(m)
        if o is not None:
            for t in o.itertuples(index=False):
                k = t.metric_key
                if not isinstance(k, str) or len(k) != 14:
                    continue
                c = cand.setdefault(k, dict(smiles=t.smiles))
                c["scored"] = 1
                for x in NUM + RANKS:
                    c.setdefault(x, float(getattr(t, x)))
        items = sorted(cand.items(), key=lambda kv: first_rank(kv[1]))
        for k, c in items[:MAX_C]:
            rows.append(dict(molecule_id=m, key=k, **c))
    t = pd.DataFrame(rows)
    for x in LISTS + NUM + RANKS + ("scored",):
        if x not in t:
            t[x] = np.nan
    t["hit"] = t.key.to_numpy() == a.ik14c.reindex(t.molecule_id).to_numpy()
    return t, a, sorted(lists)


def first_rank(c):
    """Return the best rank of a candidate over all lists."""
    r = [c[x] for x in LISTS if x in c]
    return min(r) if r else 30 + c.get("baseline_rank", 99)


def cv(out, src, names, files=None):
    """Build the candidate packs of the given CV sets."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import metric

    out = Path(out) / "cv"
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        p = files or paths(src, name)
        t, a, lists = candidates(p, metric.ik14)
        mols = t.molecule_id.drop_duplicates().tolist()
        at, bo, ok = graphs(t.smiles.tolist(), 1)
        q = pd.read_parquet(p["test"])
        q["molecule_id"] = q.molecule_id.astype(str)
        q = q[q.molecule_id.isin(mols)].reset_index(drop=True)
        pk = [
            chem.peaks(x, y)
            for x, y in zip(
                q.ms2_mzs, q.ms2_normalized_intensities, strict=True
            )
        ]
        idx = {m: i for i, m in enumerate(mols)}
        ref = a.reindex(mols)
        np.savez(
            out / f"{name}.part.npz",
            c_mol=t.molecule_id.map(idx).to_numpy(np.int32),
            c_hit=t.hit.to_numpy(bool),
            c_ok=ok,
            c_atoms=at,
            c_bonds=bo,
            c_scored=t.scored.fillna(0).to_numpy(np.int8),
            c_lists=t[list(LISTS)].to_numpy(np.float32),
            c_num=t[list(NUM)].to_numpy(np.float32),
            c_ranks=t[list(RANKS)].to_numpy(np.float32),
            c_key=t.key.to_numpy("U14"),
            c_smiles=t.smiles.to_numpy(str),
            q_mol=q.molecule_id.map(idx).to_numpy(np.int32),
            q_mz=np.stack([x[0] for x in pk]),
            q_it=np.stack([x[1] for x in pk]),
            q_prec=q.precursor_mz.to_numpy(np.float32),
            q_add=np.array([chem.adduct_id(x) for x in q.adduct], np.int8),
            m_key=ref.ik14c.to_numpy("U14"),
            m_set=ref["set"].to_numpy("U4"),
            m_half=np.array([chem.half(k) for k in ref.ik14c], np.int8),
            m_fresh=np.array([chem.is_fresh(k) for k in ref.ik14c]),
            m_id=np.array(mols, "U40"),
            have=np.array(lists, "U16"),
        )
        os.replace(out / f"{name}.part.npz", out / f"{name}.npz")
        rr = t[t.hit].groupby("molecule_id").ma5_base.min()
        rr = (1 / rr).reindex(mols).fillna(0)
        print(
            f"{name}: {len(mols)} molecules, {len(t)} candidates "
            f"(graphs {int(ok.sum())}), {len(q)} spectra, lists {lists}, "
            f"MRR of ma5_base {rr.mean():.4f}, "
            f"answer among candidates {t.hit.sum() / len(mols):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["base"]:
        base(sys.argv[2])
    elif sys.argv[1:2] == ["cv"] and len(sys.argv) > 4:
        cv(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1:2] == ["new"] and len(sys.argv) == 4:
        new(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
