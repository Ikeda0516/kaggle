"""12-08 H-MULTIFAM (PLAN.md, EXP-168): re-rank n523's final lists in the notebook by the 10-family ensemble, the way
exp/2026-12-08/multifam.py measured it on the Trust CV (pool S, --p5).

usage: python mfrun.py BUNDLE WORK OUT [DEV]
       python mfrun.py --selftest BUNDLE OUT [DEV]   (the environment only; see selftest)
BUNDLE: the flat dataset folder (tools/mfnb.py bundle: mf_train.npz = the tune half's training table and, as the reference, the hold
half's features with the box's ensemble z; casmi_mf_bundle.json; the wheels). WORK: the notebook's working folder after n523
(submission.csv = n523's lists, neural_ours.parquet, snap_cNN.csv of the snapshot cells). OUT: a fresh folder; gets submission.csv
(same molecules, rows and columns, only the smiles changed) and mf_status.json. Nothing in WORK is written.
Lists as the screening reads them (casmi.allnb.keys_job): the first 25 of the ';' split, stripped, empty ones dropped; keys =
tools/metric.ik14 (None if unreadable or 2,000 characters or more; here ""). The P5-off list = tools/p5drop.apply (n523snapP5);
each snapshot name TAG_cNN = the last snapshot at or before cell NN (multifam.last_at_or_before). The families are trained here on
the table (same code and settings as the CV run), scored on the test candidates, z-averaged, put in order (multifam.to_lists) and the
P5 candidates go back where n523's list has them (multifam.reinsert). Keys are written back as the first SMILES that had them (n523's
list first); repeated keys and unreadable guesses are left out.
Refuses (the notebook then keeps n523) unless: the table is the mark's, rgf / xgboost / catboost load from the bundled wheels, RDKit is
the mark's version (the scorer's), every family runs, and the ensemble trained here picks the same first candidate as the box's on at
least min_agree of the hold half's molecules (the check that this environment's libraries give the validated ensemble). The process
asks the kernel to kill it first when memory runs out (oom_score_adj 1000) and stops when less than min_free_gb is available.
Tests: tests/test_mfnb.py."""

import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MARK = "casmi_mf_bundle.json"
TOP = 25
LONG = 2000  # casmi.allnb.keys_job leaves these without a key
BUNDLED = ("rgf", "xgboost", "catboost")


def parse(v):
    """Return the guesses of one submission cell as the screening reads them."""
    gs = [x.strip() for x in str(v)[:200_000].split(";")[:TOP]]
    return [x for x in gs if x]


def read_lists(path):
    """Return ({molecule: guesses} (first row wins), molecule ids in file order) of a submission file."""
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for m, v in zip(df.molecule_id, df.smiles, strict=True):
        out.setdefault(m, parse(v))
    return out, list(df.molecule_id)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def harden(min_free_gb=3.0):
    """Ask to be killed first on out-of-memory (the notebook's kernel survives); refuse when memory is short."""
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    try:
        import psutil
        free = psutil.virtual_memory().available / 2**30
    except Exception:  # noqa: BLE001
        return None
    if free < min_free_gb:
        raise RuntimeError(f"only {free:.1f} GB of memory available (< {min_free_gb})")
    return round(free, 1)


def wheel_fits(name, tag=None):
    """Tell whether a wheel file name fits this Python (py3-none or this cpXY)."""
    tag = tag or f"cp{sys.version_info.major}{sys.version_info.minor}"
    parts = name[:-4].split("-")
    if len(parts) < 5:
        return False
    py = parts[-3].split(".")
    return any(p.startswith("py3") for p in py) or tag in py


def ensure(bundle, pylib):
    """Install the bundled wheels that fit this Python into pylib, first on sys.path (the same versions in the box and on
    Kaggle). Return ({what: result}, the bundled modules that did not load from the bundle although a wheel fits)."""
    out, want = {}, set()
    pylib = Path(pylib)
    for w in sorted(Path(bundle).glob("*.whl")):
        if not wheel_fits(w.name):
            continue
        want.add(w.name.split("-")[0].replace("rgf_python", "rgf"))
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet",
                            "--disable-pip-version-check", "--target", str(pylib), str(w)],
                           capture_output=True, text=True, errors="replace", timeout=900, start_new_session=False)
        out[w.name] = "ok" if r.returncode == 0 else f"rc {r.returncode}: {r.stderr[-200:]}"
    if pylib.is_dir():
        sys.path.insert(0, str(pylib))
    importlib.invalidate_caches()
    bad = []
    for mod in BUNDLED:
        try:
            m = importlib.import_module(mod)
            where = "bundle" if str(pylib) in str(getattr(m, "__file__", "")) else "image"
            out[mod] = f"{getattr(m, '__version__', '?')} ({where})"
        except Exception as e:  # noqa: BLE001
            where = "missing"
            out[mod] = f"missing: {type(e).__name__}: {str(e)[:120]}"
        if mod in want and where != "bundle":
            bad.append(mod)
    return out, bad


def versions():
    """Return the versions of the libraries the families and the keys use."""
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "torch", "rdkit"):
        try:
            out[mod] = getattr(importlib.import_module(mod), "__version__", "?")
        except Exception as e:  # noqa: BLE001
            out[mod] = f"missing: {type(e).__name__}"
    return out


def keys_of(smiles, procs=4):
    """Return {smiles: InChIKey-14 or None} (tools/metric.ik14), in a spawn process pool when there are many (a dead worker
    raises BrokenProcessPool instead of hanging)."""
    import metric
    todo = sorted({x for x in smiles if len(x) < LONG})
    if procs <= 1 or len(todo) < 200:
        return {x: metric.ik14(x) for x in todo}
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("spawn")) as ex:
        got = list(ex.map(metric.ik14, todo, chunksize=64))
    return dict(zip(todo, got, strict=True))


def top1(z, gid, brank):
    """Return {group: index of its first candidate} (highest z, then the base's order)."""
    z, gid, brank = np.asarray(z, float), np.asarray(gid), np.asarray(brank)
    order = np.lexsort((brank, -z, gid))
    g = gid[order]
    first = np.r_[True, g[1:] != g[:-1]]
    return dict(zip(g[first].tolist(), order[first].tolist(), strict=True))


def agreement(z, zref, gid, brank):
    """Return the share of groups whose first candidate is the same under z and zref."""
    a, b = top1(z, gid, brank), top1(zref, gid, brank)
    return sum(a[g] == b[g] for g in b) / max(len(b), 1)


def train_score(MF, T, fams, Xte, cols, dev):
    """Train every family on the table; score Xte and the reference rows. Return (status, test scores, reference scores)."""
    Xh = T["Xh"]
    Xall = np.vstack([Xte, Xh]).astype(np.float32)
    st, ste, sth = {}, [], []
    for f in fams:
        r = MF.run_family(f, T["X"], T["y"], T["gid"], Xall, cols, dev)
        if "scores" in r:
            sc = r.pop("scores")
            ste.append(sc[: len(Xte)])
            sth.append(sc[len(Xte):])
        st[f] = r
        print(f, r, flush=True)
    return st, ste, sth


def checked(mark, T, st, sth, MF):
    """Raise unless every family ran and the reference agreement is high enough; return the agreement."""
    ok = [f for f, r in st.items() if r.get("status") == "ok"]
    if len(ok) < int(mark.get("min_ok", len(st))):
        raise RuntimeError(f"only {len(ok)} families ran: {st}")
    agree = agreement(MF.zmean(sth, T["gh"]), T["zh"], T["gh"], T["bh"])
    if agree < float(mark.get("min_agree", 0.95)):
        raise RuntimeError(f"the ensemble here agrees with the box's on {agree:.3f} of the reference molecules only")
    return round(agree, 4)


def prepare(bundle, out, scratch):
    """The common start: the mark, the table check, memory, wheels, RDKit. Return (mark, npz path, status)."""
    mark = json.loads((Path(bundle) / MARK).read_text())
    st = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"))
    st["free_gb"] = harden(float(mark.get("min_free_gb", 3.0)))
    npz = Path(bundle) / "mf_train.npz"
    if sha256(npz) != mark["npz_sha256"]:
        raise RuntimeError("the training table is not the one of the mark")
    st["packages"], bad = ensure(bundle, Path(scratch or out) / "pylib")
    st["versions"] = versions()
    if bad:
        raise RuntimeError(f"not loaded from the bundle: {bad} ({st['packages']})")
    want = mark.get("rdkit")
    if want and st["versions"].get("rdkit") != want:
        raise RuntimeError(f"RDKit {st['versions'].get('rdkit')} is not the scorer's {want}")
    return mark, npz, st


def run(bundle, work, out, dev="cpu", procs=4, scratch=None):
    """Write OUT/submission.csv and OUT/mf_status.json; return the status."""
    t0 = time.time()
    bundle, work, out = Path(bundle), Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mark, npz, st = prepare(bundle, out, scratch)
    import pandas as pd

    import multifam as MF
    import p5drop
    MF.JOBS = max(1, min(os.cpu_count() or 4, 12))
    T = np.load(npz, allow_pickle=False)
    names, cols = [str(x) for x in T["names"]], [str(x) for x in T["cols"]]
    cells = [int(x) for x in T["cells"]]
    base, report, tag = str(T["base"]), str(T["report"]), str(T["tag"])
    fams = list(mark.get("families") or [str(x) for x in T["families"]])
    sub = pd.read_csv(work / "submission.csv", dtype=str, keep_default_na=False)
    rep_l, mols = read_lists(work / "submission.csv")
    ours = pd.read_parquet(work / "neural_ours.parquet", columns=["molecule_id", "smiles"])
    ours["smiles"] = ours.smiles.astype(str)
    p5 = p5drop.apply(sub[["molecule_id", "smiles"]], ours)
    sm = {report: rep_l, base: {}}
    for m, v in zip(p5.molecule_id, p5.smiles, strict=True):
        sm[base].setdefault(m, parse(v))
    avail = {}
    for p in work.glob("snap_c*.csv"):
        try:
            avail[int(p.stem.split("_c")[1])] = p
        except ValueError:
            continue
    if not avail:
        raise RuntimeError("no snapshots in the working folder")
    cache = {}
    for c in cells:
        c0 = MF.last_at_or_before(sorted(avail), c)
        if c0 not in cache:
            cache[c0] = read_lists(avail[c0])[0]
        sm[f"{tag}_c{c}"] = cache[c0]
    if sorted(sm) != sorted(names):
        raise RuntimeError(f"lists {sorted(sm)} != trained {sorted(names)}")
    st["snapshots"] = {f"c{c}": int(MF.last_at_or_before(sorted(avail), c)) for c in cells}
    t1 = time.time()
    keys = keys_of([x for L in sm.values() for g in L.values() for x in g], procs)
    st["keys"] = dict(n=len(keys), unreadable=sum(v is None for v in keys.values()), seconds=round(time.time() - t1, 1))
    rows = [("t", m, "", "") for m in dict.fromkeys(mols)]
    lists = {v: {(r[0], r[1]): [keys.get(x) or "" for x in sm[v].get(r[1], [])] for r in rows} for v in names}
    rep = {}
    for v in [report, base] + [n for n in names if n not in (report, base)]:
        for m, g in sm[v].items():
            for x in g:
                k = keys.get(x)
                if k:
                    rep.setdefault((m, k), x)
    d = MF.build(rows, lists, names, base)
    if d["cols"] != cols:
        raise RuntimeError("feature columns differ from the training table's")
    st["train_rows"], st["test_rows"] = int(len(T["y"])), int(len(d["y"]))
    st["families"], scores, sth = train_score(MF, T, fams, d["X"], cols, dev)
    st["agree"] = checked(mark, T, st["families"], sth, MF)
    el = MF.to_lists(rows, d["gid"], d["keys"], MF.zmean(scores, d["gid"]), d["brank"])
    new, first, changed, kept = [], 0, 0, 0
    for m, v in zip(sub.molecule_id, sub.smiles, strict=True):
        r = ("t", m)
        rl = MF.reinsert(lists[report][r], lists[base][r], el.get(r, []))
        kept += sum(1 for x in set(lists[report][r][:TOP]) - set(lists[base][r]) if x)
        seen, outl = set(), []
        for k in rl:
            if k and k not in seen and (m, k) in rep:
                seen.add(k)
                outl.append(rep[(m, k)])
        if not outl:
            new.append(v)
            continue
        new.append(";".join(outl[:TOP]))
        old = [k for k in lists[report][r] if k]
        first += bool(old) and old[0] != [k for k in rl if k][0]
        changed += list(dict.fromkeys(k for k in rl if k))[:TOP] != list(dict.fromkeys(old))[:TOP]
    res = sub.copy()
    res["smiles"] = new
    tmp = out / "submission.csv.tmp"
    res.to_csv(tmp, index=False)
    tmp.replace(out / "submission.csv")
    st.update(molecules=len(res), first_changed=int(first), lists_changed=int(changed), p5_kept=int(kept),
              families_ok=[f for f, r in st["families"].items() if r.get("status") == "ok"],
              seconds=round(time.time() - t0, 1))
    (out / "mf_status.json").write_text(json.dumps(st, indent=1))
    return st


def selftest(bundle, out, dev="cpu"):
    """The commit's check of the environment when the chain left no files to re-rank (a fast commit): the same start and the
    same families and reference agreement as run(), without a submission. Writes OUT/mf_selftest.json (ok: run() would go on)."""
    t0 = time.time()
    bundle, out = Path(bundle), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    st = dict(selftest=True, ok=False)
    try:
        mark, npz, st0 = prepare(bundle, out, None)
        st.update(st0)
        import multifam as MF
        MF.JOBS = max(1, min(os.cpu_count() or 4, 12))
        T = np.load(npz, allow_pickle=False)
        cols = [str(x) for x in T["cols"]]
        fams = list(mark.get("families") or [])
        st["families"], _, sth = train_score(MF, T, fams, T["Xh"][:0], cols, dev)
        st["families_ok"] = [f for f, r in st["families"].items() if r.get("status") == "ok"]
        st["agree"] = checked(mark, T, st["families"], sth, MF)
        st["ok"] = True
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    st["seconds"] = round(time.time() - t0, 1)
    (out / "mf_selftest.json").write_text(json.dumps(st, indent=1))
    return st


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["--selftest"]:
        st = selftest(a[1], a[2], a[3] if len(a) > 3 else "cpu")
        print(json.dumps({k: v for k, v in st.items() if k != "families"}, indent=1))
        print("families:", {f: (r.get("status"), r.get("seconds")) for f, r in st.get("families", {}).items()})
        return 0 if st["ok"] else 1
    st = run(a[0], a[1], a[2], a[3] if len(a) > 3 else "cpu")
    print(json.dumps({k: v for k, v in st.items() if k != "families"}, indent=1))
    print("families:", {f: (r.get("status"), r.get("seconds")) for f, r in st["families"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
