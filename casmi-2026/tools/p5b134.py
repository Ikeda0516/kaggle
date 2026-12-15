#!/usr/bin/env python3
"""p5d1 fused with b134's list (PLAN.md H-ALLNB-HOLD, 12-03).

b134 = thivnti/casmi26-apex-deep-pubchem-v52 (a public notebook). The
fusion is casmi.allnb.fuse in the metric's key space (structure ->
RemoveStereochemistry -> tautomer canonical -> InChIKey[:14]):
score = 1/(k+i) over p5d1's list + w/(k+i) over b134's, both without
unreadable guesses and repeats; the text of a structure is p5d1's when
both have it. Chosen on tune: k 5, w 1.6.

The notebook = the p5d1 notebook UNCHANGED + two cells:
  1. b134 in its own process under /tmp (its /kaggle/working paths are
     moved there, its glob of /kaggle/input does not see the chain's
     copies of its files), killed at 9 h - 50 min from the start or when
     the free memory falls below 1.5 GB;
  2. the fusion in its own process (this file, "fuse"), killed at
     9 h - 15 min. Any failure leaves p5d1's submission.csv.

  p5b134.py fuse BASE.csv OTHER.csv OUT.csv K W
  p5b134.py build P5D1_DIR B134.ipynb B134_DATA OUT_DIR SLUG
Tests: tests/test_p5b134.py. Only the standard library, pandas, RDKit.
"""

import json
import sys
from pathlib import Path

TOP = 25
PRELUDE_END = "# ---- end of the CASMI prelude ----\n"
# Data sets of the chain that hold copies of b134's files.
CHAIN_ONLY = (
    "casmi26-attributed-v4g-reproduction-assets",
    "catalogue-experiment-saner",
    "casmi-spectrum-model-v1",
    "casmi26-extlib-gnps-full",
    "casmi-2026-spectral-library-massbankharmonized",
    "casmi26-fold-safe-fpnet",
    "casmi26-fr3to25-clean",
    "casmi26-natural-product-knowledge-table",
    "casmi26-natural-product-panel-benchmark",
    "casmi26-scorer-train-v80",
)
RDKIT = "2026.03.3"  # the metric's version (competition page)
# b134's own failures: its list is then not the one screened (12-03 review)
FATAL = ("PUBCHEM CHANNEL FAILED", "ICE FAILED", "GL FAILED")
FALLBACK = ["CCO"]  # b134's list of a molecule it could not do
LONG = 2000  # as casmi.allnb.keys_job: longer texts are not read
_KEYS = {}
_TAUT = []


def ik14(smiles):
    """Return the metric's key of a structure (None if unreadable)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    if len(smiles) >= LONG:
        return None
    if smiles in _KEYS:
        return _KEYS[smiles]
    out = None
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        if not _TAUT:
            _TAUT.append(rdMolStandardize.TautomerEnumerator())
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            Chem.RemoveStereochemistry(mol)
            k = Chem.MolToInchiKey(_TAUT[0].Canonicalize(mol))[:14]
            out = k or None
    except (ValueError, RuntimeError, TypeError, AttributeError):
        out = None
    _KEYS[smiles] = out
    return out


def _key_pairs(chunk):
    """Return [(text, key)] of a chunk (a worker process)."""
    return [(s, ik14(s)) for s in chunk]


def warm(texts, procs=4):
    """Fill the key cache of many texts with a few processes."""
    todo = sorted({s for s in texts if isinstance(s, str) and s not in _KEYS})
    if procs <= 1 or len(todo) < 2000:
        for s in todo:
            ik14(s)
        return
    import multiprocessing as mp

    step = 500
    chunks = [todo[i:i + step] for i in range(0, len(todo), step)]
    with mp.get_context("fork").Pool(procs) as pool:
        for part in pool.imap_unordered(_key_pairs, chunks):
            _KEYS.update(part)


def _clean(guesses, key):
    """Return [(key, text)] without unreadable guesses and repeats."""
    out, seen = [], set()
    for s in guesses:
        k = key(s)
        if k and k not in seen:
            seen.add(k)
            out.append((k, s))
    return out


def fuse_lists(base, other, k, w, key=ik14):
    """Return {molecule: texts} of the base fused with the other lists."""
    out = {}
    for m, g in base.items():
        b = _clean(g, key)
        score, text = {}, {}
        for i, (x, s) in enumerate(b):
            score[x] = 1.0 / (k + i)
            text[x] = s
        for i, (x, s) in enumerate(_clean(other.get(m, []), key)):
            score[x] = score.get(x, 0.0) + w / (k + i)
            text.setdefault(x, s)
        order = sorted(score, key=lambda x: -score[x])[:TOP]
        # nothing readable in either list: the base as it was
        out[m] = [text[x] for x in order] or list(g)[:TOP]
    return out


def read_sub(path):
    """Return {molecule: [texts]} of a submission file (order kept)."""
    import pandas as pd

    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for m, v in zip(s["molecule_id"], s["smiles"]):
        if str(m) not in out:
            gs = [x.strip() for x in str(v).split(";")[:TOP]]
            out[str(m)] = [x for x in gs if x]
    return out


def fuse_files(base_path, other_path, out_path, k, w):
    """Write the fused file; the base's rows in the base's order."""
    import pandas as pd

    import rdkit

    if rdkit.__version__ != RDKIT:
        raise RuntimeError(f"RDKit {rdkit.__version__}, not the metric's")
    base = read_sub(base_path)
    other = {
        m: g for m, g in read_sub(other_path).items() if g != FALLBACK
    }
    warm([s for g in [*base.values(), *other.values()] for s in g])
    got = fuse_lists(base, other, k, w)
    rows = [(m, ";".join(got[m])) for m in base]
    if any(not v for _, v in rows) or any(
        len(v.split(";")) > TOP for _, v in rows
    ):
        raise ValueError("an empty or too long list")
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(
        out_path, index=False
    )
    changed = sum(got[m][:1] != base[m][:1] for m in base)
    print(f"fused {len(rows)} molecules, new rank 1: {changed}")


def b134_script(src, scratch, input_root="/kaggle/input"):
    """Return b134's code moved to scratch, with a glob that skips the
    chain's copies of b134's files."""
    prelude = (
        "try:\n"
        "    open('/proc/self/oom_score_adj', 'w').write('1000')\n"
        "except OSError:\n"
        "    pass\n"
        "import glob as _casmi_glob\n"
        "_casmi_orig = _casmi_glob.glob\n"
        f"_CASMI_DROP = {CHAIN_ONLY!r}\n"
        f"_CASMI_ROOT = {input_root!r}\n\n"
        "def _casmi_glob_fn(p, *a, **k):\n"
        "    r = _casmi_orig(p, *a, **k)\n"
        "    if isinstance(p, str) and p.startswith(_CASMI_ROOT):\n"
        "        r = [x for x in r if not any(d in x for d in _CASMI_DROP)]\n"
        "    return r\n\n"
        "_casmi_glob.glob = _casmi_glob_fn\n"
        + PRELUDE_END
    )
    return prelude + src.replace("/kaggle/working", scratch)


def cells(b134_src, k, w, working="/kaggle/working", scratch="/tmp/b134w",
          session_s=9 * 3600, stop_before=50 * 60, need=20 * 60,
          fuse_before=15 * 60):
    """Return the code of the two cells appended to the p5d1 notebook."""
    code = b134_script(b134_src, scratch)
    tool = Path(__file__).read_text()
    run = f'''# ---- CASMI own: b134 (thivnti/casmi26-apex-deep-pubchem-v52) in its own process (PLAN.md H-ALLNB-HOLD) ----
import os as _o, sys as _s, time as _t, shutil as _sh, subprocess as _sp, signal as _sg
_CASMI_W, _CASMI_S = {working!r}, {scratch!r}
_CASMI_OK = False
_CASMI_T0 = globals().get("NB_T0")
if not isinstance(_CASMI_T0, (int, float)):
    _CASMI_T0 = _t.time()
try:
    import psutil as _ps
    _ct = _ps.Process().create_time()
    if _CASMI_T0 - 600 < _ct <= _CASMI_T0:  # a sane start of this kernel
        _CASMI_T0 = _ct
except Exception:
    pass
_CASMI_END = _CASMI_T0 + {session_s}


def _casmi_free_gb():
    """The free memory: the smaller of the machine's and the cgroup's."""
    out = 1e9
    try:
        for _l in open("/proc/meminfo"):
            if _l.startswith("MemAvailable:"):
                out = int(_l.split()[1]) / 2**20
    except Exception:
        pass
    for _lim, _use in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                       ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                        "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            _a = open(_lim).read().strip()
            if _a.isdigit() and int(_a) < 1 << 50:
                out = min(out, (int(_a) - int(open(_use).read())) / 2**30)
            break
        except Exception:
            pass
    return out


try:
    _sh.copy(_CASMI_W + "/submission.csv", _CASMI_W + "/submission_p5d1.csv")
    _o.makedirs(_CASMI_S, exist_ok=True)
    open(_CASMI_S + "/run.py", "w").write({code!r})
    _left = _CASMI_END - {stop_before} - _t.time()
    if _left < {need}:
        raise TimeoutError(f"only {{_left:.0f}} s left for b134")
    _p = _sp.Popen([_s.executable, _CASMI_S + "/run.py"], cwd=_CASMI_S,
                   stdout=open(_CASMI_S + "/log.txt", "w"), stderr=_sp.STDOUT,
                   start_new_session=True)
    while _p.poll() is None:
        _t.sleep(2)
        if _t.time() > _CASMI_END - {stop_before} or _casmi_free_gb() < 1.5:
            print("b134 stopped: time or memory", flush=True)
            try:
                _o.killpg(_p.pid, _sg.SIGKILL)
            except Exception:
                pass
            break
    try:
        _p.wait(timeout=120)
    except Exception:
        print("b134 did not end after the kill; going on", flush=True)
    _log = open(_CASMI_S + "/log.txt", errors="replace").read()
    _bad = [m for m in {FATAL!r} if m in _log]
    _CASMI_OK = (_p.returncode == 0 and not _bad
                 and _o.path.exists(_CASMI_S + "/submission.csv"))
    print("b134 rc", _p.returncode, "failed parts", _bad, "list", _CASMI_OK,
          round(_t.time() - _CASMI_T0), "s from the start", flush=True)
except Exception as _e:
    print("b134 skipped, p5d1 stays:", repr(_e))
'''
    fuse = f'''# ---- CASMI own: p5d1 fused with b134 in the metric's key space (k = {k}, w = {w}; H-ALLNB-HOLD) ----
try:
    if not _CASMI_OK:
        raise RuntimeError("no b134 list")
    open(_CASMI_S + "/p5b134.py", "w").write({tool!r})
    _left = _CASMI_END - {fuse_before} - _t.time()
    if _left < 60:
        raise TimeoutError("no time left for the fusion")
    _r = _sp.run([_s.executable, _CASMI_S + "/p5b134.py", "fuse", _CASMI_W + "/submission_p5d1.csv",
                  _CASMI_S + "/submission.csv", _CASMI_S + "/fused.csv", "{k}", "{w}"],
                 capture_output=True, text=True, errors="replace", timeout=_left)
    print(_r.stdout[-500:], _r.stderr[-500:])
    if _r.returncode != 0:
        raise RuntimeError(f"fusion rc {{_r.returncode}}")
    import pandas as _pd
    _a = _pd.read_csv(_CASMI_W + "/submission_p5d1.csv", dtype=str, keep_default_na=False)
    _b = _pd.read_csv(_CASMI_S + "/fused.csv", dtype=str, keep_default_na=False)
    assert list(_a.molecule_id) == list(_b.molecule_id) and (_b.smiles.str.len() > 0).all()
    _sh.copy(_CASMI_S + "/fused.csv", _CASMI_W + "/submission.csv.fztmp")
    _o.replace(_CASMI_W + "/submission.csv.fztmp", _CASMI_W + "/submission.csv")
    print("submission.csv = p5d1 fused with b134")
except Exception as _e:
    print("fusion skipped, p5d1 stays:", repr(_e))
    try:
        if _o.path.exists(_CASMI_W + "/submission_p5d1.csv"):
            _sh.copy(_CASMI_W + "/submission_p5d1.csv", _CASMI_W + "/submission.csv.fztmp")
            _o.replace(_CASMI_W + "/submission.csv.fztmp", _CASMI_W + "/submission.csv")
    except Exception as _e2:
        print("could not put p5d1 back:", repr(_e2))
'''
    return run, fuse


def notebook_code(path):
    """Return the code cells of a notebook as one script."""
    nb = json.loads(Path(path).read_text())
    return "\n\n".join(
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in nb["cells"]
        if c["cell_type"] == "code"
    )


def build(base_dir, b134_ipynb, b134_data, out_dir, slug, user="ikeda0516",
          k=5, w=1.6):
    """Write the notebook and its kernel metadata to out_dir."""
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    meta = json.loads((base_dir / "kernel-metadata.json").read_text())
    nb_file = next(iter(sorted(base_dir.glob("*.ipynb"))))
    nb = json.loads(nb_file.read_text())
    run, fuse = cells(notebook_code(b134_ipynb), k, w)
    for i, src in enumerate((run, fuse)):
        nb["cells"].append(
            dict(cell_type="code", execution_count=None,
                 id=f"casmi-p5b134-{i}", metadata={}, outputs=[],
                 source=src)
        )
    data = list(meta.get("dataset_sources", []))
    data += [d for d in b134_data if d not in data]
    meta.update(
        id=f"{user}/{slug}", title=slug, code_file=f"{slug}.ipynb",
        is_private=True, dataset_sources=data, enable_internet=False,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1))
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))


def main(argv):
    """Run the command line."""
    if argv[0] == "fuse":
        fuse_files(argv[1], argv[2], argv[3], int(argv[4]), float(argv[5]))
        return 0
    if argv[0] == "build":
        build(argv[1], argv[2], argv[3].split(","), argv[4], argv[5])
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
