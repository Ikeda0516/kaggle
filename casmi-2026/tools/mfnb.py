#!/usr/bin/env python3
"""The n523 notebook (with its snapshot cells, kbase/n523snap) + the H-MULTIFAM re-rank cell (PLAN.md H-MULTIFAM, EXP-168).

The notebook = the n523snap notebook UNCHANGED + one cell at the end. The cell finds the bundle (a private dataset, flat: the
training table mf_train.npz with the reference rows, the mark casmi_mf_bundle.json and the wheels of rgf / xgboost / catboost) by its
mark file, writes the code embedded in the cell (exp/2026-12-08/multifam.py, exp/2026-12-08/mfrun.py, tools/p5drop.py, tools/metric.py)
under /tmp and refuses unless its sha256 are the mark's, then runs mfrun.py in its own process group (at most 90 min and never past
9 h - 15 min from NB_T0 or, without it, from the kernel's start; the keys took 50-270 s for 138-500 molecules in the box), checks the
file it wrote (same columns, same molecules in the same order, 1-25 guesses where n523 had any) and only then replaces
submission.csv. When the chain left nothing to re-rank (a fast commit), it runs mfrun.py --selftest instead (the environment and the
reference agreement, into mf_selftest.json). Any failure leaves n523's submission.csv (kept as submission_n523.csv).

  mfnb.py bundle TRAIN_NPZ WHEELS_DIR OUT [FAMILIES] [MIN_OK]   (the dataset's folder)
  mfnb.py build BASE_DIR OUT SLUG DATASET [MARK]                 (refuses when the code differs from MARK's)
Tests: tests/test_mfnb.py. Review 12-08 (agent): hashes checked, OOM, strict wheels and RDKit, no hanging pool, utf-8.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MARK = "casmi_mf_bundle.json"
CODE = {"multifam.py": "exp/2026-12-08/multifam.py", "mfrun.py": "exp/2026-12-08/mfrun.py", "p5drop.py": "tools/p5drop.py",
        "metric.py": "tools/metric.py"}
FAMILIES = ("gbdt", "xgb", "cat", "linear", "knn", "ert", "rf", "rgf", "ffm", "nn")
RDKIT = "2026.03.3"  # the scorer's (CLAUDE.md)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_files():
    """Return {file name: source} of the code the cell writes."""
    return {k: (REPO / v).read_text(encoding="utf-8") for k, v in CODE.items()}


def code_hashes():
    return {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in code_files().items()}


def bundle(train_npz, wheels_dir, out, families=",".join(FAMILIES), min_ok=None, rdkit=RDKIT, min_agree=0.95,
           min_free_gb=3.0):
    """Write the dataset's flat folder: the training table, the wheels and the mark."""
    import numpy as np
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(train_npz, out / "mf_train.npz")
    wheels = sorted(Path(wheels_dir).glob("*.whl")) if wheels_dir else []
    for w in wheels:
        shutil.copyfile(w, out / w.name)
    fams = [f for f in str(families).split(",") if f]
    T = np.load(out / "mf_train.npz", allow_pickle=False)
    mark = dict(npz_sha256=sha256(out / "mf_train.npz"), families=fams,
                min_ok=int(min_ok) if min_ok is not None else len(fams), rdkit=rdkit, min_agree=float(min_agree),
                min_free_gb=float(min_free_gb), names=[str(x) for x in T["names"]], cells=[int(x) for x in T["cells"]],
                base=str(T["base"]), report=str(T["report"]), tag=str(T["tag"]), train_rows=int(len(T["y"])),
                reference_rows=int(len(T["gh"])), wheels=[w.name for w in wheels], code_sha256=code_hashes())
    (out / MARK).write_text(json.dumps(mark, indent=1))
    return mark


def cell(working="/kaggle/working", input_root="/kaggle/input", scratch="/tmp/casmi_mf", session_s=9 * 3600,
         stop_before=15 * 60, most=90 * 60, need=300, dev="cpu"):
    """Return the code of the cell appended to the n523 notebook."""
    return f'''# ---- CASMI own: H-MULTIFAM re-rank of n523 (10 model families on rank-only features; PLAN.md H-MULTIFAM, EXP-168) ----
import os as _o, sys as _s, time as _t, glob as _g, shutil as _sh, subprocess as _sp, signal as _sg, json as _js, hashlib as _hl
_MF_W, _MF_S = {working!r}, {scratch!r}
_MF_KEEP = _MF_W + "/submission_n523.csv"


def _mf_call(cmd, env, timeout):
    """Run cmd in its own process group; kill the whole group on timeout. Return (rc, output)."""
    pr = _sp.Popen(cmd, env=env, cwd=_MF_S, stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True, errors="replace",
                   start_new_session=True)
    try:
        so, _ = pr.communicate(timeout=timeout)
    except _sp.TimeoutExpired:
        _o.killpg(pr.pid, _sg.SIGKILL)
        so, _ = pr.communicate()
        raise TimeoutError("ran out of time: " + so[-800:])
    return pr.returncode, so


try:
    _MF_T0 = globals().get("NB_T0")
    if not isinstance(_MF_T0, (int, float)):  # n523 sets no NB_T0: the kernel process's start
        try:
            import psutil as _ps
            _MF_T0 = float(_ps.Process(_o.getpid()).create_time())
        except Exception:
            _MF_T0 = _t.time()
    _left = min({most}, _MF_T0 + {session_s} - {stop_before} - _t.time())
    if _left < {need}:
        raise TimeoutError(f"only {{_left:.0f}} s left")
    _marks = sorted((x for d in ("/*", "/*/*", "/*/*/*", "/*/*/*/*")
                     for x in _g.glob({input_root!r} + d + "/{MARK}")), key=len)
    if not _marks:
        raise FileNotFoundError("no casmi-mf bundle")
    _bd = _o.path.dirname(_marks[0])
    with open(_marks[0], encoding="utf-8") as _fh:
        _mk = _js.load(_fh)
    _code = {code_files()!r}
    _hs = {{_p: _hl.sha256(_src.encode("utf-8")).hexdigest() for _p, _src in _code.items()}}
    if _hs != _mk.get("code_sha256"):
        raise RuntimeError("the embedded code is not the bundle's")
    _sh.rmtree(_MF_S, ignore_errors=True)
    _o.makedirs(_MF_S + "/code")
    for _p, _src in _code.items():
        with open(_MF_S + "/code/" + _p, "w", encoding="utf-8") as _fh:
            _fh.write(_src)
    _sh.copy(_MF_W + "/submission.csv", _MF_KEEP)
    _pp = [_MF_S + "/code"]
    try:
        import rdkit as _rd  # the RDKit the chain uses (the scorer's version is checked in the child)
        _pp.append(_o.path.dirname(_o.path.dirname(_rd.__file__)))
    except Exception:
        pass
    _env = dict(_o.environ, PYTHONPATH=_o.pathsep.join(_pp), OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
                PYTHONIOENCODING="utf-8")
    if not (_o.path.isfile(_MF_W + "/neural_ours.parquet") and _g.glob(_MF_W + "/snap_c*.csv")):
        # a fast commit leaves nothing to re-rank: check the environment (wheels, RDKit, the 10 families, the reference
        # agreement) and keep n523
        try:
            _rc, _so = _mf_call([_s.executable, _MF_S + "/code/mfrun.py", "--selftest", _bd, _MF_S + "/self", {dev!r}],
                                _env, max(60, min(1800, _left)))
            print("multifam selftest rc", _rc, _so[-3000:], flush=True)
            _sh.copy(_MF_S + "/self/mf_selftest.json", _MF_W + "/mf_selftest.json")
        except Exception as _e3:
            print("multifam selftest failed:", repr(_e3)[:800], flush=True)
        raise FileNotFoundError("no chain files to re-rank (neural_ours.parquet, snap_c*.csv)")
    _rc, _so = _mf_call([_s.executable, _MF_S + "/code/mfrun.py", _bd, _MF_W, _MF_S + "/out", {dev!r}], _env, _left)
    print(_so[-4000:], flush=True)
    if _rc != 0:
        raise RuntimeError(f"mfrun rc {{_rc}}")
    import pandas as _pd
    _a = _pd.read_csv(_MF_KEEP, dtype=str, keep_default_na=False)
    _n = _pd.read_csv(_MF_S + "/out/submission.csv", dtype=str, keep_default_na=False)
    assert list(_a.columns) == list(_n.columns), "columns"
    assert list(_a.molecule_id) == list(_n.molecule_id), "molecules"
    _cnt = lambda d: d.smiles.str.split(";").apply(lambda g: len([x for x in g if x.strip()]))  # noqa: E731
    assert ((_cnt(_n) >= 1) | (_cnt(_a) == 0)).all() and (_n.smiles.str.split(";").str.len() <= 25).all(), "guesses"
    _sh.copy(_MF_S + "/out/submission.csv", _MF_W + "/submission.csv.mftmp")
    _o.replace(_MF_W + "/submission.csv.mftmp", _MF_W + "/submission.csv")
    _sh.copy(_MF_S + "/out/mf_status.json", _MF_W + "/mf_status.json")
    print("submission.csv = n523 re-ranked by the H-MULTIFAM ensemble", flush=True)
except Exception as _e:
    print("multifam skipped, n523 stays:", repr(_e)[:1500], flush=True)
    try:
        if _o.path.exists(_MF_KEEP):
            _sh.copy(_MF_KEEP, _MF_W + "/submission.csv.mftmp")
            _o.replace(_MF_W + "/submission.csv.mftmp", _MF_W + "/submission.csv")
    except Exception as _e2:
        print("could not put n523 back:", repr(_e2), flush=True)
'''


def build(base_dir, out_dir, slug, dataset, mark=None, user="ikeda0516"):
    """Write the notebook and its kernel metadata to out_dir (refused when the code differs from the bundle mark's)."""
    if mark is not None:
        got = json.loads(Path(mark).read_text()).get("code_sha256")
        if got != code_hashes():
            raise SystemExit(f"the code differs from {mark}: re-bundle (and upload a new dataset version) first")
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    meta = json.loads((base_dir / "kernel-metadata.json").read_text())
    nbs = sorted(base_dir.glob("*.ipynb"))
    if len(nbs) != 1:
        raise SystemExit(f"{base_dir}: want one notebook, found {len(nbs)}")
    nb = json.loads(nbs[0].read_text())
    nb["cells"].append(dict(cell_type="code", execution_count=None, id="casmi-mf-0", metadata={}, outputs=[],
                            source=cell()))
    data = list(meta.get("dataset_sources", []))
    if dataset not in data:
        data.append(dataset)
    keep = ("language", "kernel_type", "enable_gpu", "enable_tpu", "keywords", "kernel_sources", "competition_sources",
            "model_sources", "docker_image", "machine_shape")
    new = {k: meta[k] for k in keep if k in meta}
    new.update(id=f"{user}/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True, dataset_sources=data,
               enable_internet=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1))
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new, indent=1))
    return len(nb["cells"])


def main(argv):
    """Run the command line."""
    if argv[:1] == ["bundle"] and 4 <= len(argv) <= 6:
        print(json.dumps(bundle(*argv[1:]), indent=1))
        return 0
    if argv[:1] == ["build"] and len(argv) in (5, 6):
        print("cells", build(*argv[1:]))
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
