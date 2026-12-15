#!/usr/bin/env python3
"""The p5d1 notebook + the H-STACK1 re-rank cell (PLAN.md H-STACK1 (e)).

The notebook = casmi-own-p5d1 UNCHANGED + one cell. The cell finds the
bundle (a private dataset, flat: the frozen stack of the run and its
RankLab models; tools/stack1nb.py bundle) by its mark file, writes the
lab's code (embedded in the cell) next to it under /tmp, runs
casmi.lab.onenb in its own process (killed 10 min before 9 h from the
start - 15 min, at most 40 min), checks the file it wrote and only then replaces
submission.csv. Any failure leaves p5d1.

  stack1nb.py bundle RUN_DIR RUNS_DIR OUT      (the dataset's folder)
  stack1nb.py build P5D1_DIR OUT SLUG DATASET
Tests: tests/test_stack1nb.py.
"""

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE = ("chem", "net", "names", "cvset", "stack", "ens", "train", "pack",
        "onenb")
MARK = "casmi_stack1_bundle.json"


def copy_code(dest):
    """Copy the lab's code the re-rank needs into a bundle."""
    dest = Path(dest)
    lab = dest / "src/casmi/lab"
    lab.mkdir(parents=True, exist_ok=True)
    (dest / "src/casmi/__init__.py").write_text("")
    (lab / "__init__.py").write_text("")
    for n in CODE:
        shutil.copyfile(REPO / f"src/casmi/lab/{n}.py", lab / f"{n}.py")
    (dest / "tools").mkdir(exist_ok=True)
    shutil.copyfile(REPO / "tools/metric.py", dest / "tools/metric.py")


def bundle(run_dir, runs_dir, out):
    """Write the dataset's flat folder: stack, models, mark (no code).

    Kaggle's upload skips folders, so the files are flat; the cell puts
    them back in the layout casmi.lab.onenb reads.
    """
    run_dir, runs_dir, out = Path(run_dir), Path(runs_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("stack.pt", "stack.json"):
        shutil.copyfile(run_dir / f, out / f)
    meta = json.loads((run_dir / "stack.json").read_text())
    for i in meta["models"]:
        shutil.copyfile(runs_dir / i / "model.pt", out / f"{i}.model.pt")
        cfg = json.loads((runs_dir / i / "config.json").read_text())
        (out / f"{i}.config.json").write_text(json.dumps(cfg))
    (out / MARK).write_text(json.dumps(dict(run=run_dir.name,
                                            models=meta["models"])))


def code_files():
    """Return {path in the bundle: source} of the code the cell writes."""
    out = {"src/casmi/__init__.py": "", "src/casmi/lab/__init__.py": ""}
    for n in CODE:
        out[f"src/casmi/lab/{n}.py"] = (REPO / f"src/casmi/lab/{n}.py").read_text()
    out["tools/metric.py"] = (REPO / "tools/metric.py").read_text()
    return out


def cell(working="/kaggle/working", input_root="/kaggle/input",
         scratch="/tmp/stack1", guard=None, session_s=9 * 3600,
         stop_before=15 * 60, most=40 * 60, need=120):
    """Return the code of the cell appended to the p5d1 notebook."""
    extra = [] if guard is None else [str(guard)]
    return f'''# ---- CASMI own: H-STACK1 re-rank of p5d1 (frozen one-chain stack; PLAN.md H-STACK1, EXP-137) ----
import os as _o, sys as _s, time as _t, glob as _g, shutil as _sh, subprocess as _sp
_S1_W, _S1_S = {working!r}, {scratch!r}
try:
    _S1_T0 = globals().get("NB_T0")
    if not isinstance(_S1_T0, (int, float)):
        _S1_T0 = _t.time()
    _S1_END = _S1_T0 + {session_s} - {stop_before}
    _left = min({most}, _S1_END - _t.time())
    if _left < {need}:
        raise TimeoutError(f"only {{_left:.0f}} s left")
    _marks = sorted((x for d in ("/*", "/*/*", "/*/*/*", "/*/*/*/*")
                     for x in _g.glob({input_root!r} + d + "/{MARK}")), key=len)
    if not _marks:
        raise FileNotFoundError("no stack1 bundle")
    _flat = _o.path.dirname(_marks[0])
    _b = _S1_S + "/bundle"
    _sh.rmtree(_S1_S, ignore_errors=True)
    for _p, _src in {code_files()!r}.items():
        _o.makedirs(_o.path.dirname(_b + "/" + _p), exist_ok=True)
        open(_b + "/" + _p, "w").write(_src)
    _o.makedirs(_b + "/stack")
    for _f in ("stack.pt", "stack.json"):
        _sh.copy(_flat + "/" + _f, _b + "/stack/" + _f)
    import json as _json
    for _i in _json.load(open(_marks[0]))["models"]:
        _o.makedirs(_b + "/models/" + _i)
        _sh.copy(_flat + "/" + _i + ".model.pt", _b + "/models/" + _i + "/model.pt")
        _sh.copy(_flat + "/" + _i + ".config.json", _b + "/models/" + _i + "/config.json")
    _sh.copy(_marks[0], _b + "/{MARK}")
    _sh.copy(_S1_W + "/submission.csv", _S1_W + "/submission_p5d1.csv")
    try:
        import torch as _torch
        _dev = "cuda" if _torch.cuda.is_available() else "cpu"
    except Exception:
        _dev = "cpu"
    _env = dict(_o.environ, PYTHONPATH=_b + "/src" + _o.pathsep + _b + "/tools")
    _comp = globals().get("COMP")
    _test = ([_comp + "/test.parquet"] if isinstance(_comp, str) and _o.path.isfile(_comp + "/test.parquet") else []) \
        or sorted(_g.glob({input_root!r} + "/competitions/*/test.parquet")) \
        or sorted(_g.glob({input_root!r} + "/enveda-*/test.parquet"))
    _r = _sp.run([_s.executable, "-m", "casmi.lab.onenb", _b, _S1_W, _test[0], _S1_S + "/out", _dev] + {extra!r},
                 env=_env, cwd=_S1_S, capture_output=True, text=True, errors="replace",
                 timeout=_left, start_new_session=True)
    print(_r.stdout[-1500:], _r.stderr[-800:])
    if _r.returncode != 0:
        raise RuntimeError(f"onenb rc {{_r.returncode}}")
    import pandas as _pd
    _a = _pd.read_csv(_S1_W + "/submission_p5d1.csv", dtype=str, keep_default_na=False)
    _n = _pd.read_csv(_S1_S + "/out/submission.csv", dtype=str, keep_default_na=False)
    assert list(_a.molecule_id) == list(_n.molecule_id)
    assert (_n.smiles.str.len() > 0).all() and _n.smiles.str.split(";").str.len().max() <= 25
    _sh.copy(_S1_S + "/out/submission.csv", _S1_W + "/submission.csv.s1tmp")
    _o.replace(_S1_W + "/submission.csv.s1tmp", _S1_W + "/submission.csv")
    print("submission.csv = p5d1 re-ranked by the H-STACK1 stack", flush=True)
except Exception as _e:
    print("stack1 skipped, p5d1 stays:", repr(_e))
    try:
        if _o.path.exists(_S1_W + "/submission_p5d1.csv"):
            _sh.copy(_S1_W + "/submission_p5d1.csv", _S1_W + "/submission.csv.s1tmp")
            _o.replace(_S1_W + "/submission.csv.s1tmp", _S1_W + "/submission.csv")
    except Exception as _e2:
        print("could not put p5d1 back:", repr(_e2))
'''


def build(base_dir, out_dir, slug, dataset, user="ikeda0516"):
    """Write the notebook and its kernel metadata to out_dir."""
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    meta = json.loads((base_dir / "kernel-metadata.json").read_text())
    nb = json.loads(next(iter(sorted(base_dir.glob("*.ipynb")))).read_text())
    nb["cells"].append(dict(cell_type="code", execution_count=None,
                            id="casmi-stack1-0", metadata={}, outputs=[],
                            source=cell()))
    data = list(meta.get("dataset_sources", []))
    if dataset not in data:
        data.append(dataset)
    meta.update(id=f"{user}/{slug}", title=slug, code_file=f"{slug}.ipynb",
                is_private=True, dataset_sources=data, enable_internet=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1))
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))


def main(argv):
    """Run the command line."""
    if argv[:1] == ["bundle"] and len(argv) == 4:
        bundle(*argv[1:])
        return 0
    if argv[:1] == ["build"] and len(argv) == 5:
        build(*argv[1:])
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
