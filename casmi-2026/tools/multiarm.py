#!/usr/bin/env python3
"""11-24 H-MULTIARM (PLAN.md): many settings of a public notebook's post-processing in ONE run.
The 0.505 notebook spends 110 min in its pipeline (cell 7) and ~30 min in the post-processing cells 8-22, all of which read and rewrite
files in /kaggle/working. This tool writes a notebook that runs cells 0..POST-1 once, then the post cells for the base arm (unchanged),
at every post cell where some arm diverges it snapshots the working files and the kernel's globals, runs those arms (each restores the
snapshot, re-executes cell 0 with its edits (constants), executes its edited post cells, and keeps its
submission.csv as arms/sub_<arm>.csv), restores the snapshot, deletes it and goes on with the base arm: one snapshot at a time. Session clocks (NB_T0) are shifted so that time guards see the base arm's elapsed time.
Arms (TSV as tools/nbvar.py): name <TAB> edit ...; edit 'OLD=>NEW' replaces one whole code line of cell 0 or of a post cell; '@N' forces
divergence at post cell N (a replay check). A cell-0 edit must only change names that no cell 1..POST-1 reads (else the arm would need the
pipeline again): refused.
  multiarm.py build NB_IN NB_OUT --arms ARMS.tsv [--post 8]
Tests: tests/test_multiarm.py."""

import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nbvar as NV

RUNNER = r"""
# ---- H-MULTIARM runner (tools/multiarm.py) ----
import re, os as _ma_os, shutil as _ma_sh, json as _ma_json, time as _ma_time, copy as _ma_copy, traceback as _ma_tb
_MA_WORK = _ma_os.getcwd(); _MA_TMP = _ma_os.environ.get('MA_TMP', '/tmp/multiarm'); _MA_OUT = _ma_os.path.join(_MA_TMP, 'arms')
_ma_os.makedirs(_MA_OUT, exist_ok=True)
_MA_SKIP = {'In', 'Out', 'exit', 'quit', 'get_ipython'}
def _ma_keep(k):
    return not (k.startswith('_ma_') or k.startswith('_MA_') or k in _MA_SKIP or k.startswith('__') or re.match(r'^_i*\d*$', k) or k in ('_ih', '_oh', '_dh'))
def _ma_dc(v):
    try:
        import pandas as _pd, numpy as _np
        if isinstance(v, (dict, list, set, _pd.DataFrame, _pd.Series, _np.ndarray)): return _ma_copy.deepcopy(v)
    except Exception:
        pass
    return v
def _ma_snap(d):
    p = _ma_os.path.join(_MA_TMP, f'snap{d}')
    if _ma_os.path.exists(p): _ma_sh.rmtree(p)
    _ma_sh.copytree(_MA_WORK, p, symlinks=True)
    g = {k: _ma_dc(v) for k, v in globals().items() if _ma_keep(k)}
    return dict(files=p, g=g, elapsed=_ma_time.time() - globals().get('NB_T0', _ma_time.time()))
def _ma_restore(s):
    for n in _ma_os.listdir(_MA_WORK):
        q = _ma_os.path.join(_MA_WORK, n)
        _ma_sh.rmtree(q) if _ma_os.path.isdir(q) and not _ma_os.path.islink(q) else _ma_os.remove(q)
    _ma_sh.copytree(s['files'], _MA_WORK, symlinks=True, dirs_exist_ok=True)
    G = globals()
    for k in [k for k in G if _ma_keep(k) and k not in s['g']]: del G[k]
    G.update({k: _ma_dc(v) for k, v in s['g'].items()})
    if 'NB_T0' in G: G['NB_T0'] = _ma_time.time() - s['elapsed']
def _ma_exec(name, i, src):
    t = _ma_time.time()
    try:
        exec(compile(src, f'arm_{name}_cell{i}', 'exec'), globals()); return dict(cell=i, s=round(_ma_time.time() - t, 1), ok=True)
    except BaseException as e:
        return dict(cell=i, s=round(_ma_time.time() - t, 1), ok=False, err=repr(e)[:300], tb=_ma_tb.format_exc()[-1500:])
def _ma_keep_sub(name, log):
    p = _ma_os.path.join(_MA_WORK, 'submission.csv')
    if _ma_os.path.isfile(p): _ma_sh.copyfile(p, _ma_os.path.join(_MA_OUT, f'sub_{name}.csv'))
    else: log.append(dict(cell=-1, ok=False, err='no submission.csv'))
_MA_REPORT = {}
def _ma_arm(_ma_name, _ma_d, _ma_c0, _ma_cells, _ma_s):
    _t = _ma_time.time(); _log = []
    try:
        _ma_restore(_ma_s)
        if _ma_c0 is not None: _log.append(_ma_exec(_ma_name, 0, _ma_c0))
        for _i in range(_ma_d, _MA_POST + len(_MA_BASE)): _log.append(_ma_exec(_ma_name, _i, _ma_cells[_i - _MA_POST]))
        _ma_keep_sub(_ma_name, _log)
    except BaseException as _e:
        _log.append(dict(cell=-1, ok=False, err=repr(_e)[:300], tb=_ma_tb.format_exc()[-1500:]))
    _MA_REPORT[_ma_name] = dict(diverge=_ma_d, s=round(_ma_time.time() - _t, 1), cells=_log)
    print('arm', _ma_name, 'diverge', _ma_d, _MA_REPORT[_ma_name]['s'], 's', 'failed cells', [c['cell'] for c in _log if not c['ok']], flush=True)
    _ma_json.dump(_MA_REPORT, open(_ma_os.path.join(_MA_OUT, 'arms_report.json'), 'w'), indent=1)
# one snapshot at a time (11-25: disk): at each divergence point run its arms, restore, go on with the base arm
_MA_T = _ma_time.time(); _ma_log = []
for _ma_i in range(_MA_POST, _MA_POST + len(_MA_BASE)):
    if _ma_i in _MA_NEED:
        _ma_s = _ma_snap(_ma_i)
        for _ma_name, (_ma_d, _ma_c0, _ma_cells) in _MA_ARMS.items():
            if _ma_d == _ma_i: _ma_arm(_ma_name, _ma_d, _ma_c0, _ma_cells, _ma_s)
        _ma_restore(_ma_s); _ma_sh.rmtree(_ma_s['files'], ignore_errors=True); del _ma_s
    _ma_log.append(_ma_exec('base', _ma_i, _MA_BASE[_ma_i - _MA_POST]))
_ma_keep_sub('base', _ma_log); _MA_REPORT['base'] = dict(diverge=None, s=round(_ma_time.time() - _MA_T, 1), cells=_ma_log)
_MA_FINAL = _ma_os.path.join(_MA_OUT, 'sub_base.csv')
if _ma_os.path.isfile(_MA_FINAL): _ma_sh.copyfile(_MA_FINAL, _ma_os.path.join(_MA_WORK, 'submission.csv'))   # the notebook's own result = base
_ma_sh.copytree(_MA_OUT, _ma_os.path.join(_MA_WORK, 'arms'), dirs_exist_ok=True)
_ma_json.dump(_MA_REPORT, open(_ma_os.path.join(_MA_WORK, 'arms', 'arms_report.json'), 'w'), indent=1)
print('MULTIARM_DONE', len(_MA_REPORT), 'arms', flush=True)
"""


def _src(c):
    return (
        c["source"]
        if isinstance(c["source"], list)
        else c["source"].splitlines(True)
    )


def _names(line):
    """names assigned on a config line: 'A, B = 1, 2' -> [A, B]"""
    m = re.match(
        r"^\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*=(?!=)",
        line,
    )
    return [n.strip() for n in m.group(1).split(",")] if m else []


def plan(cells, arms, post):
    """cells: code-cell sources (str); arms: {name: [edits]} -> {name: (diverge, cell0 source or None, [post sources])}, sorted needs"""
    out = {}
    for name, edits in arms.items():
        src = [list(c.splitlines(True)) for c in cells]
        touched = set()
        forced = None
        c0 = False
        for e in edits:
            if re.fullmatch(r"@\d+", e.strip()):
                forced = int(e.strip()[1:])
                if not post <= forced < len(cells):
                    raise ValueError(f"{name}: {e} is not a post cell")
                continue
            if "=>" not in e:
                raise ValueError(f"{name}: edit without '=>': {e!r}")
            a, b = (x.rstrip() for x in e.split("=>", 1))
            hits = [
                (ci, li)
                for ci in [0] + list(range(post, len(cells)))
                for li, l in enumerate(src[ci])
                if l.rstrip("\n").rstrip() == a
            ]
            if len(hits) != 1:
                raise ValueError(
                    f"{name}: {a!r}: {len(hits)} whole-line matches in cell 0 and the post cells (need 1)"
                )
            ci, li = hits[0]
            src[ci][li] = b + ("\n" if src[ci][li].endswith("\n") else "")
            if ci == 0:
                c0 = True
                ns = _names(a)
                if not ns:
                    raise ValueError(
                        f"{name}: cell-0 edit {a!r} assigns no name"
                    )
                for n in ns:
                    pat = re.compile(r"\b" + re.escape(n) + r"\b")
                    if any(pat.search(cells[i]) for i in range(1, post)):
                        raise ValueError(
                            f"{name}: {n} is read before the post cells: needs a full run"
                        )
                    use = [
                        i
                        for i in range(post, len(cells))
                        if pat.search(cells[i])
                    ]
                    touched.update(use or [len(cells) - 1])
            else:
                touched.add(ci)
        if forced is not None:
            touched.add(forced)
        if not touched:
            raise ValueError(f"{name}: no edit (the base arm is always run)")
        out[name] = (
            min(touched),
            "".join(src[0]) if c0 else None,
            ["".join(s) for s in src[post:]],
        )
    return out


def build(nb_in, nb_out, arms_file, post=8):
    nb = json.load(open(nb_in, encoding="utf-8"))
    arms = NV.variants(arms_file)
    if "base" in arms:
        raise ValueError("'base' is reserved for the unchanged arm")
    code = [
        i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"
    ]
    cells = ["".join(_src(nb["cells"][i])) for i in code]
    P = plan(cells, arms, post)
    head = (
        f"_MA_POST = {post}\n_MA_BASE = {cells[post:]!r}\n"  # Python literals (repr), not JSON
        f"_MA_ARMS = { ({k: (d, c0, cs) for k, (d, c0, cs) in P.items()})!r}\n_MA_NEED = {sorted({d for d, _, _ in P.values()})}\n"
    )
    keep = [
        c
        for j, c in enumerate(nb["cells"])
        if not (c.get("cell_type") == "code" and code.index(j) >= post)
    ]
    keep.append(
        dict(
            cell_type="code",
            execution_count=None,
            metadata={},
            outputs=[],
            source=(head + RUNNER).splitlines(True),
        )
    )
    nb["cells"] = keep
    tmp = str(nb_out) + ".tmp"
    json.dump(
        nb, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1
    )
    os.replace(tmp, nb_out)
    return P


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("nb_in")
    ap.add_argument("nb_out")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--post", type=int, default=8)
    a = ap.parse_args(argv)
    P = build(a.nb_in, a.nb_out, a.arms, a.post)
    for k, (d, c0, _) in P.items():
        print(f"{k}: diverge at cell {d}{' (+ cell 0)' if c0 else ''}")


if __name__ == "__main__":
    main()
