"""12-06 H-P5FUSE / H-RAWFUSE (PLAN.md, EXP-150/151): two chains in one notebook.

NOT IN USE (12-06): chain A alone takes about 7 h on Kaggle's hidden test, so B does not fit
in 9 h. An adversarial review found defects to fix before any use: the timeout does not
reach the B kernel (jupyter starts it in its own session) or its stage processes; B's own
time guards count from B's start; the fusion has no deadline; A's kernel may be the OOM
victim while A's list is outside /kaggle/working; nbconvert runs the kernel in the
notebook's folder; the "taut" cache key; an empty A list (the CV returns B's); placeholder
B lists of the fast commit. See PLAN.md 12-06.

The notebook runs chain A (its own cells; with or without the P5 drop) and
leaves A's list in /kaggle/working/submission.csv. dual() then saves A's
list, empties the working directory, runs chain B (another notebook, here
casmi-own-p5d1) as a separate process with nbconvert in that directory,
for at most the time left before LIMIT - MARGIN seconds from the start of
the kernel, and fuses B's list into A's on the metric's keys exactly as
casmi.allnb.fuse does in the CV (RRF: 1/(k+i) for A, w/(k+i) for B, keys
without repeats, 25 kept). Each key is written with A's spelling when A
has it. On any trouble (no time, B fails, B's list does not fit) the
working directory ends with A's list as it was. Tests: tests/test_dualfuse.py.
"""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

LIMIT, MARGIN, MIN_B = 32400, 2400, 3600
_KEYS = {}


def ik14(smiles):
    """Return the metric's key (RemoveStereo, tautomer, InChIKey[:14]) or None."""
    if not isinstance(smiles, str):
        return None
    if smiles in _KEYS:
        return _KEYS[smiles]
    out = None
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        if "taut" not in _KEYS:
            _KEYS["taut"] = rdMolStandardize.TautomerEnumerator()
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            Chem.RemoveStereochemistry(mol)
            out = Chem.MolToInchiKey(_KEYS["taut"].Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError, TypeError):
        out = None
    _KEYS[smiles] = out
    return out


def lists_of(df):
    """Return {molecule: [smiles, ...]} of a submission frame."""
    out = {}
    for m, v in zip(df.molecule_id.astype(str), df.smiles.fillna("").astype(str)):
        out[m] = [x.strip() for x in v.split(";") if x.strip()]
    return out


def fuse_sub(a, b, k, w, top=25, key=ik14):
    """Return A's frame with B fused in (A's molecules and order)."""
    import pandas as pd

    la, lb = lists_of(a), lists_of(b)
    ids = a.molecule_id.astype(str).tolist()
    out = []
    for m, raw in zip(ids, a.smiles.fillna("").astype(str)):
        rep, ka, kb = {}, [], []
        for s in la.get(m, []):
            x = key(s)
            if x and x not in rep:
                rep[x] = s
                ka.append(x)
        if not ka:
            out.append(raw)
            continue
        seen = set()
        for s in lb.get(m, []):
            x = key(s)
            if x and x not in seen:
                seen.add(x)
                kb.append(x)
                rep.setdefault(x, s)
        score = {x: 1.0 / (k + i) for i, x in enumerate(ka)}
        for i, x in enumerate(kb):
            score[x] = score.get(x, 0.0) + w / (k + i)
        fused = sorted(score, key=lambda x: -score[x])[:top]
        out.append(";".join(rep[x] for x in fused))
    return pd.DataFrame({"molecule_id": ids, "smiles": out})


def wipe_dir(d):
    """Empty a directory without following links."""
    for p in Path(d).iterdir():
        if p.is_symlink() or not p.is_dir():
            p.unlink()
        else:
            shutil.rmtree(p)


def run_cmd(cmd, cwd, timeout_s, log):
    """Run cmd in its own process group; kill the group after timeout_s."""
    with open(log, "ab") as f:
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            return p.wait(timeout=max(1, timeout_s))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            return "timeout"


def run_notebook(nb, work, timeout_s, log):
    """Run a notebook with nbconvert in work (the same image and kernel)."""
    out = Path(log).with_suffix(".ipynb")
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
           "--execute", str(nb), "--output", str(out),
           "--ExecutePreprocessor.timeout=-1",
           "--ExecutePreprocessor.kernel_name=python3"]
    return run_cmd(cmd, work, timeout_s, log)


def since_start():
    """Return the seconds since this kernel started (None when unknown)."""
    try:
        import psutil

        return time.time() - psutil.Process(os.getpid()).create_time()
    except Exception:  # noqa: BLE001
        return None


def dual(work, b_nb, k, w, tmp="/tmp/casmi_dual", elapsed=since_start,
         key=ik14, runner=run_notebook, limit=LIMIT, margin=MARGIN, min_b=MIN_B):
    """Run B after A and fuse; return a one-line status."""
    import pandas as pd

    work, tmp = Path(work), Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    a_path = work / "submission.csv"
    if not a_path.is_file():
        return "skipped: no A list"
    a = pd.read_csv(a_path, dtype=str, keep_default_na=False)
    shutil.copyfile(a_path, tmp / "a.csv")
    status, final = None, a
    try:
        el = elapsed()
        budget = None if el is None else limit - margin - el
        if budget is None or budget < min_b:
            status = f"skipped: no time for B (elapsed {el}, budget {budget})"
            return status
        wipe_dir(work)
        shutil.copyfile(b_nb, tmp / "b.ipynb")
        t0 = time.time()
        rc = runner(tmp / "b.ipynb", work, budget, tmp / "b_log.txt")
        secs = round(time.time() - t0)
        b_path = work / "submission.csv"
        if rc != 0 or not b_path.is_file():
            status = f"b failed: rc {rc} after {secs} s, list {b_path.is_file()}"
            return status
        b = pd.read_csv(b_path, dtype=str, keep_default_na=False)
        shutil.copyfile(b_path, tmp / "b.csv")
        ids = set(a.molecule_id.astype(str))
        common = len(ids & set(b.molecule_id.astype(str)))
        if common < max(1, len(ids) // 2):
            status = f"b failed: only {common} of {len(ids)} molecules in B's list"
            return status
        out = fuse_sub(a, b, k, w, key=key)
        assert list(out.molecule_id) == a.molecule_id.astype(str).tolist()
        assert out.smiles.str.len().min() > 0
        changed = int((out.smiles.values != a.smiles.values).sum())
        first = int((out.smiles.str.split(";").str[0].values
                     != a.smiles.str.split(";").str[0].values).sum())
        final = out
        status = (f"fused: k {k} w {w}, B {secs} s, {common} common, "
                  f"{changed} of {len(out)} lists changed, {first} new rank 1")
        return status
    except Exception as e:  # noqa: BLE001
        status = f"b failed: {type(e).__name__}: {str(e)[:200]}"
        final = a
        return status
    finally:
        if status is not None and not status.startswith("skipped"):
            final.to_csv(work / "submission.csv", index=False)
            shutil.copyfile(tmp / "a.csv", work / "submission_a.csv")
            if (tmp / "b.csv").is_file():
                shutil.copyfile(tmp / "b.csv", work / "submission_b.csv")
        if status is not None:
            (work / "own_dual_status.txt").write_text(status + "\n")
        print("own dual:", status, flush=True)
