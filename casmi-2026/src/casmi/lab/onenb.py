"""H-STACK1 in the notebook: p5d1 re-ranked by a frozen one-chain stack.

The inputs are what the p5d1 notebook leaves in /kaggle/working: the
0.505 chain's list before the own post-processing
(submission_before_post.csv = ma5_base), its scored candidates
(neural_ours.parquet) and p5d1 itself (submission.csv); plus the
competition's test.parquet. Everything after is the lab's own code on a
pack of the test built without answers: pack.cv (candidates and
graphs), train.score_cv (the frozen RankLab models), stack.rescore (the
frozen networks of the stack). A molecule the pack does not hold keeps
p5d1's list.

usage: python -m casmi.lab.onenb BUNDLE WORKING TEST SCRATCH [DEVICE [GUARD]]
  writes SCRATCH/submission.csv (the caller checks it and copies it);
  exit code 0 only when the whole file was made.
BUNDLE: stack/{stack.pt, stack.json}, models/<id>/{config.json,
model.pt}, and the mark file. Tests: tests/test_onenb.py.
"""

import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi.lab import cvset, net, pack, stack, train

TOP = 25
MARK = "casmi_stack1_bundle.json"
# Share of molecules whose first candidate leaves p5d1's: 0.145-0.436 on
# the 22 CV sets (nk2f, nkf the highest; 12-04). Far more = broken inputs.
GUARD = 0.60
RDKIT = "2026.03.3"
# Shares of the scored candidates holding each value, never lower on the
# CV sets than: library_max and neural_* 1.00, ice 0.59, gl 0.69; graphs
# made 0.72 (np2b2f). Below these floors the inputs are not the ones the
# stack learned on (a failed ICE or GL stage, a broken file).
FLOOR = dict(ice=0.3, gl=0.3)
FLOOR_OTHER = 0.95
FLOOR_GRAPHS = 0.5
MIN_FREE_GB = 6.0


class Refused(Exception):
    """The new order is not used."""


def precision(dev):
    """Score in full precision where bfloat16 is not native (T4)."""
    ok = str(dev).startswith("cuda") and torch.cuda.is_available()
    if ok:
        try:
            ok = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            ok = torch.cuda.is_bf16_supported()
    if not ok:
        train.amp = contextlib.nullcontext


def free_gb():
    """Return the free memory: the machine's and the cgroup's, the less."""
    out = 1e9
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                out = int(line.split()[1]) / 2**20
    except OSError:
        pass
    for lim, use in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
         "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            a = open(lim).read().strip()
            if a.isdigit() and int(a) < 1 << 50:
                out = min(out, (int(a) - int(open(use).read())) / 2**30)
            break
        except (OSError, ValueError):
            pass
    return out


def check_inputs(z):
    """Raise Refused when the pack is not like the CV packs."""
    from casmi.lab.names import NUM

    sc = z["c_scored"] > 0
    if not sc.any():
        raise Refused("no scored candidates")
    for i, name in enumerate(NUM):
        share = float(np.isfinite(z["c_num"][sc, i]).mean())
        if share < FLOOR.get(name, FLOOR_OTHER):
            raise Refused(f"{name} held by {share:.1%} of the scored")
    ok = float(z["c_ok"].mean())
    if ok < FLOOR_GRAPHS:
        raise Refused(f"graphs for {ok:.1%} of the candidates")


def pack_test(test, base_csv, ours, out):
    """Return the sets of the test (no answers) and its npz."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(base_csv).iloc[:, 0].astype(str).drop_duplicates()
    ans = out / "ans_test.parquet"
    pd.DataFrame(dict(molecule_id=ids, ik14c="", set="T")).to_parquet(ans)
    files = dict(
        test=Path(test),
        ans=ans,
        ours=Path(ours),
        lists={"ma5_base": Path(base_csv)},
    )
    pack.cv(out, None, ["test"], files)
    return cvset.Sets(out / "cv", ["test"]), np.load(out / "cv/test.npz")


def model_scores(sets, folder, ids, dev):
    """Return {model id: flat scores} of the frozen models."""
    out = {}
    for i in ids:
        d = Path(folder) / i
        c = json.loads((d / "config.json").read_text())["model"]
        m = net.Ranker(c)
        state = torch.load(
            d / "model.pt", map_location="cpu", weights_only=True
        )
        m.load_state_dict({k: v.float() for k, v in state.items()})
        try:
            m = m.to(dev).eval()
            out[i] = train.score_cv(m, sets, c["n_peak"], dev)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            m = m.to("cpu").eval()
            out[i] = train.score_cv(m, sets, c["n_peak"], "cpu")
        del m
    return out


def orders(sets, z, s):
    """Return {molecule: [smiles]} by the scores (ties: the pack's order)."""
    s = s.cpu().numpy()
    out = {}
    for r, m in enumerate(z["m_id"]):
        rows = np.flatnonzero(z["c_mol"] == r)
        pos = sets.c_pos[rows]
        v = s[r, pos]
        keep = np.isfinite(v)
        if keep.any():
            idx = rows[keep][np.lexsort((pos[keep], -v[keep]))]
            out[str(m)] = list(dict.fromkeys(z["c_smiles"][idx]))[:TOP]
    return out


def run(bundle, working, test, scratch, dev="cpu", guard=GUARD, log=print):
    """Return the re-ranked p5d1 (a DataFrame); raise if not usable."""
    bundle, working = Path(bundle), Path(working)
    if not (bundle / MARK).is_file():
        raise FileNotFoundError("not a stack1 bundle")
    p5 = pd.read_csv(working / "submission.csv", dtype=str)
    p5["molecule_id"] = p5.molecule_id.astype(str)
    sets, z = pack_test(
        test,
        working / "submission_before_post.csv",
        working / "neural_ours.parquet",
        scratch,
    )
    check_inputs(z)
    saved = stack.load(bundle / "stack")
    precision(dev)
    models = model_scores(sets, bundle / "models", saved["models"], dev)
    s = stack.rescore(saved, sets, models)
    new = orders(sets, z, s)
    import metric

    out, moved, n = [], 0, 0
    for m, v in zip(p5.molecule_id, p5.smiles.fillna(""), strict=True):
        old = [x.strip() for x in v.split(";") if x.strip()]
        got = new.get(m)
        if got:
            n += 1
            a = metric.ik14(got[0])
            moved += a is None or old[:1] == [] or a != metric.ik14(old[0])
            out.append(";".join(got))
        else:
            out.append(v)
    share = moved / max(n, 1)
    log(f"stack1: {n} of {len(p5)} molecules re-ranked, new first {moved} "
        f"({share:.1%})")
    if n == 0 or share > guard:
        raise Refused(f"{n} re-ranked, {share:.1%} new first")
    res = p5[["molecule_id"]].copy()
    res["smiles"] = out
    return res


def main(argv):
    """Write SCRATCH/submission.csv; 0 when it is whole."""
    bundle, working, test, scratch = (Path(x) for x in argv[:4])
    dev = argv[4] if len(argv) > 4 else "cpu"
    guard = float(argv[5]) if len(argv) > 5 else GUARD
    try:
        try:  # this process, not the notebook, is the one to go
            open("/proc/self/oom_score_adj", "w").write("1000")
        except OSError:
            pass
        if free_gb() < MIN_FREE_GB:
            raise Refused(f"only {free_gb():.1f} GB free")
        import rdkit

        if rdkit.__version__ != RDKIT:
            raise Refused(f"RDKit {rdkit.__version__}")
        res = run(bundle, working, test, scratch, dev, guard)
        Path(scratch).mkdir(parents=True, exist_ok=True)
        part = Path(scratch) / "submission.part.csv"
        res.to_csv(part, index=False)
        part.replace(Path(scratch) / "submission.csv")
        return 0
    except Exception as e:  # noqa: BLE001
        print("stack1 not used:", repr(e)[:300], flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
