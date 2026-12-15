"""H-STACK1: stackings with what one run of the 0.505 chain gives.

The full stackings (kind "stack") read the lists of two chains (0.505
and the 0.509 arms); a notebook would have to run both. These jobs
(kind "stack1", ids q00000...) use the 0.505 chain's list, our own list
and the chain's scored candidates only (PLAN.md H-STACK1, 12-03). They
share the lab's run directory and lock with the workers.

    python -m casmi.lab.single PACK ROOT --first 0 --count 300
    python -m casmi.lab.single PACK ROOT --report oof/stack1_report.md

Every job keeps its four final networks in its run directory
(stack.pt, stack.json): the notebook uses exactly the evaluated ones.
A GPU error or an interruption gives the seed back (its directory is
removed); five failures in a row stop the runner.
"""

import argparse
import json
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from casmi.lab import cvset, stack, worker
from casmi.lab.names import OLD

ONE = stack.ONE_CHAIN
STOP = "STOP_STACK1"
IN_A_ROW = 5


def log(*a):
    """Print with the time."""
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def lab_of(a):
    """Return a worker's state with the sets and the models loaded.

    Like worker.Lab.load_sets, without rescoring the later sets (the
    workers do that).
    """

    class A:
        cuda = not a.cpu and torch.cuda.is_available()
        pack, hours, src, oof = a.pack, 1e4, None, None
        root = a.root

    if not a.cpu and not A.cuda:
        raise RuntimeError("no GPU")
    lab = worker.Lab(A)
    found = {p.stem for p in (Path(a.pack) / "cv").glob("*.npz")}
    found = {n for n in found if "." not in n and lab.complete(n)}
    names = [n for n in OLD if n in found] + sorted(found - set(OLD))
    lab.sets = cvset.load(a.pack, names, lab.dev)
    lab.set_names = names
    with lab.stream.lock():
        lab.stream.refresh()
    log("sets", names, "width", lab.sets.width)
    return lab


def run(a):
    """Run the jobs first .. first + count - 1 that nobody claimed."""
    lab = lab_of(a)
    models = lab.models()
    log("models", len(models))
    st = lab.stream
    bad = 0

    def term(*_):
        raise SystemExit(143)

    old = signal.signal(signal.SIGTERM, term)
    try:
        for seed in range(a.first, a.first + a.count):
            if (Path(a.root) / STOP).exists() or (
                Path(a.root) / "STOP"
            ).exists():
                log("STOP")
                break
            rid = f"q{seed:05d}"
            cfg = dict(kind="stack1", seed=seed, lists=list(ONE))
            with st.lock():
                if not st.claim(rid, cfg):
                    continue
            if one(lab, models, seed, rid):
                bad = 0
            else:
                bad += 1
                if bad >= IN_A_ROW:
                    log("five failures in a row: the runner stops")
                    return 3
                time.sleep(min(60 * bad, a.pause))
    finally:
        signal.signal(signal.SIGTERM, old)
    return 0


def give_back(st, rid):
    """Remove a claimed run that has no result (the seed may run again)."""
    d = st.runs / rid
    with st.lock():
        if not (d / "result.json").exists():
            shutil.rmtree(d, ignore_errors=True)


def one(lab, models, seed, rid):
    """Run one claimed job; return False if it failed."""
    st = lab.stream
    d = st.runs / rid
    t0 = time.time()
    try:
        r = stack.job(
            lab.sets,
            models,
            seed,
            log,
            lab.halt(rid),
            lists=ONE,
            keep=d,
        )
        r = dict(r, id=rid, seconds=round(time.time() - t0))
        cvset.dump(d / "result.json", r)
        log("done", rid, r["seconds"], "s tune", round(r["tune"], 4))
        return True
    except Exception as e:  # noqa: BLE001
        text = traceback.format_exc()[-3000:]
        log("FAILED", rid, text)
        if worker.gpu_error(e):
            give_back(st, rid)
            if lab.dev.type == "cuda":
                torch.cuda.empty_cache()
        else:
            cvset.dump(d / "failed.json", dict(error=repr(e)[:300], text=text))
        return False
    except BaseException:
        log("interrupted", rid)
        give_back(st, rid)
        raise


def summary(root):
    """Return the finished stack1 records, the best clean tune first."""
    out = []
    for f in sorted((Path(root) / "runs").glob("q*/result.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if r.get("kind") == "stack1":
            out.append(r)
    return sorted(out, key=lambda r: -r["tune"])


def _pm(r, ref, part):
    x = r[ref]
    return f"{x[part]:+.4f} {x[part + '_se']:.4f}"


def report(root, path, top=15):
    """Write the table of the best stack1 jobs (markdown)."""
    rows = summary(root)
    lines = [
        f"# H-STACK1 {time.strftime('%m-%d %H:%M')} "
        "(src/casmi/lab/single.py)",
        "",
        f"finished: {len(rows)}; ordered by the clean tune (out of fold)",
        "",
        "| run | tune | p5 clean hold, SE | base clean hold, SE "
        "| kmax1 clean hold, SE | later vs p5 (n) | first changed | base |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows[:top]:
        p = r["p5"]
        later = f"{p.get('later', float('nan')):+.4f} ({p.get('later_n', 0)})"
        lines.append(
            f"| {r['id']} | {r['tune']:+.4f} | {_pm(r, 'p5', 'clean_hold')} "
            f"| {_pm(r, 'base', 'clean_hold')} "
            f"| {_pm(r, 'kmax1', 'clean_hold')} | {later} "
            f"| {r.get('first_changed')} | {r['options'].get('base')} |"
        )
    Path(path).write_text("\n".join(lines) + "\n")
    return rows


def main(argv=None):
    """Run the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("root")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--pause", type=float, default=60)
    ap.add_argument("--report")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    np.seterr(all="ignore")
    torch.set_num_threads(2)
    if a.report:
        report(a.root, a.report)
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
