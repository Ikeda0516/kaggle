"""Prepare the final freeze: the best models retrained on all the data.

The configurations are chosen by the tune half only. Each is trained on
the whole pack (the CV structures and the np-examples included, as a
submission would be), saved with its hash, and the saved file is loaded
and scored twice to see that it is whole and deterministic.
The numbers of these models on the CV sets are no evidence (the answers
are in their training data) and are not reported.
"""

import shutil
import time
from pathlib import Path

import numpy as np
import torch

from casmi import track
from casmi.lab import apply, cvset, space, train

KEEP = 12


def choose(stream, n=5):
    """Return the best distinct configurations of the highest rungs."""
    out, seen = [], set()
    for rung in reversed(range(len(space.RUNGS))):
        for r in stream.trained(rung):
            if r["number"] not in seen and len(out) < n:
                seen.add(r["number"])
                out.append(r)
    return out


def prune(folder):
    """Keep only the newest frozen models."""
    old = sorted(folder.glob("f*"), key=lambda p: p.stat().st_mtime)
    for d in old[:-KEEP]:
        if d.is_dir() and not d.is_symlink():
            shutil.rmtree(d)


def job(lab, rid, cfg, log=print):
    """Train one frozen model; return its record."""
    folder = Path(lab.a.root) / "freeze"
    folder.mkdir(exist_ok=True)
    top = choose(lab.stream)
    if not top:
        return dict(kind="freeze", note="nothing to freeze yet")
    pick = top[cfg["seed"] % len(top)]
    c, seed = pick["task"]["model"], 100 + cfg["seed"]
    steps = int(space.RUNGS[pick["rung"]] * lab.a.scale * 1.2)
    run = lab.stream.runs / rid
    data = train.Data(lab.a.pack, lab.dev, "full")
    t0 = time.time()
    model, hist = train.train(
        data, c, steps, seed, log, lab.halt(rid), run / "ckpt.pt"
    )
    del data
    torch.cuda.empty_cache()
    d = folder / rid
    d.mkdir(exist_ok=True)
    state = {k: v.half().cpu() for k, v in model.state_dict().items()}
    torch.save(state, d / "model.pt")
    cvset.dump(d / "config.json", dict(model=c, steps=steps, seed=seed))
    (run / "ckpt.pt").unlink(missing_ok=True)
    t1 = time.time()
    a = train.score_cv(model, lab.sets, c["n_peak"], lab.dev)
    seconds = time.time() - t1
    saved, n_peak = apply.load_one(d, lab.dev)
    b = train.score_cv(saved, lab.sets, n_peak, lab.dev)
    again = train.score_cv(saved, lab.sets, n_peak, lab.dev)
    rec = dict(
        kind="freeze",
        source=pick["id"],
        source_rung=pick["rung"],
        steps=steps,
        train_seed=seed,
        train_seconds=round(t1 - t0),
        molecules=lab.sets.n,
        score_seconds=round(seconds, 1),
        saved_difference=float(np.nanmax(np.abs(a - b))),
        saved_correlation=float(
            np.corrcoef(a[lab.sets.ok], b[lab.sets.ok])[0, 1]
        ),
        repeat_difference=float(np.nanmax(np.abs(b - again))),
        sha256=track.sha256(d / "model.pt"),
        size_mb=round((d / "model.pt").stat().st_size / 1e6, 1),
        folder=str(d),
        hist=hist[-10:],
    )
    cvset.dump(d / "manifest.json", rec)
    prune(folder)
    return rec
