"""The endless list of experiments, as files in one directory.

runs/<id>/config.json   what to do
runs/<id>/beat          touched while the job runs
runs/<id>/result.json   the numbers (or failed.json)
runs/<id>/scores.npz    one array per CV set

Order: jobs of dead workers, then ensembles, stackings and freezes that
fall due after a number of finished trainings, then promotions (the
best quarter of a rung is trained three times longer), more seeds of
the best, and new configurations (half of them neighbours of the best).
Everything that chooses holds one lock, so two workers never collide.
"""

import contextlib
import fcntl
import json
import os
import shutil
import time
from pathlib import Path

from casmi.lab import cvset, space

STALE = 2400
TRIES = 4


def is_done(d):
    """Tell whether a run directory is finished (well or badly)."""
    return (d / "result.json").exists() or (d / "failed.json").exists()


class Stream:
    """The run directory of one lab."""

    def __init__(self, root):
        self.root = Path(root)
        self.runs = self.root / "runs"
        self.runs.mkdir(parents=True, exist_ok=True)
        self.cache = {}

    @contextlib.contextmanager
    def lock(self):
        """Hold the lab's only lock."""
        with open(self.root / "stream.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def refresh(self):
        """Read the finished runs that are not in memory yet."""
        for d in self.runs.iterdir():
            f = d / "result.json"
            if d.name not in self.cache and f.exists():
                try:
                    self.cache[d.name] = json.loads(f.read_text())
                except (OSError, ValueError):
                    self.cache[d.name] = dict(kind="broken")
        return self.cache

    def names(self, prefix):
        """Return the ids that were claimed."""
        return {d.name for d in self.runs.iterdir() if d.name[0] == prefix}

    def trained(self, rung=None):
        """Return the finished trainings, the best first (tune only)."""
        out = [
            r
            for r in self.cache.values()
            if r.get("kind") == "train" and rung in (None, r["rung"])
        ]
        return sorted(out, key=lambda r: (-r["tune"], -r.get("alone_tune", 0)))

    def claim(self, rid, cfg):
        """Make the run directory; False if it exists already."""
        d = self.runs / rid
        if d.exists():
            return False
        part = self.root / f"claim.{os.getpid()}"
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir()
        cvset.dump(part / "config.json", cfg)
        (part / "beat").touch()
        os.rename(part, d)
        return True

    def beat(self, rid):
        """Tell the others that the job is alive."""
        (self.runs / rid / "beat").touch()

    def release(self, rid, voluntary=True):
        """Give a job back; a voluntary return costs no try."""
        d = self.runs / rid
        with self.lock():
            if voluntary:
                for f in d.glob("try*"):
                    f.unlink()
            os.utime(d / "beat", (1, 1))

    def stale(self):
        """Take over a run whose worker died (at most TRIES times)."""
        now = time.time()
        for d in sorted(self.runs.iterdir()):
            if is_done(d) or not (d / "config.json").exists():
                continue
            beat = d / "beat"
            age = now - beat.stat().st_mtime if beat.exists() else now
            if age < STALE:
                continue
            tries = len(list(d.glob("try*")))
            if tries >= TRIES:
                cvset.dump(d / "failed.json", dict(error="lost too often"))
                continue
            (d / f"try{tries}").touch()
            beat.touch()
            return d.name, json.loads((d / "config.json").read_text())
        return None

    def extra(self):
        """Return an ensemble, stacking or freeze job that is due."""
        n = len(self.trained())
        good = len([r for r in self.trained() if r["rung"] >= 1])
        want = (
            ("e", "ens", 2 + n),
            ("s", "stack", 2 + n),
            ("f", "freeze", good // 40),
        )
        for prefix, kind, due in want:
            have = len(self.names(prefix))
            if have < due:
                for k in range(have, have + 20):
                    cfg = dict(kind=kind, seed=k)
                    if self.claim(f"{prefix}{k:05d}", cfg):
                        return f"{prefix}{k:05d}", cfg
        return None

    def promotion(self):
        """Return the next rung of one of the best quarter."""
        for rung in range(len(space.RUNGS) - 2, -1, -1):
            done = [r for r in self.trained(rung) if r["seed"] == 0]
            for r in done[: len(done) // 4]:
                rid = f"t{r['number']:06d}_r{rung + 1}"
                cfg = dict(r["task"], rung=rung + 1)
                if self.claim(rid, cfg):
                    return rid, cfg
        top = [r for r in self.trained(2) if r["seed"] == 0]
        if len(top) >= 6:
            for r in top[:5]:
                for s in (1, 2, 3):
                    rid = f"t{r['number']:06d}_r2s{s}"
                    cfg = dict(r["task"], rung=2, seed=s)
                    if self.claim(rid, cfg):
                        return rid, cfg
        return None

    def parents(self, n=8):
        """Return the models of the best distinct configurations."""
        out, seen = [], set()
        for r in self.trained():
            if r["number"] not in seen:
                seen.add(r["number"])
                out.append(r["task"]["model"])
        return out[:n]

    def fresh(self):
        """Return a new configuration."""
        used = {int(x[1:7]) for x in self.names("t")}
        number = max(used, default=-1) + 1
        best = self.parents()
        for k in range(number, number + 50):
            model = space.config(k)
            if k % 2 and len(self.trained()) >= 24:
                model = space.mutate(best[(k // 2) % len(best)], k)
            cfg = dict(kind="train", number=k, rung=0, seed=0, model=model)
            if self.claim(f"t{k:06d}_r0", cfg):
                return f"t{k:06d}_r0", cfg
        return None

    def next(self):
        """Claim the next job: (id, configuration)."""
        with self.lock():
            self.refresh()
            for f in (self.stale, self.extra, self.promotion, self.fresh):
                job = f()
                if job:
                    return job
        return None
