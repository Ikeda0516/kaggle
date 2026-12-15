"""One GPU worker of the lab: take the next job until time is up.

usage: python -m casmi.lab.worker PACK ROOT HOURS [--oof DIR]
       [--src DIR] [--max-jobs N]
A failing job is recorded and the next one starts. A job that the time
limit, a signal or a neighbour on the GPU interrupts is given back and
continues later from its checkpoint. Whatever goes wrong outside a job
makes the worker wait before it ends, so that a broken lab cannot burn
the queue in minutes.
"""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from casmi.lab import (
    courtesy,
    cvset,
    ens,
    freeze,
    net,
    space,
    stack,
    stream,
    train,
)
from casmi.lab.names import LISTS, OLD

DISK_GB = 152
OWN_GB = 6.0


def log(*a):
    """Print with the time."""
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def gpu_error(e):
    """Tell whether an error comes from the GPU, not from the job."""
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    text = f"{type(e).__name__} {e}".lower()
    return "cuda" in text or "accelerator" in text or "nvml" in text


class Lab:
    """The state of one worker."""

    def __init__(self, a):
        self.a, self.dev = a, torch.device("cuda:0" if a.cuda else "cpu")
        train.limit_memory(self.dev)
        self.stream = stream.Stream(a.root)
        self.courtesy = courtesy.Courtesy.here()
        self.end = time.time() + a.hours * 3600
        self.term = False
        self.data = None
        self.sets, self.set_names = None, None

    def complete(self, name):
        """Tell whether a CV pack holds every list of the ensembles."""
        try:
            with np.load(Path(self.a.pack) / f"cv/{name}.npz") as z:
                have = set(z["have"].tolist())
        except Exception:  # noqa: BLE001
            return False
        return name in OLD or set(LISTS) <= have

    def load_sets(self):
        """Load the CV packs (again when a new set appeared)."""
        found = {p.stem for p in (Path(self.a.pack) / "cv").glob("*.npz")}
        found = {n for n in found if "." not in n and self.complete(n)}
        names = [n for n in OLD if n in found] + sorted(found - set(OLD))
        if names != self.set_names:
            self.sets = cvset.load(self.a.pack, names, self.dev)
            self.set_names = names
            log("sets", names, "width", self.sets.width)
            with self.stream.lock():
                self.stream.refresh()
            self.rescore()
        return self.sets

    def pack_new(self):
        """Pack finished CV sets in the background (one process)."""
        if not self.a.src:
            return
        root = Path(self.a.root)
        cmd = ["flock", "-n", str(root / "pack.lock"), "nice", "-n", "10"]
        cmd += [sys.executable, "-m", "casmi.lab.pack", "new"]
        cmd += [str(self.a.pack), self.a.src]
        try:
            with open(root / "pack.log", "a", encoding="utf-8") as f:
                subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=f,
                    start_new_session=True,
                )
        except OSError as e:
            log("pack skipped", type(e).__name__)

    def scores_of(self, rid):
        """Return {set: scores} of a run that match the packs."""
        f = self.stream.runs / rid / "scores.npz"
        out = {}
        if f.exists():
            with np.load(f) as z:
                for n in z.files:
                    if n.startswith("tag_") or n not in self.sets.tag:
                        continue
                    if int(z[f"tag_{n}"]) == self.sets.tag[n]:
                        out[n] = z[n]
        return out

    def models(self):
        """Return {run id: scores on every set}, the best first."""
        out = {}
        for r in self.stream.trained()[:80]:
            try:
                z = self.scores_of(r["id"])
            except Exception:  # noqa: BLE001
                continue
            if all(n in z for n in self.set_names):
                out[r["id"]] = np.concatenate([z[n] for n in self.set_names])
            if len(out) >= 40:
                break
        return out

    def save_scores(self, rid, sets, flat, old=None):
        """Write the scores of a run, one array per set."""
        d, by = self.stream.runs / rid, {}
        for n, v in (old or {}).items():
            by[n], by[f"tag_{n}"] = v, self.sets.tag[n]
        for n in sets.names:
            by[n] = flat[sets.cv_c == n]
            by[f"tag_{n}"] = sets.tag[n]
        part = d / f"scores.{os.getpid()}.npz"
        np.savez(part, **by)
        os.replace(part, d / "scores.npz")

    def rescore(self):
        """Score the sets that came later with the saved good models."""
        with open(Path(self.a.root) / "rescore.lock", "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return
            for r in self.stream.trained()[:40]:
                if time.time() > self.end or self.term:
                    return
                try:
                    self.rescore_one(r)
                except Exception as e:  # noqa: BLE001
                    log("rescore", r["id"], repr(e)[:200])

    def rescore_one(self, r):
        """Score the missing sets of one run."""
        d = self.stream.runs / r["id"]
        if not (d / "model.pt").exists():
            return
        old = self.scores_of(r["id"])
        need = [n for n in self.set_names if n not in old]
        if not need:
            return
        c = r["task"]["model"]
        m = net.Ranker(c)
        state = torch.load(
            d / "model.pt", map_location="cpu", weights_only=True
        )
        m.load_state_dict({k: v.float() for k, v in state.items()})
        m = m.to(self.dev).eval()
        few = cvset.load(self.a.pack, need, "cpu")
        flat = train.score_cv(m, few, c["n_peak"], self.dev)
        self.save_scores(r["id"], few, flat, old)
        log("rescored", r["id"], need)

    def halt(self, rid):
        """Return the callback of a job: heartbeat, time and signals."""

        def stop():
            return self.term or time.time() > self.end

        def f():
            self.stream.beat(rid)
            waited = self.courtesy.wait(lambda: self.stream.beat(rid), stop)
            if waited:
                log("waited", round(waited), "s for the chain")
            return stop()

        return f

    def do_train(self, rid, cfg):
        """Train, score every set, judge on the tune half."""
        if self.data is None:
            self.data = train.Data(self.a.pack, self.dev)
        c, sets = dict(cfg["model"]), self.sets
        d = self.stream.runs / rid
        steps = int(space.RUNGS[cfg["rung"]] * self.a.scale)
        seed = 1000 * cfg["seed"] + cfg["number"]
        for k in range(3):
            try:
                model, hist = train.train(
                    self.data,
                    c,
                    steps,
                    seed,
                    log,
                    self.halt(rid),
                    d / "ckpt.pt",
                )
                break
            except torch.cuda.OutOfMemoryError:
                own = torch.cuda.max_memory_allocated(self.dev) / 2**30
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(self.dev)
                if own < OWN_GB or k == 2:
                    raise
                c["batch"], c["n_neg"] = c["batch"] // 2, c["n_neg"] // 2
                (d / "ckpt.pt").unlink(missing_ok=True)
                log("out of memory: batch", c["batch"], "neg", c["n_neg"])
        self.stream.beat(rid)
        flat = train.score_cv(model, sets, c["n_peak"], self.dev)
        j = train.judge(sets, flat)
        tune = (j["p5"]["tune"] + j["base"]["tune"]) / 2
        self.save_scores(rid, sets, flat)
        best = [r["tune"] for r in self.stream.trained()[:30]]
        if cfg["rung"] >= 1 or len(best) < 30 or tune > best[-1]:
            state = {k: v.half().cpu() for k, v in model.state_dict().items()}
            torch.save(state, d / "model.part")
            os.replace(d / "model.part", d / "model.pt")
        (d / "ckpt.pt").unlink(missing_ok=True)
        n = sum(p.numel() for p in model.parameters())
        return dict(
            kind="train",
            tune=tune,
            alone_tune=j["alone"]["tune"],
            number=cfg["number"],
            rung=cfg["rung"],
            seed=cfg["seed"],
            task=dict(cfg, model=c),
            steps=steps,
            hist=hist[-20:],
            parameters=n,
            **j,
        )

    def do(self, rid, cfg):
        """Run one job; return its record."""
        kind = cfg["kind"]
        if kind == "train":
            return self.do_train(rid, cfg)
        beat = self.halt(rid)
        beat()
        if kind == "ens":
            return ens.job(self.sets, self.models(), cfg["seed"], log, beat)
        if kind == "stack":
            return stack.job(self.sets, self.models(), cfg["seed"], log, beat)
        if kind == "stack1":
            return stack.job(
                self.sets,
                self.models(),
                cfg["seed"],
                log,
                beat,
                lists=cfg["lists"],
            )
        if kind == "freeze":
            self.data = None
            torch.cuda.empty_cache()
            return freeze.job(self, rid, cfg, log)
        raise ValueError(kind)

    def disk_ok(self):
        """Tell whether the disk has room (the trip's guard is 160)."""
        s = os.statvfs(self.a.root)
        return s.f_bavail * s.f_frsize / 2**30 > self.a.min_free

    def one(self, rid, cfg):
        """Run a claimed job; return False if it failed."""
        d = self.stream.runs / rid
        log("job", rid, json.dumps(cfg)[:400])
        t0 = time.time()
        try:
            r = dict(self.do(rid, cfg), id=rid)
            r["seconds"] = round(time.time() - t0)
            cvset.dump(d / "result.json", r)
            log("done", rid, r["seconds"], "s tune", r.get("tune"))
            return True
        except train.PausedError as e:
            self.stream.release(rid)
            log("given back", rid, e)
            return True
        except Exception as e:  # noqa: BLE001
            text = traceback.format_exc()[-3000:]
            log("FAILED", rid, text)
            if gpu_error(e):
                self.stream.release(rid, voluntary=False)
            else:
                cvset.dump(
                    d / "failed.json", dict(error=repr(e)[:300], text=text)
                )
                (d / "ckpt.pt").unlink(missing_ok=True)
            if self.a.cuda:
                torch.cuda.empty_cache()
            return False

    def loop(self):
        """Take jobs until the time is up."""
        bad = n = 0
        last_pack = 0.0
        while n < self.a.max_jobs:
            if (Path(self.a.root) / "STOP").exists():
                log("STOP")
                return 0
            if not self.disk_ok():
                log("disk low: waiting")
                time.sleep(min(600, self.a.pause))
                if time.time() > self.end:
                    return 0
                continue
            if time.time() - last_pack > 3600:
                last_pack = time.time()
                self.pack_new()
            self.load_sets()
            if time.time() > self.end or self.term:
                return 0
            job = self.stream.next()
            if job is None:
                time.sleep(60)
                continue
            if self.one(*job):
                bad = 0
            else:
                bad += 1
                if bad >= 5:
                    raise RuntimeError("five failures in a row")
                time.sleep(min(60 * bad, self.a.pause))
            n += 1
            self.report()
        return 0

    def report(self):
        """Write the report (one worker at a time)."""
        if not self.a.oof:
            return
        from casmi.lab import report

        try:
            with self.stream.lock():
                self.stream.refresh()
                report.write(self.stream, Path(self.a.oof))
        except Exception as e:  # noqa: BLE001
            log("report failed", repr(e)[:200])


def main(argv=None):
    """Run the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("root")
    ap.add_argument("hours", type=float)
    ap.add_argument("--oof")
    ap.add_argument("--src")
    ap.add_argument("--max-jobs", type=int, default=10**9)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--min-free", type=float, default=DISK_GB)
    ap.add_argument("--pause", type=float, default=1800)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    try:
        a.cuda = not a.cpu and torch.cuda.is_available()
        if not a.cuda and not a.cpu:
            raise RuntimeError("no GPU")
        torch.set_num_threads(2)
        lab = Lab(a)
        old = signal.signal(
            signal.SIGTERM, lambda *_: setattr(lab, "term", True)
        )
        try:
            return lab.loop()
        finally:
            signal.signal(signal.SIGTERM, old)
    except Exception:  # noqa: BLE001
        log("the worker stops:", traceback.format_exc()[-3000:])
        left = a.pause - (time.time() - t0)
        time.sleep(max(0.0, min(left, a.pause)))
        return 3


if __name__ == "__main__":
    sys.exit(main())
