"""Screen every public notebook on leak-free CV sets, unattended.

usage (a worker job on DL-BoxII): python -m casmi.allnb HOURS
PLAN.md H-ALLNB (user 11-29: choose from ALL the public code, not only
from the notebooks with a high score or many votes). A notebook is
untrusted: it runs only inside the box (tools/dbox.sh: no keys, no
network), and only its submission.csv is taken out; that file is read in
a child process with limits on time, memory and size.

ROOT/plan.tsv         the order: id, reference
ROOT/nb/<id>/         nb.ipynb and meta.json (the inputs)
ROOT/claims/<job>/    job = <id>@<set>; "beat" while it runs, "owner"
ROOT/results/<job>.json, ROOT/subs/<job>.csv
Stage 1 runs each notebook on np2b2f (138 molecules; the chain is
already at 0.80 there, so it only shows which notebooks work). Every
notebook that works goes on to np3 (428), and what adds something to the
0.505 chain on np3 goes on to nk2f and nkf. Every number is of the tune
half only.
"""

import contextlib
import csv
import fcntl
import json
import multiprocessing as mp
import os
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "tools")

TOP = 25
STALE = 1800
MAX_STAGE3 = 12
MIN_FREE = 163
KILL_FREE = 156
QUOTA_GB = 12
POLL = 10
LIFE = 18 * 3600
SCORE_S = 5400
SUB_MB = 5
ENV = "env_all"
ENV_OLD = "env_old"  # older pandas and duckdb: the second chance
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
STAGE1 = "np2b2f"
STAGE2 = "np3"
STAGE3 = ("nk2f", "nkf")
ALL = (STAGE1, STAGE2, *STAGE3)
WORKS = 0.02
HOURS = {"np2b2f": 5, "np3": 8, "nk2f": 8, "nkf": 8}
MB = "samartalwar__casmi-2026-spectral-library-massbankharmonized"
GN = "taeyangg4__casmi26-extlib-gnps-full"
EX = "takumuhata__casmi26-extlib"
SETS = {
    "np2b2f": ("ans_np2b2", {MB: "_np2b", GN: "_np2b2", EX: "_np2b"}),
    "np3": ("ans_np3", {MB: "_np3", GN: "_np3", EX: "_np3"}),
    "nk2f": ("ans_nk2f", {MB: "_nk2", GN: "_nk2", EX: "_nk2"}),
    "nkf": ("ans_nkf", {MB: "_nk", GN: "_nk", EX: "_nk"}),
}
# Spectral libraries that may hold the answers' spectra: a notebook that
# reads one without a copy filtered for the set leaks.
LIBS = {
    MB,
    GN,
    EX,
    "nakhun__casmi26-extlib2",
    "markbarney__casmi26-massbank-open-202611",
    "kizhowl__casmi26-massbank-original-permissive",
    "senanuretin__casmi26-gnps-cc0-expanded",
    "senanuretin__casmi26-massbank-cc0-202603",
    "senanuretin__casmi26-gnps2-cc0-snapshot",
    "aryanawasthiteykik__casmi26-gnps-community-cc0",
    "aryanawasthiteykik__casmi26-e180-not-in-train",
    "egehseyinca__enveda180-casmi26-reference-ccby4",
    "sergiomalv__casmi-open-msms-spectra",
    "akitomaruo__casmi2026-reference-library",
    "satyapb2002__casmi26-ext-delta-ccby4",
    "philgear__casmi2026-reference-assets",
    "stardjyeah__casmi26-extlib",
    "anhnamphamhoa__casmi26-extlib-compact",
    "muhakabartay__casmi-public-extra",
    "megayak__casmi26-extra-spectra",
}
# Inputs that the 0.505 chain itself uses, structures, and wheels. Any
# other input makes the result "unverified": what it was trained on is
# read before anything is adopted.
KNOWN = {
    f"{o}__{x}"
    for o, xs in {
        "metric": "rdkit-2026-3-3-wheel",
        "eveliaveldrine": "rdkit-wheels",
        "prvsiyan": "coconut-casmi26-candidates chebi-lipidmaps-casmi26 "
        "rdkit-wheel-offline",
        "aidensong123": "casmi26-offline-rdkit-2026033 casmi26-coconut-202609",
        "dmitriigluzdov": "casmi26-attributed-v4g-reproduction-assets "
        "casmi26-fold-safe-fpnet casmi26-natural-product-knowledge-table "
        "casmi26-natural-product-panel-benchmark "
        "casmi26-pubchem-popularity-prior",
        "sanpier": "casmi-spectrum-model-v1 catalogue-experiment-saner",
        "taeyangg4": "casmi26-fr3to25-clean",
        "qwertykeypadapple": "casmi26-lotus-candidates",
        "ahmedberatozer": "casmi26-v2-pool casmi26-pubchem-tier "
        "casmi26-v3-models casmi26-v4b-models casmi26-iceberg "
        "casmi26-glacier casmi26-fpnet-full1",
        "thedevastator": "open-source-natural-product-annotations",
        "xjoannax88": "casmi-coconut-candidates",
        "sergiomalv": "casmi-chebi-lmsd-structures",
        "franciscoangulo": "casmi26-pubchemlite-cc0-candidate-fingerprints",
    }.items()
    for x in xs.split()
} | {MB, GN, EX}
CANARY = json.dumps(
    dict(
        cells=[
            dict(
                cell_type="code",
                execution_count=None,
                id="c0",
                metadata={},
                outputs=[],
                source="import torch\nassert torch.cuda.is_available()\n"
                "open('submission.csv', 'w').write('molecule_id,smiles\\n')",
            )
        ],
        metadata={},
        nbformat=4,
        nbformat_minor=5,
    )
)
NAME = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9-]{0,49}/[A-Za-z0-9][A-Za-z0-9_.-]{0,100}"
)
IDS = re.compile(r"[a-z][a-z0-9]{0,30}")
GRID = [(k, w) for k in (1, 5, 20) for w in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)]


def key_of(smiles):
    """Return the metric's key of a structure."""
    import metric

    return metric.ik14(smiles)


def in_tune(key):
    """Tell whether an answer is in the half that may choose."""
    from casmi.lab import chem

    return chem.half(key) == 0


def rr(guesses, answers):
    """Return the reciprocal rank of every molecule (a Series).

    As in the metric, a guess that cannot be parsed (None) keeps its
    rank, and so does a repeat.
    """
    out = {}
    for m, a in answers.items():
        g = guesses.get(m, [])[:TOP]
        out[m] = 1.0 / (1 + g.index(a)) if a in g else 0.0
    return pd.Series(out, dtype=float)


def clean(lists):
    """Return the lists without repeats and unreadable guesses."""
    return {
        m: list(dict.fromkeys(x for x in g if x)) for m, g in lists.items()
    }


def fuse(base, other, k, w):
    """Return the base lists with another method's ranks added."""
    out = {}
    other = clean(other) if w > 0 else {}
    for m, g in clean(base).items():
        score = {x: 1.0 / (k + i) for i, x in enumerate(g)}
        for i, x in enumerate(other.get(m, [])):
            score[x] = score.get(x, 0.0) + w / (k + i)
        out[m] = sorted(score, key=lambda x: -score[x])[:TOP]
    return out


def folds(keys, n=10):
    """Return the fold of every molecule (by its name, for ever)."""
    return np.array([zlib.crc32(f"allnb{k}".encode()) % n for k in keys])


def best_fusion(base, other, answers):
    """Return (out-of-fold rr, rr of the base) of the fusion."""
    ms = list(answers)
    base, other = clean(base), clean(other)
    b = rr(base, answers).reindex(ms).values
    grid = [
        rr(fuse(base, other, k, w), answers).reindex(ms).values
        for k, w in GRID
    ]
    m = np.stack([b, *grid])
    f, out = folds(ms), b.copy()
    for k in np.unique(f):
        rest = f != k
        if rest.any():
            # a tie, or no gain, keeps the base
            pick = int(np.argmax(m[:, rest].mean(1).round(9)))
            out[~rest] = m[pick][~rest]
    return out, b


def gain(base, other, answers):
    """Return what a list adds to the base (out-of-fold weights)."""
    if not answers:
        return dict(n=0, diff=0.0, se=0.0, rescued=0, better=0, worse=0)
    base = {m: base.get(m, []) for m in answers}
    out, b = best_fusion(base, other, answers)
    o = rr(other, answers).reindex(list(answers)).values
    d = out - b
    n = len(d)
    return dict(
        n=n,
        diff=round(float(d.mean()), 5),
        se=round(float(d.std(ddof=1) / np.sqrt(n)), 5) if n > 1 else 0.0,
        rescued=int(((o > 0) & (b == 0)).sum()),
        better=int((o > b).sum()),
        worse=int((o < b).sum()),
    )


def greedy(base, others, answers, most=6):
    """Add lists to the base while it helps out of fold.

    The weights of each step are fitted on everything, so the numbers
    are optimistic; nested() gives the honest ones.
    """
    now, left, steps = clean(base), dict(others), []
    while left and len(steps) < most:
        tried, level = [], 0.0
        for name, x in left.items():
            out, b = best_fusion(now, x, answers)
            level = float(b.mean())
            tried.append((float(out.mean()), name))
        value, name = max(tried)
        if value <= level + 1e-4:
            break
        x = left.pop(name)
        fits = [
            (float(rr(fuse(now, x, k, w), answers).mean()), k, w)
            for k, w in GRID
        ]
        _, k, w = max(fits)
        now = fuse(now, x, k, w)
        steps.append(dict(add=name, k=k, w=w, mrr=round(value, 5)))
    return steps


def helpful(base, others, answers):
    """Return the lists whose out-of-fold gain is above one SE."""
    g = {n: gain(base, x, answers) for n, x in others.items()}
    good = [n for n in g if g[n]["diff"] > max(g[n]["se"], 0)]
    good.sort(key=lambda n: -g[n]["diff"])
    return {n: others[n] for n in good[:20]}


def nested(base, others, answers, n=5):
    """Return (gain, SE) of the whole procedure, out of fold.

    The choice of the lists is part of the procedure: both steps see
    only the molecules outside the fold.
    """
    ms = list(answers)
    f, d = folds(ms, n), np.zeros(len(ms))
    for j in range(n):
        fit = {m: answers[m] for m, x in zip(ms, f, strict=True) if x != j}
        now = clean(base)
        for s in greedy(base, helpful(base, others, fit), fit):
            now = fuse(now, others[s["add"]], s["k"], s["w"])
        a = rr(now, answers).values - rr(clean(base), answers).values
        d[f == j] = a[f == j]
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return round(float(d.mean()), 5), round(float(se), 5)


def works(r):
    """Tell whether a notebook finds anything by itself."""
    ok = r.get("status") == "ok" and r.get("leak") != "yes"
    return bool(ok and r.get("gain") and r.get("mrr", 0) >= WORKS)


def passed(r):
    """Tell whether a stage 2 result goes on (PLAN.md H-ALLNB)."""
    g = r.get("gain")
    if r.get("status") != "ok" or r.get("leak") == "yes" or not g:
        return False
    return (g["diff"] > 0 and g["diff"] > g["se"]) or g["rescued"] >= 2


def real_dir(p):
    """Tell whether a path is a directory and not a link."""
    return p.is_dir() and not p.is_symlink()


def mounts(meta, inputs, subst, libs, known):
    """Return what to mount for a notebook, and what is missing."""
    out, bad = dict(mounts=[], missing=[], leak="no"), []
    for x in meta.get("data", []):
        if not NAME.fullmatch(x) or "__" in x or ".." in x:
            out["missing"].append(x or "?")
            continue
        d = x.replace("/", "__")
        use = subst.get(d, d)
        if not real_dir(inputs / use):
            out["missing"].append(d)
            continue
        out["mounts"].append(f"{use}:/kaggle/input/datasets/{x}")
        if use == d and d in libs:
            out["leak"] = "yes"
        elif d not in known:
            bad.append(d)
    for x in meta.get("kernels", []):
        d = "kernel__" + x.replace("/", "__")
        if x.startswith("packagemanager/"):
            continue  # installed packages: the box's environment has them
        if not NAME.fullmatch(x) or ".." in x or not real_dir(inputs / d):
            out["missing"].append(d)
        else:
            out["mounts"].append(f"{d}:/kaggle/input/notebooks/{x}")
            if x != "popwenman/casmi26-scorer-train-v80":
                bad.append(d)
    out["missing"] += [f"model {x}" for x in meta.get("models", [])]
    if bad and out["leak"] == "no":
        out["leak"] = "unverified"
    return out


def read_json(p):
    """Return a JSON file, {} if it is missing or torn."""
    try:
        x = json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}
    return x if isinstance(x, dict) else {}


def write(p, text):
    """Write a file whole or not at all."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(f".{p.name}.{os.getpid()}")
    part.write_text(text)
    os.replace(part, p)


class Stream:
    """The order of the work, as files under one root."""

    def __init__(self, root, deep=False):
        self.root, self.deep = Path(root), deep
        self.token = uuid.uuid4().hex
        (self.root / "claims").mkdir(parents=True, exist_ok=True)

    def ids(self):
        """Return the notebooks of the plan."""
        rows = (self.root / "plan.tsv").read_text().splitlines()
        ids = [r.split("\t")[0] for r in rows if r.strip()]
        return [
            i
            for i in ids
            if IDS.fullmatch(i) and (self.root / "nb" / i).is_dir()
        ]

    def result(self, i, s):
        """Return the result of a job ({} = none)."""
        return read_json(self.root / "results" / f"{i}@{s}.json")

    def jobs(self):
        """Return every job that may run now, the most urgent first.

        The deep lane (one GPU) takes the later stages first; the others
        finish stage 1 for the whole plan first.
        """
        ids = self.ids()
        one = {i: self.result(i, STAGE1) for i in ids}
        two = {i: self.result(i, STAGE2) for i in ids}
        ok = [i for i in ids if works(one[i])]
        ok.sort(key=lambda i: -one[i]["gain"]["diff"])
        best = [i for i in ids if passed(two[i])]
        best.sort(key=lambda i: -two[i]["gain"]["diff"])
        first = [(i, STAGE1) for i in ids]
        second = [(i, STAGE2) for i in ok]
        third = [(i, s) for i in best[:MAX_STAGE3] for s in STAGE3]
        if self.deep:
            return third + second + first
        return first + second + third

    def claim(self, i, s):
        """Take a job: new, or of a worker that died (once)."""
        if (self.root / "results" / f"{i}@{s}.json").exists():
            return False
        d = self.root / "claims" / f"{i}@{s}"
        if not d.exists():
            d.mkdir()
            (d / "owner").write_text(self.token)
            (d / "beat").touch()
            return True
        beat = d / "beat"
        age = time.time() - beat.stat().st_mtime if beat.exists() else 1e9
        if age < STALE:
            return False
        if (d / "again").exists():
            self.save(i, s, dict(status="lost", why="two workers died"))
            return False
        (d / "again").touch()
        (d / "owner").write_text(self.token)
        beat.touch()
        return True

    def mine(self, i, s):
        """Tell whether this worker still holds a job."""
        f = self.root / "claims" / f"{i}@{s}" / "owner"
        try:
            return f.read_text() == self.token
        except OSError:
            return False

    def release(self, i, s):
        """Give a job back without a result."""
        with self.lock():
            if self.mine(i, s):
                shutil.rmtree(
                    self.root / "claims" / f"{i}@{s}", ignore_errors=True
                )

    def active(self):
        """Tell whether another worker is running a job."""
        for d in (self.root / "claims").iterdir():
            done = self.root / "results" / f"{d.name}.json"
            try:
                age = time.time() - (d / "beat").stat().st_mtime
            except OSError:
                continue
            if not done.exists() and age < STALE:
                return True
        return False

    def save(self, i, s, r):
        """Write the result of a job."""
        ref = read_json(self.root / "nb" / i / "meta.json").get("ref", "?")
        r = dict(ref=ref, set=s, at=time.strftime("%m-%d %H:%M")) | r
        p = self.root / "results" / f"{i}@{s}.json"
        write(p, json.dumps(r, indent=0))

    @contextlib.contextmanager
    def lock(self):
        """Hold the stream's only lock."""
        with open(self.root / "stream.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def next(self):
        """Claim the next job: (id, set), or None."""
        with self.lock():
            for i, s in self.jobs():
                if self.claim(i, s):
                    return i, s
        return None


class Keys:
    """The metric's keys of structures, each computed once (sqlite)."""

    def __init__(self, path, procs=6):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=120)
        self.db.execute(
            "create table if not exists k (smiles text primary key, key text)"
        )
        self.procs = procs

    def old(self, smiles):
        """Return what is known of these structures."""
        out = {}
        for i in range(0, len(smiles), 500):
            part = smiles[i : i + 500]
            q = ",".join("?" * len(part))
            out |= dict(
                self.db.execute(f"select * from k where smiles in ({q})", part)
            )
        return out

    def get(self, smiles):
        """Return {structure: key or None}, the new ones together."""
        smiles = sorted(set(smiles))
        out = self.old(smiles)
        todo = [x for x in smiles if x not in out]
        if not todo:
            return out
        # spawn: a fork of a process with threads can hang
        big = len(todo) > 40
        pool = mp.get_context("spawn").Pool(self.procs) if big else None
        try:
            got = (
                pool.imap_unordered(with_key, todo)
                if big
                else map(with_key, todo)
            )
            for n, (x, k) in enumerate(got):
                out[x] = k
                self.db.execute(
                    "insert or ignore into k values (?, ?)", (x, k)
                )
                if n % 50 == 49:
                    self.db.commit()
        finally:
            if pool:
                pool.terminate()
        self.db.commit()
        return out


def with_key(smiles):
    """Return (structure, key)."""
    return smiles, key_of(smiles)


def keys_job(path, want, dest, cache):
    """Write {molecule: keys} of an untrusted submission (a child)."""
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (SCORE_S, SCORE_S + 10))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    ids = set(json.loads(Path(want).read_text()))
    csv.field_size_limit(1 << 20)
    out = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = csv.reader(f)
        head = next(rows, [])
        if len(head) > 20 or not {"molecule_id", "smiles"} <= set(head):
            head = []
        m_at = head.index("molecule_id") if head else 0
        s_at = head.index("smiles") if head else 0
        for n, row in enumerate(rows):
            if n > 200_000 or not head:
                break
            if len(row) <= max(m_at, s_at):
                continue
            m = row[m_at]
            if m not in ids or m in out:
                continue
            gs = [x.strip() for x in row[s_at][:200_000].split(";")[:TOP]]
            out[m] = [x for x in gs if x]
    short = [x for g in out.values() for x in g if len(x) < 2000]
    keys = Keys(cache).get(short)
    out = {m: [keys.get(x) for x in g] for m, g in out.items()}
    write(dest, json.dumps(out))


class LowDiskError(Exception):
    """The disk is nearly full: the job is given back."""


class Runner:
    """Run jobs of the stream one after another."""

    def __init__(self, root, base, chain, oof, gpu):
        self.root, self.base = Path(root), Path(base)
        self.chain, self.oof, self.gpu = Path(chain), Path(oof), gpu
        self.stream = Stream(root, deep=gpu == "2")
        self.born = time.time()
        self.cache = self.root / "keys" / "cache.sqlite"

    def free_gb(self):
        """Return the free space of the box's disk."""
        s = os.statvfs(self.base)
        return s.f_bavail * s.f_frsize / 2**30

    def size_gb(self, d):
        """Return the size of a run directory."""
        try:
            r = subprocess.run(
                ["du", "-sxk", str(d)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            return int(r.stdout.split()[0]) / 2**20
        except (subprocess.SubprocessError, ValueError, IndexError):
            return 0.0

    def box(self, name, mount, hours, log, beat, env_name=ENV):
        """Run a notebook in the box; return its exit code.

        The box dies with this process (pdeathsig, and --die-with-parent
        inside tools/dbox.sh).
        """
        cmd = ["setpriv", "--pdeathsig", "KILL", "bash", "tools/dbox.sh"]
        cmd += ["run", name, "--gpu", self.gpu, "--hours", str(hours)]
        for m in mount:
            cmd += ["--mount", m]
        cmd += ["--", "jupyter", "nbconvert", "--to", "notebook"]
        cmd += ["--execute", "nb.ipynb", "--output", "nb_out.ipynb"]
        cmd += ["--ExecutePreprocessor.timeout=-1"]
        cmd += ["--ExecutePreprocessor.kernel_name=python3"]
        env = dict(
            os.environ,
            DBOX_ENV=env_name,
            DBOX_MAX_LOG_MB="5",
            DBOX_NUMBA_THREADS="12",
            OMP_NUM_THREADS="12",
        )
        with open(log, "wb") as f:
            p = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
            )
            end = time.time() + hours * 3600 + 900
            why = None
            try:
                while p.poll() is None and why is None:
                    beat()
                    time.sleep(POLL)
                    if time.time() > end:
                        why = "time"
                    elif self.free_gb() < KILL_FREE:
                        why = "low"
                    elif self.size_gb(self.base / "run" / name) > QUOTA_GB:
                        why = "quota"
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=60)
                    time.sleep(3)
        if why == "low" or p.returncode == 143:
            raise LowDiskError(name)  # 143: tools/dbox.sh's own disk watch
        return {"time": 124, "quota": 125}.get(why, p.returncode)

    def child(self, cmd, limit, beat):
        """Run a helper of ours with a time limit, beating meanwhile."""
        p = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        end = time.time() + limit
        try:
            while p.poll() is None and time.time() < end:
                beat()
                time.sleep(0.5)
        finally:
            if p.poll() is None:
                p.kill()
        return p.wait(timeout=60)

    def lists(self, path, ids, beat=lambda: None):
        """Return {molecule: keys} of a file (None: unreadable)."""
        stem = self.root / "tmp" / f"{uuid.uuid4().hex}"
        want, dest = Path(f"{stem}.want"), Path(f"{stem}.keys")
        write(want, json.dumps(sorted(ids)))
        try:
            cmd = [sys.executable, "-m", "casmi.allnb", "keys"]
            cmd += [str(path), str(want), str(dest), str(self.cache)]
            rc = self.child(cmd, SCORE_S + 60, beat)
            if rc != 0 or not dest.exists():
                return None
            return read_json(dest)
        finally:
            want.unlink(missing_ok=True)
            dest.unlink(missing_ok=True)

    def answers(self, s):
        """Return {molecule: key} of the tune half of a set."""
        a = pd.read_parquet(self.chain / f"{SETS[s][0]}.parquet")
        keys = Keys(self.cache).get(a.smiles)
        keys = {
            m: keys[x] for m, x in zip(a.molecule_id, a.smiles, strict=True)
        }
        return {m: k for m, k in keys.items() if k and in_tune(k)}

    def base_lists(self, s, ids):
        """Return the lists of the 0.505 chain on a set (trusted)."""
        dest = self.root / "keys" / f"base_{s}.json"
        if not read_json(dest):
            f = self.chain / "ma" / f"sub_ma5_base_{s}.csv"
            d = pd.read_csv(f, dtype=str, keep_default_na=False)
            x = {
                m: [g.strip() for g in t.split(";")[:TOP] if g.strip()]
                for m, t in zip(d.molecule_id, d.smiles, strict=True)
            }
            keys = Keys(self.cache).get([g for gs in x.values() for g in gs])
            x = {m: [keys[g] for g in gs] for m, gs in x.items()}
            write(dest, json.dumps(x))
        return {m: g for m, g in read_json(dest).items() if m in ids}

    def own_lists(self, i, s, ids, beat=lambda: None):
        """Return the lists of a finished run (kept on the disk)."""
        dest = self.root / "keys" / f"{i}@{s}.json"
        x = read_json(dest)
        if not x:
            x = self.lists(self.root / "subs" / f"{i}@{s}.csv", ids, beat)
            if x:
                write(dest, json.dumps(x))
        return x

    def score(self, i, s, beat):
        """Return the numbers of a run."""
        a = self.answers(s)
        b, o = self.base_lists(s, a), self.own_lists(i, s, a, beat)
        if o is None:  # out of time: what was computed is kept
            o = self.own_lists(i, s, a, beat)
        if o is None:
            return dict(status="unreadable")
        a = {m: k for m, k in a.items() if m in b}
        if not any(x for m in a for x in o.get(m, [])):
            return dict(status="empty")
        return dict(
            status="ok",
            n=len(a),
            mrr=round(float(rr(o, a).mean()), 5),
            base=round(float(rr(b, a).mean()), 5),
            gain=gain(b, o, a),
        )

    def run(self, i, s):
        """Run one notebook on one set; return the result."""
        meta = read_json(self.root / "nb" / i / "meta.json")
        sub = {d: d + x for d, x in SETS[s][1].items()}
        m = mounts(meta, self.base / "in", sub, LIBS, KNOWN)
        if m["missing"]:
            return dict(status="missing", missing=m["missing"])
        self.base_lists(s, ())  # the trusted keys are made before the box
        name = f"allnb_{i}_{s}"
        d = self.base / "run" / name
        log = self.root / "logs" / f"{i}@{s}.log"
        log.parent.mkdir(exist_ok=True)
        beat = self.root / "claims" / f"{i}@{s}" / "beat"
        beat.parent.mkdir(parents=True, exist_ok=True)
        comp = f"{s}_comp:/kaggle/input/competitions/{COMP}"
        mount = [comp, *m["mounts"]]
        out = self.root / "subs" / f"{i}@{s}.csv"
        for env in (ENV, ENV_OLD):
            self.wipe(d)
            (d / "work").mkdir(parents=True)
            shutil.copyfile(
                self.root / "nb" / i / "nb.ipynb", d / "work/nb.ipynb"
            )
            (self.root / "keys" / f"{i}@{s}.json").unlink(missing_ok=True)
            t0 = time.time()
            rc = self.box(name, mount, HOURS[s], log, beat.touch, env)
            r = dict(rc=rc, seconds=round(time.time() - t0), leak=m["leak"])
            r["env"] = env
            got = self.export(d / "work", out)
            # an early error: once more with older packages
            if got or rc in (0, 124, 125) or r["seconds"] > 3600:
                break
            if not (self.base / ENV_OLD).is_dir():
                break
        if not got:
            names = {124: "time", 125: "quota"}
            r["status"] = names.get(rc, "no submission")
            tail = log.read_bytes()[-1500:].decode("utf-8", "replace")
            return r | dict(why=tail)
        r |= self.score(i, s, beat.touch)
        if rc != 0 and r["status"] == "ok":
            # it stopped half-way: the file may be of an early stage
            r["status"] = "partial"
        return r

    def export(self, work, dest):
        """Take submission.csv out of the box's directory."""
        import dbox_export

        dest.parent.mkdir(exist_ok=True)
        try:
            dbox_export.export(
                str(work), "submission.csv", str(dest), SUB_MB << 20
            )
        except dbox_export.Refused:
            return False
        return True

    def wipe(self, d):
        """Remove a run directory of ours."""
        if d.parent != self.base / "run" or not d.name.startswith("allnb_"):
            return
        if not d.exists() or d.is_symlink():
            return
        for cmd in (
            ["chmod", "-R", "u+rwX", str(d)],
            ["rm", "-rf", "--one-file-system", str(d)],
        ):
            try:
                subprocess.run(
                    cmd, timeout=900, check=False, stderr=subprocess.DEVNULL
                )
            except subprocess.SubprocessError:
                pass

    def tidy(self):
        """Remove what dead workers left in the box's run directory."""
        for d in (self.base / "run").glob("allnb_*"):
            job = d.name.removeprefix("allnb_").rpartition("_")
            c = self.root / "claims" / f"{job[0]}@{job[2]}"
            try:
                f = c / "beat"
                t = f.stat().st_mtime if f.exists() else d.stat().st_mtime
            except OSError:
                continue
            if time.time() - t > 2 * STALE:
                self.wipe(d)

    def canary(self, beat=lambda: None):
        """Tell whether the box works (a notebook of one cell)."""
        name = f"allnb_canary{self.gpu}_x"
        d = self.base / "run" / name
        self.wipe(d)
        try:
            (d / "work").mkdir(parents=True)
            (d / "work/nb.ipynb").write_text(CANARY)
            log = self.root / "logs" / f"canary{self.gpu}.log"
            log.parent.mkdir(exist_ok=True)
            comp = f"{STAGE1}_comp:/kaggle/input/competitions/{COMP}"
            rc = self.box(name, [comp], 1, log, beat)
            return rc == 0 and (d / "work/submission.csv").exists()
        except Exception as e:  # noqa: BLE001
            print("canary", repr(e)[:200], flush=True)
            return False
        finally:
            self.wipe(d)

    def low_disk(self, i, s):
        """Give a job back; the third time it is recorded instead."""
        f = self.root / "lowdisk" / f"{i}@{s}"
        f.parent.mkdir(exist_ok=True)
        with open(f, "a") as h:
            h.write(time.strftime("%m-%d %H:%M\n"))
        if len(f.read_text().splitlines()) >= 3:
            self.stream.save(i, s, dict(status="low disk"))
        self.stream.release(i, s)

    def one(self, i, s):
        """Run and record one job; False when it was given back."""
        beat = self.root / "claims" / f"{i}@{s}" / "beat"
        try:
            r = self.run(i, s)
        except LowDiskError:
            r = None
        except Exception as e:  # noqa: BLE001
            r = dict(status="error", why=repr(e)[:500])
        if self.stream.mine(i, s):
            self.wipe(self.base / "run" / f"allnb_{i}_{s}")
        if r is None:
            self.low_disk(i, s)
            return False
        odd = r["status"] in ("no submission", "error")
        if odd and r.get("rc") != 0 and not self.canary(beat.touch):
            self.stream.release(i, s)
            print("the box does not work: the job is given back", flush=True)
            return False
        if self.stream.mine(i, s):
            self.stream.save(i, s, r)
        print(time.strftime("%m-%d %H:%M"), i, s, r.get("status"), flush=True)
        return True

    def loop(self, hours):
        """Take jobs until the time is up; return how many ran."""
        end, n, bad = time.time() + hours * 3600, 0, 0
        while time.time() < end and not (self.root / "STOP").exists():
            self.tidy()
            if self.free_gb() < MIN_FREE:
                print("disk low: waiting", flush=True)
                time.sleep(300)
                continue
            job = self.stream.next()
            if job is None:
                if not self.stream.active():
                    break
                time.sleep(120)
                continue
            if time.time() + (HOURS[job[1]] + 1) * 3600 > self.born + LIFE:
                self.stream.release(*job)
                break
            if not self.one(*job):
                bad += 1
                if bad >= 5:
                    print("five failures of the box: stopping", flush=True)
                    break
                time.sleep(600)
                continue
            bad, n = 0, n + 1
            try:
                self.report()
            except Exception as e:  # noqa: BLE001
                print("report failed", repr(e)[:200], flush=True)
        return n

    def report(self):
        """Write oof/allnb_report.md and oof/allnb.tsv."""
        rows = []
        for i in self.stream.ids():
            for s in ALL:
                r = self.stream.result(i, s)
                if r:
                    rows.append((i, s, r))
        ok = [x for x in rows if x[2].get("status") == "ok"]
        count = {}
        for _, s, r in rows:
            k = (s, r.get("status"))
            count[k] = count.get(k, 0) + 1
        text = [
            f"# H-ALLNB {time.strftime('%m-%d %H:%M')}",
            "",
            f"plan {len(self.stream.ids())} notebooks; results: "
            + ", ".join(f"{s} {t} {n}" for (s, t), n in count.items()),
            "",
            "Tune half only. diff = fusion with the 0.505 chain (weight "
            "chosen out of fold) minus the chain; rescued = answers in the "
            "notebook's 25 and not in the chain's.",
            "",
            "| id | notebook | set | n | alone | chain | diff | SE | rescued"
            " | better / worse | leak | min |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        tsv = ["id\tref\tset\tstatus\tn\tmrr\tbase\tdiff\tse\trescued\tleak"]
        for i, s, r in sorted(
            ok, key=lambda x: -x[2].get("gain", {}).get("diff", 0)
        ):
            g = r["gain"]
            text.append(
                f"| {i} | {r['ref']} | {s} | {r['n']} | {r['mrr']:.4f} | "
                f"{r['base']:.4f} | {g['diff']:+.4f} | {g['se']:.4f} | "
                f"{g['rescued']} | {g['better']} / {g['worse']} | "
                f"{r.get('leak')} | "
                f"{r.get('seconds', 0) // 60} |"
            )
        for i, s, r in rows:
            g = r.get("gain") or {}
            cells = [i, r.get("ref"), s, r.get("status"), r.get("n")]
            cells += [r.get("mrr"), r.get("base"), g.get("diff"), g.get("se")]
            cells += [g.get("rescued"), r.get("leak")]
            tsv.append("\t".join("" if c is None else str(c) for c in cells))
        text += self.combos(ok)
        write(self.oof / "allnb_report.md", "\n".join(text) + "\n")
        write(self.oof / "allnb.tsv", "\n".join(tsv) + "\n")

    def combos(self, ok):
        """Return the report's lines about several lists together."""
        out = []
        for s in ALL:
            have = sorted(
                i for i, t, r in ok if t == s and r.get("leak") != "yes"
            )
            if not have:
                continue
            mark = self.root / "combo" / f"{s}.json"
            old = read_json(mark)
            # the whole list again after every tenth result, or an hour
            age = time.time() - mark.stat().st_mtime if old else 1e9
            new = len(set(have) - set(old.get("of", [])))
            if new >= 10 or (new and age > 3600):
                a = self.answers(s)
                b = self.base_lists(s, a)
                a = {m: k for m, k in a.items() if m in b}
                ls = {i: self.own_lists(i, s, a) or {} for i in have}
                old = dict(of=have, steps=greedy(b, helpful(b, ls, a), a))
                old["base"] = round(float(rr(clean(b), a).mean()), 5)
                old["nested"] = nested(b, ls, a)
                write(mark, json.dumps(old))
            d, se = old["nested"]
            out += [
                "",
                f"## {s}: lists added one at a time ({len(old['of'])} lists)",
                f"base {old['base']}; choosing the lists and their weights "
                f"out of fold: {d:+.4f} (SE {se:.4f}); the steps below are "
                "optimistic",
            ]
            out += [
                f"- + {x['add']} (k {x['k']}, w {x['w']}): {x['mrr']}"
                for x in old["steps"]
            ]
        return out


def main(argv=None):
    """Run the command line."""
    args = sys.argv[1:] if argv is None else argv
    if args[0] == "keys":
        keys_job(*args[1:5])
        return 0
    hours = float(args[0])
    home = Path.home()
    base = Path(os.environ.get("DBOX_BASE", "/var/tmp/casmi_base"))
    r = Runner(
        base / "allnb",
        base,
        home / "kg/casmi/work/chain",
        Path("oof"),
        os.environ["CUDA_VISIBLE_DEVICES"],
    )
    print("ran", r.loop(hours), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
