#!/usr/bin/env python3
"""Keep CASMI's 4 GPUs fed (11-16, user: 「casmiにおいてGPUを無駄なく使えるようにしてください。」). Called every 2 min by tools/casmi_runtime.sh
(container casmi-runtime); one copy at a time (flock). One pass:
  1. local first: jobq/pending kept at TARGET["local"] jobs from jobq/backlog.tsv;
  2. DL-BoxII: tools synced, the workers tmux casmi_g0..2 (tools/worker.sh dlbox G) kept alive, results collected (oof/, logs/jobs/ ->
     logs/jobs_dlbox/, /home/yuma/kg/casmi/work/fp/; rsync --update --no-links: a newer local copy is never replaced), the queue kept at
     TARGET["dlbox"];
  3. ALERT lines (logs/ALERT, per machine at most every 3 h): the backlog has nothing left for an empty queue; DL-BoxII unreachable for
     5 passes; a bad backlog line (skipped, the rest still fed).
Backlog (jobq/backlog.tsv): name <TAB> machine any|local|dlbox <TAB> command (run from the repo root with $PY); '#' lines are comments;
each name is fed once, in file order (jobq/fed.tsv). A command with --tag must use the line's name as its tag (results are kept by tag).
Circuit breaker (review 11-16): 3 or more jobs failed within the last hour (either machine) -> jobq/FEED_PAUSED + ALERT; nothing is fed
until the session removes FEED_PAUSED. Job file names use an increasing counter (jobq/seq), never reused.
11-17: when the backlog has nothing for a machine, the pre-registered sweep jobq/sweep.tsv (same format) fills it (pick()); ALERT when
fewer than 6 sweep lines are left.
Stop: jobq/FEED_STOP. Tests: tests/test_casmi_feed.py."""

import fcntl, json, os, re, subprocess, sys, time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
K = "/home/yuma/kg/casmi"
TARGET = {"local": 1, "dlbox": 3}
NGPU = {"local": 1, "dlbox": 3}
IDLE_MIN = (
    10  # 11-18: idle alert after 10 min, low runway below one item per GPU
)
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
SSH_OPTS = [
    "-o",
    "ConnectTimeout=15",
    "-o",
    "BatchMode=yes",
    "-o",
    "UpdateHostKeys=no",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
]
SSH = ["ssh"] + SSH_OPTS + ["dlbox"]
FAIL_N, FAIL_WINDOW = 3, 3600


def parse_backlog(text):
    """-> (items, errors): a bad line is reported and skipped, never fatal"""
    out, bad = [], []
    for l in text.splitlines():
        if not l.strip() or l.lstrip().startswith("#"):
            continue
        p = l.split("\t")
        if (
            len(p) != 3
            or not NAME.match(p[0])
            or p[1] not in ("any", "local", "dlbox")
            or not p[2].strip()
        ):
            bad.append(l[:200])
            continue
        t = re.search(r"--tag\s+(\S+)", p[2])
        if t and t.group(1) != p[0]:
            bad.append(l[:200])
            continue
        out.append((p[0], p[1], p[2].strip()))
    return out, bad


def fed_names(text):
    return {l.split("\t")[0] for l in text.splitlines() if l.strip()}


def next_items(backlog, fed, machine, n):
    return [
        b for b in backlog if b[0] not in fed and b[1] in ("any", machine)
    ][:n]


def pick(backlog, sweep, fed, machine, n):
    """11-17 (user: 「これからも継続的にGPUに仕事を足すようにしてください」): the backlog first; what it cannot fill comes from the
    pre-registered sweep (jobq/sweep.tsv, same format, PLAN.md H-SWEEP), so a GPU never waits for a session. Names are fed once overall."""
    a = next_items(backlog, fed, machine, n)
    return a + next_items(sweep, fed | {x[0] for x in a}, machine, n - len(a))


def job_text(name, machine, cmd, when):
    return f"#!/bin/bash\n# CASMI job {name} (tools/casmi_feed.py {when}, jobq/backlog.tsv)\n# machine: {machine}\nset -o pipefail\n{cmd}\n"


def job_file(seq, name):
    return f"{seq:04d}_{name}.sh"


def next_seq(path):
    p = Path(path)
    n = int(p.read_text().strip() or 0) + 1 if p.exists() else 1
    p.write_text(str(n))
    return n


def seed_rows(names, n=8):
    """11-17 H-SEEDFILL (PLAN.md; user: 「GPUが常に使われるようにしてください。」): the last line of defence when the sweep runs low --
    seed replicates of the two best configurations (ensemble members and run-to-run noise), alternating own model (any machine) and
    fine-tune of public fold k (DL-BoxII). Returns (sweep lines, judge lines) for the next n unused seeds."""
    P = "$HOME/kg/casmi/work_p10k"
    out, judge = [], []
    s = 5
    while len(out) < n and s < 100:
        a = f"sf_fr10k_s{s}"
        b = f"sf_ft_f{s % 5}_s{s}"
        if a not in names:
            out.append(
                f"{a}\tany\tCASMI_WORK={P} $PY tools/fprank.py train --tag {a} --d 512 --layers 6 --heads 8 --epochs 8 --k 31 --w_bce 0 --seed {s} --fast"
                f" && cp -r {P}/fp/{a} $HOME/kg/casmi/work/fp/"
            )
            judge.append(f"{a}\tfr10k_wide_nobce_e8\twork\tB")
        if b not in names and len(out) < n:
            out.append(
                f"{b}\tdlbox\tbash tools/fpft_run.sh {b} --ckpt /kaggle/input/foldsafe/fpnet_fold{s % 5}.pt --epochs 1 --w_bce 0 --seed {s} --fast"
            )
            judge.append(f"{b}\tft_nobce_e1\twork_p10k\tC")
        s += 1
    return out, judge


def seed_fill_on(root):
    """11-18 (user: 「seed違いの効果が薄そうな実験ではなく…」): jobq/NO_SEEDFILL turns H-SEEDFILL off (the sweep_low alert stays)."""
    return not (Path(root) / "jobq/NO_SEEDFILL").exists()


def recent_failures(mtimes, now, window=FAIL_WINDOW):
    return sum(1 for t in mtimes if now - t <= window)


def parse_smi(text, machine):
    """nvidia-smi --query-gpu=[index,]utilization.gpu,memory.used --format=csv,noheader -> [(machine:index, util %, MiB)]"""
    out = []
    for i, l in enumerate(x for x in text.splitlines() if x.strip()):
        p = [re.sub(r"[^0-9]", "", v) for v in l.split(",")]
        if len(p) == 2:
            p = [str(i)] + p
        if len(p) == 3 and all(p):
            out.append((f"{machine}:{p[0]}", int(p[1]), int(p[2])))
    return out


def idle_update(state, rows, now, util_max=5, mem_max=1000, silent=()):
    """state {gpu: idle since}: a GPU with util <= util_max % and memory <= mem_max MiB is idle; any load clears it.
    A GPU not reported is dropped, except on machines in `silent` (nvidia-smi/ssh failed this pass): their entries are kept (11-18 review)."""
    st = {
        g: t
        for g, t in state.items()
        if isinstance(g, str) and isinstance(t, (int, float))
    }
    out = {
        g: st.get(g, now) for g, u, m in rows if u <= util_max and m <= mem_max
    }
    out.update({g: t for g, t in st.items() if g.split(":")[0] in silent})
    return out


def idle_minutes(state, now):
    return {g: round((now - t) / 60, 1) for g, t in state.items()}


def runway(backlog, sweep, fed, machine):
    """unfed items (backlog, ideas, sweep) the machine could still take"""
    return len(pick(backlog, sweep, fed, machine, 10**6))


def sh(cmd, timeout=300):
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")
    except OSError as ex:
        return subprocess.CompletedProcess(
            cmd, 127, "", str(ex)
        )  # 11-18 review: e.g. nvidia-smi missing


def sh_nowait(cmd, timeout=30):
    """like sh(), but a process stuck past the timeout (a hung driver) is killed and not waited for (11-18 review)"""
    try:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
    except OSError as ex:
        return subprocess.CompletedProcess(cmd, 127, "", str(ex))
    try:
        out, _ = p.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, p.returncode, out, "")
    except subprocess.TimeoutExpired:
        p.kill()
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def alert(name, msg, every=3 * 3600):
    a = R / f"logs/feed_alert_{name}"
    if a.exists() and time.time() - a.stat().st_mtime < every:
        return
    with open(R / "logs/ALERT", "a") as fh:
        fh.write(f"{time.strftime('%m-%d %H:%M')} casmi_feed: {msg}\n")
    a.write_text(time.strftime("%m-%d %H:%M"))


def code_sync(root, ssh):
    """11-29 H-TOOLING: the rsync commands for src/ and conf/ (Hydra runs on
    DL-BoxII, tools/hrun.sh); nothing is deleted there"""
    base = ["rsync", "-a", "--no-links", "--timeout=120"]
    base += ["--exclude", "__pycache__", "-e", ssh]
    dirs = [Path(root) / d for d in ("src", "conf")]
    return [base + [str(d), "dlbox:casmi/"] for d in dirs if d.is_dir()]


def main():
    os.chdir(R)
    (R / "logs").mkdir(exist_ok=True)
    log = lambda m: print(f"{time.strftime('%m-%d %H:%M:%S')} {m}", flush=True)
    lock = open("/tmp/casmi_feed.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0
    if (R / "jobq/FEED_STOP").exists():
        return 0
    backlog, bad = parse_backlog(
        (R / "jobq/backlog.tsv").read_text()
        if (R / "jobq/backlog.tsv").exists()
        else ""
    )
    sweep, bad2 = parse_backlog(
        (R / "jobq/sweep.tsv").read_text()
        if (R / "jobq/sweep.tsv").exists()
        else ""
    )
    bad += bad2
    # 11-17 (review): the gated proposals of the unattended idea run (tools/idea_gate.py) come after the backlog, before the sweep
    ideas, bad3 = parse_backlog(
        (R / "jobq/ideas.tsv").read_text()
        if (R / "jobq/ideas.tsv").exists()
        else ""
    )
    bad += bad3
    sweep = ideas + sweep
    # 11-17 (review): the judge and the idea run are started before the circuit breaker can return (a pause must not stop them)
    try:
        subprocess.Popen(
            [sys.executable, str(R / "tools/autojudge.py")],
            cwd=R,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=open(R / "logs/autojudge.log", "a"),
            stderr=subprocess.STDOUT,
        )
    except OSError as ex:
        print(f"autojudge not started: {ex}", flush=True)
    try:
        subprocess.Popen(
            ["bash", str(R / "tools/casmi_ideas.sh")],
            cwd=R,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=open(R / "logs/ideas_sh.err", "a"),
        )
    except OSError as ex:
        print(f"casmi_ideas not started: {ex}", flush=True)
    if bad:
        alert(
            "badline",
            f"{len(bad)} backlog line(s) skipped (name<TAB>machine<TAB>command; --tag = name): {bad[0]!r}",
            3600,
        )
    fedp = R / "jobq/fed.tsv"
    fed = fed_names(fedp.read_text() if fedp.exists() else "")
    now = time.strftime("%m-%d %H:%M")
    # the DL-BoxII side first only for state (sync, workers, collect), feeding goes local first
    e = " ".join(["ssh"] + SSH_OPTS)
    ok_dl = (
        sh(
            ["rsync", "-a", "--timeout=120", "-e", e]
            + [
                str(p)
                for p in sorted((R / "tools").glob("*.py"))
                + sorted((R / "tools").glob("*.sh"))
            ]
            + ["dlbox:casmi/tools/"],
            300,
        ).returncode
        == 0
    )
    unr = R / "logs/feed_dlbox_unreachable"
    if ok_dl:
        unr.unlink(missing_ok=True)
        for cmd in code_sync(R, e):
            sh(cmd, 300)
        sh(
            SSH
            + [
                'for G in 0 1 2; do tmux has-session -t casmi_g$G 2>/dev/null || tmux new-session -d -s casmi_g$G "bash ~/casmi/tools/worker.sh dlbox $G"; done; touch ~/casmi/jobq/.local_alive'
            ],
            60,
        )  # 11-28: tools/dlbox_autopilot.py leaves Kaggle alone while this is fresh
        for src, dst in (
            ("dlbox:casmi/oof/", "oof/"),
            ("dlbox:casmi/logs/jobs/", "logs/jobs_dlbox/"),
            ("dlbox:kg/casmi/work/fp/", f"{K}/work/fp/"),
        ):
            os.makedirs(dst, exist_ok=True)
            sh(
                [
                    "rsync",
                    "-a",
                    "--update",
                    "--no-links",
                    "--timeout=120",
                    "-e",
                    e,
                    src,
                    dst,
                ],
                1200,
            )
        # 11-27 H-AUTOLAB (user: 「GPUを積極的に使ってほしいです。常駐コンテナで、GPUを常に使い続けるような仕組みを整える」): the GPU side workers
        # (tools/gside.sh: a second, utilisation-gated job stream per GPU; not while jobq/STOP or GSIDE_STOP), the agent experiments' outputs
        # back into $K/agentlab/out (outside the repo and the research run's mount): data first, the markers (MANIFEST, rc) after, then the judge
        sh(
            SSH
            + [
                'mkdir -p ~/casmi/jobq/gside; [ -f ~/casmi/jobq/STOP ] || [ -f ~/casmi/jobq/GSIDE_STOP ] || for G in 0 1 2; do tmux has-session -t casmi_gs$G 2>/dev/null || tmux new-session -d -s casmi_gs$G "bash ~/casmi/tools/gside.sh dlbox $G"; done'
            ],
            60,
        )
        AL = f"{K}/agentlab"
        os.makedirs(f"{AL}/out", exist_ok=True)
        os.makedirs(f"{AL}/logs_gside", exist_ok=True)
        for extra in (["--exclude", "MANIFEST", "--exclude", "rc"], []):
            sh(
                [
                    "rsync",
                    "-a",
                    "--no-links",
                    "--max-size=25m",
                    "--timeout=120",
                    "-e",
                    e,
                ]
                + extra
                + ["dlbox:casmi/agentlab/out/", f"{AL}/out/"],
                1200,
            )
        sh(
            [
                "rsync",
                "-a",
                "--update",
                "--no-links",
                "--max-size=5m",
                "--timeout=120",
                "-e",
                e,
                "dlbox:casmi/logs/jobs_gside/",
                f"{AL}/logs_gside/",
            ],
            600,
        )
        try:
            subprocess.Popen(
                [
                    "flock",
                    "-n",
                    "/tmp/casmi_agentjudge.lock",
                    "timeout",
                    "3600",
                    sys.executable,
                    "tools/agentjudge.py",
                ],
                cwd=R,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=open(R / "logs/agentjudge.log", "a"),
                stderr=subprocess.STDOUT,
            )
        except OSError as ex:
            print(f"agentjudge not started: {ex}", flush=True)
    else:
        n = int(unr.read_text()) + 1 if unr.exists() else 1
        unr.write_text(str(n))
        if n >= 5:
            alert(
                "dlbox_unreachable",
                f"DL-BoxII unreachable for {n} passes (ssh/rsync)",
            )
    # circuit breaker: fast failures burn the backlog
    # 11-17 (review): failures of the idea run's jobs (ai*) do not count: a run must not be able to pause the whole queue
    fails = [
        p.stat().st_mtime
        for p in (R / "jobq/failed").glob("*.sh")
        if not re.match(r"\d+_ai\d", p.name)
    ]
    if ok_dl:
        r = sh(
            SSH
            + [
                "find ~/casmi/jobq/failed -name '*.sh' ! -name '*_ai[0-9]*' -mmin -60 | wc -l"
            ],
            60,
        )
        fails += (
            [time.time()] * int(r.stdout.strip() or 0)
            if r.returncode == 0
            else []
        )
    if (
        recent_failures(fails, time.time()) >= FAIL_N
        and not (R / "jobq/FEED_PAUSED").exists()
    ):
        (R / "jobq/FEED_PAUSED").write_text(
            f"{now} {FAIL_N}+ jobs failed within an hour: check logs/jobs*/ and jobq/failed, then remove this file\n"
        )
        alert(
            "paused",
            f"feeding paused: {FAIL_N}+ jobs failed within an hour (jobq/FEED_PAUSED)",
            0,
        )
    if (R / "jobq/FEED_PAUSED").exists():
        log("paused (jobq/FEED_PAUSED)")
        return 0
    pend = {"local": len(list((R / "jobq/pending").glob("*.sh")))}
    if ok_dl:
        r = sh(
            SSH + ["ls ~/casmi/jobq/pending 2>/dev/null | grep -c '\\.sh$'"],
            60,
        )
        pend["dlbox"] = (
            int(r.stdout.strip() or 0) if r.returncode in (0, 1) else None
        )
    else:
        pend["dlbox"] = None
    for m in ("local", "dlbox"):
        if pend[m] is None:
            log(f"{m}: unreachable")
            continue
        for name, _, cmd in pick(
            backlog, sweep, fed, m, max(0, TARGET[m] - pend[m])
        ):
            f = job_file(next_seq(R / "jobq/seq"), name)
            txt = job_text(name, m, cmd, now)
            if m == "local":
                tmp = R / "jobq/pending" / f".{f}.tmp"
                tmp.write_text(txt)
                tmp.rename(R / "jobq/pending" / f)
            else:
                lt = Path(f"/tmp/casmi_feed_{f}")
                lt.write_text(txt)
                r = sh(
                    ["scp", "-q"]
                    + SSH_OPTS
                    + [str(lt), f"dlbox:casmi/jobq/pending/.{f}.tmp"],
                    120,
                )
                lt.unlink()
                if r.returncode:
                    log(f"push failed: {f}")
                    continue
                if (
                    sh(
                        SSH
                        + [
                            f"mv ~/casmi/jobq/pending/.{f}.tmp ~/casmi/jobq/pending/{f}"
                        ],
                        60,
                    ).returncode
                    and sh(
                        SSH
                        + [
                            f"test -f ~/casmi/jobq/pending/{f} -o -f ~/casmi/jobq/done/{f} -o -f ~/casmi/jobq/failed/{f} || ls ~/casmi/jobq/running_*/{f}"
                        ],
                        60,
                    ).returncode
                ):
                    log(f"push failed (mv): {f}")
                    continue
            with open(fedp, "a") as fh:
                fh.write(f"{name}\t{m}\t{now}\t{f}\n")
            fed.add(name)
            pend[m] += 1
            log(f"fed {m}: {f}")
        if pend[m] == 0 and not pick(backlog, sweep, fed, m, 1):
            alert(
                f"empty_{m}",
                f"the backlog and the sweep have nothing for {m} and its queue is empty: add GPU work to jobq/backlog.tsv",
            )
            log(f"backlog empty for {m}")
    # 11-28 H-AUTOLAB (user 11-27: 「GPUを積極的に使ってほしいです」): while DL-BoxII's main queue is full (its chains are CPU-bound for
    # hours) and its GPU side lane (tools/gside.sh) is empty, the next pre-registered GPU training of jobq/ideas.tsv / jobq/sweep.tsv (never
    # the backlog: its chain lanes belong to the main queue) goes to the side lane, which runs it only on an idle GPU
    try:
        if (
            ok_dl
            and pend.get("dlbox") is not None
            and pend["dlbox"] >= TARGET["dlbox"]
        ):
            r = sh(
                SSH
                + [
                    "mkdir -p ~/casmi/jobq/gside; ls ~/casmi/jobq/gside 2>/dev/null | grep -c '\\.sh$'"
                ],
                60,
            )
            if r.returncode in (0, 1) and int(r.stdout.strip() or 0) == 0:
                for name, _, cmd in next_items(sweep, fed, "dlbox", 1):
                    f = f"{time.strftime('%m%d%H%M')}_{name}.sh"
                    txt = job_text(name, "dlbox", cmd, now).replace(
                        "set -o pipefail\n",
                        "# gpu-mem-gb: 16\n# timeout: 34000\nset -o pipefail\n",
                        1,
                    )
                    lt = Path(f"/tmp/casmi_feed_{f}")
                    lt.write_text(txt)
                    r = sh(
                        ["scp", "-q"]
                        + SSH_OPTS
                        + [str(lt), f"dlbox:casmi/jobq/gside/.{f}.tmp"],
                        120,
                    )
                    lt.unlink()
                    if (
                        r.returncode
                        or sh(
                            SSH
                            + [
                                f"mv ~/casmi/jobq/gside/.{f}.tmp ~/casmi/jobq/gside/{f}"
                            ],
                            60,
                        ).returncode
                    ):
                        log(f"side push failed: {f}")
                        continue
                    with open(fedp, "a") as fh:
                        fh.write(f"{name}\tdlbox\t{now}\tgside/{f}\n")
                    fed.add(name)
                    log(f"fed dlbox side lane: {f}")
    except Exception as ex:
        log(f"side lane feeding skipped: {type(ex).__name__}")
    left = len(
        [x for x in sweep if x[0] not in fed and not x[0].startswith("ai")]
    )
    if (
        left < 2
    ):  # 11-18 (user: seed runs are low value): the seed fill only right before the sweep runs out
        rows, jl = (
            seed_rows(fed | {x[0] for x in sweep})
            if seed_fill_on(R)
            else ([], [])
        )
        if rows:
            with open(R / "jobq/sweep.tsv", "a") as fh:
                fh.write(
                    f"# {now} H-SEEDFILL (tools/casmi_feed.py seed_rows: the sweep had {left} unfed lines)\n"
                    + "\n".join(rows)
                    + "\n"
                )
            j = R / "jobq/judge.tsv"
            pre = (
                "" if not j.exists() or j.read_text().endswith("\n") else "\n"
            )
            with open(j, "a") as fh:
                fh.write(pre + "\n".join(jl) + "\n")
            log(f"seed fill: {len(rows)} lines added to jobq/sweep.tsv")
        alert(
            "sweep_low",
            f"jobq/sweep.tsv had {left} unfed line(s); "
            + (
                f"{len(rows)} seed replicates were added (H-SEEDFILL)"
                if rows
                else "no seed replicates (jobq/NO_SEEDFILL)"
            )
            + ": register new experiments",
            6 * 3600,
        )
    try:
        # 11-18 (user: 「GPUが1つ空いています。常にGPUを使うよう監視する仕組みを整えて…」): idle GPUs and the runway -> logs/gpu_state.json + ALERT
        loc = parse_smi(
            sh_nowait(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader",
                ],
                20,
            ).stdout,
            "local",
        )
        dl = (
            parse_smi(
                sh_nowait(
                    SSH
                    + [
                        "timeout 20 nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader"
                    ],
                    60,
                ).stdout,
                "dlbox",
            )
            if ok_dl
            else []
        )
        rows = loc + dl
        silent = [m for m, r in (("local", loc), ("dlbox", dl)) if not r]
        for m in silent:
            alert(
                f"smi_{m}",
                f"GPU state of {m} unreadable (nvidia-smi or ssh failed): idle detection paused for it",
                3 * 3600,
            )
        sp = R / "logs/gpu_state.json"
        try:
            prev = json.loads(sp.read_text())
            prev = prev.get("idle_since", {}) if isinstance(prev, dict) else {}
        except (OSError, ValueError):
            prev = {}
        idle = idle_update(
            prev if isinstance(prev, dict) else {},
            rows,
            time.time(),
            silent=silent,
        )
        im = idle_minutes(idle, time.time())
        rw = {m: runway(backlog, sweep, fed, m) for m in ("local", "dlbox")}
        tmp = sp.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(
                    at=now,
                    gpus=rows,
                    idle_since=idle,
                    idle_min=im,
                    pending=pend,
                    runway=rw,
                ),
                indent=1,
            )
        )
        tmp.replace(sp)
        for g, mins in im.items():
            if mins >= IDLE_MIN:
                alert(
                    f"idle_{g.replace(':', '')}",
                    f"GPU {g} idle for {mins:.0f} min (pending {pend.get(g.split(':')[0])}; a job may still be loading on CPU): judge finished runs and add registered GPU work",
                    3600,
                )
        for m, n in rw.items():
            if n < NGPU[m]:
                alert(
                    f"low_{m}",
                    f"runway low on {m}: {n} unfed item(s) for {NGPU[m]} GPU(s) — register and queue the next experiments",
                    3 * 3600,
                )
    except Exception as ex:
        log(
            f"gpu watch failed: {ex!r}"
        )  # 11-18 review: never let the watch end a pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
