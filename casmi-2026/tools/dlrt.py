#!/usr/bin/env python3
"""The resident standby of DL-BoxII (container casmi-dlrt).

PLAN.md H-DLRT, user 11-29: 「4日にわたる出張に備えて、PCをシャット
ダウンしても自動で作業できるように常駐コンテナを整えてください。」
The container is restarted by Docker (unless-stopped), also after a
reboot. Every minute:
1. lanes      a GPU lane (tools/gside.sh) whose lock stayed free for
              WAIT seconds is run here. The lock is the one the host's
              tmux lane takes, so a lane never runs twice.
2. autopilot  if cron's autopilot has been silent for SILENT seconds,
              one pass is run here (feeding, /pub, reports; tmux is
              left to the host).
3. refill     at least KEEP RankLab jobs wait in jobq/gside.
4. watch      logs/dlrt_status.json; an idle GPU, unreadable GPUs or a
              low disk go to logs/AUTO_ALERT (rate-limited).
Stop: jobq/DLRT_STOP (this container does nothing), jobq/GSIDE_STOP,
jobq/STOP, jobq/AUTO_STOP as everywhere.
Tests: tests/test_dlrt.py.
"""

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

WAIT = int(os.environ.get("DLRT_WAIT", "900"))
SILENT = 1200
KEEP = 40
IDLE = 1800
HOME = Path("/home/yuma")
BASE = Path("/var/tmp/casmi_base")
PY = HOME / "ntl/.venv/bin/python"
JOB = """#!/bin/bash
# CASMI RankLab workers (PLAN.md H-RANKLAB; written by tools/dlrt.py)
# machine: dlbox
# gpu-mem-gb: 20
# needs: /var/tmp/casmi_base/in/ranklab/base.json
# timeout: 34200
export PYTHONPATH=$HOME/casmi/src:$PYTHONPATH OMP_NUM_THREADS=1
L=logs/jobs_gside/$(basename "$0" .sh); B=/var/tmp/casmi_base
P=(); for k in 1 2; do
  $PY -m casmi.lab.worker $B/in/ranklab $B/ranklab 8 --oof oof \\
    --src $HOME/kg/casmi/work/chain > ${L}_$k.log 2>&1 & P+=($!); sleep 20
done
rc=0; for p in "${P[@]}"; do wait $p || rc=$?; done; exit $rc
"""


def free_gb(path):
    """Return the free space of a file system."""
    return shutil.disk_usage(path).free / 2**30


class Standby:
    """The state of the standby loop."""

    def __init__(self, root, popen=subprocess.Popen, clock=time.time):
        self.root, self.popen, self.clock = Path(root), popen, clock
        self.free_since, self.child = {}, {}
        self.idle_since, self.told = {}, {}
        self.pass_ = None

    def alert(self, key, text, every=6 * 3600):
        """Write an alert, the same one at most every six hours."""
        now = self.clock()
        if now - self.told.get(key, -1e12) < every:
            return
        self.told[key] = now
        stamp = time.strftime("%m-%d %H:%M")
        try:
            with open(self.root / "logs/AUTO_ALERT", "a") as f:
                f.write(f"{stamp} dlrt: {text}\n")
        except OSError:
            pass  # a full disk must not end the loop (and the lanes)
        print(stamp, text, flush=True)

    def stopped(self, *names):
        """Tell whether one of the stop files exists."""
        return any((self.root / "jobq" / n).exists() for n in names)

    def lock_is_free(self, gpu):
        """Tell whether nobody runs this lane."""
        path = self.root / f"jobq/.gside_lock_dlbox_g{gpu}"
        with open(path, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False
        return True

    def lanes(self):
        """Take over a lane that the host left."""
        if self.stopped("DLRT_STOP"):
            self.end_lanes()
        if self.stopped("STOP", "GSIDE_STOP", "DLRT_STOP"):
            self.free_since.clear()
            return
        for gpu in range(3):
            c = self.child.get(gpu)
            if c is not None and c.poll() is None:
                continue
            if not self.lock_is_free(gpu):
                self.free_since.pop(gpu, None)
                continue
            since = self.free_since.setdefault(gpu, self.clock())
            if self.clock() - since < WAIT:
                continue
            self.free_since.pop(gpu, None)
            if not self.gpu_works(gpu):
                self.alert(f"cuda{gpu}", f"GPU {gpu} does not work here")
                self.free_since[gpu] = self.clock()
                continue
            self.alert(f"lane{gpu}", f"took over the GPU lane {gpu}")
            cmd = ["bash", "tools/gside.sh", "dlbox", str(gpu)]
            env = dict(os.environ, CASMI_IN_CONTAINER="1", GSIDE_RSS_GB="26")
            with open(self.root / f"logs/dlrt_lane_g{gpu}.log", "a") as f:
                self.child[gpu] = self.popen(
                    cmd,
                    cwd=self.root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=f,
                    start_new_session=True,
                )

    def gpu_works(self, gpu):
        """Tell whether a real computation runs on this GPU."""
        code = "import torch; print(int(torch.ones(8).cuda().sum()))"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        try:
            r = subprocess.run(
                [str(PY), "-c", code],
                capture_output=True,
                text=True,
                timeout=180,
                env=env,
            )
            return r.stdout.strip() == "8"
        except (OSError, subprocess.SubprocessError):
            return False

    def descendants(self, pid):
        """Return the processes below one of our own children."""
        out = subprocess.run(
            ["ps", "-e", "-o", "pid=,ppid="], capture_output=True, text=True
        ).stdout
        kids, todo, found = {}, [pid], []
        for line in out.splitlines():
            a, b = map(int, line.split())
            kids.setdefault(b, []).append(a)
        while todo:
            p = todo.pop()
            found.append(p)
            todo += kids.get(p, [])
        return found

    def lives(self, pid):
        """Tell whether a process still runs (a zombie does not)."""
        try:
            text = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            return False
        return text.rsplit(")", 1)[1].split()[0] != "Z"

    def end_lanes(self, wait=50):
        """Let the lanes run here end in order (they save first)."""
        pids = []
        for c in self.child.values():
            if c.poll() is None:
                pids += self.descendants(c.pid)
        for p in pids:
            try:
                os.kill(p, signal.SIGTERM)
            except OSError:
                pass
        end = time.time() + wait
        while pids and time.time() < end:
            for c in self.child.values():
                c.poll()
            pids = [p for p in pids if self.lives(p)]
            time.sleep(0.5)
        self.child.clear()

    def start(self, cmd, env):
        """Start a command whose output goes to the autopilot's log."""
        with open(self.root / "logs/autopilot.log", "a") as f:
            return self.popen(
                cmd,
                cwd=self.root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=f,
            )

    def autopilot(self):
        """Run a pass of the autopilot if cron's has gone silent."""
        if self.stopped("AUTO_STOP", "DLRT_STOP"):
            return
        if self.pass_ is not None and self.pass_.poll() is None:
            return
        last = self.root / "logs/autopilot_last"
        age = time.time() - last.stat().st_mtime if last.exists() else 1e9
        if 0 <= age < SILENT:
            return
        self.alert("cron", f"cron's autopilot is silent ({age:.0f} s)")
        env = dict(os.environ, CASMI_IN_CONTAINER="1")
        cmd = ["timeout", "-k", "60", "3600", sys.executable]
        self.pass_ = self.start(cmd + ["tools/dlbox_autopilot.py"], env)

    def refill(self):
        """Keep RankLab jobs waiting in the side queue."""
        if self.stopped("STOP", "GSIDE_STOP", "DLRT_STOP"):
            return
        q = self.root / "jobq/gside"
        have = len(list(q.glob("z*_ranklab.sh")))
        if have >= KEEP:
            return
        if free_gb(self.root) < 30 or free_gb(BASE) < 155:
            self.alert("disk", "disk low: the lab's queue is not refilled")
            return
        now = time.time()
        bad = [
            f
            for f in (self.root / "jobq/gside_failed").glob("z*_ranklab.sh")
            if 0 <= now - f.stat().st_mtime < 3600
        ]
        if len(bad) >= 3:
            self.alert("burn", "3 RankLab jobs failed within an hour")
            return
        seq = self.root / "jobq/seq_dlrt"
        text = seq.read_text().strip() if seq.exists() else ""
        n = int(text) if text.isdigit() else int(time.time()) % 10**8
        for _ in range(KEEP - have):
            n += 1
            part = q / f".zr{n:09d}.part"
            part.write_text(JOB)
            part.rename(q / f"zr{n:09d}_ranklab.sh")
        part = seq.with_name("seq_dlrt.part")
        part.write_text(str(n))
        part.replace(seq)

    def gpus(self):
        """Return the utilisation of the GPUs ([] = unreadable)."""
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu"]
        cmd += ["--format=csv,noheader,nounits"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            return [int(x) for x in r.stdout.split()]
        except (OSError, ValueError, subprocess.SubprocessError):
            return []

    def watch(self):
        """Write the status; report what is wrong."""
        use, now = self.gpus(), self.clock()
        queued = len(list((self.root / "jobq/gside").glob("*.sh")))
        if not use:
            since = self.idle_since.setdefault("none", now)
            if now - since > IDLE:
                self.alert("smi", "cannot read the GPUs")
        else:
            self.idle_since.pop("none", None)
        for i, u in enumerate(use):
            if u > 5:
                self.idle_since.pop(i, None)
            elif now - self.idle_since.setdefault(i, now) > IDLE:
                self.alert(f"gpu{i}", f"GPU {i} idle, {queued} jobs wait")
        runs = Path("/var/tmp/casmi_base/ranklab/runs")
        status = dict(
            time=time.strftime("%m-%d %H:%M:%S"),
            gpu=use,
            queued=queued,
            lanes_here=[g for g, c in self.child.items() if c.poll() is None],
            results=len(list(runs.glob("*/result.json"))),
            failed=len(list(runs.glob("*/failed.json"))),
            home_gb=round(free_gb(self.root), 1),
        )
        part = self.root / "logs/dlrt_status.part"
        part.write_text(json.dumps(status))
        part.replace(self.root / "logs/dlrt_status.json")

    def once(self):
        """Run every step; a failing one does not stop the others."""
        for f in ("lanes", "autopilot", "refill", "watch"):
            try:
                getattr(self, f)()
            except Exception as e:  # noqa: BLE001
                self.alert(f, f"step {f}: {type(e).__name__}: {e}"[:200])

    def stop(self, *_):
        """End the lanes of this container, then the loop."""
        self.end_lanes()
        sys.exit(0)


def main():
    """Run the loop."""
    s = Standby(HOME / "casmi")
    signal.signal(signal.SIGTERM, s.stop)
    print("casmi-dlrt up", time.strftime("%m-%d %H:%M:%S"), flush=True)
    while True:
        s.once()
        time.sleep(60)


if __name__ == "__main__":
    main()
