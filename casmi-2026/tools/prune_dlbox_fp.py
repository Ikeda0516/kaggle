#!/usr/bin/env python3
"""Remove the big files of judged H-AI runs on DL-BoxII (12-03).

Why: during the 11/30-12/3 trip the unattended H-AI trainings kept about
1.2 GB each on DL-BoxII's /home (work/fp and work_sim10k_strict/fp)
until /home fell under the autopilot's 30 GB floor and feeding stopped
for a day (PLAN.md 12-03).

A file on DL-BoxII goes only when ALL of these hold:
  * its tag is ai<MMDD>_<n>_<fs|fr|ft> with a row in oof/autojudge.tsv;
  * it is model.pt, pred_*.npz or spec_*.npz directly in
    ~/kg/casmi/{work,work_sim10k_strict}/fp/<tag>/ (no "__mg" sibling,
    the real path checked: no link anywhere on the way);
  * the PC holds K/work/fp/<tag>/<the same name> of exactly the same size
    (so nothing goes that exists only there: 12-03 review).
args.json and result.json always stay. At most once an hour
(logs/prune_fp.stamp). What went is logged on both machines
(logs/cleanup_auto_fp.txt); a failed log line stops the removal. Called at
the end of tools/autojudge.py. Tests: tests/test_prune_dlbox_fp.py.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
K = Path("/home/yuma/kg/casmi")
TAG = re.compile(r"ai[0-9]{4}_[0-9]{1,2}_(fs|fr|ft)")
BIG = re.compile(r"model\.pt|(pred|spec)_[A-Za-z0-9]{1,8}\.npz")
EVERY = 3600
SSH_OPTS = [
    "-o", "ConnectTimeout=15", "-o", "BatchMode=yes",
    "-o", "UpdateHostKeys=no", "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
]
REMOTE = r"""set -u
log=~/casmi/logs/cleanup_auto_fp.txt
home=$(realpath -e ~) || exit 4
rc=0
while [ $# -ge 3 ]; do
  id=$1; name=$2; size=$3; shift 3
  case "$id" in ai[0-9][0-9][0-9][0-9]_[0-9]*_f[srt]) ;; *) continue ;; esac
  case "$id" in */*|*..*) continue ;; esac
  case "$name" in model.pt|pred_*.npz|spec_*.npz) ;; *) continue ;; esac
  case "$name" in */*|*..*) continue ;; esac
  case "$size" in ''|*[!0-9]*) continue ;; esac
  for base in work work_sim10k_strict; do
    d=~/kg/casmi/$base/fp/$id
    [ -d "$d" ] && [ ! -L "$d" ] || continue
    real=$(realpath -e "$d") || continue
    [ "$real" = "$home/kg/casmi/$base/fp/$id" ] || continue
    f=$real/$name
    [ -f "$f" ] && [ ! -L "$f" ] || continue
    [ "$(stat -c %s "$f")" = "$size" ] || continue
    line="$(date '+%m-%d %H:%M') $size $f"
    echo "$line" >> "$log" || exit 3
    rm -f -- "$f" || { rc=5; continue; }
    echo "$line"
  done
done
exit $rc
"""


def candidates(judge_text, local_fp):
    """Return the judged H-AI tags that have a local copy."""
    out = []
    for line in judge_text.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        tag = parts[1]
        if not TAG.fullmatch(tag) or tag in out:
            continue
        if (Path(local_fp) / tag / "result.json").is_file():
            out.append(tag)
    return out


def manifest(tags, local_fp):
    """Return [tag, name, size, ...] of the big files the PC holds."""
    out = []
    for tag in tags:
        d = Path(local_fp) / tag
        if d.is_symlink() or not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if BIG.fullmatch(f.name) and f.is_file() and not f.is_symlink():
                size = f.stat().st_size
                if size > 0:
                    out += [tag, f.name, str(size)]
    return out


def main(judge=None, local_fp=None, stamp=None, now=None, log=None):
    """Prune once if the last time is more than an hour ago."""
    judge = Path(judge or R / "oof/autojudge.tsv")
    local_fp = Path(local_fp or K / "work/fp")
    stamp = Path(stamp or R / "logs/prune_fp.stamp")
    log = Path(log or R / "logs/cleanup_auto_fp.txt")
    now = time.time() if now is None else now
    try:
        last = float(stamp.read_text())
    except (OSError, ValueError):
        last = 0.0
    if now - last < EVERY:
        return 0
    stamp.write_text(str(now))
    if not judge.is_file():
        return 0
    args = manifest(candidates(judge.read_text(), local_fp), local_fp)
    if not args:
        return 0
    r = subprocess.run(
        ["ssh", *SSH_OPTS, "dlbox", "bash", "-s", "--", *args],
        input=REMOTE,
        text=True,
        capture_output=True,
        timeout=300,
    )
    gone = [x for x in (r.stdout or "").splitlines() if x.strip()]
    if gone:
        with open(log, "a") as fh:
            fh.write("".join(f"dlbox {x}\n" for x in gone))
    if r.returncode:
        print(f"{time.strftime('%m-%d %H:%M')} prune rc {r.returncode}: "
              f"{(r.stderr or '')[-200:]}", flush=True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
