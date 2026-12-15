#!/usr/bin/env python3
"""11-27 H-AUTOLAB (PLAN.md; user 11-27: 「論文の調査を継続して行い、Trust CVを改善しそうなものを実装する。ただし、"原子と点群とみる"など、
MMとは一見関係なさそうなアプローチに関する論文も読む。」): the gate between the unattended paper-research run and the GPU side queue.

The research run (tools/casmi_ideas.sh paper slots -> keyless container) reads the web, so the code it writes is UNTRUSTED (like a public
notebook). It is never run or imported here; it only ever runs inside the keyless, network-less GPU box on DL-BoxII (tools/agentrun.sh).
casmi_ideas.sh calls this only after the host has seen the run's container exit (logs/agent_req/started/<id>.gone; review fix 11-27).
Input: exp/ideas/<run id>/code/<name>/ -- walked with directory file descriptors (O_DIRECTORY|O_NOFOLLOW at every level, files opened
relative to their directory with O_NOFOLLOW; a swapped-in link fails), flat, regular files only, *.py *.json *.md *.txt, <= 40 files,
<= 300 KB, main.py and spec.json required. spec.json (all keys required):
  {"name": "<the directory name>", "type": "rerank" | "cvweights" | "both", "gpu_hours": 1..8, "gpu_mem_gb": 1..20,
   "hypothesis": "...", "trust_cv_link": "...", "papers": ["...", ...]}
Refused: a bad layout or spec, code containing a CV molecule id (real or the pack's opaque one) or answer key, more than --max experiment
directories a day (11-27 review fix: refused ones count too, at most 2 per run, so refusals cannot be used to group-test answer keys; a
secret hit is logged in the repo only as the same generic "content check" refusal, the detail goes to $AGENTLAB_HOME/gate_detail.log).
Fail closed: no answer files -> nothing is accepted; more than 50 entries in the code directory -> the run is refused.
Accepted -> $AGENTLAB_HOME/code/<final>/ (outside the agent's mount; staged and renamed only after the ship worked), DL-BoxII
$B/in/agentcode_<final>/, a job <MMDDHHMM>_agent_<final>.sh in DL-BoxII's jobq/gside/ (tools/gside.sh), a row in $AGENTLAB_HOME/registry.tsv
(with the run's own words, kept out of the repo), and in PLAN.md names and numbers only. Logs: logs/agentlab/gate_<MMDD>.log.
usage: agentlab_gate.py RUN_ID [--max 3] [--dry: check only, write nothing]        Tests: tests/test_agentlab_gate.py"""

import argparse, json, os, re, shutil, stat, subprocess, sys, time
from pathlib import Path

R = Path(os.environ.get("AGENTLAB_ROOT", Path(__file__).resolve().parents[1]))
H = Path(os.environ.get("AGENTLAB_HOME", "/home/yuma/kg/casmi/agentlab"))
CHAIN = Path(os.environ.get("CASMI_CHAIN", "/home/yuma/kg/casmi/work/chain"))
NAME = re.compile(r"^[a-z0-9_]{3,30}$")
RUN = re.compile(r"^[0-9]{8}_[0-9]{4}$")
FILE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,59}$")
EXT = (".py", ".json", ".md", ".txt")
CTRL = re.compile(r"[^\x20-\x7e　-ヿ一-鿿]")
MAX_FILES, MAX_BYTES, MAX_SPEC = 40, 300_000, 20_000
SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
B = "/var/tmp/casmi_base/in"
DFL = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def clean(t, n=300):
    return re.sub(
        r"\s+",
        " ",
        CTRL.sub(" ", str(t)).replace("「", "(").replace("」", ")"),
    ).strip()[:n]


def safe(t, n=60):
    return re.sub(r"[^A-Za-z0-9_.-]", "?", str(t))[:n]


def opendir(name, dir_fd=None):
    return os.open(name, DFL, dir_fd=dir_fd)


def read_at(dfd, n, cap):
    """bytes of the regular file n in directory dfd (no link followed, no FIFO opened); None otherwise"""
    try:
        fd = os.open(
            n, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd
        )
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > cap:
            return None
        b = os.read(fd, cap + 1)
        return b if len(b) <= cap else None
    finally:
        os.close(fd)


def secrets():
    """CV molecule ids, answer keys and the pack's opaque ids (code must not carry them)"""
    import pandas as pd

    out = set()
    for f in sorted(CHAIN.glob("ans_*.parquet")):
        a = pd.read_parquet(f)
        out |= {
            str(x)
            for c in ("molecule_id", "ik14c")
            if c in a.columns
            for x in a[c].dropna()
            if len(str(x)) >= 8
        }
    if (H / "idmap.parquet").exists():
        out |= set(pd.read_parquet(H / "idmap.parquet").opaque_id.astype(str))
    return out


def check(dfd, dname, secret):
    """dfd: an open descriptor of the experiment directory -> (files, spec) or ValueError"""
    names = sorted(os.listdir(dfd))
    if not 2 <= len(names) <= MAX_FILES:
        raise ValueError(f"{len(names)} entries")
    files, total = {}, 0
    for n in names:
        if not FILE.fullmatch(n) or not n.endswith(EXT):
            raise ValueError(f"bad file name {safe(n)}")
        b = read_at(dfd, n, MAX_BYTES)
        if b is None:
            raise ValueError(f"{safe(n)} is not a regular file or too big")
        total += len(b)
        files[n] = b
        if total > MAX_BYTES:
            raise ValueError("over 300 KB")
    if "main.py" not in files or "spec.json" not in files:
        raise ValueError("main.py and spec.json are required")
    if len(files["spec.json"]) > MAX_SPEC:
        raise ValueError("spec.json too big")
    try:
        sp = json.loads(files["spec.json"].decode("utf-8"))
    except Exception:
        raise ValueError("spec.json is not JSON")
    if not isinstance(sp, dict):
        raise ValueError("spec.json is not an object")
    need = {
        "name": str,
        "type": str,
        "gpu_hours": int,
        "gpu_mem_gb": int,
        "hypothesis": str,
        "trust_cv_link": str,
        "papers": list,
    }
    for k, t in need.items():
        if not isinstance(sp.get(k), t) or isinstance(sp.get(k), bool):
            raise ValueError(f"spec.{k} missing or not {t.__name__}")
    if sp["name"] != dname:
        raise ValueError("spec.name differs from the directory name")
    if sp["type"] not in ("rerank", "cvweights", "both"):
        raise ValueError("spec.type")
    if not 1 <= sp["gpu_hours"] <= 8 or not 1 <= sp["gpu_mem_gb"] <= 20:
        raise ValueError("gpu_hours 1..8, gpu_mem_gb 1..20")
    if not 1 <= len(sp["papers"]) <= 10 or not all(
        isinstance(x, str) for x in sp["papers"]
    ):
        raise ValueError("papers: 1..10 strings")
    text = b"\n".join(files.values()).decode("utf-8", "replace")
    hit = next((s for s in secret if s in text), None)
    if hit:
        with open(H / "gate_detail.log", "a") as fh:
            fh.write(
                f"{time.strftime('%m-%d %H:%M')} {safe(dname)} carries a secret string\n"
            )
        raise ValueError("content check")
    try:
        compile(
            files["main.py"].decode("utf-8"),
            "main.py",
            "exec",
            dont_inherit=True,
        )  # syntax only: nothing is executed here
    except Exception as e:
        raise ValueError(f"main.py does not compile: {type(e).__name__}")
    return files, sp


def remote(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed (exit {r.returncode})")


def ship(final, files, sp):
    """stage -> DL-BoxII code + side-queue job -> rename the staged copy into $AGENTLAB_HOME/code/<final>; returns the job name"""
    (H / "code").mkdir(parents=True, exist_ok=True)
    st = H / "code" / f".stage_{final}"
    shutil.rmtree(st, ignore_errors=True)
    st.mkdir()
    for n, b in files.items():
        (st / n).write_bytes(b)
    job = f"{time.strftime('%m%d%H%M')}_agent_{final}.sh"
    h = sp["gpu_hours"]
    (st / job).write_text(
        f"#!/bin/bash\n# CASMI agent experiment {final} (tools/agentlab_gate.py {time.strftime('%m-%d %H:%M')}; PLAN.md H-AUTOLAB)\n"
        f"# machine: dlbox\n# gpu-mem-gb: {sp['gpu_mem_gb']}\n# needs: {B}/agentpack/sets.json {B}/agentcode_{final}/main.py\n"
        f"# timeout: {(h + 2) * 3600}\nset -o pipefail\nbash tools/agentrun.sh {final} {h}\n"
    )
    remote(["ssh", "-n", *SSH, "dlbox", "mkdir -p ~/casmi/jobq/gside"])
    remote(
        [
            "rsync",
            "-a",
            "--no-links",
            "--exclude",
            job,
            "-e",
            "ssh " + " ".join(SSH),
            f"{st}/",
            f"dlbox:{B}/agentcode_{final}/",
        ]
    )
    remote(
        [
            "scp",
            "-q",
            *SSH,
            str(st / job),
            f"dlbox:casmi/jobq/gside/.{job}.tmp",
        ]
    )
    remote(
        [
            "ssh",
            "-n",
            *SSH,
            "dlbox",
            f"mv ~/casmi/jobq/gside/.{job}.tmp ~/casmi/jobq/gside/{job}",
        ]
    )
    os.rename(st, H / "code" / final)
    return job


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--max", type=int, default=3)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if not RUN.fullmatch(a.run_id):
        print("bad run id")
        return 2
    md = a.run_id[4:8]
    L = R / "logs/agentlab"
    L.mkdir(parents=True, exist_ok=True)
    lg = L / f"gate_{md}.log"
    H.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s)
        if not a.dry:
            open(lg, "a").write(
                f"{time.strftime('%m-%d %H:%M')} {a.run_id} {s}\n"
            )

    fds = []
    try:
        for i, n in enumerate(("exp", "ideas", a.run_id, "code")):
            fds.append(
                opendir(n, dir_fd=fds[-1] if fds else os.open(str(R), DFL))
                if i
                else opendir(str(R / n))
            )
    except OSError:
        log("no code directory (or not plain directories)")
        [os.close(f) for f in fds]
        return 0
    code = fds[-1]
    reg = H / "registry.tsv"
    cnt = H / f"gate_count_{md}.txt"
    done = (
        int(cnt.read_text().strip() or 0) if cnt.exists() else 0
    )  # experiment directories looked at today (accepted or refused)
    secret = secrets()
    plan = []
    if len(secret) < 100:
        log("refuse all: no answer files to check against (fail closed)")
        [os.close(f) for f in fds]
        return 0
    ents = []
    with os.scandir(code) as it:
        for e in it:
            ents.append(e.name)
            if len(ents) > 50:
                break
    if len(ents) > 50:
        log("refuse all: more than 50 entries in the code directory")
        [os.close(f) for f in fds]
        return 0
    for k, n in enumerate(sorted(ents)):
        if k >= 2:
            log(f"refuse {safe(n)}: at most 2 experiments per run")
            continue
        if done >= a.max:
            log(f"refuse {safe(n)}: the daily cap {a.max} is reached")
            continue
        if not a.dry:
            done += 1
            cnt.write_text(str(done))
        if not NAME.fullmatch(n):
            log(f"refuse {safe(n)}: bad name")
            continue
        final = f"a{md}{a.run_id[9:11]}_{n}"
        if (H / "code" / final).exists():
            log(f"refuse {n}: {final} exists")
            continue
        try:
            d = opendir(n, dir_fd=code)
        except OSError:
            log(f"refuse {n}: not a plain directory")
            continue
        try:
            files, sp = check(d, n, secret)
        except ValueError as e:
            log(f"refuse {n}: {e}")
            continue
        finally:
            os.close(d)
        if a.dry:
            log(f"ok {final} (dry)")
            continue
        try:
            job = ship(final, files, sp)
        except Exception as e:
            log(f"refuse {n}: ship failed ({type(e).__name__})")
            continue
        log(
            f"accept {final} type {sp['type']} gpu_hours {sp['gpu_hours']} mem {sp['gpu_mem_gb']} -> {job}"
        )
        with open(reg, "a") as fh:
            fh.write(
                "\t".join(
                    [
                        final,
                        time.strftime("%m-%d %H:%M"),
                        a.run_id,
                        sp["type"],
                        str(sp["gpu_hours"]),
                        str(sp["gpu_mem_gb"]),
                        job,
                        clean(sp["hypothesis"]),
                        clean(sp["trust_cv_link"]),
                        clean("; ".join(sp["papers"])),
                    ]
                )
                + "\n"
            )
        plan.append(
            f"- {final}: {sp['type']}、GPU {sp['gpu_hours']} 時間・{sp['gpu_mem_gb']} GB、ジョブ {job}（仮説と論文は {H}/registry.tsv: 無人の実行の言葉）"
        )
    for f in fds:
        os.close(f)
    if plan:
        with open(R / "PLAN.md", "a") as fh:
            fh.write(
                f"\n## 登録 H-AUTOLAB {a.run_id}（{time.strftime('%m-%d %H:%M')}、tools/agentlab_gate.py が自動で。どの結果も見る前）\n"
                "- 判定は tools/agentjudge.py（PLAN.md の 登録 H-AUTOLAB の規則）。採否はセッションが Trust CV で決める。\n"
                + "\n".join(plan)
                + "\n"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
