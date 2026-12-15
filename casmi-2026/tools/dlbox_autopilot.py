#!/usr/bin/env python3
"""11-28 CASMI autopilot ON DL-BoxII (user 11-28: 「11/30~12/3の4日間は…SSH接続やClaude Codeを使用できません。…常駐コンテナで作業を完全に
自動化してください。」「旅行中の提出も何とか行ってください。」). Run by cron every 5 min (crontab line tagged '# casmi-auto', which also sets
PATH); stdlib only. Everything stays under ~/casmi (NTL's ~/ntl, its crontab lines and its container ntl-dlrt are not touched).
Stop: jobq/AUTO_STOP (everything), jobq/AUTO_FEED_PAUSED (feeding; written by the circuit breaker, remove it to resume).
1. workers: tmux casmi_g0..2 (tools/worker.sh dlbox G) and casmi_gs0..2 (tools/gside.sh dlbox G) are started when missing (the local
   tools/casmi_feed.py does the same while the PC is on); none while jobq/STOP, no side workers while jobq/GSIDE_STOP.
2. feeding: jobq/backlog_auto.tsv (name <TAB> command [<TAB> timeout_s]; '#' comments) -> jobq/pending/x<seq>_<name>.sh while fewer than
   TARGET jobs are pending (x sorts after the local feeder's 0NNN_ names); each line once (jobq/fed_auto.tsv).
   side: jobq/backlog_auto_side.tsv (name <TAB> gpu_mem_gb <TAB> hours <TAB> command) -> jobq/gside/ one at a time (<= 20 GB, as gside.sh).
   guards: /home >= 30 GB and /var/tmp >= 160 GB free; 3 failed x-jobs within an hour -> jobq/AUTO_FEED_PAUSED (review 11-28: no burnt backlog).
3. Kaggle (/pub only while the PC is silent: tools/casmi_feed.py and pub_12h.sh touch jobq/.local_alive; 90 min without = away), with the token already
   on this machine (~/.kaggle, read by ~/kaggle_venv's CLI; never copied or printed). Times are JST (explicit +09:00), the cap is per UTC day.
   /pub as tools/pub_12h.sh (12-04: twelve 2-hour windows from 09:10 JST; here from 15 min into each window, so the PC, which runs at the
   start and marks itself alive, never races this machine): tools/autosub.py --submit (it counts the slots itself).
   own queue jobq/kaggle_queue.tsv (user/slug <TAB> version <TAB> not_before YYYY-MM-DD (JST) <TAB> message). Review 11-28 (critical): every
   own submission carries the marker "(own <slug> v<version>)" and is proven ONLY by that marker in a fresh, well-formed submissions listing;
   the state (jobq/kaggle_state.tsv) is written PENDING before the submit; while an own submit is unproven nothing else is submitted and it
   is retried only after 30 min, at most 3 times (then FAILED + ALERT); one submit per pass; at most AUTO_OWN_PER_DAY (2) own markers per
   UTC day and never when the day's submissions reach 5 - AUTO_KEEP (1 slot kept for /pub); never without a sane listing.
   every hour: the listing -> oof/auto_submissions.csv; exp/2026-11-28/auto_report.py detached (own lock, timeout) -> oof/auto_report.md.
Each step runs in its own try/except (a broken step alerts and the others go on; the Kaggle steps fail closed).
Logs: logs/autopilot.log (cron), logs/pub_auto.log, logs/AUTO_ALERT (rate-limited). Tests: tests/test_dlbox_autopilot.py"""

import csv, fcntl, hashlib, io, os, re, shutil, subprocess, sys, time
import datetime as dt
from pathlib import Path

R = Path(os.environ.get("CASMI_REPO", Path.home() / "casmi"))
KV = Path(os.environ.get("AUTO_KAGGLE_VENV", Path.home() / "kaggle_venv"))
KAGGLE, KPY = str(KV / "bin/kaggle"), str(KV / "bin/python")
PY = os.environ.get("AUTO_PY", str(Path.home() / "ntl/.venv/bin/python"))
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
JST = dt.timezone(dt.timedelta(hours=9))
NAME = re.compile(r"^[A-Za-z0-9_]{1,60}$")
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}/[a-z0-9][a-z0-9-]{0,99}$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def run(cmd, timeout=60, env=None):
    if isinstance(cmd, list):
        cmd = [
            "timeout",
            "-k",
            "30",
            str(timeout),
        ] + cmd  # review 11-28: children die with the call
    try:
        return subprocess.run(
            cmd,
            shell=isinstance(cmd, str),
            capture_output=True,
            text=True,
            timeout=timeout + 60,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")
    except OSError as e:
        return subprocess.CompletedProcess(cmd, 127, "", str(e))


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def alert(msg, key=None, every=3 * 3600):
    if key:  # review 11-28: rate-limited
        st = R / "logs/alert_state"
        st.mkdir(parents=True, exist_ok=True)
        f = st / re.sub(r"[^\w.-]", "_", key)[:80]
        if f.exists() and 0 <= time.time() - f.stat().st_mtime < every:
            return
        f.write_text(time.strftime("%m-%d %H:%M"))
    with open(R / "logs/AUTO_ALERT", "a") as fh:
        fh.write(f"{time.strftime('%m-%d %H:%M')} autopilot: {msg}\n")
    log("ALERT " + msg)


def free_gb(path):
    return shutil.disk_usage(path).free / 2**30


def now_jst():
    return dt.datetime.now(JST)


def utc_today():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def ensure_workers():
    if os.environ.get("CASMI_IN_CONTAINER"):  # 11-29 H-DLRT: no tmux here
        return
    if (R / "jobq/STOP").exists():
        return
    for kind, script in (("g", "worker.sh"), ("gs", "gside.sh")):
        if kind == "gs" and (R / "jobq/GSIDE_STOP").exists():
            continue
        for G in range(3):
            if run(
                ["tmux", "has-session", "-t", f"casmi_{kind}{G}"]
            ).returncode:
                run(
                    [
                        "tmux",
                        "new-session",
                        "-d",
                        "-s",
                        f"casmi_{kind}{G}",
                        f"bash {R}/tools/{script} dlbox {G}",
                    ]
                )
                log(f"started tmux casmi_{kind}{G}")


def ensure_dlrt():
    """11-29 H-DLRT: the standby container (tools/dlrt_up.sh) is kept running from here, and it watches this autopilot in turn"""
    if os.environ.get("CASMI_IN_CONTAINER"):
        return
    r = run(["bash", str(R / "tools/dlrt_up.sh"), "ensure"], 300)
    if r.stdout.strip():
        log(f"dlrt: {r.stdout.strip()[:200]}")
    if r.returncode:
        alert(
            f"casmi-dlrt cannot start: {(r.stdout + r.stderr).strip()[:160]}",
            key="dlrt",
            every=6 * 3600,
        )


def lines(path):
    p = R / path
    return [
        l.rstrip("\n").split("\t")
        for l in (
            p.read_text(errors="replace").splitlines() if p.exists() else []
        )
        if l.strip() and not l.startswith("#")
    ]


def fed(path):
    p = R / path
    return (
        {l.split("\t")[0] for l in p.read_text(errors="replace").splitlines()}
        if p.exists()
        else set()
    )


def next_seq(path):
    p = R / path
    t = p.read_text().strip() if p.exists() else ""
    n = int(t) + 1 if t.isdigit() else 1
    p.write_text(str(n))
    return n


def put(dirpath, fname, text):
    dirpath.mkdir(parents=True, exist_ok=True)
    tmp = dirpath / f".{fname}.tmp"
    tmp.write_text(text)
    tmp.rename(dirpath / fname)


def paused():
    if (R / "jobq/AUTO_FEED_PAUSED").exists() or (
        R / "jobq/FEED_PAUSED"
    ).exists():
        return True
    now = time.time()
    bad = [
        f
        for f in (R / "jobq/failed").glob("x*.sh")
        if 0 <= now - f.stat().st_mtime < 3600
    ]
    if len(bad) >= 3:
        (R / "jobq/AUTO_FEED_PAUSED").write_text(
            f"{time.strftime('%m-%d %H:%M')} {len(bad)} auto jobs failed within an hour: check logs/jobs and remove this file\n"
        )
        alert(
            f"feeding paused: {len(bad)} auto jobs failed within an hour (jobq/AUTO_FEED_PAUSED)"
        )
        return True
    return False


def feed(target=3):
    if paused():
        return
    pend = R / "jobq/pending"
    n = len(list(pend.glob("*.sh")))
    done = fed("jobq/fed_auto.tsv")
    for row in lines("jobq/backlog_auto.tsv"):
        if n >= target:
            break
        if (
            len(row) < 2
            or not NAME.match(row[0].strip())
            or not row[1].strip()
            or row[0].strip() in done
        ):
            continue
        name = row[0].strip()
        to = (
            row[2].strip() if len(row) > 2 and row[2].strip().isdigit() else ""
        )
        f = f"x{next_seq('jobq/seq_auto'):04d}_{name}.sh"
        put(
            pend,
            f,
            f"#!/bin/bash\n# CASMI auto job {name} (tools/dlbox_autopilot.py {time.strftime('%m-%d %H:%M')}, jobq/backlog_auto.tsv)\n"
            f"# machine: dlbox\n"
            + (f"# timeout: {to}\n" if to else "")
            + f"set -o pipefail\n{row[1]}\n",
        )
        with open(R / "jobq/fed_auto.tsv", "a") as fh:
            fh.write(f"{name}\t{time.strftime('%m-%d %H:%M')}\t{f}\n")
        done.add(name)
        n += 1
        log(f"fed {f}")


def feed_side():
    if paused():
        return
    g = R / "jobq/gside"
    # 11-29 H-DLRT: RankLab's endless jobs always wait; they do not count
    busy = list(g.glob("*.sh"))
    for d in R.glob("jobq/gside_running_dlbox_g*"):
        busy += list(d.glob("*.sh"))
    if [f for f in busy if not f.name.endswith("_ranklab.sh")]:
        return
    done = fed("jobq/fed_auto_side.tsv")
    for row in lines("jobq/backlog_auto_side.tsv"):
        if (
            len(row) < 4
            or not NAME.match(row[0].strip())
            or row[0].strip() in done
        ):
            continue
        name = row[0].strip()
        with open(R / "jobq/fed_auto_side.tsv", "a") as fh:
            if not (
                row[1].isdigit()
                and row[2].isdigit()
                and 1 <= int(row[1]) <= 20
                and 1 <= int(row[2]) <= 12
            ):
                fh.write(
                    f"{name}\t{time.strftime('%m-%d %H:%M')}\tSKIPPED bad mem/hours\n"
                )
                alert(
                    f"side line {name} skipped (mem/hours)", key=f"side_{name}"
                )
                continue
            f = f"{time.strftime('%m%d%H%M')}_{name}.sh"
            put(
                g,
                f,
                f"#!/bin/bash\n# CASMI auto side job {name} (tools/dlbox_autopilot.py)\n# machine: dlbox\n# gpu-mem-gb: {row[1]}\n"
                f"# timeout: {int(row[2]) * 3600}\nset -o pipefail\n{row[3]}\n",
            )
            fh.write(f"{name}\t{time.strftime('%m-%d %H:%M')}\t{f}\n")
            log(f"side fed {f}")
            return


def disk_ok():
    base = Path("/var/tmp/casmi_base")  # in casmi-dlrt only this is the host's
    h, v = free_gb(str(R)), free_gb(str(base if base.exists() else "/var/tmp"))
    if h < 30 or v < 160:
        alert(
            f"disk low (/home {h:.0f} GB, /var/tmp {v:.0f} GB): no feeding",
            key="disk",
        )
        return False
    return True


def local_alive(max_age=5400):
    p = R / "jobq/.local_alive"
    return (
        p.exists() and 0 <= time.time() - p.stat().st_mtime < max_age
    )  # review 11-28: a future mtime is not "alive"


def pub_key(now, late=0):
    """Return the /pub window (12-04: twelve 2-hour windows from 09:10 JST, as tools/pub_12h.sh); None in the first `late` minutes."""
    m = now.hour * 60 + now.minute
    if 540 <= m < 550:
        return None  # 09:00-09:09: the UTC day's slots have just come back
    day, off = (now, m - 550) if m >= 550 else (now - dt.timedelta(days=1), m + 1440 - 550)
    if off % 120 < late:
        return None
    return f"{day.strftime('%Y%m%d')}_w{off // 120:02d}"


def run_pub():
    key = pub_key(now_jst(), late=15)
    if key is None or (R / "logs/pub_runs/STOP").exists():
        return
    d = R / "logs/pub_runs_auto"
    d.mkdir(parents=True, exist_ok=True)
    if (d / key).exists():
        return
    t = d / f"{key}.tries"
    tv = t.read_text().split() if t.exists() else []
    n, last = (
        (int(tv[0]), float(tv[1]))
        if len(tv) == 2 and tv[0].isdigit()
        else (0, 0.0)
    )
    if n and time.time() - last < 1800:
        return  # review 11-28: retries 30 min apart (fail closed)
    if (R / "jobq/AUTO_STOP").exists() or local_alive():
        return
    t.write_text(f"{n + 1} {time.time()}")
    r = run(
        [KPY, str(R / "tools/autosub.py"), "--submit", "--top", "40"],
        timeout=1500,
        env=dict(os.environ, CASMI_KAGGLE=KAGGLE),
    )
    with open(R / "logs/pub_auto.log", "a") as fh:
        fh.write(
            f"######## {time.strftime('%m-%d %H:%M:%S')} /pub ({key}) rc={r.returncode}\n{r.stdout}{r.stderr[-2000:]}\n"
        )
    if r.returncode == 0:
        (d / key).write_text(time.strftime("%m-%d %H:%M:%S"))
    elif n + 1 >= 3:
        (d / key).write_text(f"FAILED x{n + 1}")
        alert(f"/pub failed 3 times in the window {key} (logs/pub_auto.log)", key="pub_failed", every=24 * 3600)


def submissions_csv():
    r = run(
        [
            KAGGLE,
            "competitions",
            "submissions",
            COMP,
            "--csv",
            "--page-size",
            "50",
        ],
        timeout=180,
    )
    if r.returncode:
        return None
    i = r.stdout.find("ref,")
    return r.stdout[i:] if i >= 0 else None


def parse_listing(text):
    """-> the listing's rows (dicts) or None when it is missing or malformed (review 11-28: never count slots from a bad listing)"""
    if not text:
        return None
    try:
        rows = list(csv.DictReader(io.StringIO(text)))
    except csv.Error:
        return None
    if (
        not rows
        and text.startswith("ref,")
        and "date" in text.splitlines()[0]
        and "description" in text.splitlines()[0]
    ):
        return []
    if not rows or "date" not in rows[0] or "description" not in rows[0]:
        return None
    if any(
        not re.match(r"^\d{4}-\d{2}-\d{2}", str(r.get("date") or ""))
        for r in rows
    ):
        return None
    return rows


def state():
    """jobq/kaggle_state.tsv (slug, version, status, unix time, tries; the last line of a key wins)"""
    p = R / "jobq/kaggle_state.tsv"
    out = {}
    for l in p.read_text(errors="replace").splitlines() if p.exists() else []:
        x = l.split("\t")
        if len(x) == 5 and x[4].isdigit():
            try:
                out[(x[0], x[1])] = (x[2], float(x[3]), int(x[4]))
            except ValueError:
                pass
    return out


def set_state(slug, ver, status, tries):
    with open(R / "jobq/kaggle_state.tsv", "a") as fh:
        fh.write(f"{slug}\t{ver}\t{status}\t{time.time()}\t{tries}\n")
        fh.flush()
        os.fsync(fh.fileno())


def submit(cmd):
    r = run(cmd, timeout=600)
    return r.returncode, (r.stdout + r.stderr).strip()


def own_queue(per_day=None, keep=None):
    """review 11-28 (2nd): states PENDING (written before the call), SENT (the CLI said 'Successfully': never resent; ALERT if not listed
    within 3 h), RETRY (refused or unclear: again after 2 h, at most 3 tries, then FAILED), SUBMITTED (the marker is in the listing).
    While any item is PENDING / SENT / RETRY-waiting nothing else is submitted; one submit per pass; runs whether or not the PC is on (the
    queue exists only here, the marker guards against a hand-made duplicate)."""
    per_day = (
        int(os.environ.get("AUTO_OWN_PER_DAY", 2))
        if per_day is None
        else per_day
    )
    keep = int(os.environ.get("AUTO_KEEP", 1)) if keep is None else keep
    q, seen = [], set()
    for row in lines("jobq/kaggle_queue.tsv"):
        row = [x.strip() for x in row]
        if (
            len(row) < 4
            or not SLUG.match(row[0])
            or not row[1].isdigit()
            or not DATE.match(row[2])
        ):
            alert(
                f"bad queue line skipped: {'|'.join(row)[:120]!r}",
                key="badq_"
                + hashlib.md5("|".join(row).encode()).hexdigest()[:10],
                every=86400,
            )
            continue
        k = (row[0], str(int(row[1])))
        if k not in seen:
            seen.add(k)
            q.append((k[0], k[1], row[2], row[3]))
    if not q or (R / "jobq/AUTO_STOP").exists():
        return
    rows = parse_listing(submissions_csv())
    if rows is None:
        alert(
            "own queue: the submissions listing is unreadable or malformed; nothing submitted",
            key="listing",
            every=6 * 3600,
        )
        return
    today, jst = utc_today(), now_jst().strftime("%Y-%m-%d")
    descs = [str(r.get("description") or "") for r in rows]
    used = sum(1 for r in rows if str(r.get("date")).startswith(today))
    mine = sum(
        1
        for r in rows
        if str(r.get("date")).startswith(today)
        and "(own " in str(r.get("description") or "")
    )
    st = state()
    now = time.time()
    for slug, ver, nb, msg in q:  # proofs first
        s, ts, tries = st.get((slug, ver), ("", 0.0, 0))
        if s != "SUBMITTED" and any(
            f"(own {slug} v{ver})" in d for d in descs
        ):
            set_state(slug, ver, "SUBMITTED", tries)
            st[(slug, ver)] = ("SUBMITTED", now, tries)
            log(f"proven by the listing: {slug} v{ver}")
    for (slug, ver), (s, ts, tries) in list(
        st.items()
    ):  # anything in flight blocks the queue (fail closed on clock steps)
        age = now - ts
        if s == "SENT" and age >= 3 * 3600:
            alert(
                f"own submit {slug} v{ver}: the CLI said Successfully but it is not listed after 3 h; not resent",
                key=f"unlisted_{slug}_{ver}",
                every=10**9,
            )
            set_state(slug, ver, "SENT_UNLISTED", tries)
            st[(slug, ver)] = ("SENT_UNLISTED", now, tries)
            continue
        if (s == "SENT" and age < 3 * 3600) or (
            s in ("PENDING", "RETRY") and age < 7200
        ):
            return
    for slug, ver, nb, msg in q:
        s, ts, tries = st.get((slug, ver), ("", 0.0, 0))
        if s in ("SUBMITTED", "SENT", "SENT_UNLISTED", "FAILED") or nb > jst:
            continue
        if tries >= 3:
            set_state(slug, ver, "FAILED", tries)
            alert(f"own submit FAILED after 3 tries: {slug} v{ver}")
            continue
        if (
            used >= 5 - keep
            or mine >= per_day
            or (R / "jobq/AUTO_STOP").exists()
        ):
            return
        mark = f"(own {slug} v{ver})"
        text = (
            re.sub(r"[^\w .,:;+()=/-]", "", msg)
            .replace("(own", "own")[:100]
            .lstrip("-")
        )
        set_state(slug, ver, "PENDING", tries + 1)
        rc, out = submit(
            [
                KAGGLE,
                "competitions",
                "submit",
                COMP,
                "-k",
                slug,
                "-v",
                ver,
                "-f",
                "submission.csv",
                "-m",
                f"{mark} {text}",
            ]
        )
        ok = rc == 0 and "Successfully" in out
        set_state(slug, ver, "SENT" if ok else "RETRY", tries + 1)
        log(
            f"own submit {slug} v{ver} try {tries + 1}: rc={rc} {'SENT' if ok else 'RETRY in 2 h'}: {out[-200:]!r} (proof = the marker in a later listing)"
        )
        if not ok:
            alert(
                f"own submit {slug} v{ver} try {tries + 1} refused or unclear (rc {rc}): {out[-120:]!r}",
                key=f"try_{slug}_{ver}_{tries + 1}",
            )
        return  # one submit per pass


def hourly():
    st = R / "logs/autopilot_hourly"
    if st.exists() and 0 <= time.time() - st.stat().st_mtime < 3600:
        return
    st.write_text(time.strftime("%m-%d %H:%M"))
    text = submissions_csv()
    if parse_listing(text) is not None:
        (R / "oof/auto_submissions.csv").write_text(text)
    rep = R / "exp/2026-11-28/auto_report.py"
    if rep.exists():  # detached, own lock (review 11-28)
        env = dict(os.environ, CASMI_REPO=str(R), PYTHONPATH=str(R / "pylib"))
        subprocess.Popen(
            [
                "flock",
                "-n",
                str(R / "jobq/.report.lock"),
                "timeout",
                "-k",
                "30",
                "1800",
                PY,
                str(rep),
            ],
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=open(R / "logs/auto_report.log", "a"),
            stderr=subprocess.STDOUT,
        )


def main(argv=None):
    if (R / "jobq/AUTO_STOP").exists():
        return 0
    (R / "jobq").mkdir(exist_ok=True)
    lk = open(R / "jobq/.autopilot.lock", "a")
    try:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return 0
        steps = [
            ("workers", ensure_workers),
            ("dlrt", ensure_dlrt),
            (
                "feed",
                lambda: (
                    disk_ok()
                    and (
                        feed(int(os.environ.get("AUTO_TARGET", 3))),
                        feed_side(),
                    )
                ),
            ),
            ("pub", lambda: None if local_alive() else run_pub()),
            ("own_queue", own_queue),
            ("hourly", hourly),
        ]
        for name, f in steps:
            try:
                f()
            except Exception as e:
                alert(
                    f"step {name} failed: {type(e).__name__}: {str(e)[:160]}",
                    key=f"step_{name}",
                    every=3600,
                )
        (R / "logs/autopilot_last").write_text(time.strftime("%m-%d %H:%M:%S"))
        return 0
    finally:
        lk.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
