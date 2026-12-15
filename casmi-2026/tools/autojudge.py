#!/usr/bin/env python3
"""Judge finished GPU runs without a session (11-17, user: 「これからも継続的にGPUに仕事を足すようにしてください。」).
jobq/judge.tsv: tag <TAB> ref <TAB> work (work | work_p10k: the CASMI_WORK of tools/cv2.py eval) <TAB> rule (B | C). Each tag is judged once,
when its predictions (pred_A/B/C.npz) are in /home/yuma/kg/casmi/work/fp/<tag> (the feeder collects DL-BoxII's there):
  1. tools/cv2.py eval TAG (subprocess, CASMI_WORK) -> oof/cv2_<tag>_<set>_S2.parquet (the reference must have its files already);
  2. the paired difference on A u C against ref (cv2.paired, tau 0.005), dB and dC;
  3. adopt = mu > 0 and (rule B: dB >= 0 | rule C: dC >= 0) -- the registered rule of PLAN.md (H-SWEEP, H-FT*);
  4. one line in oof/autojudge.tsv (read by the session and by the daily idea run). Nothing else is changed: adoption into a submission is
     the session's.
At most --max tags a call (eval takes minutes). Called every 2 min by tools/casmi_runtime.sh (flock). Tests: tests/test_autojudge.py."""

import argparse, fcntl, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
K = Path("/home/yuma/kg/casmi")
TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
WORKS = ("work", "work_p10k")
RULES = ("B", "C")
COLS = [
    "when",
    "tag",
    "ref",
    "rule",
    "A",
    "C",
    "B",
    "d",
    "se",
    "mu",
    "dB",
    "dC",
    "adopt",
]


def parse_registry(text):
    out = []
    for l in text.splitlines():
        if not l.strip() or l.lstrip().startswith("#"):
            continue
        p = l.split("\t")
        if (
            len(p) == 4
            and TAG.match(p[0])
            and TAG.match(p[1])
            and p[2] in WORKS
            and p[3] in RULES
        ):
            out.append(tuple(p))
    return out


def decide(mu, dB, dC, rule):
    return bool(mu > 0 and (dB if rule == "B" else dC) >= 0)


def scores(tag, ref, rule, oof="oof", tau=0.005):
    sys.path.insert(0, str(R / "tools"))
    import cv2 as V

    L = lambda t, n: pd.read_parquet(f"{oof}/cv2_{t}_{n}_S2.parquet")
    a = {n: L(tag, n) for n in "ABC"}
    b = {n: L(ref, n) for n in "ABC"}
    ac = pd.concat([a["A"], a["C"]]).set_index("mol").rr_narrow
    rc = pd.concat([b["A"], b["C"]]).set_index("mol").rr_narrow
    p = V.paired(ac, rc, tau)
    dB = a["B"].rr_narrow.mean() - b["B"].rr_narrow.mean()
    dC = a["C"].rr_narrow.mean() - b["C"].rr_narrow.mean()
    return dict(
        tag=tag,
        ref=ref,
        rule=rule,
        A=a["A"].rr_narrow.mean(),
        C=a["C"].rr_narrow.mean(),
        B=a["B"].rr_narrow.mean(),
        d=p["d"],
        se=p["se"],
        mu=p["mu"],
        dB=dB,
        dC=dC,
        adopt=decide(p["mu"], dB, dC, rule),
    )


def ready(tag, root=K):
    d = root / "work/fp" / tag
    return (
        d.is_dir()
        and not d.is_symlink()
        and all((d / f"pred_{n}.npz").is_file() for n in "ABC")
    )


def place(tag, work, root=K):
    """the eval of a work_p10k tag reads <root>/work_p10k/fp/<tag>: regular files copied from work/fp (no links followed)"""
    if work == "work":
        return
    s = root / "work/fp" / tag
    d = root / work / "fp" / tag
    d.mkdir(parents=True, exist_ok=True)
    for f in s.iterdir():
        if f.is_file() and not f.is_symlink() and not (d / f.name).exists():
            shutil.copyfile(f, d / f.name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=2)
    a = ap.parse_args(argv)
    os.chdir(R)
    lock = open("/tmp/casmi_autojudge.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0
    reg = parse_registry(
        (R / "jobq/judge.tsv").read_text()
        if (R / "jobq/judge.tsv").exists()
        else ""
    )
    out = R / "oof/autojudge.tsv"
    done = (
        set(pd.read_csv(out, sep="\t", dtype=str, keep_default_na=False).tag)
        if out.exists()
        else set()
    )
    # 11-17 (review): a tag whose eval failed is recorded and not retried on every pass (remove its line to retry)
    fl = R / "oof/autojudge_failed.tsv"
    done |= (
        {
            l.split("\t")[1]
            for l in fl.read_text().splitlines()
            if l.count("\t") >= 1
        }
        if fl.exists()
        else set()
    )
    fail = lambda tag, why: fl.open("a").write(
        f"{time.strftime('%m-%d %H:%M')}\t{tag}\t{why[:200]!r}\n"
    )
    n = 0
    for tag, ref, work, rule in reg:
        if n >= a.max or tag in done or not ready(tag):
            continue
        n += 1
        # 11-18: tools/fprank.py scores its own predictions at the end of training with the right DB (its CASMI_WORK, e.g. the 10,226-bit
        # work_p10k) into oof/cv2_<tag>_<set>_S2.parquet; an eval here with another work directory fails (a bit-width mismatch). Use those.
        if not all(
            (R / f"oof/cv2_{tag}_{s}_S2.parquet").is_file() for s in "ABC"
        ):
            place(tag, work)
            env = dict(os.environ, CASMI_WORK=str(K / work))
            try:
                r = subprocess.run(
                    [sys.executable, "tools/cv2.py", "eval", tag],
                    capture_output=True,
                    text=True,
                    timeout=3600,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                fail(tag, "eval timeout")
                continue
            if r.returncode:
                print(
                    f"{time.strftime('%m-%d %H:%M')} eval failed {tag}: {r.stderr[-300:]}",
                    flush=True,
                )
                fail(tag, r.stderr[-200:])
                continue
        try:
            s = scores(tag, ref, rule)
        except (FileNotFoundError, KeyError, ValueError) as e:
            print(f"{time.strftime('%m-%d %H:%M')} {tag}: {e}", flush=True)
            fail(tag, str(e))
            continue
        s["when"] = time.strftime("%m-%d %H:%M")
        new = not out.exists()
        with open(out, "a") as fh:
            if new:
                fh.write("\t".join(COLS) + "\n")
            fh.write(
                "\t".join(
                    f"{s[c]:.4f}" if isinstance(s[c], float) else str(s[c])
                    for c in COLS
                )
                + "\n"
            )
        print(
            f"{s['when']} judged {tag} vs {ref}: A {s['A']:.4f} mu {s['mu']:+.4f} d{rule} {s['d' + rule]:+.4f} adopt {s['adopt']}",
            flush=True,
        )
    # 12-03: judged H-AI runs leave DL-BoxII's /home (the trip's stall)
    try:
        import prune_dlbox_fp

        prune_dlbox_fp.main()
    except Exception as e:  # noqa: BLE001
        print(f"{time.strftime('%m-%d %H:%M')} prune: {e!r}"[:300], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
