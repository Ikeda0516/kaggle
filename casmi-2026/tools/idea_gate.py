#!/usr/bin/env python3
"""The gate between the unattended idea run and the GPU queue (11-17, user: 「codeやdiscussionを分析したり過去の類似コンペの内容を有効
活用したり、外部のサイトでまだ実験に用いていないモデルを試したり、あらゆるサイトの口コミから有益な情報をえるなどして、常にGPUが空かない
ようにしてください。」).

The idea run (tools/casmi_ideas.sh -> keyless container) reads web pages and Kaggle posts, so everything it writes is untrusted data. Its
proposals file exp/ideas/<date>.tsv is read here (no links, size cap) and every row must be one of a few FIXED templates:
  id <TAB> tool <TAB> preset <TAB> overrides <TAB> ref <TAB> rule <TAB> hypothesis
  tool fprank, presets fr10k_wide_nobce (work_p10k) | fs10ks_wide_nobce (work_sim10k_strict, DL-BoxII);  tool fpft, preset ft_nobce (fold k).
  overrides: key=value pairs from a whitelist, each a number in a range (no other characters reach a command line).
  ref: a model with v2 scores (oof/cv2_<ref>_A_S2.parquet); rule B | C (tools/autojudge.py).
The command, the job name (ai<MMDD>_<n>_<fr|fs|ft>) and the machine come from this file only. The hypothesis is cleaned text kept for the
record (PLAN.md, quoted as the run's words). At most --max rows a day. Ideas that need new code stay in the run's report for the session.
Output: lines appended to jobq/ideas.tsv (fed after the backlog, before the sweep), jobq/judge.tsv, a registration block in PLAN.md (names
and numbers only, before any result), logs/ideas/gate_<date>.log (with the run's hypothesis text). 11-17 review: fixed ref/rule per preset,
a size cap and a 9 h timeout per job, the daily cap counted over the day's runs.
usage: idea_gate.py exp/ideas/<date>.tsv --date MMDD [--dry]        Tests: tests/test_idea_gate.py."""

import argparse, math, os, re, stat, sys, time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
W = "$HOME/kg/casmi"
PRESETS = {
    # 11-17 (review): the reference and the rule are fixed per preset (a run must not pick a weak baseline to make "adopt" easy)
    "fr10k_wide_nobce": dict(
        tool="fprank",
        work="work_p10k",
        machine="any",
        short="fr",
        ref="fr10k_wide_nobce_e8",
        rule="B",
        base=dict(d=512, layers=6, heads=8, epochs=8, k=31, w_bce=0),
    ),
    "fs10ks_wide_nobce": dict(
        tool="fprank",
        work="work_sim10k_strict",
        machine="dlbox",
        short="fs",
        ref="fs10k_wide_nobce_strict_e8",
        rule="B",
        base=dict(d=512, layers=6, heads=8, epochs=8, k=31, w_bce=0),
    ),
    "ft_nobce": dict(
        tool="fpft",
        machine="dlbox",
        short="ft",
        ref="ft_nobce_e1",
        rule="C",
        base=dict(fold=0, epochs=1, w_bce=0),
    ),
}
# key -> (type, low, high); ints are whole numbers, floats finite
KEYS = {
    "fprank": dict(
        d=(int, 64, 768),
        layers=(int, 1, 8),
        heads=(int, 1, 16),
        epochs=(int, 1, 12),
        bs=(int, 32, 1024),
        lr=(float, 1e-6, 1e-3),
        k=(int, 3, 255),
        w_bce=(float, 0.0, 2.0),
        tims_w=(int, 1, 10),
        merge_p=(float, 0.0, 0.8),
        seed=(int, 0, 99),
    ),
    "fpft": dict(
        fold=(int, 0, 4),
        epochs=(float, 0.05, 2.0),
        bs=(int, 16, 1024),
        lr=(float, 1e-7, 5e-4),
        k=(int, 3, 255),
        w_bce=(float, 0.0, 2.0),
        tims_w=(int, 1, 10),
        seed=(int, 0, 99),
    ),
}
COST_MAX = (
    512 * 512 * 8 * 12
)  # 11-17 (review): d^2 * layers * epochs of a fprank job, about twice the preset (one GPU for at most ~8 h)
TIMEOUT = "timeout 32400"  # 9 h, so a job cannot hold a GPU for the worker's 12 h limit
NUM = re.compile(r"^[0-9]+(\.[0-9]+)?([eE]-?[0-9]+)?$")
TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
KEY = re.compile(r"^[a-z_]{1,12}$")
CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏‪-‮⁦-⁩]")


def read_untrusted(p, limit=200_000):
    """the file's text, or None: a regular file opened without following a link, at most `limit` bytes"""
    try:
        fd = os.open(
            str(p), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        )  # 11-17 (review): a FIFO must not block
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            return None
        return os.read(fd, limit + 1).decode("utf-8", "replace")
    finally:
        os.close(fd)


def clean(text, n=300):
    return re.sub(r"\s+", " ", CTRL.sub(" ", text)).strip()[:n]


def fmt(v):
    return str(v) if isinstance(v, int) else f"{v:g}"


def parse_overrides(s, tool):
    out = {}
    for tok in s.split():
        if tok.count("=") != 1:
            raise ValueError(f"not key=value: {tok[:40]!r}")
        k, v = tok.split("=")
        if not KEY.match(k) or k not in KEYS[tool]:
            raise ValueError(f"key not allowed: {k[:20]!r}")
        if k in out:
            raise ValueError(f"duplicate key {k}")
        if not NUM.match(v):
            raise ValueError(f"not a number: {v[:20]!r}")
        typ, lo, hi = KEYS[tool][k]
        x = float(v)
        if not math.isfinite(x) or not (lo <= x <= hi):
            raise ValueError(f"{k}={v} outside [{lo}, {hi}]")
        if typ is int:
            if x != int(x):
                raise ValueError(f"{k} must be whole")
            x = int(x)
        out[k] = x
    return out


def command(name, preset, ov):
    P = PRESETS[preset]
    a = dict(P["base"])
    a.update(ov)
    if P["tool"] == "fprank":
        if a["d"] % a["heads"]:
            raise ValueError("d must be divisible by heads")
        if a["d"] ** 2 * a["layers"] * a["epochs"] > COST_MAX:
            raise ValueError("too large: d^2 * layers * epochs over the cap")
        w = f"{W}/{P['work']}"
        order = [
            "d",
            "layers",
            "heads",
            "epochs",
            "k",
            "w_bce",
            "bs",
            "lr",
            "tims_w",
            "merge_p",
            "seed",
        ]
        args = " ".join(f"--{k} {fmt(a[k])}" for k in order if k in a)
        fast = (
            "" if a.get("merge_p", 0) > 0 else " --fast"
        )  # tools/fprank.py does not combine the two
        return (
            f"CASMI_WORK={w} {TIMEOUT} $PY tools/fprank.py train --tag {name} {args}{fast} && cp -r {w}/fp/{name} {W}/work/fp/",
            "work",
        )
    order = ["epochs", "w_bce", "bs", "lr", "k", "tims_w", "seed"]
    args = " ".join(f"--{k} {fmt(a[k])}" for k in order if k in a)
    if a["epochs"] * (2 if a.get("bs", 256) < 128 else 1) > 2:
        raise ValueError("too long for one job")
    # tools/fpft_run.sh itself exports the predictions to work_p10k/fp/<tag> and work/fp/<tag> (a cp -r would nest <tag>/<tag>)
    return (
        f"{TIMEOUT} bash tools/fpft_run.sh {name} --ckpt /kaggle/input/foldsafe/fpnet_fold{a['fold']}.pt {args} --fast",
        "work_p10k",
    )


def signature(cmd):
    """the training configuration of a command line without its name, the timeout, the copy and --fast (11-17: a proposal identical to a
    queued or already-run configuration is rejected)"""
    c = re.sub(r"\s*&&\s*cp -r .*$", "", cmd)
    c = re.sub(r"--tag \S+|timeout \d+|--fast|tools/fpft_run\.sh \S+", " ", c)
    toks = c.split()
    out = {}
    i = 0
    while i < len(toks):
        t = toks[i]
        if (
            t.startswith("--")
            and i + 1 < len(toks)
            and not toks[i + 1].startswith("--")
        ):
            v = toks[i + 1]
            try:
                v = f"{float(v):g}"
            except ValueError:
                pass
            out[t] = v
            i += 2
        else:
            out[t] = ""
            i += 1
    return tuple(sorted(out.items()))


def gate(text, date, refs, taken=(), max_rows=6, seen=()):
    """-> (accepted dicts, rejected (line, reason)); refs = tags that have v2 scores; taken = names already used"""
    acc, rej = [], []
    used = set(taken)
    n = 0
    seen_sigs = set(seen)
    lines = [l for l in text.splitlines() if l.strip()]
    if lines and lines[0].lower().startswith("id\t"):
        lines = lines[1:]
    for l in lines:
        if l.lstrip().startswith("#"):
            continue
        p = l.split("\t")
        try:
            if len(p) != 7:
                raise ValueError(f"{len(p)} columns, 7 expected")
            _, tool, preset, ov, _ref, _rule, hyp = (
                p  # ref / rule columns are ignored (fixed per preset)
            )
            if preset not in PRESETS or PRESETS[preset]["tool"] != tool:
                raise ValueError(
                    f"tool/preset not allowed: {tool[:20]!r}/{preset[:30]!r}"
                )
            ref, rule = PRESETS[preset]["ref"], PRESETS[preset]["rule"]
            if ref not in refs:
                raise ValueError(
                    f"the preset's reference {ref} has no v2 scores yet"
                )
            o = parse_overrides(ov, tool)
            if len(acc) >= max_rows:
                raise ValueError(f"over the daily limit of {max_rows}")
            while True:
                n += 1
                name = f"ai{date}_{n}_{PRESETS[preset]['short']}"
                if name not in used:
                    break
            cmd, jw = command(name, preset, o)
            sig = signature(cmd)
            if sig in seen_sigs:
                raise ValueError(
                    "the same configuration is already queued or was run"
                )
            used.add(name)
            seen_sigs.add(sig)
            acc.append(
                dict(
                    name=name,
                    machine=PRESETS[preset]["machine"],
                    cmd=cmd,
                    judge=f"{name}\t{ref}\t{jw}\t{rule}",
                    preset=preset,
                    overrides=" ".join(f"{k}={fmt(v)}" for k, v in o.items()),
                    ref=ref,
                    rule=rule,
                    hypothesis=clean(hyp),
                )
            )
        except ValueError as e:
            rej.append((clean(l, 160), str(e)))
    return acc, rej


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("--date", required=True)
    ap.add_argument("--max", type=int, default=6)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"\d{4}", a.date):
        print("bad --date")
        return 2
    os.chdir(R)
    (R / "logs/ideas").mkdir(parents=True, exist_ok=True)
    text = read_untrusted(a.tsv)
    if text is None:
        print(f"no readable proposals file: {a.tsv}")
        return 1
    oof = R / "oof"
    refs = {
        t
        for t in {x["ref"] for x in PRESETS.values()}
        if all((oof / f"cv2_{t}_{n}_S2.parquet").is_file() for n in "ABC")
    }
    rd = lambda f: (R / f).read_text() if (R / f).exists() else ""
    names = lambda t: {
        l.split("\t")[0]
        for l in t.splitlines()
        if l.strip() and not l.startswith("#")
    }
    taken = (
        names(rd("jobq/backlog.tsv"))
        | names(rd("jobq/sweep.tsv"))
        | names(rd("jobq/ideas.tsv"))
        | names(rd("jobq/fed.tsv"))
        | names(rd("jobq/judge.tsv"))
    )
    today = len(
        [
            n
            for n in names(rd("jobq/ideas.tsv"))
            if n.startswith(f"ai{a.date}_")
        ]
    )  # 11-17 (review): the cap is per day
    cmds = lambda t: [
        l.split("\t")[2]
        for l in t.splitlines()
        if l.count("\t") == 2 and not l.startswith("#")
    ]
    seen = {
        signature(c)
        for c in cmds(rd("jobq/backlog.tsv"))
        + cmds(rd("jobq/sweep.tsv"))
        + cmds(rd("jobq/ideas.tsv"))
    }
    acc, rej = gate(text, a.date, refs, taken, max(0, a.max - today), seen)
    now = time.strftime("%m-%d %H:%M")
    log = (
        [
            f"{now} {a.tsv}: accepted {len(acc)}, rejected {len(rej)} (already today {today})"
        ]
        + [f"  reject: {r} | {l}" for l, r in rej]
        + [
            f"  accept: {x['name']} {x['machine']} | {x['cmd']} | hypothesis (the run's words): {x['hypothesis']}"
            for x in acc
        ]
    )
    print("\n".join(log))
    with open(R / f"logs/ideas/gate_{a.date}.log", "a") as f:
        f.write("\n".join(log) + "\n")
    if a.dry or not acc:
        return 0
    # 11-17 (review): the ideas have their own file, fed after the backlog and before the sweep (tools/casmi_feed.py), so a run cannot
    # push the session's lines back; each job has a 9 h timeout
    with open(R / "jobq/ideas.tsv", "a") as f:
        f.write(
            f"# {now} ideas {a.date} (tools/idea_gate.py from {a.tsv}; PLAN.md 'H-AI{a.date}')\n"
            + "".join(
                f"{x['name']}\t{x['machine']}\t{x['cmd']}\n" for x in acc
            )
        )
    j = R / "jobq/judge.tsv"
    pre = "" if not j.exists() or j.read_text().endswith("\n") else "\n"
    with open(j, "a") as f:
        f.write(pre + "".join(x["judge"] + "\n" for x in acc))
    # 11-17 (review): the run's hypothesis text is NOT copied into PLAN.md (a later session reads PLAN.md); it is in the gate log only
    blk = [
        f"\n## 登録 H-AI{a.date}（{now}、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.py → oof/autojudge.tsv）",
        f"- 中身は決まった型（tools/idea_gate.py の PRESETS）と数の変更だけ。無人の実行が書いた仮説の文は logs/ideas/gate_{a.date}.log にある（データとして読む）。",
    ]
    blk += [
        f"- {x['name']}: {x['preset']} {x['overrides'] or '(変更なし)'}、相手 {x['ref']}、規則 {x['rule']}"
        for x in acc
    ]
    with open(R / "PLAN.md", "a") as f:
        f.write("\n".join(blk) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
