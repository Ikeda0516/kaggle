#!/usr/bin/env python3
"""10-25 (/prompt, PLAN.md 21:3x): after tools/kget.py has filled past_comp/<comp>/discussion/ (all topics) and notebooks/, build the rest of the
unified layout of one past competition, without copying any text twice:
  solutions/index.md   the solution write-ups (topics whose title gives a place / rank or says "solution"), by rank, each linking to its full
                       text in ../discussion/ and to the code it links (repos/, notebooks/)
  repos/<owner>__<repo>/   GitHub repositories linked from those write-ups: shallow clone (--depth 1) with only files <= 5 MB checked out
                       (the larger ones are listed in .skipped_large_files.txt); one clone per repository even when several write-ups link it
  repos/index.md       repository -> the write-ups that link it
  notebooks/<slug>/    Kaggle notebooks linked from the write-ups, pulled unless kget.py already pulled that slug
  README.md            what is here: fetch date, commands, counts (no summary of the contents)
Downloaded repositories and notebooks are untrusted data: never run them.
  kget_solutions.py past_comp/<comp> [--no_clone] [--related "text"]"""

import shutil, argparse, datetime, json, os, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KAGGLE = "/home/yuma/ntl_venv/bin/kaggle"  # CASMI: the image's Kaggle CLI (tools/dock.sh run), as in tools/kget.py
ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--no_clone", action="store_true")
ap.add_argument(
    "--related",
    default="",
    help="a line for README.md about related competitions in past_comp",
)
a = ap.parse_args()
R = Path(a.root)
comp = R.name
DISC, NB, SOL, REP = (
    R / "discussion",
    R / "notebooks",
    R / "solutions",
    R / "repos",
)
ORD = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}
PLACE = re.compile(
    r"(?<![\d.])(\d{1,4})\s*(?:st|nd|rd|th)\b|\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b\s+place"
    r"|\b(?:top|rank)[\s-]*(\d{1,4})\b|#\s*(\d{1,4})\b",
    re.I,
)
IS_SOL = re.compile(
    r"\bsolution|\bplace\b|\b\d{1,4}\s*(?:st|nd|rd|th)\b|\bgold\b|write-?up|approach",
    re.I,
)
NOT_SOL = re.compile(r"\b(?:question|help|error|bug|how to|issue)\b", re.I)
GH = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
KN = re.compile(
    r"https?://www\.kaggle\.com/(?:code|kernels|kernel)/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)"
)


def title_of(p):  # tools/fetch_discussions.py writes "# [<id>] <title>"
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# "):
            return re.sub(r"^\[\d+\]\s*", "", line[2:].strip())
    return p.stem


def body_of(
    p,
):  # the topic's own post: the first "- [<message id>]" block under "## Messages" (the comments follow as further blocks)
    t = p.read_text(encoding="utf-8", errors="replace")
    i = t.find("## Messages")
    t = t[i:] if i >= 0 else t
    blocks = re.split(r"\n- \[\d+\]", t)
    return blocks[1] if len(blocks) > 1 else t


topics = (
    sorted(p for p in DISC.glob("*.md") if p.name != "index.md")
    if DISC.exists()
    else []
)
sols = []
for p in topics:
    ti = title_of(p)
    if not IS_SOL.search(ti) or NOT_SOL.search(ti):
        continue
    m = PLACE.search(ti)
    rank = None
    if m:
        g = [x for x in m.groups() if x]
        rank = ORD.get(g[0].lower()) if g[0].isalpha() else int(g[0])
    if rank is None and not re.search(
        r"solution|write-?up|approach", ti, re.I
    ):
        continue
    body = body_of(p)
    gh = []
    kn = []
    for o, r in GH.findall(body):
        r = re.sub(r"(\.git|[.,;:)\]]+)$", "", r)
        if r and (o.lower(), r.lower()) not in [
            (x.lower(), y.lower()) for x, y in gh
        ]:
            gh.append((o, r))
    for u, s in KN.findall(body):
        if (u, s) not in kn:
            kn.append((u, s))
    sols.append(
        {
            "rank": rank,
            "title": ti,
            "file": p.name,
            "id": p.name.split("-", 1)[0],
            "github": gh,
            "kaggle": kn,
        }
    )
sols.sort(key=lambda s: (s["rank"] is None, s["rank"] or 0, s["id"]))

REP.mkdir(parents=True, exist_ok=True)
SOL.mkdir(parents=True, exist_ok=True)
NB.mkdir(parents=True, exist_ok=True)
repo_users = {}
for s in sols:
    for o, r in s["github"]:
        repo_users.setdefault(
            f"{o}__{r}".lower(),
            {
                "url": f"https://github.com/{o}/{r}",
                "dir": f"{o}__{r}",
                "by": [],
            },
        )["by"].append(s)
env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
for key, info in repo_users.items():
    d = REP / info["dir"]
    if a.no_clone or (d / ".git").exists():
        info["state"] = "on disk" if (d / ".git").exists() else "not cloned"
        continue
    try:
        r = subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:limit=5m",
                "--no-checkout",
                "-q",
                info["url"],
                str(d),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired:  # 10-26: one slow repository stopped the whole index (bengaliai-speech, pii)
        shutil.rmtree(d, ignore_errors=True)
        info["state"] = "clone failed: timeout (600 s)"
        print(info["url"], info["state"], flush=True)
        continue
    if r.returncode:
        info["state"] = (
            "clone failed: "
            + (r.stderr.strip().splitlines() or [""])[-1][:120]
        )
        print(info["url"], info["state"], flush=True)
        continue
    ls = subprocess.run(
        ["git", "-C", str(d), "ls-tree", "-r", "-l", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    small, big = [], []
    for line in ls:
        meta, path = line.split("\t", 1)
        size = meta.split()[3]
        (small if size != "-" and int(size) <= 5_000_000 else big).append(path)
    for i in range(0, len(small), 200):
        subprocess.run(
            ["git", "-C", str(d), "checkout", "HEAD", "--"]
            + small[i : i + 200],
            env=env,
            capture_output=True,
            text=True,
        )
    if big:
        (d / ".skipped_large_files.txt").write_text(
            "\n".join(big) + "\n", encoding="utf-8"
        )
    info["state"] = f"{len(small)} files" + (
        f", {len(big)} larger than 5 MB not checked out" if big else ""
    )
    print(info["url"], info["state"], flush=True)
have = {p.name for p in NB.iterdir() if p.is_dir()}
for s in sols:
    for u, sl in s["kaggle"]:
        if sl in have:
            continue
        d = NB / sl
        d.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            [KAGGLE, "kernels", "pull", f"{u}/{sl}", "-p", str(d), "-m"],
            capture_output=True,
            text=True,
        )
        print(
            ("pulled " if r.returncode == 0 else "FAILED ") + f"{u}/{sl}",
            flush=True,
        )
        have.add(sl)

esc = lambda t: t.replace("|", "\\|")
L = [
    f"# Solution write-ups: {comp}",
    f"Topics of ../discussion/ whose title gives a place or says solution ({len(sols)}), by rank. The full text is only in ../discussion/.",
    "",
    "| rank | title | topic | GitHub | Kaggle notebooks |",
    "| --- | --- | --- | --- | --- |",
]
for s in sols:
    g = (
        ", ".join(f"[{o}/{r}](../repos/{o}__{r}/)" for o, r in s["github"])
        or "-"
    )
    k = (
        ", ".join(f"[{sl}](../notebooks/{sl}/)" for _, sl in s["kaggle"])
        or "-"
    )
    L.append(
        f"| {s['rank'] if s['rank'] is not None else '-'} | {esc(s['title'])} | [{s['id']}](../discussion/{s['file']}) | {g} | {k} |"
    )
(SOL / "index.md").write_text("\n".join(L) + "\n", encoding="utf-8")
L = [
    f"# Repositories linked from the solution write-ups: {comp}",
    "Shallow clones (files <= 5 MB). Untrusted code: read only, never run.",
    "",
    "| repository | state | linked from (rank: topic) |",
    "| --- | --- | --- |",
]
for info in repo_users.values():
    L.append(
        f"| [{info['url'][19:]}]({info['url']}) | {info.get('state', '')} | "
        + ", ".join(
            f"{s['rank'] if s['rank'] is not None else '-'}: {s['id']}"
            for s in info["by"]
        )
        + " |"
    )
(REP / "index.md").write_text("\n".join(L) + "\n", encoding="utf-8")
nnb = sum(
    1
    for p in NB.iterdir()
    if p.is_dir() and (any(p.glob("*.ipynb")) or any(p.glob("*.py")))
)
lists = (
    sorted(x.name for x in (R / "lists").glob("*.csv"))
    if (R / "lists").exists()
    else []
)
readme = [
    f"# {comp}",
    f"https://www.kaggle.com/competitions/{comp}",
    "",
    f"Fetched {datetime.date.today()} by `tools/kget.py {comp} --root past_comp/{comp} --topics 0 --code 30 --skip_existing` and "
    f"`tools/kget_solutions.py past_comp/{comp}`. Contents are the raw pages (not summarised); downloaded code is untrusted, never run.",
    "",
    "| path | what | count |",
    "| --- | --- | --- |",
    f"| discussion/ | every discussion topic with its comments (index.md) | {len(topics)} |",
    f"| solutions/index.md | the solution write-ups by rank, linking to discussion/ and to their code | {len(sols)} |",
    f"| repos/ | GitHub repositories linked from the write-ups (index.md) | {len(repo_users)} |",
    f"| notebooks/ | public notebooks (top 30 by score and by votes) and the Kaggle notebooks the write-ups link | {nnb} |",
    f"| lists/ | public notebook lists ({', '.join(lists)}) | {len(lists)} |",
]
if (R / "SUMMARY.md").exists():
    readme.append("| SUMMARY.md | our own notes on this competition | 1 |")
if a.related:
    readme += ["", a.related]
(R / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
print(
    json.dumps(
        {
            "comp": comp,
            "topics": len(topics),
            "solutions": len(sols),
            "repos": len(repo_users),
            "notebooks": nnb,
        }
    ),
    flush=True,
)
