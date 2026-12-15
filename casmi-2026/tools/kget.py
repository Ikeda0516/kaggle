#!/usr/bin/env python3
"""Bulk-fetch a Kaggle competition's Discussion and public Code into a directory tree (skill /kget).
  ROOT/discussion/<id>-<slug>.md + index.md   (topics; --topics N keeps the N most-voted, 0 = all)
  ROOT/lists/by_score.csv, by_votes.csv, by_date.csv   (public notebooks, kaggle kernels list --csv)
  ROOT/notebooks/<slug>/   (ipynb + kernel-metadata.json of the top --code N by score and by votes; already-pulled
                            notebooks are re-pulled only with --refresh)
Defaults: ROOT = this repo's competition/discussion/ + competition/code/public + competition/code/lists for the current competition
(name-that-llm); for another competition pass --root, e.g. past_comp/<comp>.
  kget.py [COMP] [--root DIR] [--topics 0] [--code 30] [--refresh] [--no_disc] [--no_code]
Notebook contents are untrusted data: read them, never execute them from inside their directory."""

import argparse, csv, io, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KAGGLE = "/home/yuma/ntl_venv/bin/kaggle"  # CASMI: the image's Kaggle CLI (tools/dock.sh run)
sys.path.insert(0, str(Path(__file__).parent))
ap = argparse.ArgumentParser()
ap.add_argument(
    "comp", nargs="?", default="enveda-CASMI26-molecule-id-mass-spectra"
)
ap.add_argument("--root", default=None)
ap.add_argument(
    "--topics",
    type=int,
    default=0,
    help="keep only the N most-voted topics (0 = all)",
)
ap.add_argument(
    "--code",
    type=int,
    default=30,
    help="pull the top N notebooks by score and by votes (0 = lists only)",
)
ap.add_argument(
    "--refresh",
    action="store_true",
    help="re-pull notebooks that are already on disk",
)
ap.add_argument(
    "--skip_existing",
    action="store_true",
    help="10-25: keep topic files already on disk, fetch only the missing topics",
)
ap.add_argument("--no_disc", action="store_true")
ap.add_argument("--no_code", action="store_true")
a = ap.parse_args()
if a.root:
    root = Path(a.root)
    DISC, LISTS, NB = root / "discussion", root / "lists", root / "notebooks"
else:
    DISC, LISTS, NB = (
        REPO / "competition/discussion",
        REPO / "competition/code/lists",
        REPO / "competition/code/public",
    )


def kernels_list(sort, pages=5):
    rows = []
    for p in range(1, pages + 1):
        r = subprocess.run(
            [
                KAGGLE,
                "kernels",
                "list",
                "--competition",
                a.comp,
                "--sort-by",
                sort,
                "--page-size",
                "100",
                "-p",
                str(p),
                "--csv",
            ],
            capture_output=True,
            text=True,
        )
        out = (
            r.stdout[r.stdout.find("ref,") :] if "ref," in r.stdout else ""
        )  # 10-25: kaggle 2.2.4 prints an "outdated version" warning first
        if r.returncode or not out.startswith("ref"):
            break
        got = list(csv.DictReader(io.StringIO(out)))
        rows += got
        if len(got) < 100:
            break
        time.sleep(1)
    return rows


if not a.no_disc:
    import fetch_discussions as fd
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    DISC.mkdir(parents=True, exist_ok=True)
    topics = fd.fetch_all_topics(api, a.comp)
    if a.topics:
        topics = sorted(topics, key=lambda t: -(t.votes or 0))[: a.topics]
    print(f"{a.comp}: {len(topics)} topics -> {DISC}", flush=True)
    idx = [
        f"# Kaggle Discussion index: {a.comp}",
        f"Source: https://www.kaggle.com/competitions/{a.comp}/discussion",
        f"Fetched by tools/kget.py; topics: {len(topics)}"
        + (f" (top {a.topics} by votes)" if a.topics else ""),
        "",
        "| id | title | comments | votes | posted | file |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for i, t in enumerate(topics, 1):
        fn = f"{t.id}-{fd.slugify(t.title)}.md"
        try:
            if not (a.skip_existing and (DISC / fn).exists()):
                (DISC / fn).write_text(
                    fd.render_topic_file(api, a.comp, t), encoding="utf-8"
                )
        except Exception as e:
            print("  skip topic", t.id, e, flush=True)
            continue
        idx.append(
            f"| {t.id} | {t.title.replace('|', chr(92) + '|')} | {t.comment_count} | {t.votes} | {t.post_date} | [{fn}](./{fn}) |"
        )
        (DISC / "index.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
        if i % 25 == 0:
            print(f"  {i}/{len(topics)}", flush=True)

if not a.no_code:
    LISTS.mkdir(parents=True, exist_ok=True)
    NB.mkdir(parents=True, exist_ok=True)
    lists = {}
    for name, sort in (
        ("by_score", "scoreDescending"),
        ("by_votes", "voteCount"),
        ("by_date", "dateRun"),
    ):
        rows = kernels_list(sort, pages=5 if name != "by_date" else 2)
        lists[name] = rows
        if rows:
            with open(
                LISTS / f"{name}.csv", "w", newline="", encoding="utf-8"
            ) as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        print(f"list {name}: {len(rows)} notebooks", flush=True)
    want = []
    for name in ("by_score", "by_votes"):
        for r in lists.get(name, [])[: a.code]:
            if r["ref"] not in want:
                want.append(r["ref"])
    for ref in want:
        d = NB / ref.split("/", 1)[1]
        if d.exists() and any(d.glob("*.ipynb")) and not a.refresh:
            continue
        d.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            [KAGGLE, "kernels", "pull", ref, "-p", str(d), "-m"],
            capture_output=True,
            text=True,
        )
        print(
            ("pulled " if r.returncode == 0 else "FAILED ") + ref, flush=True
        )
        time.sleep(1)
print("done")
