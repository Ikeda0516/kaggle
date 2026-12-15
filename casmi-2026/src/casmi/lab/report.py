"""The lab's report: oof/ranklab_report.md and oof/ranklab_runs.csv.

Rows are ordered by the tune half (stackings: out of fold inside it).
The hold half and the later sets are printed only for the best rows,
and everything here is search material: the final choice follows
PLAN.md (H-RANKLAB), not this table.
"""

import csv
import os
import time
from pathlib import Path

TOP = 10
REFS = ("p5", "base", "kmax1", "k1p5")


def _f(x):
    return "" if x is None else f"{x:+.4f}"


def _groups(r):
    g = r["base"]["hold_groups"]
    return " ".join(
        f"{k}{g[k][1]:+.3f}±{g[k][2]:.3f}"
        for k in ("A1", "A2", "B1", "N2", "K2")
        if k in g
    )


def _rows(stream, kind):
    out = [r for r in stream.cache.values() if r.get("kind") == kind]
    return sorted(out, key=lambda r: (-r.get("tune", 0), r.get("id", "")))


def _put(path, text):
    part = Path(f"{path}.{os.getpid()}.part")
    part.write_text(text)
    part.replace(path)


def _models(rows):
    out = [
        "## Models (best by tune)",
        "",
        "| run | rung | tune | p5 hold | SE | base hold | SE | lam | alone |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows[:TOP]:
        a, b = r["p5"], r["base"]
        out.append(
            f"| {r['id']} | {r['rung']} | {_f(r['tune'])} | {_f(a['hold'])} "
            f"| {a['hold_se']:.4f} | {_f(b['hold'])} | {b['hold_se']:.4f} "
            f"| {a['lam']} | {r['alone']['hold']:.3f} |"
        )
    return out


def _searches(title, rows):
    out = [
        "",
        f"## {title} ({len(rows)})",
        "",
        "| run | tune | "
        + " | ".join(f"{n} clean hold, SE" for n in REFS)
        + " | base hold with b1n, SE"
        + " | hold by group vs 0.505 | later sets (n) "
        "| first changed vs 0.505, 0.511 | options |",
        "|---|---|" + "---|" * len(REFS) + "---|---|---|---|---|",
    ]
    for r in rows[:TOP]:
        cells = [
            f"{_f(r[n]['clean_hold'])} {r[n]['clean_hold_se']:.4f}"
            for n in REFS
        ]
        cells.append(f"{_f(r['base']['hold'])} {r['base']['hold_se']:.4f}")
        a = r["p5"]
        o = {k: v for k, v in r["options"].items() if k != "pop"}
        out.append(
            f"| {r['id']} | {_f(r['tune'])} | "
            + " | ".join(cells)
            + f" | {_groups(r)} | {_f(a.get('later'))} ({a['later_n']}) "
            f"| {list(r['first_changed'].values())} | {str(o)[:150]} |"
        )
    return out


def write(stream, oof):
    """Write both files."""
    oof = Path(oof)
    tr, en = _rows(stream, "train"), _rows(stream, "ens")
    st, fz = _rows(stream, "stack"), _rows(stream, "freeze")
    failed = sum(1 for _ in stream.runs.glob("*/failed.json"))
    per = {k: sum(r["rung"] == k for r in tr) for k in range(4)}
    seconds = sum(r.get("seconds", 0) for r in tr + en + st + fz)
    lines = [
        f"# RankLab {time.strftime('%m-%d %H:%M')}",
        "",
        f"finished: {len(tr)} trainings (rungs {per}), {len(en)} ensembles, "
        f"{len(st)} stackings, {len(fz)} freezes, {failed} failed; "
        f"{seconds / 3600:.1f} GPU hours",
        "",
        "Differences of the v4 MRR@25 against a list: p5 = 0.505 without "
        "the late candidates (p5d1), base = 0.505, kmax1 = 0.511 family, "
        "k1p5 = 0.511 without the late candidates. The target is the Trust "
        "CV (no Public score enters); chosen on the tune half only; hold = "
        "the other half; clean = without the b1n sets (the chain's scorers "
        "saw their spectra); later sets = sets built after the lab, "
        "structures never trained on.",
        "",
        *_models(tr),
        *_searches("Ensembles", en),
        *_searches("Stackings for MRR@25", st),
        "",
        "## Frozen models (no CV evidence)",
        "",
    ]
    for r in [x for x in fz if "sha256" in x][-12:]:
        lines.append(
            f"- {r['id']}: from {r['source']}, {r['size_mb']} MB, sha256 "
            f"{r['sha256'][:12]}, saved file against memory "
            f"{r['saved_difference']:.3f} (corr "
            f"{r['saved_correlation']:.5f}), repeat "
            f"{r['repeat_difference']:.1e}, {r['score_seconds']} s for "
            f"{r['molecules']} molecules"
        )
    _put(oof / "ranklab_report.md", "\n".join(lines) + "\n")
    part = Path(f"{oof / 'ranklab_runs.csv'}.{os.getpid()}.part")
    with open(part, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("id kind rung seed tune seconds".split())
        for r in tr + en + st + fz:
            w.writerow(
                r.get(k, "")
                for k in ("id", "kind", "rung", "seed", "tune", "seconds")
            )
    part.replace(oof / "ranklab_runs.csv")
