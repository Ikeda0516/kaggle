"""Bring the finished results into MLflow, each one once.

usage: python -m casmi.track_import [RANKLAB_RUNS_DIR]
Experiments: ranklab (every run of RankLab), allnb (the screening of the
public notebooks), components (oof/autojudge.tsv), and since 12-04
submissions (my submissions with their scores, tools/fetch_subs.py) and
exp (the rows of EXP_SUMMARY.md). The tables stay the source; MLflow is
the place to look at them. Submissions and exp rows are updated in place
when they change (a score that arrives, a row that is corrected).
"""

import csv
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from casmi import track

MIRROR = Path("/home/yuma/kg/casmi/work/ranklab_mirror/runs")
SUBS_CSV = Path("/home/yuma/kg/casmi/work/kaggle_subs.csv")
LONG = 5000  # MLflow keeps tag values up to 8000 characters


def number(x):
    """Return a finite number, or None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def record(experiment, name, when, params, metrics, tags, cap=500):
    """Return a record whose id depends only on what it describes."""
    key = f"{experiment}/{name}".encode()
    nums = {k: number(v) for k, v in metrics.items()}
    return dict(
        id=hashlib.md5(key).hexdigest(),
        time=when,
        name=name,
        experiment=experiment,
        params={k: str(v)[:500] for k, v in params.items()},
        metrics={k: v for k, v in nums.items() if v is not None},
        tags={k: str(v)[:cap] for k, v in tags.items()},
        files=[],
    )


def stamp(path):
    """Return the time of a file."""
    t = datetime.datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    return t.isoformat(timespec="seconds")


def ranklab(runs):
    """Return the records of RankLab's finished runs."""
    out = []
    for f in sorted(Path(runs).glob("*/result.json")):
        try:
            r = json.loads(f.read_text())
            params = track.flatten(
                dict(
                    model=(r.get("task") or {}).get("model") or {},
                    options=r.get("options") or {},
                )
            )
            for k in ("rung", "seed", "number", "steps"):
                if k in r:
                    params[k] = r[k]
            metrics = {}
            for k, v in r.items():
                if isinstance(v, dict):
                    metrics |= {
                        f"{k}.{a}": b
                        for a, b in v.items()
                        if k not in ("task", "options")
                        and isinstance(b, (int, float))
                    }
                elif isinstance(v, (int, float)) and k not in params:
                    metrics[k] = v
            tags = dict(kind=r.get("kind"), machine="dlbox")
            name = f.parent.name
        except (OSError, ValueError, AttributeError):
            continue
        out.append(record("ranklab", name, stamp(f), params, metrics, tags))
    return out


def rows(path):
    """Return the complete rows of a table."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            got = list(csv.DictReader(f, delimiter="\t"))
    except OSError:
        return []
    return [r for r in got if None not in r.values() and None not in r]


def autojudge(path):
    """Return the records of the judged components."""
    out = []
    for r in rows(path):
        ms = {k: r[k] for k in ("A", "B", "C", "d", "se", "mu", "dB", "dC")}
        tags = dict(adopt=r["adopt"], rule=r["rule"], when=r["when"])
        params = dict(tag=r["tag"], against=r["ref"])
        name = f"{r['tag']} {r['when']}"
        out.append(
            record("components", name, stamp(Path(path)), params, ms, tags)
        )
    return out


def screening(path):
    """Return the records of the screened notebooks."""
    out = []
    for r in rows(path):
        keys = ("n", "mrr", "base", "diff", "se", "rescued")
        tags = dict(status=r["status"], leak=r.get("leak", ""))
        params = dict(notebook=r["ref"], set=r["set"])
        name = f"{r['id']}@{r['set']}"
        ms = {k: r[k] for k in keys}
        out.append(record("allnb", name, stamp(Path(path)), params, ms, tags))
    return out


def kind(description):
    """Return own, pub (a public notebook by /pub) or user."""
    d = (description or "").strip()
    if re.match(r"own[: ]", d):
        return "own"
    return "pub" if "(pub " in d else "user"


def submissions(path):
    """Return the records of my scored or failed submissions."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            got = list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError):
        return []
    out = []
    for r in got:
        ref, status = r.get("ref"), r.get("status")
        date, desc = r.get("date"), r.get("description")
        if not ref or not status or not date or desc is None:
            continue
        if "COMPLETE" not in status and "ERROR" not in status:
            continue  # its score is still to come
        try:
            t = datetime.datetime.fromisoformat(
                date.strip().replace("Z", "+00:00")
            )
        except ValueError:
            continue
        utc = datetime.timezone.utc
        t = t.replace(tzinfo=utc) if t.tzinfo is None else t.astimezone(utc)
        ms = dict(public=r.get("publicScore"), private=r.get("privateScore"))
        tags = dict(date=t.strftime("%Y-%m-%d %H:%M:%S UTC"), status=status,
                    kind=kind(desc),
                    description=desc, file=r.get("fileName") or "")
        out.append(record("submissions", ref, t.isoformat(), {}, ms, tags,
                          cap=LONG))
    return out


def exp_table(path):
    """Return the records of the rows of EXP_SUMMARY.md."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    out, seen = [], {}
    for line in text.splitlines():
        if not line.startswith("| EXP-"):
            continue
        body = line.strip()
        body = body[:-1] if body.endswith("|") else body
        # ID | 時刻 | 内容 | 結果 | 判定 (older rows lack 判定)
        parts = [x.strip() for x in re.split(r"\s*\|\s*", body[1:], maxsplit=4)]
        if len(parts) < 4:
            continue
        name, when, what, result = parts[:4]
        verdict = parts[4] if len(parts) > 4 else ""
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name}#{seen[name]}"
        try:
            t = datetime.datetime.strptime(f"2026-{when}", "%Y-%m-%d %H:%M")
            t = t.astimezone().isoformat(timespec="seconds")
        except ValueError:
            t = stamp(Path(path))
        tags = dict(when=when, what=what, result=result, verdict=verdict)
        out.append(record("exp", name, t, {}, {}, tags, cap=LONG))
    return out


def runs_by_record(client, experiment):
    """Return {record id: run} of an experiment ({} if there is none)."""
    from mlflow.entities import ViewType

    e = client.get_experiment_by_name(experiment)
    out, token = {}, None
    while e is not None:
        got = client.search_runs(
            [e.experiment_id], run_view_type=ViewType.ALL, max_results=1000,
            page_token=token,
        )
        out |= {r.data.tags.get("record_id"): r for r in got}
        token = got.token
        if not token:
            break
    return out


def upsert(records, root=track.ROOT):
    """Store new records, update changed ones; return (new, updated, same)."""
    import mlflow

    client = mlflow.MlflowClient(track.uri(root))
    have, new, updated, same = {}, 0, 0, 0
    for r in records:
        e = r["experiment"]
        if e not in have:
            have[e] = runs_by_record(client, e)
        run = have[e].get(r["id"])
        if run is None:
            if r["id"] in have[e]:
                same += 1  # stored a moment ago by this call
                continue
            track.store(r, root)
            have[e][r["id"]] = None
            new += 1
            continue
        rid, changed = run.info.run_id, False
        for k, v in r["tags"].items():
            if run.data.tags.get(k) != v:
                client.set_tag(rid, k, v)
                changed = True
        for k, v in r["metrics"].items():
            if run.data.metrics.get(k) != v:
                client.log_metric(rid, k, v)
                changed = True
        updated += changed
        same += not changed
    return new, updated, same


def known_ids(experiment, root):
    """Return the record ids that an experiment holds already."""
    import mlflow
    from mlflow.entities import ViewType

    c = mlflow.MlflowClient(track.uri(root))
    e = c.get_experiment_by_name(experiment)
    out, token = set(), None
    while e is not None:
        got = c.search_runs(
            [e.experiment_id], run_view_type=ViewType.ALL, max_results=1000,
            page_token=token,
        )
        out |= {r.data.tags.get("record_id") for r in got}
        token = got.token
        if not token:
            break
    return out


def take(records, root=track.ROOT):
    """Store the records; return (new, known)."""
    new = known = 0
    have = {}
    for r in records:
        e = r["experiment"]
        if e not in have:
            have[e] = known_ids(e, root)
        if r["id"] in have[e] or not track.store(r, root):
            known += 1
        else:
            new += 1
            have[e].add(r["id"])
    return new, known


def main(argv=None):
    """Run the command line."""
    args = sys.argv[1:] if argv is None else argv
    runs = Path(args[0]) if args else MIRROR
    root = track.ROOT
    steps = (
        ("ranklab", lambda: "new %d, known %d" % take(ranklab(runs), root)),
        ("components", lambda: "new %d, known %d" % take(
            autojudge(track.REPO / "oof/autojudge.tsv"), root)),
        ("allnb", lambda: "new %d, known %d" % take(
            screening(track.REPO / "oof/allnb.tsv"), root)),
        ("submissions", lambda: "new %d, updated %d, same %d" % upsert(
            submissions(SUBS_CSV), root)),
        ("exp", lambda: "new %d, updated %d, same %d" % upsert(
            exp_table(track.REPO / "EXP_SUMMARY.md"), root)),
    )
    bad = 0
    with track.writer(root):
        for name, step in steps:
            try:  # one source that fails does not stop the others
                print(name, step(), flush=True)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"{name} failed: {e!r}"[:300], flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
