"""Run records: MLflow here, a JSON file where MLflow is missing.

A record is a plain dict (make). On DL-BoxII it waits as
oof/mlflow_pending/<id>.json; the feeder brings it home and
`python -m casmi.track sync` takes it in, each record once. The tables
oof/autojudge.tsv and EXP_SUMMARY.md are not touched.
"""

import contextlib
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import uuid
from pathlib import Path

# MLflow reports its use to an outside server unless told otherwise.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["DO_NOT_TRACK"] = "true"

ROOT = Path("/home/yuma/kg/casmi/work/mlflow")
DB = ROOT / "mlflow.db"
REPO = Path(__file__).resolve().parents[2]
PENDING = REPO / "oof/mlflow_pending"
LIMIT = 100_000_000
SECRET = re.compile(
    r"(^|[._-])(api_?key|token|passw(or)?d|secret|credential)s?($|[._-])",
    re.IGNORECASE,
)


def flatten(tree, prefix=""):
    """Return {dotted name: text} of a nested configuration."""
    out = {}
    for k, v in tree.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, name + "."))
        else:
            out[name] = str(v)
    return out


def git_state(repo=REPO):
    """Return (commit, dirty); "unknown" where there is no git."""

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.strip()

    try:
        return git("rev-parse", "HEAD"), str(bool(git("status", "-s")))
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unknown"


def sha256(path):
    """Return the sha256 of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def make(name, experiment, params, metrics, tags, files, limit=LIMIT):
    """Return a record; secrets in the configuration are refused."""
    flat = flatten(params)
    for key in flat:
        if SECRET.search(key):
            raise ValueError(f"a secret does not belong here: {key}")
    finite = {k: float(v) for k, v in metrics.items() if math.isfinite(v)}
    commit, dirty = git_state()
    tags = {k: str(v) for k, v in tags.items()}
    tags.update(git_commit=commit, git_dirty=dirty, host=socket.gethostname())
    left = sorted(set(metrics) - set(finite))
    if left:
        tags["metrics_left_out"] = ",".join(left)
    small = []
    for f in map(Path, files):
        if f.stat().st_size <= limit:
            small.append(str(f))
        else:
            tags[f"big/{f.name}"] = f"{f} sha256 {sha256(f)}"
    now = datetime.datetime.now().astimezone()
    return {
        "id": uuid.uuid4().hex,
        "time": now.isoformat(timespec="seconds"),
        "name": name,
        "experiment": experiment,
        "params": flat,
        "metrics": finite,
        "tags": tags,
        "files": small,
    }


def have_mlflow():
    """Tell whether MLflow is installed on this machine."""
    return importlib.util.find_spec("mlflow") is not None


def uri(root=ROOT):
    """Return the tracking address of the local database."""
    return f"sqlite:///{Path(root) / 'mlflow.db'}"


def save_pending(record, place=PENDING):
    """Write the record as one JSON file (whole or not at all)."""
    place = Path(place)
    place.mkdir(parents=True, exist_ok=True)
    final = place / f"{record['id']}.json"
    part = final.with_suffix(".part")
    part.write_text(json.dumps(record, ensure_ascii=False, indent=1))
    os.replace(part, final)
    return final


@contextlib.contextmanager
def writer(root=ROOT):
    """Hold the one lock of the writers of a store (hourly job, make)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".write.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def store(record, root=ROOT):
    """Put a record into MLflow; return False if it is there already."""
    import mlflow
    from mlflow.entities import Metric, Param, ViewType

    root = Path(root)
    (root / "artifacts").mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(uri(root))
    exp = client.get_experiment_by_name(record["experiment"])
    if exp is None:
        place = (root / "artifacts" / record["experiment"]).as_uri()
        exp_id = client.create_experiment(record["experiment"], place)
    else:
        exp_id = exp.experiment_id
    if not re.fullmatch(r"[0-9a-f]{32}", record["id"]):
        raise ValueError("odd record id")
    same = f"tags.record_id = '{record['id']}'"
    # deleted runs count too: a run deleted in the page stays deleted
    if client.search_runs([exp_id], same, ViewType.ALL, max_results=1):
        return False
    start = datetime.datetime.fromisoformat(record["time"]).timestamp()
    # record_id last: a run cut short has none, so it is made again whole
    run = client.create_run(
        exp_id, int(start * 1000), dict(record["tags"]), record["name"]
    ).info.run_id
    ms = int(start * 1000)
    params = [Param(k, v) for k, v in record["params"].items()]
    metrics = [Metric(k, v, ms, 0) for k, v in record["metrics"].items()]
    for i in range(0, max(len(params), len(metrics), 1), 100):
        client.log_batch(run, metrics[i : i + 100], params[i : i + 100])
    for f in record["files"]:
        if Path(f).is_file():
            client.log_artifact(run, f)
    client.set_tag(run, "record_id", record["id"])
    client.set_terminated(run)
    return True


def save(record, place=PENDING, root=ROOT):
    """Store the record, or leave it waiting where MLflow is missing."""
    if not have_mlflow():
        return save_pending(record, place)
    store(record, root)
    return Path(root) / "mlflow.db"


def sync(place=PENDING, root=ROOT):
    """Take in the waiting records; return (new, known, broken)."""
    new = known = broken = 0
    with writer(root):
        for f in sorted(Path(place).glob("*.json")):
            try:
                record = json.loads(f.read_text())
                if store(record, root):
                    new += 1
                else:
                    known += 1
            except Exception as e:  # noqa: BLE001  one bad file, not all
                broken += 1
                print(f"skipped {f.name}: {e!r}"[:200])
    return new, known, broken


if __name__ == "__main__":
    if sys.argv[1:] != ["sync"]:
        sys.exit("usage: python -m casmi.track sync")
    print("new %d, known %d, broken %d" % sync())
