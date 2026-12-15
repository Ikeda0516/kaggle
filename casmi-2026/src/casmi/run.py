"""Hydra entry point: compose a configuration, call the existing tools.

Only a thin dispatcher: the training and the scoring stay in tools/ and
exp/. Every run leaves one record (casmi.track).
usage: python src/casmi/run.py [+exp=NAME] [key=value ...]
"""

import re
import subprocess
import sys
import time
from pathlib import Path

import hydra
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import score, track  # noqa: E402  (a script inside src)

PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
CONF = str(Path(__file__).resolve().parents[2] / "conf")


def _plain(text):
    if not PLAIN.fullmatch(str(text)):
        raise ValueError(f"not a plain name: {text!r}")
    return str(text)


def model_dir(cfg):
    """Return the directory of the trained model."""
    return f"{cfg.paths.work}/{_plain(cfg.model.kind)}/{_plain(cfg.name)}"


def train_command(cfg, run_dir):
    """Return the training command, or None."""
    if "train" not in cfg.steps or cfg.model.kind == "none":
        return None
    if cfg.model.kind != "contrast":
        raise ValueError(f"unknown model kind {cfg.model.kind!r}")
    data = cfg.data.train
    if cfg.data.rows:
        data = f"{run_dir}/train_head.parquet"
    cmd = [sys.executable, "tools/contrast.py", "train"]
    cmd += [str(data), model_dir(cfg)]
    cmd += ["--epochs", str(cfg.model.epochs), "--seed", str(cfg.seed)]
    if cfg.model.device:
        cmd += ["--device", str(cfg.model.device)]
    return cmd + (["--iso"] if cfg.model.iso else [])


def eval_command(cfg):
    """Return the scoring command, or None."""
    if "eval" not in cfg.steps or cfg.eval.kind == "none":
        return None
    if cfg.eval.kind == "ct_decomp":
        cmd = [sys.executable, "exp/2026-11-28/ct_decomp.py"]
        cmd += [model_dir(cfg), _plain(cfg.eval.tag)]
        sets = cfg.eval.sets
        return cmd + ([",".join(map(_plain, sets))] if sets else [])
    if cfg.eval.kind == "arms":
        if not cfg.eval.compute:
            return None
        sets = ",".join(map(_plain, cfg.eval.compute))
        cmd = [sys.executable, "exp/2026-11-28/arms_p5.py"]
        return cmd + [_plain(cfg.eval.tag), sets]
    raise ValueError(f"unknown eval kind {cfg.eval.kind!r}")


def plan(cfg, run_dir):
    """Return the commands of this run, in order."""
    _plain(cfg.name)
    cmds = [train_command(cfg, run_dir), eval_command(cfg)]
    return [c for c in cmds if c]


def head_rows(path, n, out):
    """Write the first n rows of a parquet file into the directory."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=n))
    table = pa.Table.from_batches([batch])
    pq.write_table(table, out / "train_head.parquet")
    return out / "train_head.parquet"


def scores(cfg, oof):
    """Return (metrics, tags) of the evaluation that has finished."""
    if "eval" not in cfg.steps or cfg.eval.kind == "none":
        return {}, {}
    if cfg.eval.kind == "ct_decomp":
        table = score.load_decomp(cfg.eval.tag, oof)
    else:
        table = score.load_arms(cfg.eval.tag, oof)
    arms, out = list(cfg.eval.arms), {}
    for i, arm in enumerate(arms):
        got = score.metrics(table, arm, cfg.eval.ref)
        pre = "" if i == 0 else f"{arm}/"
        out.update({pre + k: v for k, v in got.items()})
    return out, {"arm": arms[0], "ref": cfg.eval.ref}


def execute(cfg, run_dir, oof=None):
    """Run the plan; return the record (failed runs have one too)."""
    run_dir, repo = Path(run_dir), score.repo_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    oof = Path(oof) if oof else repo / "oof"
    tags = {"status": "ok", "note": cfg.track.note}
    metrics, logs, t0 = {}, [], time.time()
    cmds = plan(cfg, run_dir)
    if "train" in cfg.steps and cfg.data.rows:
        head_rows(cfg.data.train, cfg.data.rows, run_dir)
    for i, cmd in enumerate(cmds):
        logs.append(run_dir / f"step{i}.log")
        with open(logs[-1], "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, cwd=repo, stdout=f, stderr=f).returncode
        print(f"step {i} rc={rc} log {logs[-1]}", flush=True)
        if rc:
            tags.update(status="failed", failed_step=f"{i} rc={rc}")
            break
    if tags["status"] == "ok":
        metrics, more = scores(cfg, oof)
        tags.update(more)
    metrics["seconds"] = time.time() - t0
    own = OmegaConf.masked_copy(cfg, [k for k in cfg if k != "hydra"])
    params = OmegaConf.to_container(own, resolve=True)
    return track.make(
        cfg.name, cfg.track.experiment, params, metrics, tags, logs
    )


@hydra.main(config_path=CONF, config_name="config", version_base="1.3")
def main(cfg):
    """Run one job and store its record."""
    run_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    record = execute(cfg, run_dir)
    print("record:", track.save(record))
    for k, v in sorted(record["metrics"].items()):
        print(f"  {k} {v:+.4f}")
    if record["tags"]["status"] != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
