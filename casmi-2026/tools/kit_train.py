#!/usr/bin/env python3
"""11-27 Trust CV v3 (PLAN.md): retrain the public spectrum-scorer kit (sanpier/casmi-spectrum-model-v1, Apache-2.0) the way popwenman's
casmi26-scorer-train-v80 does (the kit's config.json with paths, epochs and time budgets replaced, external_paths [], plus the kit's
prepare.py alias fix for normalized_smiles) on whatever competition train is mounted. Runs INSIDE tools/dbox.sh (no network), via tools/kit_run.sh:
  kit_train.py --epochs 80 --holdout_hours 5 --refit_hours 6 --out /kaggle/working/out
The kit is found under /kaggle/input as casmi_spectrum_model_v1/train.py, the train at /kaggle/input/competitions/<comp>/train.parquet.
Options (11-27): --drop FILE (JSON {"libs": [...], "keys": [...]}) filters the train while the kit reads it (no filtered copy on disk);
--refit_only_epochs N trains only the full-data refit for N epochs (the recipe of ishankarnick/casmi-scorer-x1full: 210 epochs, no holdout stage).
Output in OUT: final_model.pt (the full refit), best/last_validation_model.pt, config_used.json, training_result.json, data_audit.json,
model.py, features.py (the files the chain's scorer stages look for). Tests: tests/test_kit_train.py (stage_kit, make_cfg)."""

import argparse, json, shutil, sys, time
from pathlib import Path

OLD = "'smiles':['smiles','canonical_smiles']"
NEW = "'smiles':['smiles','canonical_smiles','normalized_smiles']"
COMP = "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet"


def stage_kit(kit, stage):
    """copy the kit to stage and apply the alias fix; True when the fix was applied"""
    shutil.copytree(
        kit,
        stage,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    p = Path(stage) / "prepare.py"
    s = p.read_text()
    if OLD in s:
        p.write_text(s.replace(OLD, NEW))
        return True
    return False


def load_drop(path):
    if not path:
        return None
    d = json.loads(Path(path).read_text())
    return dict(libs=list(d.get("libs", [])), keys=set(d.get("keys", [])))


def filtered(batches, drop):
    """wrap the kit's prepare.batches: drop rows of the query libraries and of the hidden answers' structures"""
    if drop is None:
        return batches

    def f(path):
        for b in batches(path):
            m = b["ingest_lib"].astype(str).isin(drop["libs"]) | b[
                "inchikey14"
            ].astype(str).isin(drop["keys"])
            yield b[~m.to_numpy()].reset_index(drop=True)

    return f


def make_cfg(
    kit_cfg, train_path, work, out, epochs, holdout_hours, refit_hours
):
    c = dict(kit_cfg)
    c.update(
        train_path=str(train_path),
        work=str(work),
        output=str(out),
        epochs=int(epochs),
        holdout_hours=float(holdout_hours),
        refit_hours=float(refit_hours),
        external_paths=[],
    )
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--holdout_hours", type=float, required=True)
    ap.add_argument("--refit_hours", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default=COMP)
    ap.add_argument("--drop", default=None)
    ap.add_argument("--refit_only_epochs", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    hits = sorted(
        Path("/kaggle/input").rglob("casmi_spectrum_model_v1/train.py")
    )
    assert len(hits) == 1, hits
    kit = hits[0].parent
    out = Path(a.out)
    stage = out.parent / "kit_staged"
    work = out.parent / "cache"
    print("KIT", kit, "alias fix", stage_kit(kit, stage), flush=True)
    sys.path.insert(0, str(stage))
    import prepare, train  # the staged kit (untrusted code, in the box)

    drop = load_drop(a.drop)
    prepare.batches = filtered(prepare.batches, drop)
    print(
        "DROP",
        None
        if drop is None
        else dict(libs=drop["libs"], keys=len(drop["keys"])),
        flush=True,
    )
    cfg = make_cfg(
        json.loads((kit / "config.json").read_text()),
        a.train,
        work,
        out,
        a.epochs,
        a.holdout_hours,
        a.refit_hours,
    )
    print(
        "CFG",
        json.dumps(
            {
                k: cfg[k]
                for k in (
                    "seed",
                    "epochs",
                    "batch_size",
                    "holdout_hours",
                    "refit_hours",
                    "refit_full",
                    "train_path",
                )
            }
        ),
        flush=True,
    )
    prepare.prepare(cfg)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(work / "data_audit.json", out / "data_audit.json")
    print("PREP_DONE", round(time.time() - t0), "s", flush=True)
    if a.refit_only_epochs:  # x1full: the full-data refit only
        import torch

        out.mkdir(parents=True, exist_ok=True)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data = train.Data(cfg)
        res = train.train_stage(
            data,
            cfg,
            out,
            dev,
            refit=True,
            epochs=a.refit_only_epochs,
            deadline=time.monotonic() + cfg["refit_hours"] * 3600,
        )
        res["final_model_training"] = (
            f"full data refit only, {a.refit_only_epochs} epochs"
        )
    else:
        res = train.run(cfg)
    print("TRAIN_RESULT", json.dumps(res), flush=True)
    (out / "training_result.json").write_text(json.dumps(res, indent=2))
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))
    for f in ("model.py", "features.py"):
        shutil.copy2(kit / f, out / f)
    shutil.rmtree(work, ignore_errors=True)
    print("KIT_TRAIN_DONE", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
