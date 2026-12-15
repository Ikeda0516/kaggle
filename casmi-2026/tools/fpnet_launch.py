#!/usr/bin/env python3
"""Inside the box (tools/fpnet_run.sh): start the PUBLIC FPNet trainer or evaluator (dataset dmitriigluzdov/casmi26-fold-safe-fpnet:
train_fivefold.py / eval_ckpt.py; model and data code: v4g assets, casmi26-v3-models/code) in the current directory.
  work -> the harness (spectrum cache of the full train.parquet + the public pool + the fold-0 split; built 11-16 by the public code's own
  build_spec_cache) and check_inputs.json = the public fold-0 input check (the trainer asserts it).
  fpnet_launch.py --tag T [trainer options]        fpnet_launch.py eval --ckpt A.pt[,B.pt] --out FILE
The trainer resumes from <tag>_resume.pt in the current directory. Tests: tests/test_dbox.py."""

import os, runpy, shutil, sys

FS = "/kaggle/input/foldsafe"
CODE = "/kaggle/input/v4g/casmi26-v3-models/code"
HARNESS = "/kaggle/input/fpharness"


def plan(argv):
    script = "eval_ckpt.py" if argv[:1] == ["eval"] else "train_fivefold.py"
    return f"{FS}/{script}", ["--code", CODE, "--run", "."] + (
        argv[1:] if argv[:1] == ["eval"] else argv
    )


if __name__ == "__main__":
    if not os.path.lexists("work"):
        os.symlink(HARNESS, "work")
    if not os.path.exists("check_inputs.json"):
        shutil.copyfile(f"{FS}/check_inputs_fold0.json", "check_inputs.json")
    script, args = plan(sys.argv[1:])
    sys.argv = [script] + args
    runpy.run_path(script, run_name="__main__")
