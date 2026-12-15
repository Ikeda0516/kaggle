"""H-STACK1 (e): the notebook's re-rank against the lab's numbers (12-04).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib, CUDA_VISIBLE_DEVICES):
    python exp/2026-12-04/stack1_check.py SET RUN OUT

Builds what the p5d1 notebook would leave for the set (the 0.505 chain's
list before the post-processing, its neural_ours, p5d1 itself), a bundle
of the run's frozen stack and models, and runs casmi.lab.onenb on it
(bfloat16 like the lab, and float32 like a T4). Compares with
stack.rescore on the lab's own pack of the set (the scores the models
gave in the lab): the same lists? the same MRR?
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "tools")

import metric  # noqa: E402
from casmi.lab import cvset, onenb, pack, stack, train  # noqa: E402

B = Path("/var/tmp/casmi_base")
CHAIN = Path.home() / "kg/casmi/work/chain"


def mrr(lists, ans):
    """Return the MRR@25 of {molecule: [smiles]} against the answers."""
    out = {}
    for m, key in ans.items():
        r = 0.0
        for i, s in enumerate(lists.get(m, [])[:25]):
            if metric.ik14(s) == key:
                r = 1.0 / (i + 1)
                break
        out[m] = r
    return pd.Series(out)


def main():
    """Run the check."""
    name, run, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    work = out / "working"
    work.mkdir(exist_ok=True)
    test = name.replace("lf3", "")
    p = pack.paths(CHAIN, name)
    ours = p["ours"]
    if not ours.exists():
        ours = pack.dlbox_paths(CHAIN, B / "in", name)["ours"]
    print("ours", ours, flush=True)
    shutil.copyfile(CHAIN / f"ma/sub_ma5_base_{name}.csv",
                    work / "submission_before_post.csv")
    shutil.copyfile(ours, work / "neural_ours.parquet")
    o = pd.read_parquet(ours)
    full = pack.read_list(work / "submission_before_post.csv")
    p5 = pack.without_late(full, o)
    pd.DataFrame([(m, ";".join(v)) for m, v in p5.items()],
                 columns=["molecule_id", "smiles"]).to_csv(
        work / "submission.csv", index=False)
    # the bundle: the stack of the run and its models
    bundle = out / "bundle"
    shutil.rmtree(bundle, ignore_errors=True)
    runs = B / "ranklab/runs"
    (bundle / "stack").mkdir(parents=True)
    for f in ("stack.pt", "stack.json"):
        shutil.copyfile(runs / run / f, bundle / "stack" / f)
    saved = stack.load(bundle / "stack")
    for i in saved["models"]:
        (bundle / "models" / i).mkdir(parents=True)
        shutil.copyfile(runs / i / "model.pt", bundle / f"models/{i}/model.pt")
        cfg = json.loads((runs / i / "config.json").read_text())
        (bundle / f"models/{i}/config.json").write_text(json.dumps(cfg))
    (bundle / onenb.MARK).write_text(json.dumps(dict(run=run)))
    # the answers
    an = "np2b2" if test.startswith("np2b2") else test
    a = next(f for f in (p["ans"], CHAIN / f"ans_{an}.parquet",
                         CHAIN / f"ans_{test}.parquet") if f.exists())
    a = pd.read_parquet(a)
    a["molecule_id"] = a.molecule_id.astype(str)
    ans = dict(zip(a.molecule_id, a.ik14c, strict=False))
    tpath = B / f"in/{test}_comp/test.parquet"
    res = {}
    lab_amp = train.amp
    for mode in ("bf16", "fp32"):
        train.amp = lab_amp
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if mode == "fp32":
            onenb.precision("cpu")  # full precision on the GPU too
        got = onenb.run(bundle, work, tpath, out / f"scratch_{mode}", dev,
                        guard=1.0)
        lists = {m: v.split(";") for m, v in zip(got.molecule_id, got.smiles)}
        res[mode] = lists
    train.amp = lab_amp
    # the lab's own order on its pack, with the scores the lab saved
    sets = cvset.Sets(B / "in/ranklab/cv", [name])
    z = np.load(B / f"in/ranklab/cv/{name}.npz")
    models = {}
    for i in saved["models"]:
        s = np.load(runs / i / "scores.npz")
        models[i] = s[name]
    s = stack.rescore(saved, sets, models)
    lab = onenb.orders(sets, z, s)
    p5l = {m: v for m, v in p5.items()}
    rep = {}
    for k, lists in (("lab", lab), ("p5d1", p5l), ("nb_bf16", res["bf16"]),
                     ("nb_fp32", res["fp32"])):
        r = mrr(lists, ans)
        rep[k] = dict(n=len(r), mrr=round(float(r.mean()), 4))
    for k in ("nb_bf16", "nb_fp32"):
        same = sum(
            [metric.ik14(x) for x in res[k[3:]].get(m, [])]
            == [metric.ik14(x) for x in lab.get(m, [])]
            for m in lab
        )
        first = sum(
            res[k[3:]].get(m, [None])[:1] == lab.get(m, [None])[:1] for m in lab
        )
        rep[k] |= dict(same_list=same, same_first=first, of=len(lab))
    # the lab's own record of the run on this set (the stack's rr)
    rr = sets.rr(s.masked_fill(~sets.valid, float("-inf")))
    rep["lab_rr_mean"] = round(float(rr.mean()), 4)
    print(json.dumps(rep, indent=1), flush=True)
    (out / "check.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
