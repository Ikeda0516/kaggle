"""12-11 H-PCNET (PLAN.md): the Kaggle point-cloud cell (tools/pc_post.run, the shipped model.pt / pc_choice.json) applied to
one chain's box lists, as a new box tag; then the tag can be read like any other (exp/2026-12-11/netprop_chain.py TAG=...).

  $PY exp/2026-12-11/pcnet.py apply BASE_TAG NEW_TAG DDIR [SETS=np2b2f,np3,nk2f,nkf,ev250] [DEV=cuda] [PROCS=16]   (DL-BoxII)
  $PY exp/2026-12-11/pcnet.py read OUT.json NEW=s531neonpc BASE=s531neon                                     (read only)
The new lists land in allnb/own/<NEW_TAG>@<set>/submission.csv (register NEW_TAG in exp/2026-12-04/sameenv.py). Nothing is made
when a source is missing or the tag exists; a failure in any set removes every set made so far. Tests: tests/test_pcnet.py."""
import functools
import json
import shutil
import sys
from pathlib import Path

BASE = Path("/var/tmp/casmi_base")
OWN = BASE / "allnb" / "own"
SETS = ("np2b2f", "np3", "nk2f", "nkf", "ev250")


def plan(base_tag, new_tag, sets, own=OWN, base=BASE):
    """[(set, source list, new tag dir, input dir with the set's test.parquet)]; refuses before anything is written."""
    out = []
    for s in sets:
        src = own / f"{base_tag}@{s}" / "submission.csv"
        dst = own / f"{new_tag}@{s}"
        inp = base / "in" / f"{s}_comp"
        if not src.is_file():
            raise FileNotFoundError(src)
        if dst.exists():
            raise FileExistsError(dst)
        if not (inp / "test.parquet").is_file():
            raise FileNotFoundError(inp / "test.parquet")
        out.append((s, src, dst, inp))
    return out


def apply(base_tag, new_tag, ddir, sets=SETS, dev=None, own=OWN, base=BASE, run=None, procs=None):
    """Copy each set's list to the new tag and re-rank it in place with the cell; return {set: the cell's status line}.
    procs: the cell's worker processes for the point clouds (it takes every CPU by default; DL-BoxII is shared)."""
    if run is None:
        import pc_post  # noqa: PLC0415 (tools/ on PYTHONPATH)

        run = functools.partial(pc_post.run, procs=procs) if procs else pc_post.run
    steps = plan(base_tag, new_tag, sets, own, base)
    made, res = [], {}
    try:
        for s, src, dst, inp in steps:
            dst.mkdir(parents=True)
            made.append(dst)
            shutil.copyfile(src, dst / "submission.csv")
            res[s] = run(work=str(dst), inp=str(inp), ddir=str(ddir), dev=dev)
            print(s, res[s], flush=True)
    except BaseException:
        for d in made:
            shutil.rmtree(d, ignore_errors=True)
        raise
    return res


def read(out_path, new, base_tag):
    """Read only: new - base over the box (np3's MULTIPLEX dropped, as netprop_chain.py) and on ev250."""
    import pandas as pd  # noqa: PLC0415
    import fuse2 as F2  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from neglib import half, rr_of  # noqa: PLC0415
    from no7_judge import drop_multiplex, paired  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    rows, lists = V.load([base_tag, new])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    rows = drop_multiplex(rows, dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)))
    a = {(r[0], r[1]): lists[new][(r[0], r[1])] for r in rows}
    b = {(r[0], r[1]): lists[base_tag][(r[0], r[1])] for r in rows}
    ans = answers_of("ev250")
    mols = sorted(ans)
    ev_a = E.key_lists(OWN / f"{new}@ev250" / "submission.csv", mols)
    ev_b = E.key_lists(OWN / f"{base_tag}@ev250" / "submission.csv", mols)
    res = dict(new=new, base=base_tag,
               all_box=F2.compare(a, b, rows), tune=F2.compare(a, b, [r for r in rows if half(r[3]) == 0]),
               hold=F2.compare(a, b, [r for r in rows if half(r[3]) == 1]),
               ev250=paired([rr_of(ev_a.get(m, []), ans[m]) for m in mols], [rr_of(ev_b.get(m, []), ans[m]) for m in mols]),
               first_moves_box=sum(1 for k in a if (a[k] or [None])[0] != (b[k] or [None])[0]))
    Path(out_path).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str), flush=True)
    return res


def main(argv):
    cmd = argv[1]
    if cmd == "apply":
        base_tag, new_tag, ddir = argv[2], argv[3], argv[4]
        opt = dict(a.split("=", 1) for a in argv[5:])
        sets = tuple(opt["SETS"].split(",")) if "SETS" in opt else SETS
        apply(base_tag, new_tag, ddir, sets=sets, dev=opt.get("DEV"), procs=int(opt["PROCS"]) if "PROCS" in opt else None)
    elif cmd == "read":
        opt = dict(a.split("=", 1) for a in argv[3:])
        read(argv[2], opt.get("NEW", "s531neonpc"), opt.get("BASE", "s531neon"))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
