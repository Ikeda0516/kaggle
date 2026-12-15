"""12-12 (user: will we get a medal?): per-molecule reciprocal ranks of our final candidates and of the public clusters' notebooks in the
same boxes, for exp/2026-12-12/medal_mc2.py. Report only: nothing is chosen from it.

  $PY exp/2026-12-12/rrdump.py OUT.json      (DL-BoxII, cwd ~/casmi, PYTHONPATH as 0060a_tunepc.sh)
A "+net" version is the version's list after the Kaggle netprop cell (tools/netprop_cell.py), as exp/2026-12-11/netprop_chain.py runs it."""

import json
import sys
import tempfile
from pathlib import Path

sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09", "exp/2026-12-11"]

PLAIN = ("s531neon", "s531snap", "n524snap", "n523snap", "n522", "s531neonpc", "s531neontunepc", "n524neon")
NET = ("s531neon", "s531neonpc", "s531neontunepc", "n524neon")


def main():
    import pandas as pd  # noqa: PLC0415

    import allnb_hold as H  # noqa: PLC0415
    import netprop_cell as C  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from neglib import EV_DROP, rr_of  # noqa: PLC0415
    from netprop_chain import BASE, BOX, OWN, libs_of  # noqa: PLC0415
    from no7_judge import drop_multiplex  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    rows, lists = V.load(list(PLAIN))
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    rows = drop_multiplex(rows, dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)))
    out = [dict(set=s, mol=m, grp=g, share=H.SHARE[g], rr={v: rr_of(lists[v][(s, m)], a) for v in PLAIN}) for s, m, g, a in rows]
    by = {(r["set"], r["mol"]): r for r in out}
    key = {(s, m): a for s, m, _, a in rows}
    ans = answers_of("ev250")
    evm = sorted(ans)
    ev = {m: dict(set="ev250", mol=m, grp="C1", share=None, rr={}) for m in evm}
    for v in PLAIN:
        f = OWN / f"{v}@ev250" / "submission.csv"
        if not f.is_file():
            print("no ev250 list:", v, flush=True)
            continue
        got = E.key_lists(f, evm)
        for m in evm:
            ev[m]["rr"][v] = rr_of(got.get(m, []), ans[m])
    with tempfile.TemporaryDirectory() as tmp:
        for v in NET:
            for s in BOX:
                mols = [r["mol"] for r in out if r["set"] == s]
                f = Path(tmp) / f"{v}_{s}.csv"
                info = C.run(E.sources(s)[v], BASE / "in" / f"{s}_comp" / "test.parquet", libs_of(s), f, mols=mols)
                got = E.key_lists(f, mols)
                for m in mols:
                    by[(s, m)]["rr"][v + "+net"] = rr_of(got.get(m, []), key[(s, m)])
                print(v, s, info, flush=True)
            name = "ev250x"
            f = Path(tmp) / f"{v}_{name}.csv"
            C.run(OWN / f"{v}@ev250" / "submission.csv", BASE / "in" / "ev250_comp" / "test.parquet", libs_of(name), f, mols=evm,
                  drop=EV_DROP[name])
            got = E.key_lists(f, evm)
            for m in evm:
                ev[m]["rr"][v + "+net"] = rr_of(got.get(m, []), ans[m])
    Path(sys.argv[1]).write_text(json.dumps(out + list(ev.values())))
    print("rows", len(out), "ev250", len(ev))


if __name__ == "__main__":
    main()
