"""H-E180X: how often the chain ranks a synthetic enveda-180 structure above the answer.

The data page says enveda-180 is "synthetic drug-like screening compounds, a
different region of chemical space from the test molecules", and the test
"focuses on molecules that resemble those found in natural samples". A structure
whose only spectra in train come from enveda-180 and that no natural-product
table lists (COCONUT, LOTUS) is then an unlikely answer. This reads, on the box
sets and ev250, what moving such structures to the end of each list (the pubex
move: the others keep their order) would do to the chain's final lists.

Usage: python exp/2026-12-09/e180x.py OUT.json [TAG=s531snap] [SETS=np2b2f,np3,nk2f,nkf,ev250]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path("/var/tmp/casmi_base/in")


def move_to_end(keys, flagged):
    """The pubex move: flagged entries go to the end, both parts keep their order."""
    return [k for k in keys if k not in flagged] + [k for k in keys if k in flagged]


def rr(keys, answer, top=25):
    """Reciprocal rank of the answer within the first `top` entries (0 if absent)."""
    for i, k in enumerate(keys[:top]):
        if k == answer:
            return 1.0 / (i + 1)
    return 0.0


def flag_set(lib_sets, np_keys, only="enveda-180"):
    """Keys whose train libraries are exactly {only} and that no NP table lists."""
    return {k for k, libs in lib_sets.items() if libs == {only} and k not in np_keys}


def main():
    sys.path[:0] = ["exp/2026-12-09", "exp/2026-12-08", "exp/2026-12-04", "exp/2026-12-03", "tools", "src"]
    import allnb_hold as H
    import sameenv as E
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey
    from stagewise import answers_of

    RDLogger.DisableLog("rdApp.*")
    out = sys.argv[1]
    kv = dict(a.split("=", 1) for a in sys.argv[2:])
    tag = kv.get("TAG", "s531snap")
    sets = kv.get("SETS", "np2b2f,np3,nk2f,nkf,ev250").split(",")

    tr = pd.read_parquet(IN / "comp_full" / "train.parquet", columns=["inchikey14", "ingest_lib"])
    lib_sets = tr.groupby("inchikey14").ingest_lib.agg(lambda s: frozenset(s)).to_dict()
    lib_sets = {k: set(v) for k, v in lib_sets.items()}
    np_keys = set(pd.read_parquet(IN / "yangkuangou__coconut-2026-10-casmi26-keys" / "coconut_casmi26_keys.parquet", columns=["official_key14"]).official_key14.astype(str))
    np_keys |= set(pd.read_parquet(IN / "qwertykeypadapple__casmi26-lotus-candidates" / "candidates_lotus.parquet", columns=["inchikey14"]).inchikey14.astype(str))
    np_keys |= set(pd.read_parquet(IN / "dmitriigluzdov__casmi26-natural-product-knowledge-table" / "lotus_structure_genus.parquet", columns=["ik14"]).ik14.astype(str))
    flagged_plain = flag_set(lib_sets, np_keys)
    n_e180 = sum(1 for v in lib_sets.values() if "enveda-180" in v)

    a3 = pd.read_parquet("/home/yuma/kg/casmi/work/chain/ans_np3.parquet")
    mpx = dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool)))
    R = H.ROOT / "own"
    res = dict(tag=tag, flagged=len(flagged_plain), e180_keys=n_e180, sets={})
    for s in sets:
        ans = answers_of(s)
        mols = sorted(ans)
        sub = pd.read_csv(R / f"{tag}@{s}" / "submission.csv")
        sub["molecule_id"] = sub.molecule_id.astype(str)
        smi = dict(zip(sub.molecule_id, sub.smiles.astype(str)))
        lists = E.key_lists(R / f"{tag}@{s}" / "submission.csv", mols)
        d, changed, new1, lost1, won1, ans_flag, top1_flag, n = [], 0, 0, 0, 0, 0, 0, 0
        for m in mols:
            if s == "np3" and mpx.get(m, False):
                continue
            keys = lists.get(m, [])
            sm = [x for x in smi.get(m, "").split(";") if x][: len(keys)]
            # metric keys from sameenv; plain keys to look the structure up in train / NP tables
            plain = []
            for x in sm:
                mol = Chem.MolFromSmiles(x)
                plain.append(MolToInchiKey(mol)[:14] if mol is not None else "")
            fl = {k for k, p in zip(keys, plain) if (p in flagged_plain or k in flagged_plain) and k not in np_keys}
            new = move_to_end(keys, fl)
            a = ans[m]
            r0, r1 = rr(keys, a), rr(new, a)
            n += 1
            d.append(r1 - r0)
            changed += new != keys
            if keys and new and keys[0] != new[0]:
                new1 += 1
                lost1 += keys[0] == a
                won1 += new[0] == a
            ans_flag += a in fl
            top1_flag += bool(keys) and keys[0] in fl
        d = np.array(d)
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        res["sets"][s] = dict(
            n=n,
            d=round(float(d.mean()), 4),
            se=round(float(se), 4),
            lists_changed=int(changed),
            new_rank1=int(new1),
            rank1_won=int(won1),
            rank1_lost=int(lost1),
            answer_flagged=int(ans_flag),
            rank1_flagged=int(top1_flag),
        )
        print(s, res["sets"][s])
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
