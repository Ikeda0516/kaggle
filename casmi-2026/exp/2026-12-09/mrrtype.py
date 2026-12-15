"""12-09 H-BOTTLENECK part 2 (PLAN.md): what kind of mistake costs the chain its MRR on the four clean sets.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/mrrtype.py OUT.json [CHAIN=s531snap] [SETS=np2b2f,np3,nk2f,nkf]
Each molecule gets one type (from the chain's final list and the answer):
  hit      the answer is first
  lib      the first is a structure with training spectra (a library structure); the answer is not
  iso      the first has the answer's formula (an isomer) and is not a library structure
  formula  the first has another formula (adduct or formula mistake)
  (empty lists count as formula)
and, for every type, whether the answer is in the 25 (in_list) or not. The loss of a molecule is 1 - RR.
Reported per set and with the v4 weights over all four sets (exp/2026-12-03/allnb_hold.weights): the share of the loss per type,
the answer's rank when present, the Tanimoto similarity of the first to the answer (Morgan r2), and how many isomers of the
answer the list holds. Tests: tests/test_mrrtype.py."""

import json
import sys
from pathlib import Path

import numpy as np

TOP = 25
TYPES = ("hit", "lib", "iso", "formula")


def mol_type(first_key, first_formula, answer_key, answer_formula, library_keys):
    """Type of one molecule from its first candidate (None = empty list)."""
    if first_key is None:
        return "formula"
    if first_key == answer_key:
        return "hit"
    if first_key in library_keys:
        return "lib"
    if first_formula is not None and first_formula == answer_formula:
        return "iso"
    return "formula"


def summarise(rows, weights=None):
    """rows: dicts with type, rr, in_list. Returns the loss per type (weighted mean of 1 - rr, split by type and in_list)."""
    if not rows:
        return {}
    w = np.full(len(rows), 1.0 / len(rows)) if weights is None else np.asarray(weights, dtype=np.float64)
    loss = np.array([1.0 - r["rr"] for r in rows])
    out = dict(n=len(rows), mrr=float((w * np.array([r["rr"] for r in rows])).sum()), loss=float((w * loss).sum()))
    for t in TYPES:
        for inl in (True, False):
            m = np.array([r["type"] == t and r["in_list"] == inl for r in rows])
            name = f"{t}_{'in' if inl else 'out'}"
            out[name] = dict(n=int(m.sum()), share_of_molecules=float(w[m].sum()), loss=float((w * loss)[m].sum()))
    return out


def main():
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    import pandas as pd  # noqa: PLC0415
    from rdkit import Chem, DataStructs  # noqa: PLC0415
    from rdkit.Chem import rdFingerprintGenerator  # noqa: PLC0415
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: PLC0415

    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from casmi import allnb  # noqa: PLC0415

    out_path = Path(sys.argv[1])
    opt = dict(a.split("=", 1) for a in sys.argv[2:])
    chain = opt.get("CHAIN", "s531snap")
    sets = opt.get("SETS", "np2b2f,np3,nk2f,nkf").split(",")
    lib = set(pd.read_parquet(Path.home() / "kg/casmi/work/structs.parquet", columns=["ik14c"]).ik14c)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    memo = {}

    def info(smi):
        if smi not in memo:
            m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
            memo[smi] = (None, None) if m is None else (CalcMolFormula(m), gen.GetFingerprint(m))
        return memo[smi]

    def smiles_of(path, ids):
        d = pd.read_csv(path)
        d["molecule_id"] = d.molecule_id.astype(str)
        d = d[d.molecule_id.isin(ids)]
        return {m: str(s).split(";")[:TOP] for m, s in zip(d.molecule_id, d.smiles, strict=True)}

    rows_all, res = [], {}
    for s in sets:
        a = pd.read_parquet(H.CHAIN / f"{allnb.SETS[s][0]}.parquet")
        ans_smi = {str(m): x for m, x in zip(a.molecule_id, a.smiles, strict=True)}
        ans = H.answers(s)
        mols = sorted(ans)
        path = Path(E.sources(s)[chain])
        keys = E.key_lists(path, mols)
        smis = smiles_of(path, set(mols))
        grp = H.pack_lists(s)[2]
        rows = []
        for m in mols:
            ks, ss = keys.get(m, [])[:TOP], smis.get(m, [])
            rank = next((i + 1 for i, k in enumerate(ks) if k == ans[m]), 0)
            af, afp = info(ans_smi[m])
            f1, fp1 = info(ss[0]) if ss else (None, None)
            t = mol_type(ks[0] if ks else None, f1, ans[m], af, lib)
            n_iso = sum(info(x)[0] == af for x in ss) if af else 0
            sim = float(DataStructs.TanimotoSimilarity(afp, fp1)) if afp is not None and fp1 is not None else None
            rows.append(dict(set=s, mol=m, group=grp.get(m, "N2"), type=t, rank=rank, rr=0.0 if rank == 0 else 1.0 / rank,
                             in_list=rank > 0, sim1=sim, n_iso=n_iso, first_lib=bool(ks and ks[0] in lib)))
        res[s] = summarise(rows)
        res[s]["rank_when_in"] = {t: np.bincount([min(r["rank"], 6) for r in rows if r["type"] == t and r["in_list"]],
                                                 minlength=7).tolist() for t in TYPES}
        res[s]["sim1_median"] = {t: float(np.median([r["sim1"] for r in rows if r["type"] == t and r["sim1"] is not None]))
                                 if any(r["type"] == t and r["sim1"] is not None for r in rows) else None for t in TYPES}
        res[s]["n_iso_median"] = {t: float(np.median([r["n_iso"] for r in rows if r["type"] == t])) if any(r["type"] == t for r in rows)
                                  else None for t in TYPES}
        rows_all += rows
        print(s, json.dumps({k: (v if not isinstance(v, dict) or "n" not in v else (v["n"], round(v["loss"], 4)))
                             for k, v in res[s].items() if k not in ("rank_when_in", "sim1_median", "n_iso_median")}), flush=True)
        print("   rank when in list (1..5, 6+):", res[s]["rank_when_in"], "| sim1 median:", res[s]["sim1_median"],
              "| isomers in list:", res[s]["n_iso_median"], flush=True)
    w, _ = H.weights([(r["set"], r["mol"], r["group"], None) for r in rows_all])
    res["v4_all"] = summarise(rows_all, w)
    print("v4 over all sets:", json.dumps({k: (v if not isinstance(v, dict) else (v["n"], round(v["share_of_molecules"], 3),
                                                                                round(v["loss"], 4)))
                                           for k, v in res["v4_all"].items()}), flush=True)
    out_path.write_text(json.dumps(dict(chain=chain, res=res, rows=rows_all), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
