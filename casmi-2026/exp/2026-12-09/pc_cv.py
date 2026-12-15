"""12-09 H-PCLOUD (PLAN.md): re-rank the chain's final 25 with the point-cloud forward model (tools/pcfwd.py); CV on the four clean
sets with the ISDB rule (exp/2026-12-09/isdb_cv.py).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/pc_cv.py answers KEYS.json [SETS=np2b2f,np3,nk2f,nkf]     answer keys of the sets (kept out of training)
    python exp/2026-12-09/pc_cv.py score OUT.json TAGS=pc_radius,pc_full,pc_bond [CHAINS=s531snap,n523snap] [SETS=...] [DEV=cuda]
Registered rule (PLAN.md H-PCLOUD, before any number): for each molecule and each listed candidate, the cosine between the model's
prediction under each of the molecule's query spectra (its adduct, mode, instrument, collision energy, precursor) and that query (top
64 peaks, sqrt, L2, 0.2 Da bins), best over the queries. New score = -log(rank) + w * (cos - median cos of the list's candidates
with a cloud); candidates without a cloud get 0; lists with fewer than 2 such candidates are left alone. The arm (TAGS) and w from
{0.5, 1, 2, 4, 8} are chosen on the tune half of the first chain (md5 parity of the answer key); the hold half is read once; SE by
a molecule bootstrap (2,000). Adopt for a Public check if the first chain's hold d >= SE and the last chain's hold d >= 0.
Read only: per arm, the hold at the arm's own tune-best w (the paper's r ablation); the share of pairs (answer, a same-formula
candidate ranked above it) where the answer's cosine is higher (FIORA 42-54 %, EXP-159); the model-only MRR.
Tests: tests/test_pc_cv.py."""

import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from isdb_cv import WS, half, rerank, summarise
from extlib_sim import IN, rr
import pcfwd as P
from specs import top_peaks

TOP = 25


def smiles_lists(path, ids, top=TOP):
    """Return {molecule: [SMILES]} of a submission, parsed as the keys child (casmi.allnb.keys_job) parses it."""
    csv.field_size_limit(1 << 20)
    out = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = csv.reader(f)
        head = next(rows, [])
        if not {"molecule_id", "smiles"} <= set(head):
            return out
        m_at, s_at = head.index("molecule_id"), head.index("smiles")
        for row in rows:
            if len(row) <= max(m_at, s_at):
                continue
            m = row[m_at]
            if m not in ids or m in out:
                continue
            gs = [x.strip() for x in row[s_at][:200_000].split(";")[:top]]
            out[m] = [x for x in gs if x]
    return out


def queries_of_test(test):
    """Return {molecule: [(mz, it, prec, adduct id, mode, instr, ce)]}, peaks prepared as the training spectra (specs.top_peaks)."""
    out = {}
    fam = P.instr_family(test.instrument_type.tolist())
    for j, r in enumerate(test.itertuples(index=False)):
        prec = float(r.precursor_mz)
        mz, it = top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, prec, 64)
        a = P.ADDUCT_LIST.index(r.adduct) if r.adduct in P.ADDUCT_LIST else -1
        mode = 1 if "neg" in str(r.ionization_mode).lower() else 0
        ces = [float(x) for x in (r.collision_energy_ev if r.collision_energy_ev is not None else []) if x is not None]
        ce = float(np.mean(ces)) if ces else float("nan")
        out.setdefault(str(r.molecule_id), []).append((mz, it, prec, a, mode, int(fam[j]), ce))
    return out


def candidate_cos(mols, lists, queries, clouds, pred):
    """Return {molecule: {SMILES: best cosine over the molecule's queries}} for the candidates with a cloud."""
    items = []
    for m in mols:
        for s in dict.fromkeys(lists.get(m, [])):
            if clouds.get(s) is not None:
                items += [(m, s, q) for q in range(len(queries[m]))]
    if not items:
        return {}
    cos = pred([clouds[s] for _, s, _ in items], [queries[m][q] for m, _, q in items])
    out = {}
    for (m, s, _), c in zip(items, cos, strict=True):
        d = out.setdefault(m, {})
        d[s] = max(d.get(s, -1.0), float(c))
    return out


def key_cos(keys, smiles, cos):
    """Return {key: cosine} of a list (the best over SMILES sharing a key; None keys and missing clouds skipped)."""
    out = {}
    for k, s in zip(keys, smiles, strict=True):
        if k is not None and s in cos:
            out[k] = max(out.get(k, -1.0), cos[s])
    return out


def summarise_arms(df, arms, chains, sets):
    """Return the tables, the registered choice (arm and w on the first chain's tune half) and the verdict."""
    res = dict(arms={}, chains=chains, sets=sets)
    for arm in arms:
        ra = {}
        for c in chains:
            x = df[(df.arm == arm) & (df.chain == c)]
            tune, hold = x[x.half == 0], x[x.half == 1]
            tab = {str(w): dict(tune=summarise(tune[f"d_{w}"]), hold=summarise(hold[f"d_{w}"]), moves=int(x[f"move_{w}"].sum()))
                   for w in WS}
            wb = max(WS, key=lambda w: tab[str(w)]["tune"]["d"])
            ra[c] = dict(table=tab, w_tune=wb, hold=tab[str(wb)]["hold"], base_mrr=float(x.base.mean()) if len(x) else 0.0,
                         hold_per_set={s: summarise(hold[hold.set == s][f"d_{wb}"]) for s in sets})
        res["arms"][arm] = ra
    first, last = chains[0], chains[-1]
    arm, w = max(((a, w) for a in arms for w in WS), key=lambda t: res["arms"][t[0]][first]["table"][str(t[1])]["tune"]["d"])
    chosen = {c: res["arms"][arm][c]["table"][str(w)]["hold"] for c in chains}
    res["choice"] = dict(arm=arm, w=w, hold=chosen)
    ok = chosen[first]["d"] >= chosen[first]["se"] and chosen[last]["d"] >= 0
    res["verdict"] = "adopt for a Public check" if ok else "reject"
    return res


def pair_share(rows):
    """Share of (answer, same-formula candidate above it) pairs where the answer's cosine is higher (ties count half)."""
    win = n = 0.0
    for r in rows:
        for c in r.get("pairs", []):
            n += 1
            win += 1.0 if r["ans_cos"] > c else 0.5 if r["ans_cos"] == c else 0.0
    return dict(pairs=int(n), share=win / n if n else float("nan"))


def formula(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return CalcMolFormula(m) if m is not None else None


def main():
    """Run a command."""
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    import allnb_hold as H  # noqa: PLC0415

    cmd, out_path = sys.argv[1], Path(sys.argv[2])
    opt = dict(a.split("=", 1) for a in sys.argv[3:])
    sets = opt.get("SETS", "np2b2f,np3,nk2f,nkf").split(",")
    if cmd == "answers":
        keys = sorted({k for s in sets for k in H.answers(s).values()})
        out_path.write_text(json.dumps(keys))
        print("answer keys", len(keys), flush=True)
        return 0
    import sameenv as E  # noqa: PLC0415
    import torch  # noqa: PLC0415

    chains = opt.get("CHAINS", "s531snap,n523snap").split(",")
    arms = opt["TAGS"].split(",")
    dev = opt.get("DEV", "cuda" if torch.cuda.is_available() else "cpu")
    data, allsmi = {}, set()
    for s in sets:
        q = queries_of_test(pd.read_parquet(IN / f"{s}_comp/test.parquet"))
        ans = H.answers(s)
        mols = sorted(m for m in q if m in ans)
        lists = {}
        for c in chains:
            path = E.sources(s)[c]
            keys, smi = E.key_lists(path, mols), smiles_lists(path, set(mols))
            lists[c] = {m: (keys[m][:TOP], smi[m][:TOP]) for m in mols
                        if m in keys and m in smi and len(keys[m]) == len(smi[m])}
            allsmi |= {x for _, g in lists[c].values() for x in g}
            print(s, c, "lists", len(lists[c]), "of", len(mols), flush=True)
        data[s] = (q, ans, mols, lists)
    allsmi = sorted(allsmi)
    with mp.get_context("spawn").Pool(16) as pool:
        clouds = dict(zip(allsmi, pool.map(P.cloud, allsmi, chunksize=32), strict=True))
        forms = dict(zip(allsmi, pool.map(formula, allsmi, chunksize=64), strict=True))
    print("candidates", len(allsmi), "with a cloud", sum(v is not None for v in clouds.values()), flush=True)
    rows, extra, store = [], {}, {}
    for arm in arms:
        model = P.load_model(f"{P.D}/pc/{arm}/model.pt", dev)
        pred = lambda cl, qs: P.predict_cos(model, cl, qs, dev=dev, bs=256)  # noqa: E731
        pairs_rows, mo = [], []
        for s in sets:
            q, ans, mols, lists = data[s]
            union = {m: [x for c in chains for x in lists[c].get(m, ([], []))[1]] for m in mols}
            cos = candidate_cos(mols, union, q, clouds, pred)
            store.setdefault(arm, {})[s] = cos  # kept for later read-only analyses (arm ensembles, the ISDB order)
            for c in chains:
                for m in mols:
                    if m not in lists[c]:
                        continue
                    keys, smi = lists[c][m]
                    kc = key_cos(keys, smi, cos.get(m, {}))
                    a = ans[m]
                    base = rr(keys, a)
                    r = dict(arm=arm, set=s, chain=c, mol=m, half=half(a), base=base, n_cos=len(kc))
                    for w in WS:
                        new = rerank(keys, kc, w, "median")
                        r[f"d_{w}"] = rr(new, a) - base
                        r[f"move_{w}"] = bool(new[:1] != keys[:1])
                    rows.append(r)
                    if c == chains[0] and a in kc:
                        at = keys.index(a)
                        fa = forms.get(smi[at])
                        pairs_rows.append(dict(ans_cos=kc[a], pairs=[kc[k] for k, x in zip(keys[:at], smi[:at], strict=True)
                                                                     if k in kc and k != a and forms.get(x) == fa]))
                        o = sorted(kc, key=lambda k: -kc[k])
                        mo.append(1.0 / (o.index(a) + 1))
        extra[arm] = dict(pair_share=pair_share(pairs_rows), model_only_mrr=float(np.mean(mo)) if mo else float("nan"),
                          n_model_only=len(mo))
        print(arm, json.dumps(extra[arm]), flush=True)
        del model
    df = pd.DataFrame(rows)
    df.to_parquet(str(out_path) + ".rows.parquet")  # 12-11 H-PCU: per-molecule rows (exp/2026-12-11/pc_u.py reads them)
    res = summarise_arms(df, arms, chains, sets)
    res["read_only"] = extra
    res["note"] = "H-PCLOUD registered 12-09 (PLAN.md)"
    for arm in arms:
        for c in chains:
            h = res["arms"][arm][c]
            print("%-10s %-9s base %.4f | w=%s hold d %+.4f ± %.4f (up %d, down %d, n %d)" % (
                arm, c, h["base_mrr"], h["w_tune"], h["hold"]["d"], h["hold"]["se"], h["hold"]["up"], h["hold"]["down"],
                h["hold"]["n"]), flush=True)
    ch = res["choice"]
    print("choice (tune of %s): arm %s w %s | hold %s | verdict: %s" % (
        chains[0], ch["arm"], ch["w"], {c: "%+.4f ± %.4f" % (v["d"], v["se"]) for c, v in ch["hold"].items()}, res["verdict"]),
        flush=True)
    out_path.write_text(json.dumps(res, indent=1))
    import gzip  # noqa: PLC0415

    with gzip.open(str(out_path) + ".cos.json.gz", "wt") as f:
        json.dump(store, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
