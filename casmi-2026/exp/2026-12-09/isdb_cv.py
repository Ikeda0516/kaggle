"""12-09 H-ISDB (PLAN.md): re-rank the chain's final 25 with ISDB-LOTUS in-silico spectra (CFM-ID 4), CV on the four clean sets.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/isdb_cv.py OUT.json [ISDB=path] [CHAINS=s531snap,n523snap] [SETS=np2b2f,np3,nk2f,nkf]
ISDB: isdb_spectra.parquet of the public Kaggle dataset hemantkumarbk/isdb-np-insilico-msms-library (ISDB v5.0.0 on LOTUS, CC BY 4.0;
untrusted data, read as columns only). One summed-energy spectrum per structure and polarity, [M+H]+ / [M-H]- only, keyed by
inchikey14 and inchikey_file (the union is used).
Registered rule (PLAN.md H-ISDB, before any number): for each molecule, the cosine (the chain's Stage 7 computation, 0.015 Da, at
least 2 pairs) between its same-polarity query spectra and each listed candidate's ISDB spectra, best over the pairs. New score =
-log(rank) + w * (cos - median cos of the list's candidates with a spectrum); candidates without a spectrum get 0 ("median", the
main form) or count as cosine 0 ("zero", reported only). Lists with fewer than 2 candidates with a spectrum are left alone. w from
{0.5, 1, 2, 4, 8} on the tune half (md5 parity of the answer key), read on the hold half; SE by a molecule bootstrap (2,000).
Tests: tests/test_isdb_cv.py.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from extlib_sim import IN, calc_cosine, queries_of, rr

WS = (0.5, 1.0, 2.0, 4.0, 8.0)
ISDB = Path("/home/yuma/kg/casmi/work/endgame/isdb/isdb_spectra.parquet")
MIN_PAIRS = 2


def half(key):
    """Return 0 (tune) or 1 (hold) from the md5 parity of a structure key."""
    return int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2


def rerank(keys, cos, w, neutral="median"):
    """Return keys re-ordered by -log(rank) + w * (cos - median); cos holds the candidates with a spectrum."""
    keys = list(keys)
    present = [cos[k] for k in keys if k in cos]
    if len(present) < 2 or w == 0:
        return keys
    med = float(np.median(present))
    miss = 0.0 if neutral == "median" else w * (0.0 - med)

    def score(i):
        k = keys[i]
        return -np.log(i + 1.0) + (w * (cos[k] - med) if k in cos else miss)

    order = sorted(range(len(keys)), key=lambda i: (-score(i), i))
    return [keys[i] for i in order]


def best_cos(queries, specs, min_pairs=MIN_PAIRS):
    """Return the best cosine between the queries and the spectra {mode: [(mz, it)]} of the same polarity (0 if none)."""
    best = 0.0
    for q in queries:
        for m, i in specs.get(q["mode"], ()):
            c, n = calc_cosine(q["mz"], q["it"], m, i)
            if n >= min_pairs and c > best:
                best = c
    return best


def boot_se(x, n=2000, seed=0):
    """Return the bootstrap SE of the mean of x."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    return float(x[idx].mean(axis=1).std(ddof=1))


def load_isdb(path, need):
    """Return {key14: {mode: [(mz, it)]}} for the keys in need (inchikey14 or the first block of inchikey_file)."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    t = pq.read_table(path, columns=["inchikey14", "inchikey_file", "polarity", "mz", "intensity"])
    k14 = t.column("inchikey14").to_pylist()
    kf = [None if x is None else str(x)[:14] for x in t.column("inchikey_file").to_pylist()]
    need = set(need)
    rows = [r for r in range(len(k14)) if k14[r] in need or kf[r] in need]
    sub = t.take(rows)
    pol = sub.column("polarity").to_pylist()
    mz = sub.column("mz").to_pylist()
    it = sub.column("intensity").to_pylist()
    out = {}
    for j, r in enumerate(rows):
        mode = 1 if str(pol[j]).lower().startswith("pos") else -1
        m = np.asarray(mz[j], dtype=np.float64)
        i = np.asarray(it[j], dtype=np.float64)
        ok = (m > 0) & (i > 0)
        o = np.argsort(m[ok])
        spec = (m[ok][o], i[ok][o])
        for k in {k14[r], kf[r]} & need:
            out.setdefault(k, {}).setdefault(mode, []).append(spec)
    return out


def summarise(d):
    """Return mean, SE, up, down of the per-molecule differences."""
    x = np.asarray(d, dtype=np.float64)
    return dict(n=len(x), d=float(x.mean()) if len(x) else 0.0, se=boot_se(x) if len(x) > 1 else float("nan"),
                up=int((x > 0).sum()), down=int((x < 0).sum()))


def main():
    """Run the registered CV and write the report."""
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415

    out_path = Path(sys.argv[1])
    opt = dict(a.split("=", 1) for a in sys.argv[2:])
    chains = opt.get("CHAINS", "s531snap,n523snap").split(",")
    sets = opt.get("SETS", "np2b2f,np3,nk2f,nkf").split(",")
    path = Path(opt.get("ISDB", str(ISDB)))
    data, need = {}, set()
    for s in sets:
        q = queries_of(pd.read_parquet(IN / f"{s}_comp/test.parquet"))
        ans = H.answers(s)
        mols = sorted(m for m in q if m in ans)
        lists = {c: E.key_lists(E.sources(s)[c], mols) for c in chains}
        data[s] = (q, ans, mols, lists)
        need |= set(ans[m] for m in mols)
        for c in chains:
            for m in mols:
                need |= set((lists[c].get(m) or [])[:25])
    isdb = load_isdb(path, need)
    print("ISDB keys found", len(isdb), "of", len(need), flush=True)
    rows = []  # one row per (set, chain, molecule)
    cov = {}
    for s in sets:
        q, ans, mols, lists = data[s]
        cache = {}
        cov[s] = dict(molecules=len(mols), answers_in_isdb=sum(ans[m] in isdb for m in mols))
        for c in chains:
            n_lists2 = 0
            for m in mols:
                keys = (lists[c].get(m) or [])[:25]
                cos = {}
                for k in keys:
                    if k in isdb:
                        if (m, k) not in cache:
                            cache[(m, k)] = best_cos(q[m], isdb[k])
                        cos[k] = cache[(m, k)]
                n_lists2 += len(cos) >= 2
                a = ans[m]
                base = rr(keys, a)
                r = dict(set=s, chain=c, mol=m, half=half(a), base=base, ans_in_isdb=a in isdb, n_isdb=len(cos),
                         ans_cos=cos.get(a))
                for nt in ("median", "zero"):
                    for w in WS:
                        new = rerank(keys, cos, w, nt)
                        r[f"{nt}_{w}"] = rr(new, a) - base
                        r[f"{nt}_{w}_move"] = bool(new[:1] != keys[:1])
                rows.append(r)
            cov[s][f"{c}_lists_with_2"] = n_lists2
        print(s, json.dumps(cov[s]), flush=True)
    df = pd.DataFrame(rows)
    res = dict(coverage=cov, chains={}, note="H-ISDB registered 12-09 09:40 (PLAN.md)")
    tot = sum(v["molecules"] for v in cov.values())
    res["answers_in_isdb_share"] = sum(v["answers_in_isdb"] for v in cov.values()) / max(tot, 1)
    for c in chains:
        x = df[df.chain == c]
        tune, hold = x[x.half == 0], x[x.half == 1]
        rc = {}
        for nt in ("median", "zero"):
            tab = {str(w): dict(tune=summarise(tune[f"{nt}_{w}"]), hold=summarise(hold[f"{nt}_{w}"]),
                                moves=int(x[f"{nt}_{w}_move"].sum())) for w in WS}
            wbest = max(WS, key=lambda w: tab[str(w)]["tune"]["d"])
            per_set = {s: summarise(hold[hold.set == s][f"{nt}_{wbest}"]) for s in sets}
            rc[nt] = dict(table=tab, w_tune=wbest, hold=tab[str(wbest)]["hold"], hold_per_set=per_set)
        rc["base_mrr"] = float(x.base.mean())
        res["chains"][c] = rc
        h = rc["median"]["hold"]
        print("%-9s base MRR %.4f | main w=%s hold d %+.4f ± %.4f (up %d, down %d, n %d) | zero w=%s hold d %+.4f ± %.4f" % (
            c, rc["base_mrr"], rc["median"]["w_tune"], h["d"], h["se"], h["up"], h["down"], h["n"],
            rc["zero"]["w_tune"], rc["zero"]["hold"]["d"], rc["zero"]["hold"]["se"]), flush=True)
    s5, n5 = res["chains"][chains[0]]["median"]["hold"], res["chains"][chains[-1]]["median"]["hold"]
    res["verdict"] = ("adopt for a Public check" if res["answers_in_isdb_share"] >= 0.05 and s5["d"] >= s5["se"] and n5["d"] >= 0
                      else "reject")
    print("answers in ISDB %.3f | verdict: %s" % (res["answers_in_isdb_share"], res["verdict"]), flush=True)
    out_path.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
