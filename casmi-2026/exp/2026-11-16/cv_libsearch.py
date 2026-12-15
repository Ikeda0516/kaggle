"""11-16: Trust CV v1 (PLAN.md) of the plain library search (tools/libsearch.py) - a check that the CV machinery works and a floor for
the class-1 scene; not a submission candidate. Query sets A (np-examples) and B (Q-TOF), scenes S1 (the query spectra leave the library) and
S2 (the query structures leave the library, stay in the structure DB). Positive-mode precursors corrected by -0.000548 Da (host, D 748882).
Per-molecule reciprocal ranks -> oof/libsearch_v0_<set>_<scene>.parquet; MRR, hit@1, hit@25, molecule-bootstrap SE -> stdout.
Run: tools/dock.sh run python exp/2026-11-16/cv_libsearch.py [sets] [scenes]"""

import sys, time, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool

sys.path.insert(0, "tools")
import libsearch as LS, cv_queries as cq

D = "/home/yuma/kg/casmi"
MCORR = 0.000548
Z = np.load(f"{D}/work/specs64.npz")
MZ, IT, PREC = Z["mz"], Z["it"], Z["prec"]
meta = pd.read_parquet(f"{D}/work/cv/meta.parquet")
ion = (
    pq.read_table(f"{D}/data/train.parquet", columns=["ionization_mode"])
    .column(0)
    .to_numpy(zero_copy_only=False)
)
mode = (ion == "negative").astype(np.int8)
st = pd.read_parquet(f"{D}/work/structs.parquet")
sidx = pd.Series(np.arange(len(st)), index=st.ik14c)
spec_struct = sidx.loc[meta.ik14c].values
LIB = LS.Library(st.mass.values, spec_struct, mode, MZ, IT)
G = {}


def one(args):
    mol, rows, key = args
    spectra = []
    for r in rows:
        p = float(PREC[r]) - (MCORR if mode[r] == 0 else 0.0)
        spectra.append((MZ[r], IT[r], p, meta.adduct.iat[r], int(mode[r])))
    ranked = LS.rank_molecule(LIB, spectra, G["mask"])
    keys = st.ik14c.values[ranked]
    hit = np.where(keys == key)[0]
    return mol, (1.0 / (hit[0] + 1) if len(hit) else 0.0), len(ranked)


def boot_se(rr, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(rr)
    return float(
        np.std([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    )


if __name__ == "__main__":
    sets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "B"]
    scenes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["S1", "S2"]
    for s in sets:
        q = pd.read_parquet(f"{D}/work/cv/queries_{s}.parquet")
        jobs = [(m, g.row.values, g.ik14c.iat[0]) for m, g in q.groupby("mol")]
        for sc in scenes:
            G["mask"] = cq.library_mask(meta, q, sc).values
            t0 = time.time()
            with Pool(14) as p:
                res = p.map(one, jobs, chunksize=8)
            df = pd.DataFrame(res, columns=["mol", "rr", "n_ranked"])
            df.to_parquet(f"oof/libsearch_v0_{s}_{sc}.parquet", index=False)
            print(
                f"{s}-{sc}: {len(df)} molecules | MRR {df.rr.mean():.4f} (SE {boot_se(df.rr):.4f}) | hit@1 {(df.rr == 1).mean():.3f} | "
                f"hit@25 {(df.rr > 0).mean():.3f} | {time.time() - t0:.0f} s",
                flush=True,
            )
