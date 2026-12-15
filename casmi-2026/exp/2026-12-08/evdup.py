"""12-08 H-EV250 (PLAN.md): how easy is ev250's class 1? The best cosine of each query against the library copy's spectra of the same
structure (other libraries), and whether a query has an exact copy there (the same spectrum filed in another library).

usage (DL-BoxII): python exp/2026-12-08/evdup.py OUT.json
The library copy is $B/in/ev250_comp/train.parquet (train without the 1,184 query rows), the queries the original enveda-np-examples
rows of $B/in/comp_full/train.parquet (raw m/z, before the test's correction). Cosine: peaks binned at 0.01 Da, intensities^0.5,
peaks below the precursor - 0.5 Da, only library rows of the same ionization mode. Read beside the hidden test: its class 1 are
new timsTOF measurements, so a query with a library copy at cosine >= 0.99 is easier than the test's class 1.
"""

import json
import sys

import numpy as np
import pyarrow.parquet as pq

B = "/var/tmp/casmi_base/in"
COLS = ["ingest_lib", "inchikey14", "ionization_mode", "instrument_type", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


def vec(mzs, its, prec, width=0.01):
    """Return {bin: weight} of a spectrum (sqrt intensities, peaks below precursor - 0.5 Da), unit length."""
    out = {}
    for m, i in zip(mzs, its, strict=True):
        if m < prec - 0.5 and i > 0:
            k = int(round(m / width))
            out[k] = out.get(k, 0.0) + float(i) ** 0.5
    n = sum(v * v for v in out.values()) ** 0.5
    return {k: v / n for k, v in out.items()} if n > 0 else {}


def cosine(a, b):
    """Return the dot product of two unit sparse vectors."""
    if len(a) > len(b):
        a, b = b, a
    return float(sum(v * b.get(k, 0.0) for k, v in a.items()))


def summary(best):
    """Return the quantiles and the share of exact copies of a list of best cosines."""
    x = np.asarray(best, float)
    q = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(x) else [float("nan")] * 5
    return dict(n=len(x), q10=float(q[0]), q25=float(q[1]), median=float(q[2]), q75=float(q[3]), q90=float(q[4]),
                ge099=float((x >= 0.99).mean()) if len(x) else float("nan"),
                ge09=float((x >= 0.9).mean()) if len(x) else float("nan"))


def main():
    """Write the numbers."""
    out = sys.argv[1]
    full = pq.read_table(f"{B}/comp_full/train.parquet", columns=COLS, filters=[("ingest_lib", "=", "enveda-np-examples")])
    q = full.to_pandas()
    keys = set(q.inchikey14)
    lib = pq.read_table(f"{B}/ev250_comp/train.parquet", columns=COLS, filters=[("inchikey14", "in", sorted(keys))]).to_pandas()
    lv = {}
    for r in lib.itertuples(index=False):
        lv.setdefault((r.inchikey14, r.ionization_mode), []).append(
            (r.ingest_lib, r.instrument_type, vec(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)))
    best, best_tims, mol_best, libs = [], [], {}, {}
    for r in q.itertuples(index=False):
        v = vec(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        cands = lv.get((r.inchikey14, r.ionization_mode), [])
        cs = [(cosine(v, w), lb, it) for lb, it, w in cands]
        b = max(cs)[0] if cs else 0.0
        bt = max((c for c, _, it in cs if "tims" in str(it).lower()), default=0.0)
        best.append(b)
        best_tims.append(bt)
        mol_best[r.inchikey14] = max(mol_best.get(r.inchikey14, 0.0), b)
        if cs and b >= 0.99:
            lb = max(cs)[1]
            libs[lb] = libs.get(lb, 0) + 1
    res = dict(queries=len(q), structures=len(keys), library_rows=len(lib),
               no_library_spectrum_same_mode=int(sum(1 for r in q.itertuples(index=False)
                                                     if not lv.get((r.inchikey14, r.ionization_mode)))),
               per_query=summary(best), per_query_timstof_only=summary(best_tims),
               per_molecule=summary(list(mol_best.values())), exact_copy_libraries=libs)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
