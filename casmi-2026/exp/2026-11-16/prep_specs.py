"""11-16: every train spectrum -> its top-64 peaks (after dropping peaks above precursor + 2 Da and below 0.1% of the base peak), sqrt
intensities, L2-normalised; padded arrays, file order = train.parquet's rows. Output /home/yuma/kg/casmi/work/specs64.npz
(mz, it: float32 [N, 64]; prec, ce_mean: float32 [N]; npk: int16 [N]). Run: tools/dock.sh run python exp/2026-11-16/prep_specs.py"""

import sys, time, numpy as np, pyarrow.parquet as pq

sys.path.insert(0, "tools")
from specs import top_peaks

D = "/home/yuma/kg/casmi"
K = 64
pf = pq.ParquetFile(f"{D}/data/train.parquet")
N = pf.metadata.num_rows
MZ = np.zeros((N, K), np.float32)
IT = np.zeros((N, K), np.float32)
PR = np.zeros(N, np.float32)
CE = np.full(N, np.nan, np.float32)
NP = np.zeros(N, np.int16)
i0 = 0
t0 = time.time()
for g in range(pf.metadata.num_row_groups):
    tb = pf.read_row_group(
        g,
        columns=[
            "ms2_mzs",
            "ms2_normalized_intensities",
            "precursor_mz",
            "collision_energy_ev",
        ],
    )
    mzs = tb.column("ms2_mzs").to_pylist()
    its = tb.column("ms2_normalized_intensities").to_pylist()
    pr = tb.column("precursor_mz").to_numpy(zero_copy_only=False)
    ces = tb.column("collision_energy_ev").to_pylist()
    for j in range(len(mzs)):
        m, w = top_peaks(mzs[j], its[j], pr[j], K)
        n = len(m)
        MZ[i0 + j, :n] = m
        IT[i0 + j, :n] = w
        NP[i0 + j] = n
        if ces[j]:
            CE[i0 + j] = float(np.mean(ces[j]))
    PR[i0 : i0 + len(mzs)] = pr
    i0 += len(mzs)
    print(f"group {g}: {i0}/{N} rows, {time.time() - t0:.0f} s", flush=True)
np.savez(f"{D}/work/specs64.npz", mz=MZ, it=IT, prec=PR, ce_mean=CE, npk=NP)
print(
    "empty spectra:",
    int((NP == 0).sum()),
    "| peaks per spectrum mean",
    float(NP.mean()),
)
