"""11-16 H-FT (PLAN.md): the work directory for tools/fpft.py = 128 peaks (work_p128) + the public 10,226-bit fingerprint (work_p10k) + the
number of collision energies (exp/2026-11-16/prep_cen.py). Copies only. Run: python3 exp/2026-11-16/build_ft_work.py OUT"""

import os, shutil, sys

K = "/home/yuma/kg/casmi"
out = sys.argv[1]
for d in ("cv", "pool"):
    os.makedirs(f"{out}/{d}", exist_ok=True)
for src, files in (
    (f"{K}/work_p128", ["specs64.npz", "cv/queries_C.npz"]),
    (
        f"{K}/work",
        [
            "train_meta.npz",
            "structs.parquet",
            "cv/queries_A.parquet",
            "cv/queries_B.parquet",
            "cv/structs_C.parquet",
            "train_cen.npy",
            "cv/queries_C_cen.npy",
        ],
    ),
    (
        f"{K}/work_p10k",
        ["fp_morgan2.npy", "cv/fp_C_morgan2.npy", "pool/db_v2.npz"],
    ),
):
    for f in files:
        shutil.copyfile(f"{src}/{f}", f"{out}/{f}")
print("ft_work:", sorted(os.listdir(out)), sorted(os.listdir(out + "/cv")))
