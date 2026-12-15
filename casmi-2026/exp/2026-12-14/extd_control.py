"""12-13 Task 2: a positive control of the Source D cell (tools/extd.py): spectra of Source D itself, disturbed, as the hidden test.
  tools/dock.sh run python exp/2026-12-14/extd_control.py        expected: nearly every molecule is found and goes to rank 1
Kinds: 'exact' (m/z jitter 2 mDa, precursor 2 ppm, intensity noise 20 %), 'noisy' (a third of the peaks gone, 20 % noise peaks, noise 50 %),
'two adducts' (exact, only spectra that ARE [M-2H2O+H]+ or [M-H2O-H]-: the table lacked both until 12-13 22:00)."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

sys.path.insert(0, "tools")
import extd  # noqa: E402

if "OLD" in __import__("os").environ:  # the cell before 12-13 22:00
    extd.ADDUCT_DELTA.pop("[M-2H2O+H]+")
    extd.ADDUCT_DELTA.pop("[M-H2O-H]-")

RDLogger.DisableLog("rdApp.*")
D = Path("/home/yuma/kg/casmi/work/extd_upload")
AD = {"positive": {"[M+H]+": 1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M+NH4]+": 18.033823, "[M-H2O+H]+": -17.003289, "[M-2H2O+H]+": -35.01385},
      "negative": {"[M-H]-": -1.007276, "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969402, "[M-H2O-H]-": -19.01784}}


def main():
    rng = np.random.default_rng(0)
    meta = pd.read_parquet(D / "extd_meta.parquet")
    print(len(meta), list(meta.columns))
    print(meta.ionization_mode.value_counts(dropna=False).to_dict())
    off, mz, it = (np.load(D / f"extd_{x}.npy") for x in ("offsets", "mz", "in"))
    npk = np.diff(off)
    ok = np.flatnonzero((npk >= 6) & meta.precursor_mz.between(150, 1180).to_numpy())
    print("spectra with >= 6 peaks and the test's mass range", len(ok), "| with < 4 peaks (can never match)", int((npk < 4).sum()))
    for kind in (sys.argv[1:] or ("exact", "noisy", "two adducts")):
        rows, sub, want, skipped = [], [], {}, 0
        pick = ok if kind != "two adducts" else np.flatnonzero(meta.adduct.astype(str).str.contains("2H2O|H2O-H").to_numpy() & (npk >= 6))
        for i in rng.permutation(pick):
            if len(want) >= 400:
                break
            r = meta.iloc[i]
            m = Chem.MolFromSmiles(r.smiles)
            if m is None:
                skipped += 1
                continue
            w = CalcExactMolWt(m)
            mode = "positive" if r.ionization_mode == "positive" else "negative"
            a, dm = min(((a, abs(r.precursor_mz - w - d)) for a, d in AD[mode].items()), key=lambda t: t[1])
            if dm > 0.01 or (kind == "two adducts" and a not in ("[M-2H2O+H]+", "[M-H2O-H]-")):
                skipped += 1
                continue
            p, q = mz[off[i]:off[i + 1]].astype(float), it[off[i]:off[i + 1]].astype(float)
            s = 0.2
            if kind == "noisy":
                keep = rng.random(len(p)) > 1 / 3
                p, q, s = p[keep], q[keep], 0.5
                k = max(1, len(p) // 5)
                p, q = np.r_[p, rng.uniform(50, r.precursor_mz, k)], np.r_[q, q.max() * 0.1 * rng.random(k)] if len(q) else q
            if len(p) < 4:
                skipped += 1
                continue
            p = p + rng.normal(0, 0.002, len(p))
            q = np.clip(q * (1 + rng.normal(0, s, len(q))), 1e-4, None)
            o = np.argsort(p)
            mid = f"m{len(want):04d}"
            pm = r.precursor_mz * (1 + rng.normal(0, 2e-6))
            rows.append(dict(molecule_id=mid, spectrum_id=mid + "a", ms2_mzs=p[o], ms2_normalized_intensities=q[o] / q.max(), precursor_mz=pm, adduct=a, ionization_mode=mode))
            want[mid] = r.smiles
            sub.append((mid, "CCO;CCC;CCN"))
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "in/enveda-casmi26-molecule-id-mass-spectra").mkdir(parents=True)
            (t / "in/d").mkdir()
            (t / "w").mkdir()
            pd.DataFrame(rows).to_parquet(t / "in/enveda-casmi26-molecule-id-mass-spectra/test.parquet")
            for f in D.iterdir():
                (t / "in/d" / f.name).write_bytes(f.read_bytes())
            pd.DataFrame(sub, columns=["molecule_id", "smiles"]).to_csv(t / "w/submission.csv", index=False)
            msg = extd.run(str(t / "w"), str(t / "in"))
            out = pd.read_csv(t / "w/submission.csv").set_index("molecule_id").smiles
        import metric  # noqa: PLC0415

        g = {m: [metric.ik14(x) for x in out[m].split(";")] for m in want}
        k = {m: metric.ik14(s) for m, s in want.items()}
        print(kind, msg, "| the true structure at rank 1:", sum(g[m][0] == k[m] for m in want), "rank 2:", sum(len(g[m]) > 1 and g[m][1] == k[m] for m in want), "of", len(want), "| skipped", skipped, flush=True)


if __name__ == "__main__":
    main()
