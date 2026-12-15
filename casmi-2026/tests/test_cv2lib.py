"""11-27 Trust CV v3 (2c): exp/2026-11-27/cv2lib.py drops the A2 + C3 answer structures from copies of MassBank and GNPS-full, keeps A1, and
never writes through the hard links to the originals."""

import importlib.util, os
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem

R = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "cv2lib", R / "exp/2026-11-27/cv2lib.py"
)
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


def ik(s):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(s))


def test_drops_a2_and_c3_keeps_a1_and_the_originals(tmp_path):
    a1, a2, c3, other = "CCO", "CC(=O)O", "c1ccccc1O", "CCCC"
    ans = tmp_path / "ans.parquet"
    pd.DataFrame(
        dict(
            molecule_id=["m1", "m2", "m3"],
            smiles=[a1, a2, c3],
            set=["A1", "A2", "C3"],
            ik14c=[ik(s)[:14] for s in (a1, a2, c3)],
        )
    ).to_parquet(ans)
    inn = tmp_path / "in"
    mb = inn / L.MB
    gn = inn / L.GN
    mb.mkdir(parents=True)
    gn.mkdir(parents=True)
    rows = [ik(s) for s in (a1, a2, a2, c3, other)]
    pd.DataFrame(dict(inchikey=rows, x=range(5))).to_parquet(
        mb / "spectra.parquet"
    )
    pd.DataFrame(dict(inchikey=rows[:2])).to_parquet(
        mb / "structures_with_fingerprints.parquet"
    )
    pd.DataFrame(dict(inchikey=rows)).to_csv(
        mb / "spectra_preview.csv", index=False
    )
    pd.DataFrame(dict(inchikey14=[r[:14] for r in rows])).to_parquet(
        gn / "ext_meta.parquet"
    )
    np.save(gn / "ext_mz.npy", np.arange(5.0))
    np.save(gn / "ext_in.npy", np.arange(5.0) * 10)
    L.main(["--answers", str(ans), "--tag", "t1", "--base", str(tmp_path)])
    s = pd.read_parquet(inn / f"{L.MB}_t1/spectra.parquet")
    assert s.x.tolist() == [0, 4]
    assert (
        len(
            pd.read_parquet(
                inn / f"{L.MB}_t1/structures_with_fingerprints.parquet"
            )
        )
        == 1
    )
    assert len(pd.read_csv(inn / f"{L.MB}_t1/spectra_preview.csv")) == 2
    assert np.load(inn / f"{L.GN}_t1/ext_mz.npy").tolist() == [
        0.0,
        4.0,
    ] and np.load(inn / f"{L.GN}_t1/ext_in.npy").tolist() == [0.0, 40.0]
    assert len(pd.read_parquet(inn / f"{L.GN}_t1/ext_meta.parquet")) == 2
    assert len(pd.read_parquet(mb / "spectra.parquet")) == 5 and np.load(
        gn / "ext_mz.npy"
    ).tolist() == [0, 1, 2, 3, 4]  # originals intact
    assert (inn / f"{L.GN}_t1/CV2LIB_BUILT").exists()
