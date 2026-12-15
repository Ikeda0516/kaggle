#!/usr/bin/env python3
"""H-ICEFT (11-20, PLAN.md): our train spectra -> the ms-pred (coleygroup, 708148c) dataset layout for GLACIER / ICEBERG fine-tuning.

Spec: research/models/20261120_mspred_finetune_spec.md. Rows: timsTOF [M+H]+ spectra of train.parquet with >= min_peaks peaks, whose
structure (inchikey14) is not a CV structure (query sets A and B; C and np2b are not in train); per_struct spectra per structure (random,
seed 0). Written as instrument QTOF (ms-pred drops unknown instruments), collision energy rounded to an integer eV.
  mspred_data.py build --out DIR [--per_struct 1 --min_peaks 3 --max_rows 60000]
      -> DIR/labels.tsv, DIR/spec_files.hdf5 (key "<spec>.ms", SIRIUS .ms text), DIR/splits/split.tsv   (h5py needed: run with the
         ms-pred environment /var/tmp/casmi_base/env_mspred on DL-BoxII)
Tests: tests/test_mspred_data.py."""

import argparse, os, sys
import numpy as np, pandas as pd

K = os.environ.get(
    "MSPRED_K", "/home/yuma/kg/casmi"
)  # DL-BoxII: MSPRED_K=/var/tmp/casmi_mspred


def ms_text(parentmass, ion, ce, mzs, its):
    keep = [(m, i) for m, i in zip(mzs, its) if m <= parentmass + 1 and i > 0]
    # ms-pred's parse_spectra (common/misc_utils.py:1899) groups ">" lines: the first group is metadata, then a non-">" line, then one
    # ">collision <eV>" header per spectrum followed by "mz inten" number pairs (no column-name line)
    return (
        "\n".join(
            [
                f">parentmass {parentmass:.4f}",
                f">ionization {ion}",
                "",
                f">collision {int(round(ce))}",
            ]
            + [f"{m:.4f} {i:.6f}" for m, i in keep]
        )
        + "\n"
        if keep
        else ""
    )


def label_row(spec, smiles, inchikey, formula, ion, ce, precursor):
    return dict(
        dataset="casmi_tims",
        spec=spec,
        ionization=ion,
        formula=formula,
        smiles=smiles,
        inchikey=inchikey,
        instrument="QTOF",
        collision_energies=f"['{int(round(ce))}']",
        precursor=precursor,
    )


def select(df, exclude, per_struct=1, min_peaks=3, seed=0):
    x = df[
        (df.adduct == "[M+H]+")
        & df.instrument_type.astype(str).str.contains("tims")
        & (df.num_peaks >= min_peaks)
        & ~df.inchikey14.isin(exclude)
    ]
    return (
        x.sample(frac=1.0, random_state=seed)
        .groupby("inchikey14", sort=True)
        .head(per_struct)
    )


def split_keys(keys, val=0.05, test=0.02, seed=0):
    ks = sorted(set(keys))
    rng = np.random.default_rng(seed)
    u = rng.random(len(ks))
    return {
        k: ("test" if v < test else "val" if v < test + val else "train")
        for k, v in zip(ks, u)
    }


def build(a):
    import pyarrow.parquet as pq, h5py

    cols = [
        "inchikey14",
        "inchikey",
        "normalized_smiles",
        "molecular_formula",
        "adduct",
        "instrument_type",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "num_peaks",
        "collision_energy_ev",
    ]
    df = pq.read_table(f"{K}/data/train.parquet", columns=cols).to_pandas()
    excl = set()
    for n in ("A", "B"):
        excl |= set(
            pd.read_parquet(f"{K}/work/cv/queries_{n}.parquet")
            .ik14c.astype(str)
            .str[:14]
        )
    s = select(df, excl, a.per_struct, a.min_peaks)
    if len(s) > a.max_rows:
        s = s.sample(a.max_rows, random_state=0)
    os.makedirs(f"{a.out}/splits", exist_ok=True)
    rows = []
    sp = split_keys(s.inchikey14)
    with h5py.File(f"{a.out}/spec_files.hdf5", "w") as h:
        for n, r in enumerate(s.itertuples()):
            ce = (
                float(np.mean(r.collision_energy_ev))
                if r.collision_energy_ev is not None
                and len(r.collision_energy_ev)
                else 30.0
            )
            t = ms_text(
                float(r.precursor_mz),
                "[M+H]+",
                ce,
                list(r.ms2_mzs),
                list(r.ms2_normalized_intensities),
            )
            if not t:
                continue
            spec = f"ct{n:07d}"
            d = h.create_dataset(f"{spec}.ms", (1,), dtype=h5py.string_dtype())
            d[0] = t
            rows.append(
                label_row(
                    spec,
                    r.normalized_smiles,
                    r.inchikey,
                    r.molecular_formula,
                    "[M+H]+",
                    ce,
                    float(r.precursor_mz),
                )
                | {"_k": r.inchikey14}
            )
    lab = pd.DataFrame(rows)
    lab.drop(columns="_k").to_csv(f"{a.out}/labels.tsv", sep="\t", index=False)
    pd.DataFrame({"spec": lab.spec, "Fold_0": [sp[k] for k in lab._k]}).to_csv(
        f"{a.out}/splits/split.tsv", sep="\t", index=False
    )
    print(
        f"mspred_data: {len(lab)} spectra, {lab._k.nunique()} structures, excluded {len(excl)} CV keys -> {a.out}"
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_struct", type=int, default=1)
    ap.add_argument("--min_peaks", type=int, default=3)
    ap.add_argument("--max_rows", type=int, default=60000)
    build(ap.parse_args(argv))


if __name__ == "__main__":
    main()
