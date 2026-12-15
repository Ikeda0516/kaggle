#!/usr/bin/env python3
"""11-26 H-DREAMSNET (PLAN.md): DreaMS embeddings of the spectra of a parquet (ms2_mzs, ms2_normalized_intensities, precursor_mz).
Runs ONLY inside the image casmi-dreams:1 (py3.10, torch 2.2.1, dreams pinned) through tools/dreams_box.sh: --network none, the
weights (Lightning pickles, Zenodo 10997887) mounted read-only at /w, the parquet read-only at /in, the output directory at /out.
Writes /out/emb.npy (float16 .npy memmap, n x d, row = parquet row; rows with no peak get the zero vector), /out/keys.parquet (the
requested key columns, same row order) and /out/meta.json.
usage: dreams_embed.py --parquet /in/x.parquet --out /out --keys molecule_id,ionization_mode [--batch 512] [--chunk 200000]"""

import argparse, json, os, sys, time
import numpy as np
from pathlib import Path


def to_spec(mzs, ints):
    """(2, n) float array for the DreaMS preprocessor; an empty peak list becomes one zero peak (its row is zeroed later)"""
    m = np.asarray(mzs if mzs is not None else [], np.float64)
    i = np.asarray(ints if ints is not None else [], np.float64)
    n = min(len(m), len(i))
    if n == 0:
        return np.zeros((2, 1)), False
    return np.vstack([m[:n], i[:n]]), True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--w", default="/w")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    import torch, pyarrow.parquet as pq
    from torch.utils.data import DataLoader
    import dreams.utils.data as du, dreams.utils.dformats as dformats
    from dreams.models.heads.heads import ContrastiveHead
    from dreams.definitions import SPECTRUM

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.amp)
    head = ContrastiveHead.load_from_checkpoint(
        os.path.join(a.w, "embedding_model.ckpt"),
        backbone_pth=Path(a.w) / "ssl_model.ckpt",
        map_location=dev,
    ).eval()
    pre = du.SpectrumPreprocessor(
        dformat=dformats.DataFormatA(), n_highest_peaks=100
    )
    pf = pq.ParquetFile(a.parquet)
    n = (
        pf.metadata.num_rows
        if not a.limit
        else min(a.limit, pf.metadata.num_rows)
    )
    keys = a.keys.split(",")
    pq.write_table(
        pq.read_table(a.parquet, columns=keys).slice(0, n),
        os.path.join(a.out, "keys.parquet"),
    )
    E = None
    r0 = 0
    t0 = time.time()
    for b in pf.iter_batches(
        batch_size=a.chunk,
        columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"],
    ):
        if r0 >= n:
            break
        if r0 + len(b) > n:
            b = b.slice(0, n - r0)
        d = b.to_pydict()
        sp = [
            to_spec(m, i)
            for m, i in zip(d["ms2_mzs"], d["ms2_normalized_intensities"])
        ]
        ok = np.array([s[1] for s in sp])
        pm = [float(x) if x is not None else 0.0 for x in d["precursor_mz"]]
        dl = DataLoader(
            du.RawSpectraDataset([s[0] for s in sp], pm, pre),
            batch_size=a.batch,
            shuffle=False,
            num_workers=a.workers,
        )
        out = []
        with torch.inference_mode():
            for bi, x in enumerate(dl):
                with torch.autocast(
                    "cuda", dtype=amp, enabled=amp is not None
                ):
                    out.append(
                        head(x[SPECTRUM].to(dev, dtype=torch.float32))
                        .float()
                        .cpu()
                        .numpy()
                    )
                if bi % 50 == 49:
                    print(
                        f"  {r0 + (bi + 1) * a.batch} rows {time.time() - t0:.0f}s",
                        flush=True,
                    )
        X = np.concatenate(out).astype(np.float16)
        X[~ok] = 0
        if E is None:
            E = np.lib.format.open_memmap(
                os.path.join(a.out, "emb.npy"),
                mode="w+",
                dtype=np.float16,
                shape=(n, X.shape[1]),
            )
        E[r0 : r0 + len(X)] = X
        r0 += len(X)
        print(f"{r0}/{n} rows {time.time() - t0:.0f}s", flush=True)
    E.flush()
    json.dump(
        dict(n=n, d=int(E.shape[1]), keys=keys, src=a.parquet),
        open(os.path.join(a.out, "meta.json"), "w"),
    )


if __name__ == "__main__":
    main()
