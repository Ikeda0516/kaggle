"""Read every public notebook as text and group them (nothing is run).

usage: python exp/2026-11-29/census_scan.py LIST.json NBDIR OUTDIR
Copies are found by the overlap of normalised code lines; text packed
inside a notebook (base64 + zlib / gzip / lzma) is unpacked as data, with
a size limit. Writes notebooks.parquet (one row each) and lines.npz.
"""

import base64
import binascii
import gzip
import io
import json
import lzma
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

LIMIT = 8_000_000
B64 = re.compile(r"[A-Za-z0-9+/=_-]{400,}")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def unpack(text):
    """Return the texts hidden in long base64 strings."""
    out = []
    for m in list(B64.finditer(text))[:400]:
        s = m.group(0)
        for alt in (None, b"-_"):
            try:
                raw = base64.b64decode(s + "=" * (-len(s) % 4), altchars=alt)
            except (binascii.Error, ValueError):
                continue
            for k in ("zlib", "gzip", "lzma", "raw"):
                try:
                    if k == "zlib":
                        t = zlib.decompressobj().decompress(raw, LIMIT)
                    elif k == "gzip":
                        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
                            t = f.read(LIMIT)
                    elif k == "lzma":
                        t = lzma.LZMADecompressor().decompress(raw, LIMIT)
                    else:
                        t = raw
                    s2 = t.decode("utf-8")
                except Exception:  # noqa: BLE001
                    continue
                if len(s2) > 200:
                    out.append(s2)
                    break
            else:
                continue
            break
    return out


def code_of(folder):
    """Return (code, packed code) of one notebook."""
    text = ""
    for f in sorted(folder.glob("*")):
        if f.name == "kernel-metadata.json" or f.stat().st_size > 60_000_000:
            continue
        try:
            t = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if f.suffix == ".ipynb":
            try:
                cells = json.loads(t).get("cells", [])
            except ValueError:
                continue
            for c in cells:
                if isinstance(c, dict) and c.get("cell_type") == "code":
                    s = c.get("source", "")
                    text += "".join(s) if isinstance(s, list) else str(s)
                    text += "\n"
        elif f.suffix in (".py", ".r", ".R"):
            text += t
    packed, todo = "", [text]
    for _ in range(2):
        got = [u for t in todo for u in unpack(t)]
        todo = []
        for u in got:
            if u.lstrip().startswith("{") and '"cells"' in u[:5000]:
                try:
                    u = "\n".join(
                        "".join(c.get("source", ""))
                        for c in json.loads(u)["cells"]
                    )
                except (ValueError, KeyError, TypeError):
                    pass
            packed += u + "\n"
            todo.append(u)
        if len(packed) > 20_000_000:
            break
    return text, packed


def lines_of(text):
    """Return the set of normalised code lines."""
    out = set()
    for x in text.splitlines():
        x = re.sub(r"\s+", " ", x.split("#")[0]).strip()
        if 12 <= len(x) <= 2000:
            out.add(x)
    return out


def main():
    """Scan everything."""
    rows = json.loads(Path(sys.argv[1]).read_text())
    nb, out = Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    vocab, ids, ptr, rec = {}, [], [0], []
    for r in rows:
        d = nb / r["ref"].replace("/", "__")
        meta = {}
        try:
            meta = json.loads((d / "kernel-metadata.json").read_text())
        except (OSError, ValueError):
            continue
        text, packed = code_of(d)
        ls = lines_of(text) | lines_of(packed)
        ids += [vocab.setdefault(x, len(vocab)) for x in ls]
        ptr.append(len(ids))
        rec.append(
            dict(
                ref=r["ref"],
                title=r.get("title"),
                score=r.get("score"),
                votes=r.get("votes"),
                run=r.get("run"),
                lang=meta.get("language"),
                gpu=meta.get("enable_gpu"),
                internet=meta.get("enable_internet"),
                data=";".join(x or "?" for x in meta.get("dataset_sources") or []),
                kernels=";".join(x or "?" for x in meta.get("kernel_sources") or []),
                models=";".join(x or "?" for x in meta.get("model_sources") or []),
                chars=len(text),
                packed=len(packed),
                lines=len(ls),
            )
        )
    m = sparse.csr_matrix(
        (np.ones(len(ids), np.float32), ids, ptr), (len(rec), len(vocab))
    )
    both = (m @ m.T).toarray()
    n = np.asarray(m.sum(1)).ravel()
    jac = both / np.maximum(n[:, None] + n[None] - both, 1)
    # families: Jaccard >= 0.5 (complete within the greedy order by size)
    fam = -np.ones(len(rec), int)
    for i in np.argsort(-n):
        if fam[i] < 0:
            fam[(jac[i] >= 0.5) & (fam < 0)] = i
            fam[i] = i
    df = pd.DataFrame(rec)
    df["family"] = fam
    df.to_parquet(out / "notebooks.parquet", index=False)
    sparse.save_npz(out / "lines.npz", m)
    (out / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    print(len(df), "notebooks", df.family.nunique(), "families", len(vocab))


if __name__ == "__main__":
    main()
