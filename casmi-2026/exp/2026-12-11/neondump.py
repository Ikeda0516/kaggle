#!/usr/bin/env python3
"""12-11 H-TUNE (PLAN.md): add a side-effect-only dump of neon17's fusion inputs to a notebook that carries the neon17 cell.

The neon17 cell re-orders ranks 2-25 by sc = -log(1+i) + w_log * sig with
  lin = (1 - alpha_jn) * sig_self + alpha_jn * jn4_z   (sig_self alone when no e160 score is there)
  sig = z((1 - rrf_alpha) * z(lin) + rrf_alpha * z_rrf)
so with sig_self, jn4_z, z_rrf (RRF over the columns the run used) and z_rrf_self (RRF over the 8 own columns only: what
alpha_jn = 0 uses) and valid per molecule, every (alpha_jn, w_log, rrf_alpha) can be replayed on CPU
(exp/2026-12-11/neontune.py). The dump goes to <work_dir>/neon17_dump.json (JSON, no pickle); every inserted block sits in
try/except, so the cell's own output is never changed.

usage: python3 exp/2026-12-11/neondump.py NB_DIR OUT_DIR   (NB_DIR: one .ipynb + kernel-metadata.json; OUT_DIR must not exist)
Tests: tests/test_neondump.py."""

import copy
import json
import shutil
import sys
from pathlib import Path

MARK = "NEON17_END_HOURS = 8.75\n"

A_RESET = "    n_jn4_full4 = 0\n\n    for row in sub_df.itertuples(index=False):\n"
B_RESET = """    try:
        globals()['_NEON17_DUMP'] = []
    except Exception:
        pass
"""

A_ROW = "        z_lin = n5._zscore(lin, valid)\n"
B_ROW = """        try:
            _nd_jn = (jn_wsum > 0.0 and alpha_jn > 0.0)
            globals().setdefault('_NEON17_DUMP', []).append(dict(
                mid=str(mid), top25=[str(x) for x in top25],
                valid=[bool(x) for x in np.asarray(valid, dtype=bool)],
                sig_self=[float(x) for x in sig_self],
                jn4_z=([float(x) for x in jn4_z] if _nd_jn else None),
                z_rrf=[float(x) for x in n7._rrf_of_cols(mat, valid, k_rrf=4.0)],
                z_rrf_self=[float(x) for x in n7._rrf_of_cols(np.stack(cols_self, axis=1), valid, k_rrf=4.0)],
                n_jn=int(len(jn_cols))))
        except Exception as _nd_e:
            print('[neon17_dump] row skipped', repr(_nd_e)[:120], flush=True)
"""

A_WRITE = "    new_df = sub_orig.copy()\n    new_df[col] = new_preds\n"
B_WRITE = """    try:
        import json as _nd_json
        from pathlib import Path as _NdPath
        (_NdPath(str(work_dir)) / 'neon17_dump.json').write_text(_nd_json.dumps(dict(
            alpha_jn=float(alpha_jn), w_log=float(w_log), rrf_alpha=float(rrf_alpha),
            rows=globals().get('_NEON17_DUMP', []))))
        print('[neon17_dump] wrote', len(globals().get('_NEON17_DUMP', [])), 'rows', flush=True)
    except Exception as _nd_e:
        print('[neon17_dump] failed', repr(_nd_e)[:200], flush=True)
"""

# (anchor, block, where): the block goes before or after the anchor
PLAN = ((A_RESET, B_RESET, "before"), (A_ROW, B_ROW, "after"), (A_WRITE, B_WRITE, "before"))
BLOCKS = (B_RESET, B_ROW, B_WRITE)


def patch_source(src):
    """Return src with the three dump blocks inserted; refuse a missing or repeated anchor, or a source already patched."""
    if "_NEON17_DUMP" in src:
        raise ValueError("already patched")
    for anchor, _, _ in PLAN:
        if src.count(anchor) != 1:
            raise ValueError(f"anchor found {src.count(anchor)} times: {anchor[:50]!r}")
    for anchor, block, where in PLAN:
        src = src.replace(anchor, block + anchor if where == "before" else anchor + block)
    return src


def text(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def patch_notebook(nb):
    """Return a copy of nb with the one cell that carries MARK patched."""
    hits = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code" and MARK in text(c)]
    if len(hits) != 1:
        raise ValueError(f"neon17 cell found {len(hits)} times")
    out = copy.deepcopy(nb)
    out["cells"][hits[0]]["source"] = patch_source(text(nb["cells"][hits[0]]))
    return out


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    src, out = Path(a[0]), Path(a[1])
    if out.exists():
        sys.exit(f"{out} exists")
    nbs = sorted(src.glob("*.ipynb"))
    if len(nbs) != 1:
        sys.exit(f"{src}: expected one .ipynb")
    nb = patch_notebook(json.loads(nbs[0].read_text()))
    out.mkdir(parents=True)
    (out / nbs[0].name).write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    shutil.copyfile(src / "kernel-metadata.json", out / "kernel-metadata.json")
    print(f"wrote {out / nbs[0].name}")


if __name__ == "__main__":
    main()
