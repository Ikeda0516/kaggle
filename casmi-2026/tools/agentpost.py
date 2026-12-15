#!/usr/bin/env python3
"""11-27 H-AUTOLAB (review fix 4/15): turn an agent experiment's raw outputs (untrusted parquet / JSON written by untrusted code) into
strict TSVs of ids, keys and numbers, INSIDE a second keyless, network-less box on DL-BoxII (tools/agentrun.sh), so no native parser on
the keyed side ever touches attacker-made files.
  in : /kaggle/input/agentout/{rerank.parquet, cvweights.parquet, notes.json}   (any may be missing; links / non-files are ignored)
       /kaggle/input/agentpack (sets.json, sets/<set>/candidates.parquet: the known molecule ids and smiles -> metric_key)
       /kaggle/input/casmi_tools/metric.py (the official key: RDKit 2026.03.3 tautomer -> InChIKey-14)
  out: /kaggle/working/post/rerank_keys.tsv   molecule_id <TAB> set <TAB> KEY1;KEY2;... (<= 25; "-" for a SMILES that gives no key)
       /kaggle/working/post/cvweights.tsv     molecule_id <TAB> set <TAB> w           (finite, >= 0)
       /kaggle/working/post/notes.tsv         key <TAB> number                        (numeric leaves of notes.json, <= 200)
       /kaggle/working/post/post.tsv          check <TAB> value                       (what was dropped and why, numbers only)
Limits: parquet <= 200,000 rows and <= 400 MB uncompressed (read from the metadata before any data), SMILES <= 300 characters, 25 per
list, at most 3,000 SMILES not in the pack's candidates. Only molecule ids of the pack (rerank: EVAL sets only) survive.
Tests: tests/test_agentpost.py (AGENTPOST_IN / AGENTPACK / AGENTPOST_OUT / AGENTPOST_METRIC move the paths)."""

import json, math, os, re, stat, sys

IN = os.environ.get("AGENTPOST_IN", "/kaggle/input/agentout")
PACK = os.environ.get("AGENTPACK", "/kaggle/input/agentpack")
OUT = os.environ.get("AGENTPOST_OUT", "/kaggle/working/post")
MET = os.environ.get("AGENTPOST_METRIC", "/kaggle/input/casmi_tools")
MAX_ROWS, MAX_BYTES, MAX_SMI, MAX_NEW, MAX_NOTES = (
    200_000,
    400 << 20,
    300,
    3000,
    200,
)
KEY = re.compile(r"^[A-Z]{14}$")
NK = re.compile(r"[^a-z0-9_.]+")


def regular(p):
    try:
        return stat.S_ISREG(os.lstat(p).st_mode)
    except OSError:
        return False


def read_pq(p, cols):
    import pyarrow.parquet as pq

    f = pq.ParquetFile(p)
    md = f.metadata
    if md.num_rows > MAX_ROWS:
        raise ValueError("rows")
    if (
        sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
        > MAX_BYTES
    ):
        raise ValueError("size")
    if not set(cols) <= set(f.schema_arrow.names):
        raise ValueError("columns")
    return f.read(columns=cols).to_pandas()


def main():
    import pandas as pd

    os.makedirs(OUT, exist_ok=True)
    rep = {}
    sets = json.load(open(f"{PACK}/sets.json"))
    ev, allsets = (
        set(sets["eval_sets"]),
        set(sets["train_sets"]) | set(sets["eval_sets"]),
    )
    mols, key = {}, {}
    for S in allsets:
        c = pd.read_parquet(
            f"{PACK}/sets/{S}/candidates.parquet",
            columns=["molecule_id", "smiles", "metric_key"],
        )
        mols[S] = set(c.molecule_id.astype(str))
        key.update(zip(c.smiles.astype(str), c.metric_key.astype(str)))
    if regular(f"{IN}/rerank.parquet"):
        try:
            t = read_pq(
                f"{IN}/rerank.parquet", ["molecule_id", "set", "smiles"]
            )
            rows, new = [], set()
            for m, S, v in zip(
                t.molecule_id.astype(str),
                t.set.astype(str),
                t.smiles.astype(str),
            ):
                if S not in ev or m not in mols[S]:
                    rep["rerank_unknown_rows"] = (
                        rep.get("rerank_unknown_rows", 0) + 1
                    )
                    continue
                L = [s.strip() for s in v.split(";") if s.strip()][:25]
                if any(len(s) > MAX_SMI for s in L):
                    rep["rerank_long_smiles_rows"] = (
                        rep.get("rerank_long_smiles_rows", 0) + 1
                    )
                    continue
                new |= {s for s in L if s not in key}
                rows.append((m, S, L))
            if len(new) > MAX_NEW:
                raise ValueError("new_smiles")
            if new:
                sys.path.insert(0, MET)
                import metric as ME

                for s in sorted(new):
                    try:
                        key[s] = ME.ik14(s)
                    except Exception:
                        key[s] = None
            seen = set()
            with open(f"{OUT}/rerank_keys.tsv", "w") as fh:
                for m, S, L in rows:
                    if (S, m) in seen:
                        continue
                    seen.add((S, m))
                    ks = [
                        key.get(s)
                        if key.get(s) and KEY.match(str(key.get(s)))
                        else "-"
                        for s in L
                    ]
                    fh.write(f"{m}\t{S}\t{';'.join(ks)}\n")
            rep["rerank_rows"] = len(seen)
            rep["rerank_new_smiles"] = len(new)
        except Exception as e:
            rep[
                "rerank_error_"
                + (
                    str(e)
                    if isinstance(e, ValueError)
                    and str(e) in ("rows", "size", "columns", "new_smiles")
                    else NK.sub("_", type(e).__name__.lower())[:30]
                )
            ] = 1
    if regular(f"{IN}/cvweights.parquet"):
        try:
            t = read_pq(f"{IN}/cvweights.parquet", ["molecule_id", "set", "w"])
            n = 0
            with open(f"{OUT}/cvweights.tsv", "w") as fh:
                for m, S, w in zip(
                    t.molecule_id.astype(str), t.set.astype(str), t.w
                ):
                    try:
                        w = float(w)
                    except Exception:
                        continue
                    if (
                        S in allsets
                        and m in mols[S]
                        and math.isfinite(w)
                        and w >= 0
                    ):
                        fh.write(f"{m}\t{S}\t{w:.6g}\n")
                        n += 1
            rep["cvweights_rows"] = n
        except Exception as e:
            rep[
                "cvweights_error_" + NK.sub("_", type(e).__name__.lower())[:30]
            ] = 1
    if (
        regular(f"{IN}/notes.json")
        and os.lstat(f"{IN}/notes.json").st_size <= 1 << 20
    ):
        try:
            d = json.load(open(f"{IN}/notes.json"))
            flat = []

            def walk(x, p):
                if len(flat) >= MAX_NOTES:
                    return
                if isinstance(x, bool):
                    return
                if isinstance(x, (int, float)) and math.isfinite(x):
                    flat.append(
                        (NK.sub("_", p.lower()).strip("_")[:60] or "x", x)
                    )
                    return
                if isinstance(x, dict):
                    for k, v in list(x.items())[:MAX_NOTES]:
                        walk(v, f"{p}.{k}" if p else str(k))
                elif isinstance(x, list):
                    for i, v in enumerate(x[:50]):
                        walk(v, f"{p}.{i}")

            walk(d, "")
            with open(f"{OUT}/notes.tsv", "w") as fh:
                for k, v in flat:
                    fh.write(f"{k}\t{v:.6g}\n")
        except Exception as e:
            rep[
                "notes_error_" + NK.sub("_", type(e).__name__.lower())[:30]
            ] = 1
    with open(f"{OUT}/post.tsv", "w") as fh:
        for k, v in sorted(rep.items()):
            fh.write(f"{NK.sub('_', k)[:60]}\t{int(v)}\n")


if __name__ == "__main__":
    main()
