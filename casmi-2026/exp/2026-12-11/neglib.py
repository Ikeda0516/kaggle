#!/usr/bin/env python3
"""12-11 H-NEGLIB (PLAN.md): negative library evidence. A class-2 or class-3 answer has no public spectrum by definition (the box
sets removed the answers' spectra from every library); a candidate that HAS reference spectra none of which looks like the query is
then unlikely to be the answer. This measures that on the chain's final lists before any notebook cell is written.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-11/neglib.py build TABLE.parquet [TAG=s531neon]
    python exp/2026-12-11/neglib.py sim TABLE.parquet OUT.json [KEEP1=only]   (KEEP1=only: H-NEGLIB2, the rules that keep rank 1)
build: one row per (set, molecule, position in the 25) of TAG's lists: the official key (the judge's), the plain InChIKey-14 (the
libraries' key), and against the reference spectra of that structure in the set's libraries (the box's copies: the set's train,
MassBank, GNPS-full, extlib; at most PER_LIB per library): n_ref/best = how many references of the query's ionisation mode and the
best cosine to any query spectrum; n_add/best_add = the same for the query's adduct; n_nc/best_nc = mode, without references that
are near copies (cosine >= COPY) of a query spectrum. Sets: the four box sets (clean rows: MULTIPLEX of np3 out) and the class-1
check ev250 twice, its references without the enveda-np-examples library (ev250x) and without any Enveda library (ev250xx).
sim: a rule = (tau, scope, keep1): the positions with references whose best < tau move to the end of the 25 (order kept); keep1
never moves rank 1. The rule is chosen on the tune half (md5 parity of the answer key) of the box rows by the v4 difference (ties
to the cautious end), read once on the hold half and on ev250x, ev250xx (mode and nocopy).
Pass (registered 12-11): hold d >= SE, and every ev250 reading d >= -SE. Tests: tests/test_neglib.py."""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

BIN = 0.01
TOP = 25
PER_LIB = 60
COPY = 0.98
TAUS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
SCOPES = ("adduct", "mode")
BASE = Path("/var/tmp/casmi_base")
OWN = BASE / "allnb" / "own"
MB = "samartalwar__casmi-2026-spectral-library-massbankharmonized"
GN = "taeyangg4__casmi26-extlib-gnps-full"
EX = "takumuhata__casmi26-extlib"
SUFFIX = {"np2b2f": {MB: "_np2b", GN: "_np2b2", EX: "_np2b"}, "np3": {MB: "_np3", GN: "_np3", EX: "_np3"},
          "nk2f": {MB: "_nk2", GN: "_nk2", EX: "_nk2"}, "nkf": {MB: "_nk", GN: "_nk", EX: "_nk"}}
EV_DROP = {"ev250x": ("enveda-np-examples",), "ev250xx": ("enveda-np-examples", "enveda-180")}
BOX = ("np2b2f", "np3", "nk2f", "nkf")


def binof(mz):
    return int(math.floor(float(mz) / BIN + 0.5))


def vec(mzs, ints):
    """{bin: sqrt(intensity)} of a peak list (zero intensities and zero m/z dropped, duplicates by max)."""
    out = {}
    for m, i in zip(mzs, ints):
        if i is None or m is None or not (i > 0) or not (m > 0):
            continue
        b = binof(m)
        v = math.sqrt(float(i))
        if v > out.get(b, 0.0):
            out[b] = v
    return out


def cos(a, b):
    """Cosine of two vec()s, each peak of a meeting the best of b's bins k-1, k, k+1 (clipped at 1)."""
    if not a or not b:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    dot = sum(v * max(b.get(k - 1, 0.0), b.get(k, 0.0), b.get(k + 1, 0.0)) for k, v in a.items())
    return min(1.0, dot / (na * nb)) if na > 0 and nb > 0 else 0.0


def add_core(a):
    """'[M+H-H2O]+', '[M-H2O+H]+' and 'M-H2O+H' -> 'M|+H|-H2O' (terms sorted, charge dropped)."""
    s = str(a).replace(" ", "")
    if s.startswith("["):
        j = s.rfind("]")
        s = s[1:j] if j > 0 else s[1:]
    m = re.match(r"^(\d*M)(.*)$", s)
    if not m:
        return s
    return m.group(1) + "|" + "|".join(sorted(re.findall(r"[+-][^+-]+", m.group(2))))


def mode_of(x):
    s = str(x).strip().lower()
    return "positive" if s.startswith("pos") else "negative" if s.startswith("neg") else s


def demote(keys, flags):
    """keys with the flagged positions moved to the end, both parts in their order."""
    return [k for k, f in zip(keys, flags, strict=True) if not f] + [k for k, f in zip(keys, flags, strict=True) if f]


def rr_of(keys, ans, top=TOP):
    for p, k in enumerate(keys[:top]):
        if k is not None and k == ans:
            return 1.0 / (p + 1)
    return 0.0


def refuted(row, tau, scope):
    n, b = {"adduct": ("n_add", "best_add"), "nocopy": ("n_nc", "best_nc")}.get(scope, ("n_ref", "best"))
    return bool(row[n] > 0 and row[b] < tau)


def flags(rows, tau, scope, keep1):
    f = [refuted(r, tau, scope) for r in rows]
    if keep1 and f:
        f[0] = False
    return f


def rules(keep1s=(True, False)):
    """(tau, scope, keep1), from the cautious end: keep rank 1 first, the adduct scope first, low tau first."""
    return [(t, s, k) for k in keep1s for s in SCOPES for t in TAUS]


def choose(tune):
    best = max(tune.values())
    return next(r for r in rules() if r in tune and tune[r] >= best - 1e-12)


def verdict(hold, evs):
    return bool(hold["diff"] >= hold["se"] and all(e["diff"] >= -e["se"] for e in evs))


def half(key):
    return int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2


# ---------------------------------------------------------------- build (DL-BoxII)
def read_lists(path):
    """{molecule: SMILES items} split as casmi.allnb.keys_job does (so the items line up with sameenv.key_lists)."""
    import csv  # noqa: PLC0415

    csv.field_size_limit(1 << 20)
    out = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = csv.reader(f)
        head = next(rows)
        m_at, s_at = head.index("molecule_id"), head.index("smiles")
        for r in rows:
            if len(r) > max(m_at, s_at) and r[m_at] not in out:
                out[r[m_at]] = [x for x in (y.strip() for y in r[s_at][:200_000].split(";")[:TOP]) if x]
    return out


def plain_keys(smiles):
    from rdkit import Chem, RDLogger  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    out = {}
    for x in smiles:
        k = None
        if len(x) < 2000:
            try:
                m = Chem.MolFromSmiles(x)
                k = Chem.MolToInchiKey(m)[:14] if m is not None else None
            except Exception:  # noqa: BLE001
                k = None
        out[x] = k or None
    return out


def refs_for(s, want):
    """{ik14: [(mode, adduct core, vec, lib)]} of the set's libraries, at most PER_LIB per library."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.compute as pc  # noqa: PLC0415
    import pyarrow.dataset as ds  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    want = sorted(want)
    out, count = {}, {}

    def add(k, mode, adduct, v, lib):
        if not v or count.get((k, lib), 0) >= PER_LIB:
            return
        count[(k, lib)] = count.get((k, lib), 0) + 1
        out.setdefault(k, []).append((mode_of(mode), add_core(adduct), v, lib))

    base = "ev250" if s.startswith("ev250") else s
    drop = EV_DROP.get(s, ())
    t = ds.dataset(BASE / "in" / f"{base}_comp" / "train.parquet").to_table(
        columns=["inchikey14", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities", "ingest_lib"],
        filter=pc.field("inchikey14").isin(want))
    for r in t.to_pylist():
        if r["ingest_lib"] not in drop:
            add(r["inchikey14"], r["ionization_mode"], r["adduct"], vec(r["ms2_mzs"], r["ms2_normalized_intensities"]), "train")
    suf = SUFFIX.get(s, {})
    mb = pq.read_table(BASE / "in" / (MB + suf.get(MB, "")) / "spectra.parquet",
                       columns=["inchikey", "adduct", "ion_mode", "mzs", "intensities"])
    k14 = pc.utf8_slice_codeunits(mb.column("inchikey"), 0, 14)
    mb = mb.append_column("k14", k14).filter(pc.is_in(k14, value_set=pa.array(want)))
    for r in mb.to_pylist():
        add(r["k14"], r["ion_mode"], r["adduct"], vec(r["mzs"], r["intensities"]), "mb")
    for name, lib in ((GN, "gnps"), (EX, "extlib")):
        d = BASE / "in" / (name + suf.get(name, ""))
        meta = pq.read_table(d / "ext_meta.parquet", columns=["inchikey14", "adduct", "ionization_mode"]).to_pandas()
        idx = np.flatnonzero(meta.inchikey14.isin(want).to_numpy())
        if not len(idx):
            continue
        mz = np.load(d / "ext_mz.npy", mmap_mode="r", allow_pickle=False)
        it = np.load(d / "ext_in.npy", mmap_mode="r", allow_pickle=False)
        for i in idx:
            r = meta.iloc[i]
            add(r.inchikey14, r.ionization_mode, r.adduct, vec(mz[i], it[i]), lib)
    return out


def evidence(queries, refs):
    """queries [(mode, core, vec)], refs [(mode, core, vec, lib)] -> the row's evidence columns."""
    n_ref = n_add = n_nc = n_copy = 0
    best = best_add = best_nc = float("nan")
    libs = set()
    for mode, core, v, lib in refs:
        cs = [(qc, cos(qv, v)) for qm, qc, qv in queries if qm == mode]
        if not cs:
            continue
        c = max(x for _, x in cs)
        n_ref += 1
        libs.add(lib)
        best = c if not (best >= c) else best
        ca = [x for qc, x in cs if qc == core]
        if ca:
            n_add += 1
            best_add = max(ca) if not (best_add >= max(ca)) else best_add
        if c >= COPY:
            n_copy += 1
        else:
            n_nc += 1
            best_nc = c if not (best_nc >= c) else best_nc
    return dict(n_ref=n_ref, best=best, n_add=n_add, best_add=best_add, n_nc=n_nc, best_nc=best_nc, n_copy=n_copy,
                libs=",".join(sorted(libs)))


def build_set(s, mols, okeys, path, ans, grp, out):
    import pandas as pd  # noqa: PLC0415

    base = "ev250" if s.startswith("ev250") else s
    q = pd.read_parquet(BASE / "in" / f"{base}_comp" / "test.parquet")
    qs = {}
    for r in q.itertuples(index=False):
        qs.setdefault(str(r.molecule_id), []).append((mode_of(r.ionization_mode), add_core(r.adduct),
                                                      vec(r.ms2_mzs, r.ms2_normalized_intensities)))
    smi = read_lists(path)
    pk = plain_keys(sorted({x for m in mols for x in smi.get(m, [])}))
    refs = refs_for(s, {k for k in pk.values() if k})
    bad = 0
    for m in mols:
        items, ks = smi.get(m, []), okeys.get(m, [])
        if len(items) != len(ks):
            bad += 1
            continue
        for p, (x, k) in enumerate(zip(items, ks, strict=True)):
            e = evidence(qs.get(m, []), refs.get(pk.get(x), [])) if pk.get(x) else evidence([], [])
            out.append(dict(set=s, mol=m, grp=grp.get(m, "ev"), ans=ans[m], pos=p, okey=k, pkey=pk.get(x),
                            is_ans=bool(k is not None and k == ans[m]), **e))
    print(s, "molecules", len(mols), "misaligned", bad, "keys with refs", sum(1 for v in refs.values() if v), flush=True)
    if bad:
        raise SystemExit(f"{s}: {bad} lists do not line up with their keys")


def build(table, tag):
    import pandas as pd  # noqa: PLC0415

    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from no7_judge import drop_multiplex  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    rows, lists = V.load([tag])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    clean = drop_multiplex(rows, dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)))
    out = []
    for s in BOX:
        sub = [r for r in clean if r[0] == s]
        mols = [r[1] for r in sub]
        build_set(s, mols, {m: lists[tag][(s, m)] for m in mols}, E.sources(s)[tag], {r[1]: r[3] for r in sub},
                  {r[1]: r[2] for r in sub}, out)
        pd.DataFrame(out).to_parquet(table)
    ans = answers_of("ev250")
    mols = sorted(ans)
    path = OWN / f"{tag}@ev250" / "submission.csv"
    ok = E.key_lists(path, mols)
    for s in EV_DROP:
        build_set(s, mols, ok, path, ans, {}, out)
        pd.DataFrame(out).to_parquet(table)


# ---------------------------------------------------------------- sim (DL-BoxII)
def sim(t, keep1s=(True, False)):
    import fuse2 as F2  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415

    t = t.sort_values(["set", "mol", "pos"])
    per = {(s, m): g.to_dict("records") for (s, m), g in t.groupby(["set", "mol"], sort=False)}
    box_rows = sorted({(r[0]["set"], r[0]["mol"], r[0]["grp"], r[0]["ans"]) for r in per.values() if r[0]["set"] in BOX})
    tune = [r for r in box_rows if half(r[3]) == 0]
    hold = [r for r in box_rows if half(r[3]) == 1]
    base = {k: [r["okey"] for r in v] for k, v in per.items()}

    def lists_for(rule, scope=None):
        tau, sc, keep1 = rule
        return {k: demote([r["okey"] for r in v], flags(v, tau, scope or sc, keep1)) for k, v in per.items()}

    def ev(new, s):
        ks = sorted(m for (x, m) in per if x == s)
        a = [rr_of(new[(s, m)], per[(s, m)][0]["ans"]) for m in ks]
        b = [rr_of(base[(s, m)], per[(s, m)][0]["ans"]) for m in ks]
        return paired(a, b)

    res = dict(n_box=len(box_rows), n_tune=len(tune), n_hold=len(hold), describe=describe(per), grid={})
    for rule in rules(keep1s):
        new = lists_for(rule)
        res["grid"][repr(rule)] = dict(tune=F2.compare(new, base, tune)["diff"],
                                       ev250x=ev(new, "ev250x")["diff"], ev250xx=ev(new, "ev250xx")["diff"])
    pick = choose({r: res["grid"][repr(r)]["tune"] for r in rules(keep1s)})
    new = lists_for(pick)
    nocopy = lists_for(pick, scope="nocopy" if pick[1] == "mode" else pick[1])
    res["pick"] = dict(rule=list(pick), hold=F2.compare(new, base, hold), all_box_report=F2.compare(new, base, box_rows),
                       ev250x=ev(new, "ev250x"), ev250xx=ev(new, "ev250xx"),
                       ev250x_nocopy=ev(nocopy, "ev250x"), ev250xx_nocopy=ev(nocopy, "ev250xx"))
    p = res["pick"]
    res["rule"] = dict(hold_d_ge_se=p["hold"]["diff"] >= p["hold"]["se"],
                       passed=verdict(p["hold"], [p[k] for k in ("ev250x", "ev250xx", "ev250x_nocopy", "ev250xx_nocopy")]))
    return res


def describe(per):
    """Per set: answers with references, wrong firsts with references, and the answers' best cosine when they have refs."""
    out = {}
    for s in sorted({k[0] for k in per}):
        v = [r for k, r in per.items() if k[0] == s]
        ans_rows = [x for r in v for x in r if x["is_ans"]]
        firsts = [r[0] for r in v if r and not r[0]["is_ans"]]
        bests = [x["best"] for x in ans_rows if x["n_ref"] > 0]
        out[s] = dict(n=len(v), answer_in_25=len({(x["set"], x["mol"]) for x in ans_rows}),
                      answers_with_refs=int(sum(x["n_ref"] > 0 for x in ans_rows)),
                      answers_best_quartiles=[round(float(np.quantile(bests, q)), 3) for q in (0.1, 0.25, 0.5, 0.75)] if bests else [],
                      wrong_first=len(firsts), wrong_first_with_refs=int(sum(x["n_ref"] > 0 for x in firsts)),
                      wrong_first_best_median=round(float(np.median([x["best"] for x in firsts if x["n_ref"] > 0])), 3)
                      if any(x["n_ref"] > 0 for x in firsts) else None,
                      rows_with_refs=int(sum(x["n_ref"] > 0 for r in v for x in r)), rows=int(sum(len(r) for r in v)))
    return out


def main():
    import pandas as pd  # noqa: PLC0415

    cmd = sys.argv[1]
    if cmd == "build":
        opt = dict(x.split("=", 1) for x in sys.argv[3:])
        build(Path(sys.argv[2]), opt.get("TAG", "s531neon"))
        return 0
    if cmd == "sim":
        opt = dict(x.split("=", 1) for x in sys.argv[4:])
        res = sim(pd.read_parquet(sys.argv[2]), keep1s=(True,) if opt.get("KEEP1") == "only" else (True, False))
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(dict(describe=res["describe"], pick=res["pick"], rule=res["rule"]), indent=1, default=str))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
