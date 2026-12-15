"""H-NET (PLAN.md 12-11 14:18): rerank each question's candidates through the test's own spectral network.

NAP / ZODIAC style. Questions i and j of one set are neighbours when their spectra (same ion mode, greedy
modified cosine) are close. A candidate of i that resembles the neighbours' current first guesses (Morgan
Tanimoto, weighted by the neighbours' ranks) gains: new score = 1/rank + lam * consensus, inside the top k only
(keep1: the first stays first). No answer is used; tune/hold only choose and check the rule.

  build OUT_DIR [TAG=s531neon]          (DL-BoxII) one JSON per set: lists, keys, fingerprints; one npz: the similarities
  sim OUT_DIR OUT.json                   (DL-BoxII) the registered grid, the pick on tune, hold, ev250, the verdict
  sim2 OUT_DIR NEGLIB.parquet OUT.json   (DL-BoxII) H-NET2: GNPS edges (6 matched peaks) and the first-guess shield
  sim3 OUT_DIR NEGLIB.parquet OUT.json   (DL-BoxII) H-NET3: as sim2, but a shielded molecule keeps its whole list
PYTHONPATH=src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path("/var/tmp/casmi_base")
OWN = BASE / "allnb" / "own"
BOX = ("np2b2f", "np3", "nk2f", "nkf")
KMAX = 10
TAUS = (0.6, 0.7, 0.8)
LAMS = (0.25, 0.5, 1.0, 2.0, 4.0)
KS = (3, 5, 10)
NREFS = (1, 3)
KEEP1S = (True, False)


# ---------------------------------------------------------------- spectra
def prep(mzs, ints, pmz, k=60):
    """Peaks below the precursor (minus 0.5), the k strongest, square-root intensities with unit norm."""
    mz, it = np.asarray(mzs, float), np.asarray(ints, float)
    keep = (mz < float(pmz) - 0.5) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) > k:
        top = np.argsort(-it, kind="stable")[:k]
        mz, it = mz[top], it[top]
    w = np.sqrt(it)
    n = np.linalg.norm(w)
    return mz, (w / n if n > 0 else w), float(pmz)


def modcos(a, b, tol=0.02, with_n=False):
    """Greedy modified cosine: peaks match directly or shifted by the precursor difference, each peak once.

    with_n: also return how many peak pairs matched (GNPS asks for 6 before it draws an edge)."""
    ma, wa, pa = a
    mb, wb, pb = b
    none = (0.0, 0) if with_n else 0.0
    if not len(ma) or not len(mb):
        return none
    d = ma[:, None] - mb[None, :]
    m = (np.abs(d) <= tol) | (np.abs(d - (pa - pb)) <= tol)
    ii, jj = np.nonzero(m)
    if not len(ii):
        return none
    sc = wa[ii] * wb[jj]
    ua, ub, tot = set(), set(), 0.0
    for o in np.argsort(-sc, kind="stable"):
        i, j = int(ii[o]), int(jj[o])
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        tot += float(sc[o])
    tot = min(tot, 1.0)
    return (tot, len(ua)) if with_n else tot


def mol_sim(sa, sb, min_peaks=0):
    """Largest modified cosine over the pairs of spectra with the same ion mode and at least min_peaks matched
    peaks; sa, sb: [(mode, prep)]."""
    v = [c for c, n in (modcos(x[1], y[1], with_n=True) for x in sa for y in sb if x[0] == y[0]) if n >= min_peaks]
    return max(v) if v else 0.0


def sim_matrix(specs, min_peaks=0):
    n = len(specs)
    s = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            s[i, j] = s[j, i] = mol_sim(specs[i], specs[j], min_peaks)
    return s


def neighbors(s, tau):
    """[[(j, weight)] for each i]: the other questions at least tau close."""
    return [[(int(j), float(s[i, j])) for j in np.nonzero(s[i] >= tau)[0] if j != i] for i in range(len(s))]


# ---------------------------------------------------------------- structures
def tanimoto(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def consensus(cands, refs, nref):
    """cands: [bits or None]; refs: [(weight, [bits of the neighbour's guesses, best first])].

    For each candidate: sum_j w_j * max_r tanimoto(c, ref_jr) / r over r <= nref, divided by sum_j w_j."""
    out = np.zeros(len(cands))
    tot = sum(w for w, _ in refs)
    if tot <= 0:
        return out
    for i, c in enumerate(cands):
        if c is None:
            continue
        v = 0.0
        for w, guesses in refs:
            best = max((tanimoto(c, g) / (r + 1) for r, g in enumerate(guesses[:nref])), default=0.0)
            v += w * best
        out[i] = v / tot
    return out


def rerank(n, cons, lam, k, keep1):
    """New order (old positions) of a list of n: score 1/rank + lam * cons inside the top k; ties keep the order."""
    k = min(k, n)
    start = 1 if keep1 else 0
    if lam == 0 or k - start < 2:
        return list(range(n))
    head = sorted(range(start, k), key=lambda p: (-(1.0 / (p + 1) + lam * float(cons[p])), p))
    return list(range(start)) + head + list(range(k, n))


def apply_order(items, order):
    return [items[p] for p in order]


# ---------------------------------------------------------------- rules
def grid():
    return list(itertools.product(TAUS, LAMS, KS, NREFS, KEEP1S))


def choose(tune):
    """Largest tune difference; ties go to the cautious rule (keep1, small lambda, small k, large tau, nref 1)."""
    return sorted(tune, key=lambda r: (-round(tune[r], 9), not r[4], r[1], r[2], -r[0], r[3]))[0]


def verdict(hold, ev):
    return hold["diff"] >= hold["se"] and ev["diff"] >= -ev["se"]


def new_lists(sets, rule, shield=None, sim_key="sim", whole=False):
    """sets: {name: dict(mols, okeys, fps, sim)} -> {(set, mol): reordered keys}.

    shield: {(set, mol): True} keeps that molecule's first guess first (H-NET2); whole: keeps its whole list (H-NET3)."""
    tau, lam, k, nref, keep1 = rule
    shield = shield or {}
    out = {}
    for s, d in sets.items():
        nb = neighbors(d[sim_key], tau)
        for i, m in enumerate(d["mols"]):
            keys = d["okeys"][i]
            if whole and shield.get((s, m)):
                out[(s, m)] = list(keys)
                continue
            refs = [(w, d["fps"][j][:nref]) for j, w in nb[i]]
            cons = consensus(d["fps"][i][:k], refs, nref) if refs else np.zeros(0)
            cons = np.concatenate([cons, np.zeros(max(0, len(keys) - len(cons)))])
            out[(s, m)] = apply_order(keys, rerank(len(keys), cons, lam if refs else 0.0, k,
                                                   keep1 or bool(shield.get((s, m)))))
    return out


# ---------------------------------------------------------------- build (DL-BoxII)
def bits_of(smiles):
    from rdkit import Chem, RDLogger  # noqa: PLC0415
    from rdkit.Chem import rdFingerprintGenerator  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = {}
    for x in smiles:
        b = None
        if len(x) < 2000:
            try:
                m = Chem.MolFromSmiles(x)
                b = sorted(int(i) for i in gen.GetFingerprint(m).GetOnBits()) if m is not None else None
            except Exception:  # noqa: BLE001
                b = None
        out[x] = b
    return out


def build_set(s, mols, okeys, path, ans, grp, out_dir):
    import pandas as pd  # noqa: PLC0415

    from neglib import read_lists  # noqa: PLC0415

    q = pd.read_parquet(BASE / "in" / f"{s}_comp" / "test.parquet")
    sp = {}
    for r in q.itertuples(index=False):
        sp.setdefault(str(r.molecule_id), []).append((str(r.ionization_mode)[:3].lower(),
                                                      prep(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)))
    smi = read_lists(path)
    bits = bits_of(sorted({x for m in mols for x in smi.get(m, [])[:KMAX]}))
    bad = [m for m in mols if len(smi.get(m, [])) != len(okeys.get(m, []))]
    if bad:
        raise SystemExit(f"{s}: {len(bad)} lists do not line up with their keys")
    sim = sim_matrix([sp.get(m, []) for m in mols])
    sim6 = sim_matrix([sp.get(m, []) for m in mols], min_peaks=6)
    np.savez_compressed(out_dir / f"{s}.npz", sim=sim, sim6=sim6)
    (out_dir / f"{s}.json").write_text(json.dumps(dict(
        mols=mols, okeys=[okeys[m] for m in mols], ans=[ans[m] for m in mols], grp=[grp.get(m, "ev") for m in mols],
        fps=[[bits.get(x) for x in smi[m][:KMAX]] for m in mols])))
    print(s, "molecules", len(mols), "with a neighbour >= 0.7:", int((sim.max(1) >= 0.7).sum()) if len(mols) else 0,
          flush=True)


def build(out_dir, tag):
    import pandas as pd  # noqa: PLC0415

    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from no7_judge import drop_multiplex  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    rows, lists = V.load([tag])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    clean = drop_multiplex(rows, dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)))
    for s in BOX:
        sub = [r for r in clean if r[0] == s]
        mols = [r[1] for r in sub]
        build_set(s, mols, {m: lists[tag][(s, m)] for m in mols}, E.sources(s)[tag], {r[1]: r[3] for r in sub},
                  {r[1]: r[2] for r in sub}, out_dir)
    ans = answers_of("ev250")
    mols = sorted(ans)
    path = OWN / f"{tag}@ev250" / "submission.csv"
    build_set("ev250", mols, E.key_lists(path, mols), path, ans, {}, out_dir)


# ---------------------------------------------------------------- sim (DL-BoxII)
def load_sets(out_dir, names):
    out = {}
    for s in names:
        d = json.loads((out_dir / f"{s}.json").read_text())
        d["fps"] = [[frozenset(b) if b is not None else None for b in row] for row in d["fps"]]
        z = np.load(out_dir / f"{s}.npz")
        d["sim"] = z["sim"]
        if "sim6" in z.files:
            d["sim6"] = z["sim6"]
        out[s] = d
    return out


def sim(out_dir):
    import fuse2 as F2  # noqa: PLC0415
    from neglib import half, rr_of  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415

    box = load_sets(out_dir, BOX)
    ev = load_sets(out_dir, ("ev250",))
    rows = [(s, m, d["grp"][i], d["ans"][i]) for s, d in box.items() for i, m in enumerate(d["mols"])]
    tune = [r for r in rows if half(r[3]) == 0]
    hold = [r for r in rows if half(r[3]) == 1]
    base = {(s, m): d["okeys"][i] for s, d in box.items() for i, m in enumerate(d["mols"])}
    ev_base = {("ev250", m): ev["ev250"]["okeys"][i] for i, m in enumerate(ev["ev250"]["mols"])}

    def ev_cmp(new):
        d = ev["ev250"]
        a = [rr_of(new[("ev250", m)], d["ans"][i]) for i, m in enumerate(d["mols"])]
        b = [rr_of(ev_base[("ev250", m)], d["ans"][i]) for i, m in enumerate(d["mols"])]
        return paired(a, b)

    def moves(new, old):
        return sum(1 for k in old if (new[k] or [None])[0] != (old[k] or [None])[0])

    res = dict(n_box=len(rows), n_tune=len(tune), n_hold=len(hold), grid={})
    for rule in grid():
        new = new_lists(box, rule)
        res["grid"][repr(rule)] = dict(tune=F2.compare(new, base, tune)["diff"])
    pick = choose({r: res["grid"][repr(r)]["tune"] for r in grid()})
    new = new_lists(box, pick)
    new_ev = new_lists(ev, pick)
    per_set = {}
    for s in BOX:
        ks = [r for r in rows if r[0] == s]
        per_set[s] = paired([rr_of(new[(r[0], r[1])], r[3]) for r in ks], [rr_of(base[(r[0], r[1])], r[3]) for r in ks])
        per_set[s]["first_moves"] = moves({(r[0], r[1]): new[(r[0], r[1])] for r in ks},
                                          {(r[0], r[1]): base[(r[0], r[1])] for r in ks})
    res["pick"] = dict(rule=list(pick), hold=F2.compare(new, base, hold), all_box_report=F2.compare(new, base, rows),
                       per_set=per_set, ev250=ev_cmp(new_ev), ev250_first_moves=moves(new_ev, ev_base))
    p = res["pick"]
    res["rule"] = dict(hold_d_ge_se=p["hold"]["diff"] >= p["hold"]["se"], ev250_d_ge_minus_se=p["ev250"]["diff"] >= -p["ev250"]["se"],
                       passed=verdict(p["hold"], p["ev250"]))
    return res


def shields(table, tau=0.80):
    """{set: {mol: True}} where the first guess has a library spectrum at least tau close (neglib's best)."""
    import pandas as pd  # noqa: PLC0415

    t = pd.read_parquet(table, columns=["set", "mol", "pos", "okey", "best"])
    t = t[t.pos == 0]
    out = {}
    for r in t.itertuples(index=False):
        out.setdefault(r.set, {})[str(r.mol)] = (bool(r.best >= tau), r.okey)
    return out


def sim2(out_dir, table, whole=False):
    """H-NET2: GNPS edges (sim6) and the first-guess shield; ev250 read with the shields of ev250x and ev250xx.

    whole (H-NET3): a shielded molecule keeps its whole list, as neon17 does."""
    import fuse2 as F2  # noqa: PLC0415
    from neglib import half, rr_of  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415

    box = load_sets(out_dir, BOX)
    ev = load_sets(out_dir, ("ev250",))
    sh = shields(table)
    bad = [(s, m) for s, d in box.items() for i, m in enumerate(d["mols"])
           if d["okeys"][i] and sh.get(s, {}).get(m, (False, d["okeys"][i][0]))[1] != d["okeys"][i][0]]
    if bad:
        raise SystemExit(f"the neglib table does not line up: {bad[:3]}")
    box_shield = {(s, m): v[0] for s in BOX for m, v in sh.get(s, {}).items()}
    rows = [(s, m, d["grp"][i], d["ans"][i]) for s, d in box.items() for i, m in enumerate(d["mols"])]
    tune = [r for r in rows if half(r[3]) == 0]
    hold = [r for r in rows if half(r[3]) == 1]
    base = {(s, m): d["okeys"][i] for s, d in box.items() for i, m in enumerate(d["mols"])}
    e = ev["ev250"]
    ev_base = {("ev250", m): e["okeys"][i] for i, m in enumerate(e["mols"])}

    def ev_cmp(rule, name):
        shield = {("ev250", m): v[0] for m, v in sh[name].items()}
        new = new_lists(ev, rule, shield=shield, sim_key="sim6", whole=whole)
        a = [rr_of(new[("ev250", m)], e["ans"][i]) for i, m in enumerate(e["mols"])]
        b = [rr_of(ev_base[("ev250", m)], e["ans"][i]) for i, m in enumerate(e["mols"])]
        out = paired(a, b)
        out["first_moves"] = sum(1 for k in ev_base if (new[k] or [None])[0] != (ev_base[k] or [None])[0])
        out["shielded"] = sum(1 for v in shield.values() if v)
        return out

    res = dict(n_box=len(rows), n_tune=len(tune), n_hold=len(hold),
               shielded={s: sum(1 for (x, _), v in box_shield.items() if x == s and v) for s in BOX}, grid={})
    for rule in grid():
        new = new_lists(box, rule, shield=box_shield, sim_key="sim6", whole=whole)
        res["grid"][repr(rule)] = dict(tune=F2.compare(new, base, tune)["diff"])
    pick = choose({r: res["grid"][repr(r)]["tune"] for r in grid()})
    new = new_lists(box, pick, shield=box_shield, sim_key="sim6", whole=whole)
    per_set = {}
    for s in BOX:
        ks = [r for r in rows if r[0] == s]
        per_set[s] = paired([rr_of(new[(r[0], r[1])], r[3]) for r in ks], [rr_of(base[(r[0], r[1])], r[3]) for r in ks])
        per_set[s]["first_moves"] = sum(1 for r in ks if (new[(r[0], r[1])] or [None])[0] != (base[(r[0], r[1])] or [None])[0])
    res["pick"] = dict(rule=list(pick), hold=F2.compare(new, base, hold), all_box_report=F2.compare(new, base, rows),
                       per_set=per_set, ev250x=ev_cmp(pick, "ev250x"), ev250xx=ev_cmp(pick, "ev250xx"))
    p = res["pick"]
    res["rule"] = dict(hold_d_ge_se=p["hold"]["diff"] >= p["hold"]["se"],
                       ev250x_ok=p["ev250x"]["diff"] >= -p["ev250x"]["se"], ev250xx_ok=p["ev250xx"]["diff"] >= -p["ev250xx"]["se"],
                       passed=verdict(p["hold"], p["ev250x"]) and verdict(p["hold"], p["ev250xx"]))
    return res


def main():
    cmd = sys.argv[1]
    if cmd in ("sim2", "sim3"):
        res = sim2(Path(sys.argv[2]), Path(sys.argv[3]), whole=cmd == "sim3")
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(dict(shielded=res["shielded"], pick=res["pick"], rule=res["rule"]), indent=1, default=str))
        return 0
    if cmd == "build":
        opt = dict(x.split("=", 1) for x in sys.argv[3:])
        build(Path(sys.argv[2]), opt.get("TAG", "s531neon"))
        return 0
    if cmd == "sim":
        res = sim(Path(sys.argv[2]))
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(dict(pick=res["pick"], rule=res["rule"]), indent=1, default=str))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
