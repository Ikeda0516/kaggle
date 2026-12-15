"""12-12 H-NET4 and H-P5IN (PLAN.md): more edges for the network stage (tools/netprop_cell.py), and what P5's slots can give at most.

  $PY exp/2026-12-12/netlib.py edges OUTDIR SET ...          SET = np2b2f np3 nk2f nkf ev250x ev250xx; one json per set
  $PY exp/2026-12-12/netlib.py tune OUTDIR OUT.json          the tune half: arms a, b, c (registered grid)
  $PY exp/2026-12-12/netlib.py read OUTDIR OUT.json ARM...   hold and ev250x / ev250xx once (the arm printed by tune)
  $PY exp/2026-12-12/netlib.py p5 OUT.json                   H-P5IN stage 1: the ceiling
Tests: tests/test_netlib.py. DL-BoxII, cwd ~/casmi, PYTHONPATH as own3_s0.sh."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools")]
import netprop_cell as C  # noqa: E402

TAG = "s531neontunepc"
BASE = Path("/var/tmp/casmi_base")
OWN = BASE / "allnb" / "own"
BOX = ("np2b2f", "np3", "nk2f", "nkf")
EVS = ("ev250x", "ev250xx")
W, TOL = 0.02, 0.02
FLOOR, MIN_PEAKS, TOP_SPEC, KEEP = 0.55, 6, 400, 40
BIO = np.array([0, 14.01565, 15.99491, 2.01565, 18.01056, 28.03130, 27.99491, 30.01056, 31.98983, 32.02621, 42.01056, 43.98983, 68.06260,
                79.95682, 86.00039, 132.04226, 146.05791, 146.03678, 162.05282, 162.03169, 176.03209, 176.04734])
TAU2 = (0.75, 0.65, 0.55)
TAUL, LAML = (0.8, 0.7, 0.6), (0.5, 1.0, 2.0)


def is_bio(dm, tol=0.01):
    return bool(np.isfinite(dm) and (np.abs(BIO - abs(dm)) <= tol).any())


# ---------------------------------------------------------------- library side: packed spectra
def pack(off, mz, it, pmz, k=60):
    """flat peaks with offsets -> (mz [n, k], w [n, k]) as netprop_cell.prep: below precursor - 0.5, the k strongest, sqrt, unit length"""
    n = len(off) - 1
    row = np.repeat(np.arange(n), np.diff(off))
    ok = (mz < pmz[row] - 0.5) & (it > 0)
    row, mz, it = row[ok], mz[ok], it[ok]
    o = np.lexsort((-it, row))
    row, mz, it = row[o], mz[o], it[o]
    start = np.searchsorted(row, np.arange(n))
    pos = np.arange(len(row)) - start[row]
    ok = pos < k
    M, I = np.zeros((n, k), np.float32), np.zeros((n, k), np.float32)
    M[row[ok], pos[ok]], I[row[ok], pos[ok]] = mz[ok], np.sqrt(it[ok])
    s = np.linalg.norm(I, axis=1, keepdims=True)
    return M, np.divide(I, s, out=np.zeros_like(I), where=s > 0)


def list_parts(col):
    """pyarrow list column -> (offsets, flat float32)"""
    a = col.combine_chunks()
    a = a.chunk(0) if hasattr(a, "chunk") else a
    off = np.asarray(a.offsets)
    return off - off[0], np.asarray(a.values, np.float32)[off[0] : off[-1]]


def load_library(libs, drop=()):
    """-> dict(M, W, pmz, pos [bool: positive mode], sid [index into smiles/keys]), smiles, keys"""
    import pyarrow.parquet as pq  # noqa: PLC0415

    parts, book, smiles, keys = [], {}, [], []

    def sid(ks, ss):
        out = np.empty(len(ks), np.int32)
        for i, (k, s) in enumerate(zip(ks, ss, strict=True)):
            if k not in book:
                book[k] = len(keys)
                keys.append(k)
                smiles.append(s)
            out[i] = book[k]
        return out

    def add(M, I, pmz, mode, ks, ss):
        good = np.array([bool(k) and bool(s) for k, s in zip(ks, ss, strict=True)]) & np.isfinite(pmz) & ((I > 0).sum(1) >= MIN_PEAKS)
        g = np.flatnonzero(good)
        parts.append((M[g], I[g], pmz[g].astype(np.float32), np.array([C._mode(mode[i]) == "positive" for i in g], bool),
                      sid([ks[i] for i in g], [ss[i] for i in g])))

    pf = pq.ParquetFile(str(libs["train"]))
    cols = ["inchikey14", "normalized_smiles", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "ingest_lib"]
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols)
        if drop:
            t = t.filter(np.array([x not in drop for x in t.column("ingest_lib").to_pylist()]))
        if not t.num_rows:
            continue
        off, mz = list_parts(t.column("ms2_mzs"))
        _, it = list_parts(t.column("ms2_normalized_intensities"))
        pmz = t.column("precursor_mz").to_numpy().astype(np.float64)
        add(*pack(off, mz, it, pmz), pmz, t.column("ionization_mode").to_pylist(), t.column("inchikey14").to_pylist(),
            t.column("normalized_smiles").to_pylist())
    t = pq.read_table(str(libs["mb"]), columns=["inchikey", "smiles", "ion_mode", "precursor_mz", "mzs", "intensities"]).to_pandas()
    t = t[t.precursor_mz.notna() & t.mzs.notna()]
    off = np.concatenate([[0], np.cumsum([len(x) for x in t.mzs])])
    pmz = t.precursor_mz.to_numpy(np.float64)
    add(*pack(off, np.concatenate(list(t.mzs)).astype(np.float32), np.concatenate(list(t.intensities)).astype(np.float32), pmz), pmz,
        t.ion_mode.tolist(), [str(x or "")[:14] for x in t.inchikey], t.smiles.tolist())
    d = Path(libs["gnps"])
    m = pq.read_table(d / "ext_meta.parquet", columns=["inchikey14", "normalized_smiles", "ionization_mode", "precursor_mz"]).to_pandas()
    mz, it = np.load(d / "ext_mz.npy", allow_pickle=False), np.load(d / "ext_in.npy", allow_pickle=False)
    pmz = m.precursor_mz.to_numpy(np.float64)
    add(*pack(np.arange(len(m) + 1) * mz.shape[1], mz.ravel().astype(np.float32), it.ravel().astype(np.float32), np.nan_to_num(pmz)), pmz,
        m.ionization_mode.tolist(), m.inchikey14.tolist(), m.normalized_smiles.tolist())
    M, I, p, pos, s = (np.concatenate([x[i] for x in parts]) for i in range(5))
    return dict(M=M, W=I, pmz=p, pos=pos, sid=s), smiles, keys


def table(mz, w, size, dev):
    """a dense lookup of one query: bin -> weight, spread to the two bins beside it (the larger one wins)"""
    import torch  # noqa: PLC0415

    t = torch.zeros(size, device=dev)
    b = torch.as_tensor(np.floor(mz / W).astype(np.int64), device=dev)
    v = torch.as_tensor(w.astype(np.float32), device=dev)
    for d in (-1, 0, 1):
        i = (b + d).clamp(0, size - 1)
        t = t.scatter_reduce(0, i, v, "amax")
    return t


class Search:
    """an upper bound of the modified cosine against every library spectrum (no one-to-one rule), then the exact value for the best"""

    def __init__(s, lib, dev):
        import torch  # noqa: PLC0415

        s.lib, s.dev = lib, dev
        s.size = int(max(2000, float(lib["pmz"].max()) + 5) / W) + 2
        s.b = torch.as_tensor(np.floor(lib["M"] / W).astype(np.int32), device=dev)
        nl = np.where(lib["W"] > 0, lib["pmz"][:, None] - lib["M"], 0)
        s.nl = torch.as_tensor(np.floor(nl / W).astype(np.int32), device=dev)
        s.w = torch.as_tensor(lib["W"], device=dev)
        s.pos = torch.as_tensor(lib["pos"], device=dev)

    def bound(s, q):
        import torch  # noqa: PLC0415

        mz, w, pmz = q
        a, b = table(mz, w, s.size, s.dev), table(pmz - mz, w, s.size, s.dev)
        sc, n = [], []
        for i in range(0, len(s.w), 500_000):
            h = torch.maximum(a[s.b[i : i + 500_000].long()], b[s.nl[i : i + 500_000].long()]) * (s.w[i : i + 500_000] > 0)
            sc.append((h * s.w[i : i + 500_000]).sum(1))
            n.append((h > 0).sum(1))
        return torch.cat(sc), torch.cat(n)

    def query(s, q, positive):
        """-> {sid: best exact modified cosine among the library spectra of the same ion mode (>= MIN_PEAKS matched, >= FLOOR)}"""
        sc, n = s.bound(q)
        sc = sc * (s.pos == positive) * (n >= MIN_PEAKS)
        v, i = sc.topk(min(TOP_SPEC, len(sc)))
        out = {}
        for j, x in zip(i.cpu().numpy(), v.cpu().numpy(), strict=True):
            if x < FLOOR:
                break
            keep = s.lib["W"][j] > 0
            c, k = C.modcos(q, (s.lib["M"][j][keep].astype(float), s.lib["W"][j][keep].astype(float), float(s.lib["pmz"][j])), with_n=True)
            if k >= MIN_PEAKS and c >= FLOOR:
                g = int(s.lib["sid"][j])
                out[g] = max(out.get(g, 0.0), c)
        return out


# ---------------------------------------------------------------- edges of one set
def edges(outdir, sets):
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from rdkit import Chem, RDLogger  # noqa: PLC0415
    from rdkit.Chem.Descriptors import ExactMolWt  # noqa: PLC0415

    import own3 as O  # noqa: PLC0415
    from neglib import EV_DROP  # noqa: PLC0415
    from netprop_chain import libs_of  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    outdir.mkdir(parents=True, exist_ok=True)
    for s in sets:
        comp = "ev250" if s.startswith("ev250") else s
        test = pd.read_parquet(BASE / "in" / f"{comp}_comp" / "test.parquet")
        x, _, _ = O.prepare(test)
        sp, mass = {}, {}
        for r, m0 in zip(test.itertuples(index=False), x["M"], strict=True):
            m = str(r.molecule_id)
            sp.setdefault(m, []).append((str(r.ionization_mode)[:3].lower(), C.prep(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)))
            mass.setdefault(m, []).append(float(m0))
        mass = {m: float(np.nanmedian(v)) if np.isfinite(v).any() else None for m, v in mass.items()}
        ids = sorted(sp)
        pairs = []
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                c = C.mol_sim(sp[a], sp[b], MIN_PEAKS)
                if c >= FLOOR:
                    pairs.append((a, b, c))
        lib, smiles, _ = load_library(libs_of(s), drop=EV_DROP.get(s, ()))
        S = Search(lib, dev)
        near = {}
        for m in ids:
            best = {}
            for mode, q in sp[m]:
                if len(q[0]) < MIN_PEAKS:
                    continue
                for g, c in S.query(q, mode == "pos").items():
                    best[g] = max(best.get(g, 0.0), c)
            rows = []
            for g, c in sorted(best.items(), key=lambda t: (-t[1], t[0]))[: 4 * KEEP]:
                mol = Chem.MolFromSmiles(smiles[g])
                if mol is not None and mass[m] is not None:
                    rows.append((smiles[g], round(c, 5), round(ExactMolWt(mol) - mass[m], 4)))
            near[m] = rows
        (outdir / f"{s}.json").write_text(json.dumps(dict(mass=mass, pairs=pairs, near=near, n_lib=len(lib["pmz"]))))
        n = [len([1 for r in v if abs(r[2]) >= 0.5]) for v in near.values()]
        print(s, "molecules", len(ids), "library spectra", len(lib["pmz"]), "test pairs", len(pairs), "with an analog", sum(k > 0 for k in n), flush=True)
        del S, lib


# ---------------------------------------------------------------- the judged order
def new_order(n, cn, cl, lam_l, k, keep):
    """positions sorted by 1/rank + 2 cn + lam_l cl inside the top k; keep = the position that must stay first (None: free)"""
    k = min(k, n)
    if k < 2:
        return list(range(n))
    head = sorted(range(k), key=lambda p: (-(1.0 / (p + 1) + C.NP_LAM * float(cn[p]) + lam_l * float(cl[p])), p))
    if keep is not None:
        head = [keep] + [p for p in head if p != keep]
    return head + list(range(k, n))


def test_refs(m, pairs_of, mass, tau2):
    """neighbours inside the test: the current edges, and the looser ones whose mass difference is in the table"""
    out = []
    for o, c in pairs_of.get(m, []):
        if c >= C.NP_TAU or (tau2 is not None and c >= tau2 and mass[m] is not None and mass[o] is not None and is_bio(mass[m] - mass[o])):
            out.append((o, c))
    return sorted(out)


def lib_refs(rows, tau, gate, top=5):
    """the closest `top` library structures at least tau close, never the same mass (that is the chain's own library match)"""
    ok = [(s, c) for s, c, dm in rows if c >= tau and abs(dm) >= 0.5 and (not gate or is_bio(dm))]
    return ok[:top]


class Set:
    def __init__(s, name, outdir, mols=None):
        import sameenv as E  # noqa: PLC0415
        from neglib import EV_DROP, read_lists  # noqa: PLC0415
        from netprop_chain import libs_of  # noqa: PLC0415

        comp = "ev250" if name.startswith("ev250") else name
        s.name, path = name, OWN / f"{TAG}@{comp}" / "submission.csv"
        d = json.loads((outdir / f"{name}.json").read_text())
        s.lists = read_lists(path)
        s.mols = [m for m in (mols if mols is not None else sorted(s.lists)) if m in s.lists]
        s.keys = E.key_lists(path, s.mols)
        assert all(len(s.keys.get(m, [])) == len(s.lists[m]) for m in s.mols), "keys do not line up"
        s.mass, s.near = d["mass"], d["near"]
        inside = set(s.mols)
        s.pairs = {}
        for a, b, c in d["pairs"]:
            if a in inside and b in inside:
                s.pairs.setdefault(a, []).append((b, c))
                s.pairs.setdefault(b, []).append((a, c))
        need = {x for m in s.mols for x in s.lists[m][: C.NP_K]} | {r[0] for m in s.mols for r in s.near.get(m, [])}
        ks, s.bits = C._keys_and_bits(sorted(need))
        firsts = {ks[s.lists[m][0]] for m in s.mols if s.lists[m] and ks.get(s.lists[m][0])}
        refs = C.library_refs(libs_of(name), firsts, drop=EV_DROP.get(name, ()))
        import pandas as pd  # noqa: PLC0415

        q = pd.read_parquet(BASE / "in" / f"{comp}_comp" / "test.parquet", columns=["molecule_id", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"])
        s.shield = set()
        for r in q.itertuples(index=False):
            m = str(r.molecule_id)
            if m not in inside or m in s.shield or not s.lists[m]:
                continue
            u, mode = C._vec(r.ms2_mzs, r.ms2_normalized_intensities), C._mode(r.ionization_mode)
            if any(mo == mode and C._cos(u, v) >= C.NP_SHIELD for mo, v in refs.get(ks.get(s.lists[m][0]), [])):
                s.shield.add(m)

    def run(s, tau2=None, lib=None):
        """lib = (tau, lam, gate, keep1) -> {mol: keys in the new order}"""
        out = {}
        for m in s.mols:
            L, n = s.lists[m], len(s.lists[m])
            if m in s.shield or n < 2:
                out[m] = s.keys[m]
                continue
            cand = [s.bits.get(x) for x in L[: C.NP_K]]
            zero = [0.0] * len(cand)

            def cons(refs):
                return C.consensus(cand, refs, 1) if refs else zero

            now = new_order(n, cons([(c, [s.bits.get(s.lists[o][0])]) for o, c in test_refs(m, s.pairs, s.mass, None) if s.lists[o]]), zero, 0.0, C.NP_K, None)
            if tau2 is None and lib is None:
                out[m] = [s.keys[m][p] for p in now]
                continue
            cn = cons([(c, [s.bits.get(s.lists[o][0])]) for o, c in test_refs(m, s.pairs, s.mass, tau2) if s.lists[o]])
            cl, lam, keep = zero, 0.0, None
            if lib is not None:
                cl, lam = cons([(c, [s.bits.get(x)]) for x, c in lib_refs(s.near.get(m, []), lib[0], lib[2])]), lib[1]
                keep = now[0] if lib[3] else None
            out[m] = [s.keys[m][p] for p in new_order(n, cn, cl, lam, C.NP_K, keep)]
        return out


def grid_a():
    return [(t, None) for t in TAU2]


def grid_b():
    """from the cautious end: rank 1 kept, the mass gate on, a small lam, a high tau"""
    return [(None, (t, lam, g, k)) for k in (True, False) for g in (True, False) for lam in LAML for t in TAUL]


def best(tune):
    """{params: value} in the cautious order -> the first of the best"""
    top = max(tune.values())
    return next(p for p, v in tune.items() if v >= top - 1e-12)


def box_rows():
    import pandas as pd  # noqa: PLC0415

    import varfuse as V  # noqa: PLC0415
    from no7_judge import drop_multiplex  # noqa: PLC0415

    rows, _ = V.load([TAG])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    return drop_multiplex(rows, dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)))


def p5(out):
    """the ceiling of any re-ordering inside P5's slots: the answer moves to the first P5 slot of its list"""
    import fuse2 as F2  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from neglib import half, read_lists  # noqa: PLC0415

    rows, now, top, res = box_rows(), {}, {}, {}
    for s in BOX:
        path = OWN / f"{TAG}@{s}" / "submission.csv"
        mols = [r[1] for r in rows if r[0] == s]
        ans = {r[1]: r[3] for r in rows if r[0] == s}
        L, K = read_lists(path), E.key_lists(path, mols)
        o = pd.read_parquet(OWN / f"s531snap@{s}" / "neural_ours.parquet", columns=["molecule_id", "smiles"])
        scored = {str(m): set(g) for m, g in o.groupby(o.molecule_id.astype(str)).smiles}
        hit, slots, total = [], 0, 0
        for m in mols:
            k = K.get(m, [])
            assert len(k) == len(L.get(m, [])), m
            at = [i for i, x in enumerate(L.get(m, [])) if scored.get(m) and x not in scored[m]]
            slots, total = slots + len(at), total + len(k)
            new = list(k)
            if ans[m] in k and k.index(ans[m]) in at:
                i = k.index(ans[m])
                hit.append((i + 1, at[0] + 1))
                new = list(k)
                rest = [k[j] for j in at if j != i]
                for j, v in zip(at, [k[i], *rest], strict=True):
                    new[j] = v
            now[(s, m)], top[(s, m)] = k, new
        res[s] = dict(n=len(mols), p5_slot_share=round(slots / max(total, 1), 3), answer_in_p5=len(hit), rank_and_first_p5_slot=sorted(hit))
    res["ceiling"] = F2.compare(top, now, rows)
    res["ceiling_tune"] = F2.compare(top, now, [r for r in rows if half(r[3]) == 0])
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def main():
    sys.path[:0] = ["src", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09", "exp/2026-12-11"]
    cmd = sys.argv[1]
    if cmd == "edges":
        return edges(Path(sys.argv[2]), sys.argv[3:])
    if cmd == "p5":
        return p5(Path(sys.argv[2]))
    import fuse2 as F2  # noqa: PLC0415
    from neglib import half, rr_of  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    outdir, out = Path(sys.argv[2]), Path(sys.argv[3])
    rows = box_rows()
    sets = {s: Set(s, outdir, [r[1] for r in rows if r[0] == s]) for s in BOX}

    def lists(p):
        return {(s, m): k for s in BOX for m, k in sets[s].run(*p).items()}

    now = lists((None, None))
    part = [r for r in rows if half(r[3]) == (0 if cmd == "tune" else 1)]
    if cmd == "tune":
        raw = {(s, m): sets[s].keys[m] for s in BOX for m in sets[s].mols}
        res = dict(check_current_netprop=F2.compare(now, raw, rows), shielded={s: len(v.shield) for s, v in sets.items()})
        tab = {}
        for name, g in (("a", grid_a()), ("b", grid_b())):
            c = {p: F2.compare(lists(p), now, part) for p in g}
            tab |= {(name, p): v for p, v in c.items()}
            res[name] = [(p, v["diff"], v["se"], v["better"], v["worse"], {s: x["diff"] for s, x in v["sets"].items()}) for p, v in c.items()]
            res[f"best_{name}"] = p = best({p: v["diff"] for p, v in c.items()})
        pc = (res["best_a"][0], res["best_b"][1])
        v = tab[("c", pc)] = F2.compare(lists(pc), now, part)
        res["c"] = [(pc, v["diff"], v["se"], v["better"], v["worse"], {s: x["diff"] for s, x in v["sets"].items()})]
        order = {k: v["diff"] for k, v in tab.items()}
        res["choice"] = best(order)
        res["choice_d"] = order[best(order)]
    else:
        p = json.loads(sys.argv[4])
        p = (p[0], tuple(p[1]) if p[1] is not None else None)
        new = lists(p)
        ans = answers_of("ev250")
        res = dict(params=p, hold=F2.compare(new, now, part), all_box=F2.compare(new, now, rows),
                   first_moves=sum(new[k][:1] != now[k][:1] for k in now))
        for e in EVS:
            S = Set(e, outdir, sorted(ans))
            a, b = S.run(*p), S.run()
            res[e] = paired([rr_of(a.get(m, []), ans[m]) for m in sorted(ans)], [rr_of(b.get(m, []), ans[m]) for m in sorted(ans)])
        res["rule"] = dict(hold=bool(res["hold"]["diff"] >= res["hold"]["se"]), ev=all(bool(res[e]["diff"] >= -res[e]["se"]) for e in EVS))
        res["rule"]["passed"] = all(res["rule"].values())
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return None


if __name__ == "__main__":
    main()
