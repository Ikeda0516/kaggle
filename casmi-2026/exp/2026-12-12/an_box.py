"""12-12 H-ANALOG (PLAN.md): the analog-conditioned scorers (tools/anrank.py) on the box lists after H-NET4, the registered choice and reading.

  $PY exp/2026-12-12/an_box.py base OUTDIR                     own/s531neontunenl@SET (tools/netlib_cell.py on s531neontunepc) + the shields
  $PY exp/2026-12-12/an_box.py score OUTDIR NAME=DIR ...       GPU; NAME.json: {set: {mol: [score per position]}}
  $PY exp/2026-12-12/an_box.py tune OUTDIR OUT.json NAME ...
  $PY exp/2026-12-12/an_box.py read OUTDIR OUT.json NAME FORM WEIGHT
DL-BoxII, cwd ~/casmi, PYTHONPATH as own3_s0.sh. Tests: tests/test_an_box.py."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools"), str(Path(__file__).resolve().parent)]
import own3 as O  # noqa: E402

BASE = Path("/var/tmp/casmi_base")
OWN = BASE / "allnb" / "own"
SRC, TAG = "s531neontunepc", "s531neontunenl"
BOX, EVS = ("np2b2f", "np3", "nk2f", "nkf"), ("ev250x", "ev250xx")
SPECS, NEAR = 8, 5
GRID = [("K", w) for w in (0.1, 0.2, 0.31, 0.45, 0.6, 0.8, 1.0)] + [("T", w) for w in (0.05, 0.1, 0.2, 0.4)]


def comp(s):
    return "ev250" if s.startswith("ev250") else s


def move(keys, score, form, w):
    """the new order of one list (no score: as it was)"""
    if score is None or len(score) != min(len(keys), 25) or len(score) < 3 or w == 0:
        return list(keys)
    z = O.zscore([np.nan if v is None else v for v in score])
    n = len(z)
    if form == "K":
        o = O.order(z, w)
    else:
        k = min(5, n)
        o = sorted(range(k), key=lambda p: (-(1.0 / (p + 1) + w * z[p]), p)) + list(range(k, n))
    return [keys[i] for i in o] + list(keys[n:])


def pairs(rows, lists, S):
    """how often the scorer puts the answer above a candidate that the list puts above it / below it"""
    h = [0, 0, 0, 0]
    for s, m, _, a in rows:
        k, v = lists[(s, m)][:25], S.get((s, m))
        if v is None or a not in k or len(v) != len(k) or v[k.index(a)] is None:
            continue
        p = k.index(a)
        for i in range(len(k)):
            if i != p and v[i] is not None:
                j = 0 if i < p else 2
                h[j], h[j + 1] = h[j] + (v[p] > v[i]), h[j + 1] + 1
    return dict(above=round(h[0] / max(h[1], 1), 3), n_above=h[1], below=round(h[2] / max(h[3], 1), 3), n_below=h[3])


def base(outdir):
    import netlib as N  # noqa: PLC0415
    import netlib_cell as L  # noqa: PLC0415
    from neglib import EV_DROP  # noqa: PLC0415
    from netprop_chain import libs_of  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    rows, ans, shield = N.box_rows(), answers_of("ev250"), {}
    for s in (*BOX, *EVS):
        mols = sorted(ans) if comp(s) == "ev250" else [r[1] for r in rows if r[0] == s]
        d = OWN / f"{TAG}@{s}"
        d.mkdir(exist_ok=True)
        info = L.run(OWN / f"{SRC}@{comp(s)}" / "submission.csv", BASE / "in" / f"{comp(s)}_comp" / "test.parquet", libs_of(s), d / "submission.csv",
                     mols=mols, drop=EV_DROP.get(s, ()))
        assert info["analogs"] == "on", info
        S = N.Set(s, Path.home() / "kg/casmi/work/netlib1212", mols)
        assert len(S.shield) == info["shielded"], (len(S.shield), info)
        shield[s] = dict(mols=mols, shield=sorted(S.shield))
        print(s, info, flush=True)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "base.json").write_text(json.dumps(shield))


def score(outdir, dirs):
    import anrank as A  # noqa: PLC0415
    import flare as L  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from neglib import EV_DROP, read_lists  # noqa: PLC0415
    from netlib import load_library  # noqa: PLC0415
    from netprop_chain import libs_of  # noqa: PLC0415
    from rdkit import Chem, RDLogger  # noqa: PLC0415
    from rdkit.Chem.Descriptors import ExactMolWt  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    dev, info = "cuda", json.loads((outdir / "base.json").read_text())
    nets = {}
    for n, d in dirs.items():
        c = torch.load(Path(d).expanduser() / "model.pt", map_location="cpu", weights_only=True)
        net = A.build(c["args"]["d"], c["args"]["enc"], c["args"]["dec"]).to(dev).eval()
        net.load_state_dict(c["model"])
        nets[n] = (net, c["args"]["mode"] == "an")
    res = {n: {} for n in nets}
    f = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    g = lambda v: torch.as_tensor(np.asarray(v).astype(np.int64), device=dev)
    for s in (*BOX, *EVS):
        test = pd.read_parquet(BASE / "in" / f"{comp(s)}_comp" / "test.parquet")
        x, mol, ok = O.prepare(test)
        pmz = test.precursor_mz.to_numpy(np.float64)
        qm, qi = A.clean(x["mz"], x["it"], pmz, 64)
        lib, smiles, _ = load_library(libs_of(s), drop=EV_DROP.get(s, ()))
        S = A.Finder(lib["M"], lib["W"], lib["pmz"].astype(np.float64), lib["pos"], dev)
        ban = torch.zeros(len(lib["pmz"]), dtype=torch.bool, device=dev)
        lists, shield = read_lists(OWN / f"{TAG}@{s}" / "submission.csv"), set(info[s]["shield"])
        mass, graph, out, npair = {}, {}, {n: {} for n in nets}, 0

        def gr(t):
            if t not in graph:
                graph[t] = L.graph_of(t)
            return graph[t]

        for m in info[s]["mols"]:
            smi = lists.get(m, [])[:25]
            if m in shield or len(smi) < 3:
                continue
            pair = []
            for r in np.flatnonzero((mol == m) & ok)[:SPECS]:
                if (qi[r] > 0).sum() < A.MINP:
                    continue
                n = 0
                for c, v in A.distinct(*S.top(qm[r], qi[r], pmz[r], x["mode"][r] == 0, ban, k=256), lib["sid"], keep=64):
                    k = lib["sid"][c]
                    if k not in mass:
                        t = Chem.MolFromSmiles(smiles[k])
                        mass[k] = ExactMolWt(t) if t is not None else np.nan
                    if abs(mass[k] - x["M"][r]) >= 0.5:
                        pair.append((r, c, v, k))
                        n += 1
                        if n == NEAR:
                            break
            if not pair:
                continue
            npair += len(pair)
            good = [i for i, t in enumerate(smi) if Chem.MolFromSmiles(t) is not None]
            am, ai = A.clean(lib["M"][[p[1] for p in pair]], lib["W"][[p[1] for p in pair]], lib["pmz"][[p[1] for p in pair]].astype(np.float64))
            rr = np.array([p[0] for p in pair])
            cm, ci = A.clean(x["mz"][rr], x["it"][rr], pmz[rr])
            wt = np.array([p[2] for p in pair])
            for name, (net, an) in nets.items():
                tot, take = np.zeros(len(good)), range(0, len(pair), 8)
                for i in take:
                    j = slice(i, i + 8)
                    q = dict(mz=f(cm[j]), it=f(ci[j]), pmz=f(pmz[rr[j]]), M=f(x["M"][rr[j]]), adduct=g(x["adduct"][rr[j]]), inst=g(x["inst"][rr[j]]), ce=f(x["ce"][rr[j]]))
                    a = dict(mz=f(am[j]), it=f(ai[j]), pmz=f(lib["pmz"][[p[1] for p in pair[j]]]), M=f([mass[p[3]] for p in pair[j]]), val=f(np.minimum(wt[j], 1)))
                    nb = len(q["M"])
                    ag = L.GpuGraphs(L.pack([gr(smiles[p[3]]) for p in pair[j]]), dev).batch(torch.arange(nb, device=dev))
                    cg = L.GpuGraphs(L.pack([gr(smi[i_]) for i_ in good] * nb), dev).batch(torch.arange(nb * len(good), device=dev))
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        sc = net(q, a, ag, cg, torch.full((nb,), an, device=dev)).float().cpu().numpy()
                    tot += (sc * wt[j][:, None]).sum(0)
                v = [None] * len(smi)
                for i_, t in zip(good, tot / wt.sum(), strict=True):
                    v[i_] = round(float(t), 5)
                out[name][m] = v
        for n in nets:
            res[n][s] = out[n]
        print(s, "lists", len(info[s]["mols"]), "shielded", len(shield), "scored", len(out[next(iter(nets))]), "pairs", npair, flush=True)
        del S, lib
    for n, r in res.items():
        (outdir / f"{n}.json").write_text(json.dumps(r))


def main():
    sys.path[:0] = ["src", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09", "exp/2026-12-11"]
    cmd, outdir = sys.argv[1], Path(sys.argv[2])
    if cmd == "base":
        return base(outdir)
    if cmd == "score":
        return score(outdir, dict(a.split("=", 1) for a in sys.argv[3:]))
    import fuse2 as F2  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from neglib import half, rr_of  # noqa: PLC0415
    from netlib import box_rows  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    out, names = Path(sys.argv[3]), sys.argv[4:] if cmd == "tune" else sys.argv[4:5]
    rows, ans = box_rows(), answers_of("ev250")
    K = {}
    for s in (*BOX, *EVS):
        mols = sorted(ans) if comp(s) == "ev250" else [r[1] for r in rows if r[0] == s]
        K |= {(s, m): k for m, k in E.key_lists(OWN / f"{TAG}@{s}" / "submission.csv", mols).items()}
    S = {n: {(s, m): v for s, d in json.loads((outdir / f"{n}.json").read_text()).items() for m, v in d.items()} for n in names}

    def lists(n, form, w):
        return {k: move(v, S[n].get(k), form, w) for k, v in K.items()}

    now = {k: list(v) for k, v in K.items()}
    part = [r for r in rows if half(r[3]) == (0 if cmd == "tune" else 1)]
    if cmd == "tune":
        tab = {}
        for form, w in GRID:  # K first, small weights first: a tie stays at the cautious end
            for n in names:
                tab[(n, form, w)] = F2.compare(lists(n, form, w), now, part)
        top = max(v["diff"] for v in tab.values())
        pick = next(k for k, v in tab.items() if v["diff"] >= top - 1e-12)
        res = dict(tune=[(*k, v["diff"], v["se"], v["better"], v["worse"], {s: x["diff"] for s, x in v["sets"].items()}) for k, v in tab.items()],
                   pairs={n: pairs(part, K, S[n]) for n in names}, scored={n: sum(k[0] in BOX for k in S[n]) for n in names},
                   choice=pick if top > 0 else None, choice_d=top)
    else:
        n, form, w = names[0], sys.argv[5], float(sys.argv[6])
        new = lists(n, form, w)
        h = F2.compare(new, now, part)
        res = dict(choice=(n, form, w), hold=h, all_box=F2.compare(new, now, rows), first_moves=sum(new[k][:1] != now[k][:1] for k in now if k[0] in BOX))
        for e in EVS:
            res[e] = paired([rr_of(new.get((e, m), []), ans[m]) for m in sorted(ans)], [rr_of(now.get((e, m), []), ans[m]) for m in sorted(ans)])
        need = 2 if form == "T" else 1
        res["rule"] = dict(hold=bool(h["diff"] >= need * h["se"] and h["diff"] > 0), ev=all(bool(res[e]["diff"] >= -res[e]["se"]) for e in EVS))
        res["rule"]["passed"] = all(res["rule"].values())
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return None


if __name__ == "__main__":
    main()
