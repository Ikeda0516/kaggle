"""Train one ranking model on the pack and score the CV candidates."""

import contextlib
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from casmi.lab import cvset, net

LAMBDAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 2.0)
MEMORY = 9.5


class Data:
    """The training pack, on the GPU."""

    def __init__(self, folder, device, mode="cv"):
        f = Path(folder)
        self.dev, self.meta = device, json.loads((f / "base.json").read_text())

        def ld(name):
            return np.load(f / f"{name}.npy", mmap_mode="r")

        self.atoms = torch.as_tensor(np.array(ld("mol_atoms"))).to(device)
        self.bonds = torch.as_tensor(np.array(ld("mol_bonds"))).to(device)
        formula = np.array(ld("mol_formula"))
        size = np.bincount(formula)
        start = np.cumsum(np.r_[0, size])[:-1]
        self.formula = torch.as_tensor(formula.astype(np.int64)).to(device)
        self.start = torch.as_tensor(start).to(device)
        self.size = torch.as_tensor(size).to(device)
        mass = np.array(ld("mol_mass"))
        order = np.argsort(mass, kind="stable")
        self.order = torch.as_tensor(order).to(device)
        place = np.empty_like(order)
        place[order] = np.arange(len(order))
        self.place = torch.as_tensor(place).to(device)
        self.nat = torch.as_tensor(np.array(ld("mol_nat"))).to(device)
        keep = np.ones(len(ld("tr_mol")), bool)
        if mode == "cv":
            keep &= ~np.array(ld("tr_fresh")) & ~np.array(ld("tr_cv"))
            keep &= ~np.array(ld("tr_np"))
        self.keep = np.flatnonzero(keep)
        mol = np.array(ld("tr_mol"))[self.keep].astype(np.int64)
        self.mol = torch.as_tensor(mol).to(device)
        self.lib = np.array(ld("tr_lib"))[self.keep]
        for k in ("mz", "it", "prec", "add"):
            a = np.array(ld(f"tr_{k}"))
            a = a if len(keep) == len(self.keep) else a[self.keep]
            t = torch.as_tensor(a if k != "add" else a.astype(np.int64))
            setattr(self, k, t.to(device))

    def weights(self, c):
        """Return the sampling weights of the spectra."""
        mol = self.mol.cpu().numpy()
        n = np.bincount(mol, minlength=len(self.formula))[mol]
        w = np.minimum(n, c["cap"]) / n
        libs = self.meta["libs"]
        if "enveda-180" in libs:
            is_tims = self.lib == libs.index("enveda-180")
            w = w * np.where(is_tims, c["tims"], 1.0)
        nat = self.nat.cpu().numpy()[mol]
        w = w * np.exp(c["nat"] * np.clip(nat, -2, 2) / 2)
        return torch.as_tensor(np.cumsum(w / w.sum()), device=self.dev)

    def negatives(self, mol, n, share, gen):
        """Return n wrong structures for each (same formula first)."""
        b = len(mol)
        f = self.formula[mol]
        size = self.size[f][:, None]
        u = torch.rand(b, n, generator=gen, device=self.dev)
        same = self.start[f][:, None] + (u * size).long().clamp(max=10**9)
        same = torch.minimum(same, self.start[f][:, None] + size - 1)
        k = torch.randint(1, 60, (b, n), generator=gen, device=self.dev)
        sign = torch.randint(0, 2, (b, n), generator=gen, device=self.dev)
        at = self.place[mol][:, None] + k * (2 * sign - 1)
        near = self.order[at.clamp(0, len(self.order) - 1)]
        pick = torch.rand(b, n, generator=gen, device=self.dev) < share
        neg = torch.where(pick & (size > 3), same, near)
        return neg, neg == mol[:, None]


def batch_of(d, c, cdf, gen):
    """Return one training batch (candidate 0 is right)."""
    u = torch.rand(c["batch"], generator=gen, device=d.dev, dtype=cdf.dtype)
    i = torch.searchsorted(cdf, u).clamp(max=len(cdf) - 1)
    mol = d.mol[i]
    n_in = int(round(c["n_neg"] * c["batch_neg"]))
    neg, bad = d.negatives(mol, c["n_neg"] - n_in, c["same_formula"], gen)
    if n_in:
        j = torch.randint(
            0, len(mol), (len(mol), n_in), generator=gen, device=d.dev
        )
        other = mol[j]
        neg = torch.cat([neg, other], 1)
        bad = torch.cat([bad, other == mol[:, None]], 1)
    same = neg[:, :, None] == neg[:, None, :]
    bad = bad | same.tril(-1).any(-1)
    cand = torch.cat([mol[:, None], neg], 1)
    p = c["n_peak"]
    mz, it, prec = d.mz[i, :p], d.it[i, :p].float(), d.prec[i]
    if c["peak_drop"] > 0:
        gone = torch.rand(it.shape, generator=gen, device=d.dev)
        it = it * (gone >= c["peak_drop"])
    if c["it_noise"] > 0:
        e = torch.randn(it.shape, generator=gen, device=d.dev)
        it = it * (e * c["it_noise"]).exp()
    if c["ppm"] > 0:
        e = torch.randn(mz.shape, generator=gen, device=d.dev)
        mz = mz * (1 + e * c["ppm"] * 1e-6)
    return mz, it, prec, d.add[i], d.atoms[cand], d.bonds[cand], bad


def amp():
    """Return the mixed-precision context (half precision on a GPU)."""
    if torch.cuda.is_available():
        return torch.autocast("cuda", torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def score_cv(model, sets, n_peak, dev, pairs=1024):
    """Return the mean score of every CV candidate (NaN = no graph)."""
    model.eval()
    n, width = len(sets.c_mol), sets.width
    rows = np.full((sets.n, width), -1)
    rows[sets.c_mol, sets.c_pos] = np.arange(n)
    rows = np.where((rows >= 0) & sets.ok[rows], rows, -1)
    some = (rows >= 0).sum(1)
    total, count = np.zeros(n), np.zeros(n)
    order = np.argsort(some[sets.q_mol], kind="stable")
    k = 0
    while k < len(order):
        size = max(1, int(some[sets.q_mol[order[k]]]))
        q = order[k : k + max(1, min(64, pairs // size))]
        k += len(q)
        r = rows[sets.q_mol[q]]
        r = -np.sort(-r, axis=1)[:, : max(1, int(some[sets.q_mol[q]].max()))]
        use = r >= 0
        if not use.any():
            continue
        atoms = sets.atoms[r] * use[..., None, None].astype(np.uint8)
        bonds = sets.bonds[r] * use[..., None, None].astype(np.uint8)
        x = {a: torch.as_tensor(v[q]).to(dev) for a, v in sets.q.items()}
        with amp():
            s = model(
                x["mz"][:, :n_peak],
                x["it"][:, :n_peak].float(),
                x["prec"],
                x["add"].long(),
                torch.as_tensor(atoms).to(dev),
                torch.as_tensor(bonds).to(dev),
            )
        s = s.float().cpu().numpy()
        np.add.at(total, r[use], s[use])
        np.add.at(count, r[use], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan).astype(np.float32)


def judge(sets, flat):
    """Return the numbers of a model's scores on the CV sets.

    The weight lambda is chosen on the tune half only, for each of two
    base lists (p5 = late candidates dropped, base = the 0.505 list).
    """
    good = flat[sets.ok]
    if not np.isfinite(good).all() or good.std() < 1e-6:
        raise FloatingPointError("the scores are not finite or constant")
    z = sets.zscore(cvset.to_grid(sets, flat))
    out = {}
    for name in ("p5", "base"):
        s0 = sets.p5() if name == "p5" else sets.listed("ma5_base")
        ref, best = sets.rr(s0), None
        for lam in LAMBDAS:
            r = cvset.summary(sets, sets.rr(s0 + lam * z), ref)
            if best is None or r["tune"] > best["tune"]:
                best = dict(r, lam=lam)
        out[name] = best
    alone = sets.rr(torch.where(sets.valid, z, z * 0 - 9))
    out["alone"] = cvset.summary(sets, alone, alone * 0)
    return out


class PausedError(Exception):
    """The run stops here and continues later from its checkpoint."""


class Checkpoint:
    """The state of a training on the disk (every ten minutes)."""

    def __init__(self, path, every=600):
        self.path, self.every, self.last = path, every, time.time()

    def due(self):
        """Tell whether it is time to write."""
        return self.path and time.time() - self.last > self.every

    def save(self, step, model, opt, ema, gen, hist, run):
        """Write the state whole or not at all."""
        if not self.path:
            return
        part = Path(f"{self.path}.part")
        state = dict(
            step=step,
            model=model.state_dict(),
            opt=opt.state_dict(),
            ema=None if ema is None else ema.state_dict(),
            gen=gen.get_state(),
            hist=hist,
            run=run,
        )
        torch.save(state, part)
        part.replace(self.path)
        self.last = time.time()

    def load(self, model, opt, ema, gen, dev):
        """Return (step, hist, run); zeros without a checkpoint."""
        if not self.path or not Path(self.path).exists():
            return 0, [], 0.0
        try:
            s = torch.load(self.path, map_location=dev, weights_only=True)
            model.load_state_dict(s["model"])
            opt.load_state_dict(s["opt"])
            if ema is not None:
                ema.load_state_dict(s["ema"])
            gen.set_state(s["gen"].cpu())
            return s["step"], list(s["hist"]), s["run"]
        except Exception:  # noqa: BLE001  (a torn file: start again)
            Path(self.path).unlink(missing_ok=True)
            return 0, [], 0.0


def train(d, c, steps, seed, log=print, stop=None, ckpt=None):
    """Return the trained model and the training history.

    stop() is asked every 50 steps; if it says yes the state is saved
    and PausedError is raised.
    """
    torch.manual_seed(seed)
    gen = torch.Generator(d.dev).manual_seed(seed)
    model = net.Ranker(c).to(d.dev)
    fused = d.dev.type == "cuda"
    opt = torch.optim.AdamW(
        model.parameters(), lr=c["lr"], weight_decay=c["wd"], fused=fused
    )
    ema = copy.deepcopy(model) if c["ema"] > 0 else None
    keep = Checkpoint(ckpt)
    first, hist, run = keep.load(model, opt, ema, gen, d.dev)
    if first:
        log(f"continues at step {first}")
    warm = max(1, int(steps * c["warm"]))
    cdf, t0 = d.weights(c), time.time()
    for k in range(first, steps):
        up = (k + 1) / warm
        down = 0.5 * (1 + np.cos(np.pi * max(0, k - warm) / (steps - warm)))
        for g in opt.param_groups:
            g["lr"] = float(c["lr"] * min(up, max(down, 0.01)))
        *x, bad = batch_of(d, c, cdf, gen)
        with amp():
            s = model(*x)
        s = torch.cat([s[:, :1], s[:, 1:].masked_fill(bad, -1e4)], 1)
        loss = net.loss_fn(c["loss"], s, c["tau"], c["mix"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            with torch.no_grad():
                rate = min(c["ema"], (k + 1) / (k + 10))
                pe, pm = list(ema.parameters()), list(model.parameters())
                torch._foreach_lerp_(pe, pm, 1 - rate)
        if (k + 1) % 10 == 0:
            run += (s[:, 0] >= s.amax(1)).float().mean().item() / 50
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss at step {k}")
        if (k + 1) % 500 == 0:
            hist.append(round(run, 4))
            run = 0.0
            if (k + 1) % 4000 == 0:
                log(f"step {k + 1} top1 {hist[-1]} {time.time() - t0:.0f}s")
        if (k + 1) % 50 == 0 and k + 1 < steps:
            halt = stop is not None and stop()
            if halt or keep.due():
                keep.save(k + 1, model, opt, ema, gen, hist, run)
            if halt:
                raise PausedError(f"at step {k + 1}")
    return (ema if ema is not None else model).eval(), hist


def limit_memory(dev):
    """Keep this process below the declared GPU memory."""
    if dev.type == "cuda":
        total = torch.cuda.get_device_properties(dev).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(
            min(0.95, MEMORY / total), dev
        )
