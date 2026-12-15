"""The CV sets as tensors, and MRR@25 of many orders at once."""

import json
import zlib
from pathlib import Path

import numpy as np
import torch

from casmi.lab.names import CLEAN, LISTS, OLD, PARTS

MISS = 40.0


class Sets:
    """Molecules x candidates tensors of the given CV sets."""

    def __init__(self, folder, names, device="cpu"):
        self.names = [n for n in names if (folder / f"{n}.npz").exists()]
        z = [np.load(folder / f"{n}.npz") for n in self.names]
        off = np.cumsum([0] + [len(x["m_key"]) for x in z])
        mol = np.concatenate([x["c_mol"] + o for x, o in zip(z, off)])
        self.n, self.device = int(off[-1]), device
        first = np.r_[0, np.flatnonzero(np.diff(mol)) + 1]
        size = np.diff(np.r_[first, len(mol)])
        start = np.zeros(self.n, int)
        start[mol[first]] = first
        self.width = int(size.max())
        self.c_mol, self.c_pos = mol, np.arange(len(mol)) - start[mol]

        def cat(k):
            return np.concatenate([x[k] for x in z])

        def grid(a, fill):
            g = np.full((self.n, self.width), fill, a.dtype)
            g[self.c_mol, self.c_pos] = a
            return torch.as_tensor(g, device=device)

        self.valid = grid(np.ones(len(mol), bool), False)
        self.hit = grid(cat("c_hit"), False)
        self.scored = grid(cat("c_scored") > 0, False)
        lists = cat("c_lists")
        self.rank = {n: grid(lists[:, i], np.nan) for i, n in enumerate(LISTS)}
        num, ranks = cat("c_num"), cat("c_ranks")
        self.num = [grid(num[:, i], np.nan) for i in range(num.shape[1])]
        self.ranks = [grid(ranks[:, i], 0) for i in range(ranks.shape[1])]
        self.atoms, self.bonds = cat("c_atoms"), cat("c_bonds")
        self.ok, self.key = cat("c_ok"), cat("c_key")
        self.q_mol = np.concatenate([x["q_mol"] + o for x, o in zip(z, off)])
        self.q = {k: cat(f"q_{k}") for k in ("mz", "it", "prec", "add")}
        self.m_key, self.m_set = cat("m_key"), cat("m_set")
        self.half, self.fresh = cat("m_half"), cat("m_fresh")
        self.cv = np.repeat(self.names, np.diff(off))
        self.cv_c = self.cv[self.c_mol]
        seen, first_seen = set(), np.zeros(self.n, bool)
        for i, k in enumerate(zip(self.m_key, self.m_set, strict=True)):
            if k not in seen:
                seen.add(k)
                first_seen[i] = True
        self.uniq = first_seen
        self.old = np.isin(self.cv, OLD) & self.uniq
        self.tune = self.old & (self.half == 0)
        self.hold = self.old & (self.half == 1)
        self.clean = np.isin(self.cv, CLEAN)
        self.later = ~np.isin(self.cv, OLD) & self.uniq & self.fresh
        self.tag = {
            n: zlib.crc32("".join(z_["c_key"]).encode())
            for n, z_ in zip(self.names, z, strict=True)
        }

    def weights(self, mask):
        """Return the v4 weights of a subset of molecules (sum 1)."""
        w, total = np.zeros(self.n), 0.0
        for share, groups in PARTS:
            m = mask & np.isin(self.m_set, groups)
            if m.any():
                w[m] = share / m.sum()
                total += share
        return torch.as_tensor(
            w / max(total, 1e-9), dtype=torch.float32, device=self.device
        )

    def chain(self, name="ma5_base"):
        """Return the list score -log(rank); not listed = far behind."""
        r = self.rank[name]
        miss = MISS + 0.01 * torch.arange(self.width, device=self.device)
        r = torch.where(torch.isnan(r), miss.to(r.dtype), r)
        return -torch.log(r)

    def listed(self, name="ma5_base"):
        """Return the list as it is: the others are out."""
        r = self.rank[name]
        return torch.where(torch.isnan(r), float("-inf"), -torch.log(r))

    def p5(self):
        """Return our own list (the late candidates dropped)."""
        return self.listed("own_p5")

    def zscore(self, x):
        """Standardise over each molecule's candidates (NaN -> 0)."""
        ok = torch.isfinite(x) & self.valid
        n = ok.sum(1, keepdim=True).clamp(min=1)
        v = torch.where(ok, x, torch.zeros_like(x))
        mean = v.sum(1, keepdim=True) / n
        var = (torch.where(ok, x - mean, v * 0) ** 2).sum(1, keepdim=True) / n
        z = (x - mean) / (var.sqrt() + 1e-6)
        return torch.where(ok, z, torch.zeros_like(z)).clamp(-6, 6)

    def rr(self, score):
        """Return RR@25 per molecule of scores [..., mols, cands]."""
        return rr(score, self.valid, self.hit)


def rr(score, valid, hit):
    """Return RR@25 of scores [..., mols, cands] (-inf = not listed)."""
    s = score.masked_fill(~valid, float("-inf"))
    s = torch.where(torch.isnan(s), float("-inf"), s)
    own = s.masked_fill(~hit, float("-inf")).amax(-1, keepdim=True)
    width = valid.shape[-1]
    pos = torch.arange(width, device=s.device)
    at = torch.where(hit, pos, width).amin(-1, keepdim=True)
    ahead = (s > own) | ((s == own) & (pos < at))
    rank = 1 + (ahead & valid).sum(-1)
    good = torch.isfinite(own.squeeze(-1)) & (rank <= 25)
    return torch.where(good, 1.0 / rank, 0.0)


def load(folder, names=OLD, device="cpu"):
    """Return the sets of a pack folder."""
    return Sets(Path(folder) / "cv", names, device)


def to_grid(sets, flat):
    """Return a flat per-candidate array as a [mols, cands] tensor."""
    g = np.full((sets.n, sets.width), np.nan, np.float32)
    g[sets.c_mol, sets.c_pos] = flat
    return torch.as_tensor(g, device=sets.device)


def summary(sets, rr, ref):
    """Return the numbers of an order against a reference."""
    out = {}
    d = (rr - ref).cpu().numpy()
    for name, use in (
        ("tune", sets.tune),
        ("hold", sets.hold),
        ("clean_tune", sets.tune & sets.clean),
        ("clean_hold", sets.hold & sets.clean),
    ):
        w = sets.weights(use).cpu().numpy()
        out[name] = float((w * d).sum())
        out[f"{name}_se"] = se(d, sets.m_set, use)
    out["hold_groups"] = {
        str(k): [
            int(m.sum()),
            round(float(d[m].mean()), 4),
            round(float(d[m].std() / np.sqrt(m.sum())), 4),
        ]
        for k in sorted(set(sets.m_set))
        if (m := sets.hold & (sets.m_set == k)).any()
    }
    return out


def se(d, groups, mask):
    """Return the SE of the v4 mean (molecules drawn inside parts)."""
    var, total = 0.0, 0.0
    for share, g in PARTS:
        x = d[mask & np.isin(groups, g)]
        if len(x):
            var += share**2 * x.var() / len(x)
            total += share
    return float(np.sqrt(var) / max(total, 1e-9))


def dump(path, obj):
    """Write JSON whole or not at all."""
    part = Path(f"{path}.part")
    part.write_text(json.dumps(obj, indent=1, sort_keys=True))
    part.replace(path)
