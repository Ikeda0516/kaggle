"""The ranking model: a spectrum, a molecule, how well they match."""

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812  (the usual name)

from casmi.lab import chem


class Fourier(nn.Module):
    """Sine features of a mass at many scales (0.002 to 2,000 Da)."""

    def __init__(self, d, n=24):
        super().__init__()
        scale = torch.logspace(-2.7, 3.3, n)
        self.register_buffer("w", 6.2831853 / scale, persistent=False)
        self.out = nn.Linear(2 * n, d)

    def forward(self, x):
        a = x.unsqueeze(-1) * self.w
        return self.out(torch.cat([a.sin(), a.cos()], -1).to(x.dtype))


def block(d, heads, drop):
    """Return one pre-norm transformer layer."""
    return nn.TransformerEncoderLayer(
        d, heads, 2 * d, drop, "gelu", batch_first=True, norm_first=True
    )


class Spectrum(nn.Module):
    """Peaks (and one precursor token) -> tokens."""

    def __init__(self, d, layers, heads, drop):
        super().__init__()
        self.mz, self.loss = Fourier(d), Fourier(d)
        self.it = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.add = nn.Embedding(len(chem.ADDUCTS) + 1, d)
        self.layers = nn.ModuleList(
            block(d, heads, drop) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, mz, it, prec, add):
        with torch.autocast("cuda", enabled=False):
            m = torch.cat([prec[:, None], mz], 1).float()
            e = self.mz(m) + self.loss((prec[:, None] - m).float())
        w = torch.cat([torch.ones_like(prec)[:, None], it.float()], 1)
        z = e + self.it(torch.stack([w, (w + 1e-4).log() / 5], -1))
        z = torch.cat([z[:, :1] + self.add(add)[:, None], z[:, 1:]], 1)
        pad = w <= 0
        for f in self.layers:
            z = f(z, src_key_padding_mask=pad)
        return self.norm(z), pad


class Molecule(nn.Module):
    """Atoms and bonds -> atom tokens (edge-typed message passing)."""

    def __init__(self, d, layers, drop):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(n, d) for n in chem.SIZES)
        self.edge = nn.ModuleList(nn.Embedding(5, d) for _ in range(layers))
        self.mlp = nn.ModuleList(
            nn.Sequential(
                nn.Linear(2 * d, 2 * d),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(2 * d, d),
            )
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))

    def forward(self, atoms, bonds):
        """Return (tokens [N, A, d], empty [N, A])."""
        n, a = atoms.shape[:2]
        real = atoms[..., 0] > 0
        flat = atoms[real].long()
        x = sum(e(flat[:, i]) for i, e in enumerate(self.emb))
        place = real.flatten().cumsum(0) - 1
        row = torch.arange(n, device=atoms.device)[:, None] * a
        use = bonds[..., 2] > 0
        i = place[(bonds[..., 0] + row)[use]]
        j = place[(bonds[..., 1] + row)[use]]
        t = bonds[..., 2][use].long()
        src, dst, typ = torch.cat([i, j]), torch.cat([j, i]), t.repeat(2)
        for e, f, ln in zip(self.edge, self.mlp, self.norms, strict=True):
            msg = F.gelu(x[src] + e(typ))
            agg = torch.zeros_like(x).index_add_(0, dst, msg.to(x.dtype))
            x = ln(x + f(torch.cat([x, agg], -1)))
        out = x.new_zeros(n, a, x.shape[-1])
        out[real] = x
        return out, ~real


class Cross(nn.Module):
    """Atoms look at the peaks."""

    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d) for _ in range(3))
        self.q, self.kv = nn.Linear(d, d), nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * d, d),
        )
        self.h = heads

    def forward(self, x, z, pad):
        """x [B, C, A, d], z [B, P, d], pad [B, P] (True = empty)."""
        b, c, a, d = x.shape
        q = self.q(self.n1(x)).reshape(b, c * a, self.h, -1).transpose(1, 2)
        k, v = self.kv(self.n2(z)).chunk(2, -1)
        k = k.reshape(b, -1, self.h, d // self.h).transpose(1, 2)
        v = v.reshape(b, -1, self.h, d // self.h).transpose(1, 2)
        mask = (~pad)[:, None, None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(b, c, a, d)
        x = x + self.o(y)
        return x + self.ff(self.n3(x))


def pool(x, pad):
    """Return mean and max over the tokens that are not empty."""
    keep = (~pad).unsqueeze(-1).to(x.dtype)
    mean = (x * keep).sum(-2) / keep.sum(-2).clamp(min=1)
    top = x.masked_fill(pad.unsqueeze(-1), -1e4).amax(-2)
    return torch.cat([mean, top], -1)


class Ranker(nn.Module):
    """Score every candidate of every spectrum."""

    def __init__(self, c):
        super().__init__()
        d, drop = c["d"], c["drop"]
        self.spec = Spectrum(d, c["spec_layers"], c["heads"], drop)
        self.mol = Molecule(d, c["mol_layers"], drop)
        self.cross = nn.ModuleList(
            Cross(d, c["heads"], drop) for _ in range(c["cross"])
        )
        self.ps, self.pm = nn.Linear(2 * d, d), nn.Linear(2 * d, d)
        self.scale = nn.Parameter(torch.tensor(2.3))
        self.head = nn.Sequential(
            nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1)
        )

    def forward(self, mz, it, prec, add, atoms, bonds):
        """Return the scores [B, C] of the candidates' graphs."""
        b, c = atoms.shape[:2]
        most = int((atoms[..., 0] > 0).sum(-1).max())
        atoms = atoms[:, :, : max(1, most)]
        z, zpad = self.spec(mz, it, prec, add)
        x, xpad = self.mol(atoms.flatten(0, 1), bonds.flatten(0, 1))
        s, m = self.ps(pool(z, zpad)), self.pm(pool(x, xpad))
        h = None
        if len(self.cross):
            y = x.reshape(b, c, x.shape[1], -1)
            for f in self.cross:
                y = f(y, z, zpad)
            h = pool(y, xpad.reshape(b, c, -1)).float()
        # Full precision from here: isomers differ by very little.
        with torch.autocast(mz.device.type, enabled=False):
            s = F.normalize(s.float(), dim=-1)
            m = F.normalize(m.float(), dim=-1).reshape(b, c, -1)
            out = torch.einsum("bd,bcd->bc", s, m)
            out = out * self.scale.exp().clamp(max=100)
            if h is not None:
                s2 = s[:, None].expand(-1, c, -1)
                out = out + self.head(torch.cat([h, s2], -1)).squeeze(-1)
        return out


def loss_fn(kind, s, tau=1.0, mix=0.2):
    """Return a loss of scores whose column 0 is the right answer."""
    ce = F.cross_entropy(s, torch.zeros(len(s), dtype=torch.long).to(s.device))
    gap = s[:, 1:] - s[:, :1]
    finite = torch.isfinite(gap)
    gap = gap.masked_fill(~finite, -1e4)
    if kind == "ce":
        return ce
    if kind == "mrr":
        rank = 1 + torch.sigmoid(gap / tau).sum(1)
        return mix * ce - (1 / rank).mean()
    if kind == "pair":
        return F.softplus(gap / tau).sum(1).mean() / max(1, gap.shape[1] / 8)
    if kind == "log":
        rank = 1 + torch.sigmoid(gap / tau).sum(1)
        return mix * ce + rank.log().mean()
    raise ValueError(kind)
