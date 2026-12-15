"""A small network over the candidates' features, trained for MRR@25.

The target is the Trust CV v4 of the clean sets. Trained on the tune
half (inner folds choose the epoch); the hold half and the later sets
are only reported, and no Public score enters. Every job also reports
how often the first candidate changes, and can be limited to small
moves.
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812  (the usual name)

from casmi.lab import chem, cvset, ens
from casmi.lab.names import LISTS, NUM, RANKS

# What one run of the 0.505 chain gives (with its neural_ours).
ONE_CHAIN = ("ma5_base", "own_p5")


def universe(sets, lists):
    """Return the candidates that the chains of the lists give.

    A candidate is in reach when one of the lists holds it or the 0.505
    chain scored it (its neural_ours rows).
    """
    u = sets.scored.clone()
    for n in lists:
        u |= ~torch.isnan(sets.rank[n])
    return sets.valid & u


def restricted(sets, lists):
    """Return a view of the sets limited to the reach of the lists."""
    if tuple(lists) == tuple(LISTS):
        return sets
    view = copy.copy(sets)
    view.valid = universe(sets, lists)
    view.hit = sets.hit & view.valid
    return view


def features(sets, models, lists=LISTS):
    """Return [mols, cands, features] (finite everywhere)."""
    x = []
    for n in lists:
        r = sets.rank[n]
        x.append(torch.nan_to_num(-torch.log(r), nan=-4.0))
        x.append(torch.isnan(r).float())
    x.append(sets.scored.float())
    for v in sets.num:
        x += [sets.zscore(v), torch.nan_to_num(v, nan=0.0).clamp(-20, 20) / 5]
    for v in sets.ranks:
        v = torch.nan_to_num(v, nan=0.0)
        x.append(torch.where(v > 0, -torch.log(v.clamp(min=1)), v * 0 - 4))
    for flat in models.values():
        x.append(sets.zscore(cvset.to_grid(sets, flat)))
    return torch.stack([v.float() for v in x], -1)


class Net(nn.Module):
    """Candidates see each other through mean and max summaries."""

    def __init__(self, n, c):
        super().__init__()
        d = c["width"]
        self.inp = nn.Linear(n, d)
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(c["drop"])
            )
            for _ in range(c["layers"])
        )
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, ok):
        h = F.gelu(self.inp(x))
        m = ok.unsqueeze(-1).to(h.dtype)
        for f in self.layers:
            mean = (h * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(
                min=1
            )
            top = (h + (m - 1) * 1e4).amax(1, keepdim=True)
            h = h + f(torch.cat([h, mean.expand_as(h), top.expand_as(h)], -1))
        return self.out(h).squeeze(-1)


def options(seed):
    """Return the options of a stacking job."""
    rng = np.random.default_rng([41, seed])

    def pick(*v):
        return v[rng.integers(len(v))]

    return dict(
        base=pick("own_p5", "own_p5", "own_k1p5", "ma5_base"),
        width=int(pick(16, 32, 64, 128)),
        layers=int(pick(0, 1, 2)),
        drop=float(pick(0.0, 0.1, 0.3)),
        lr=float(np.exp(rng.uniform(np.log(3e-4), np.log(1e-2)))),
        wd=float(pick(0.0, 0.01, 0.1, 0.5)),
        loss=pick("ce", "mrr", "log"),
        tau=float(pick(0.25, 0.5, 1.0)),
        epochs=int(pick(30, 60, 120)),
        bound=float(pick(0.0, 0.3, 0.7, 1.5)),
        n_models=int(pick(0, 1, 4, 8)),
        noise=float(pick(0.0, 0.1, 0.3)),
        guard=float(pick(0.0, 0.0, 1.0)),
        clean=bool(pick(0, 1, 1)),
        shuffle_seed=int(seed),
    )


def per_molecule(s, sets, c):
    """Return the loss of every molecule."""
    s = s.masked_fill(~sets.valid, -1e4)
    own = s.masked_fill(~sets.hit, -1e4).amax(1, keepdim=True)
    other = sets.valid & ~sets.hit
    gap = (s - own).masked_fill(~other, -1e4)
    if c["loss"] == "ce":
        x = torch.cat([torch.zeros_like(own), gap], 1)
        return torch.logsumexp(x, 1)
    rank = 1 + torch.sigmoid(gap / c["tau"]).sum(1)
    return -1 / rank if c["loss"] == "mrr" else rank.log()


def objective(s, sets, w, c):
    """Return the weighted loss (molecules that hold their answer)."""
    s = s.masked_fill(~sets.valid, -1e4)
    v = per_molecule(s, sets, c)
    ok = sets.hit.any(1)
    loss = (v * w * ok).sum() / (w * ok).sum().clamp(min=1e-9)
    if c["guard"] > 0:
        # A group may not get worse than the base list.
        now = v.new_zeros(())
        for m in sets.guard_rows:
            k = m * (w > 0) * ok
            n = k.sum().clamp(min=1e-9)
            now = now + F.relu(((v - c["start"]) * k).sum() / n)
        loss = loss + c["guard"] * now
    return loss


def fit(x, base, sets, w, c, seed, valid_w=None):
    """Return (scores, best epoch, net) of a network trained on w.

    Without valid_w the scores are those of the last epoch, and the net
    is left as it gave them.
    """
    torch.manual_seed(seed)
    c = dict(c, start=per_molecule(base, sets, c).detach())
    net = Net(x.shape[-1], c).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
    best = (-1e9, 0, base)

    def score():
        f = net(x, sets.valid)
        if c["bound"] > 0:
            f = c["bound"] * torch.tanh(f)
        return base + f

    for e in range(c["epochs"]):
        net.train()
        inp = x + c["noise"] * torch.randn_like(x) if c["noise"] else x
        f = net(inp, sets.valid)
        if c["bound"] > 0:
            f = c["bound"] * torch.tanh(f)
        loss = objective(base + f, sets, w, c)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if e % 3 == 2 or e == c["epochs"] - 1:
            net.eval()
            with torch.no_grad():
                s = score()
                v = sets.rr(s) @ (valid_w if valid_w is not None else w)
                if valid_w is None or float(v) > best[0]:
                    best = (float(v), e + 1, s)
    return best[2], best[1], net


def job(sets, models, seed, log=print, beat=None, lists=None, keep=None):
    """Run one stacking job; return its record.

    The number the runs are ordered by is out of fold: inside the tune
    half, every molecule is scored by networks that never saw it.
    With lists (H-STACK1), the features and the candidates are limited
    to what the chains of those lists give; the references stay those
    of the full sets. With keep, the final networks are saved there.
    """
    c = options(seed)
    full = sets
    one = lists is not None
    lists = tuple(lists) if one else LISTS
    if one and not set(lists) <= set(ONE_CHAIN):
        # universe() and features() always use the 0.505 chain's scored
        # candidates and evidence: other lists would mix two chains.
        raise ValueError(f"lists of one chain only: {ONE_CHAIN}")
    if c["base"] not in lists:
        c["base"] = "own_p5" if "own_p5" in lists else lists[0]
    sets = restricted(full, lists)
    models = dict(list(models.items())[: c["n_models"]])
    x = features(sets, models, lists)
    tune = torch.as_tensor(sets.tune, device=x.device)
    inside = x[tune][sets.valid[tune]]
    mu, sd = inside.mean(0), inside.std(0) + 1e-3
    x = ((x - mu) / sd).clamp(-6, 6) * sets.valid.unsqueeze(-1)
    base = sets.listed(c["base"])
    base = torch.where(torch.isfinite(base), base, -9.0)
    fold = np.array([chem.bucket(k, "lab-inner", 4) for k in sets.m_key])
    sets.guard_rows = [
        torch.as_tensor(sets.m_set == g, device=x.device) for g in ens.GUARD
    ]
    clean = sets.clean

    def weigh(mask):
        """Return training weights (clean = without the leaky sets)."""
        return sets.weights(mask & clean if c["clean"] else mask)

    epochs = []
    for k in range(4):
        a = weigh(sets.tune & (fold != k))
        b = sets.weights(sets.tune & sets.clean & (fold == k))
        epochs.append(fit(x, base, sets, a, c, seed + k, b)[1])
        if beat:
            beat()
    c2 = dict(c, epochs=max(3, int(np.median(epochs))))
    oof = base.clone()
    for k in range(4):
        a = weigh(sets.tune & (fold != k))
        s = fit(x, base, sets, a, c2, seed + 20 + k)[0]
        m = torch.as_tensor(fold == k, device=x.device)
        oof[m] = s[m]
        if beat:
            beat()
    w = weigh(sets.tune)
    finals = []
    for k in range(4):
        finals.append(fit(x, base, sets, w, c2, seed + 10 + k))
        if beat:
            beat()
    s = sum(f[0] for f in finals) / 4
    if not (torch.isfinite(s).all() and torch.isfinite(oof).all()):
        raise FloatingPointError("the stack's scores are not finite")
    if keep is not None:
        save(keep, [f[2] for f in finals], mu, sd, c2, models, lists, x)
        meta = json.loads((Path(keep) / "stack.json").read_text())
        meta["sets"] = list(full.names)
        (Path(keep) / "stack.json").write_text(json.dumps(meta, indent=1))
    refs = ens.references(full)
    out = ens.report(sets, sets.rr(s), refs)
    inner = {n: cvset.summary(sets, sets.rr(oof), r) for n, r in refs.items()}
    for n in out:
        out[n]["tune_fit"] = out[n]["clean_tune"]
        for k in ("tune", "tune_se", "clean_tune", "clean_tune_se"):
            out[n][k] = inner[n][k]
    log(f"stack {seed} epochs {epochs} oof {out['p5']['clean_tune']:+.4f}")
    more = dict(lists=list(lists)) if one else {}
    return dict(
        kind="stack1" if one else "stack",
        seed=seed,
        options=c2,
        epochs=epochs,
        tune=(out["p5"]["clean_tune"] + out["base"]["clean_tune"]) / 2,
        models=list(models),
        first_changed=ens.moved(
            full, s.masked_fill(~sets.valid, float("-inf"))
        ),
        **more,
        **out,
    )


def save(folder, nets, mu, sd, c, models, lists, x):
    """Save the final networks and what is needed to repeat them."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            nets=[{k: v.cpu() for k, v in n.state_dict().items()} for n in nets],
            mu=mu.cpu(),
            sd=sd.cpu(),
        ),
        folder / "stack.pt",
    )
    meta = dict(
        options=c,
        models=list(models),
        lists=list(lists),
        num=list(NUM),
        ranks=list(RANKS),
        n_features=int(x.shape[-1]),
    )
    (folder / "stack.json").write_text(json.dumps(meta, indent=1))


def load(folder):
    """Return what save wrote."""
    folder = Path(folder)
    out = json.loads((folder / "stack.json").read_text())
    out.update(
        torch.load(folder / "stack.pt", map_location="cpu", weights_only=True)
    )
    return out


@torch.no_grad()
def rescore(saved, sets, models):
    """Return the scores of saved networks on sets ([mols, cands]).

    models: {run id: flat scores}; the saved ids must all be there.
    Candidates out of reach of the lists (and padding) get -inf.
    """
    lists = saved["lists"]
    view = restricted(sets, lists)
    use = {m: models[m] for m in saved["models"]}
    x = features(view, use, lists)
    same = saved.get("num", list(NUM)) == list(NUM) and saved.get(
        "ranks", list(RANKS)
    ) == list(RANKS)
    if x.shape[-1] != saved["n_features"] or not same:
        raise ValueError("the features differ from the saved ones")
    mu, sd = saved["mu"].to(x.device), saved["sd"].to(x.device)
    x = ((x - mu) / sd).clamp(-6, 6) * view.valid.unsqueeze(-1)
    c = saved["options"]
    base = view.listed(c["base"])
    base = torch.where(torch.isfinite(base), base, -9.0)
    total = torch.zeros_like(base)
    for state in saved["nets"]:
        net = Net(x.shape[-1], c).to(x.device)
        net.load_state_dict(state)
        net.eval()
        f = net(x, view.valid)
        if c["bound"] > 0:
            f = c["bound"] * torch.tanh(f)
        total = total + base + f
    out = total / len(saved["nets"])
    return out.masked_fill(~view.valid, float("-inf"))
