"""The search space: configurations drawn from a number."""

import numpy as np

RUNGS = (8000, 24000, 72000, 216000)
CHOICES = dict(
    d=(128, 192, 192, 256, 256, 384),
    spec_layers=(1, 2, 2, 3, 4),
    mol_layers=(3, 4, 4, 5, 6, 8),
    cross=(0, 1, 1, 2, 2, 3),
    heads=(4, 8),
    drop=(0.0, 0.0, 0.05, 0.1, 0.2),
    n_neg=(7, 15, 15, 31, 31, 47),
    same_formula=(1.0, 1.0, 0.75, 0.5),
    batch=(32, 48, 64, 64),
    loss=("ce", "ce", "mrr", "mrr", "log", "pair"),
    tau=(0.5, 1.0, 1.0, 2.0),
    mix=(0.05, 0.1, 0.2, 0.5, 1.0),
    wd=(0.0, 0.01, 0.01, 0.05),
    warm=(0.02, 0.05, 0.1),
    peak_drop=(0.0, 0.0, 0.1, 0.2, 0.3),
    ppm=(0.0, 2.0, 5.0, 10.0),
    it_noise=(0.0, 0.1, 0.3),
    n_peak=(48, 64, 64, 96, 128),
    tims=(1.0, 1.0, 2.0, 4.0),
    nat=(0.0, 0.0, 0.5, 1.0, 2.0),
    cap=(4, 6, 8, 12),
    ema=(0.0, 0.0, 0.999, 0.9995),
    batch_neg=(0.0, 0.0, 0.25, 0.5),
)


def config(number):
    """Return the configuration of a number, the same everywhere."""
    rng = np.random.default_rng([20261129, number])
    c = {k: v[rng.integers(len(v))] for k, v in CHOICES.items()}
    c["lr"] = float(np.exp(rng.uniform(np.log(8e-5), np.log(1.2e-3))))
    if c["d"] == 384:
        c["n_neg"] = min(c["n_neg"], 31)
        c["batch"] = min(c["batch"], 48)
    if c["cross"] >= 2:
        c["n_neg"] = min(c["n_neg"], 31)
    return c


def mutate(c, number):
    """Return a neighbour of a good configuration."""
    rng = np.random.default_rng([77, number])
    out = dict(c)
    names = list(CHOICES)
    for k in rng.choice(names, rng.integers(1, 4), replace=False):
        v = CHOICES[k]
        out[str(k)] = v[rng.integers(len(v))]
    out["lr"] = float(
        np.clip(out["lr"] * np.exp(rng.normal(0, 0.35)), 4e-5, 2e-3)
    )
    if out["d"] == 384:
        out["n_neg"], out["batch"] = min(out["n_neg"], 31), 48
    if out["cross"] >= 2:
        out["n_neg"] = min(out["n_neg"], 31)
    return out
