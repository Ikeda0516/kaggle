#!/usr/bin/env python3
"""Faster training input for the CASMI spectrum models (11-16, user: 「GPUの高速化や軽量化などを一通り行ってください」; measured in
exp/2026-11-16/bench_speed.py: 7.6 -> 14.6 it/s on the base shape with the four changes below, the GPU shared with another job).
  1. the arrays live on the GPU (no per-batch CPU indexing and copy);
  2. batches of similar peak counts, each trimmed to its longest spectrum (rounded up to 8): attention cost follows the real length
     (mean 35 peaks, the arrays are padded to 64 or 128). Zero padding is masked in the models, so trimming does not change an output;
  3. AdamW(fused=True);  4. TF32 for the fp32 matmuls (the transformer itself runs in bf16 autocast).
  GpuArrays(data, dev).batch(idx)  -> the same tuple as tools/fpmodel.Data.batch(idx, dev)[0], trimmed
  bucketed(perm, npk, bs, rng)     -> the batches of one epoch (every index once; batches of similar length, in random order)
  setup()                          -> TF32 on;  adamw(params, lr, wd, betas) -> the fused optimizer when the device supports it
torch.compile is not used: the image has no C compiler (Inductor fails). Tests: tests/test_fastdata.py."""

import numpy as np


def bucketed(perm, npk, bs, rng, chunk=64):
    out = []
    for i in range(0, len(perm), bs * chunk):
        c = perm[i : i + bs * chunk]
        c = c[np.argsort(npk[c], kind="stable")]
        out += [c[j : j + bs] for j in range(0, len(c), bs)]
    return [out[k] for k in rng.permutation(len(out))]


def setup():
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def adamw(params, lr, weight_decay=0.01, betas=(0.9, 0.999)):
    import torch

    try:
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=weight_decay, betas=betas, fused=True
        )  # params may be parameter groups with their own weight_decay
    except (RuntimeError, TypeError, ValueError):
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=weight_decay, betas=betas
        )  # CPU / old torch


class GpuArrays:
    def __init__(s, data, dev):
        import torch

        T = lambda x, dt: torch.as_tensor(x, dtype=dt, device=dev)
        s.dev = dev
        s.mz, s.it, s.M = (
            T(data.MZ, torch.float32),
            T(data.IT, torch.float32),
            T(data.M, torch.float32),
        )
        s.adduct, s.mode, s.instr, s.ce = (
            T(data.adduct.astype(np.int64), torch.long),
            T(data.mode.astype(np.int64), torch.long),
            T(data.instr.astype(np.int64), torch.long),
            T(data.ce, torch.float32),
        )
        s.prec = T(data.PREC, torch.float32)
        s.npk = (data.IT > 0).sum(1).astype(np.int16)
        s.width = data.MZ.shape[1]

    def length(s, idx):
        return min(s.width, max(8, -(-int(s.npk[idx].max()) // 8) * 8))

    def batch(s, idx):
        import torch

        ii = torch.as_tensor(idx, device=s.dev)
        n = s.length(idx)
        return (
            s.mz[ii, :n],
            s.it[ii, :n],
            s.M[ii],
            s.adduct[ii],
            s.mode[ii],
            s.instr[ii],
            s.ce[ii],
        )
