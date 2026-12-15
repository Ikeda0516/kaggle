"""tools/fastdata.py (11-16): GPU-resident arrays, length-bucketed and trimmed batches (CPU in the tests)."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, fastdata as FD
from test_fpmodel import fake_work


def test_bucketed_covers_every_index_once_in_batches_of_similar_length():
    rng = np.random.default_rng(0)
    npk = rng.integers(1, 65, 10_000).astype(np.int16)
    perm = rng.permutation(10_000)
    b = FD.bucketed(perm, npk, 32, rng, chunk=8)
    assert sorted(np.concatenate(b).tolist()) == list(range(10_000)) and all(
        len(x) <= 32 for x in b
    )
    spread = np.mean([npk[x].max() - npk[x].min() for x in b])
    assert spread < 12  # a random batch of 32 would span about 60
    assert not all(
        npk[b[i]].max() <= npk[b[i + 1]].max() for i in range(len(b) - 1)
    )  # the batch order is shuffled


def test_gpu_arrays_batch_is_the_cpu_batch_trimmed_and_the_model_does_not_notice(
    tmp_path, monkeypatch
):
    import torch

    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    d = F.Data()
    G = FD.GpuArrays(d, "cpu")
    idx = np.array([3, 7, 20, 40])
    x0, _ = d.batch(idx, "cpu")
    x1 = G.batch(idx)
    n = G.length(idx)
    assert (
        n == 8
        and x1[0].shape == (4, 8)
        and torch.equal(x1[0], x0[0][:, :8])
        and torch.equal(x1[1], x0[1][:, :8])
        and (x0[1][:, 8:] == 0).all()
    )
    for a, b in zip(x0[2:], x1[2:]):
        assert torch.equal(a, b) or (torch.isnan(a) & torch.isnan(b)).all()
    torch.manual_seed(0)
    m = F.build_model(32, 2, 4, 64).eval()
    with torch.no_grad():
        assert torch.allclose(
            m(*x0), m(*x1), atol=1e-5
        )  # trimming the masked padding changes nothing
    FD.setup()
    opt = FD.adamw(m.parameters(), 1e-3)
    assert opt.defaults["lr"] == 1e-3
