"""11-16 (user: 「LLM_OPTIMIZATION.md などを参考にし、LLMに限らず、GPUの高速化や軽量化などを一通り行ってください。」): where a training step of
tools/fprank.py spends its time, and what each speed-up buys. One process, the real data, N warm-up + N timed steps per variant
(torch.cuda.synchronize around every part). Variants are cumulative unless named otherwise.
Run: tools/dock.sh run python exp/2026-11-16/bench_speed.py [--shape base|wide] [--steps 150] [--k 31] [--work DIR]"""

import argparse, json, math, sys, time
import numpy as np, torch

sys.path.insert(0, "tools")
import fpmodel as F, cv2 as V, fprank as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="base")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--k", type=int, default=31)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    if a.work:
        for m in (F, V, R):
            m.D = a.work
    d, L = dict(base=(256, 4), wide=(512, 6))[a.shape]
    dev = "cuda"
    data = F.Data(work=a.work or F.D, fp="morgan2")
    db = V.load_db(a.work or F.D)
    nbits = data.FP.shape[1] * 8
    ok = R.allowed_rows(data, db)
    S = R.NegSampler(db["mass"], ok, a.k, seed=0)
    FP = torch.as_tensor(db["fp"], device=dev)
    rng = np.random.default_rng(0)
    amp = dict(device_type="cuda", dtype=torch.bfloat16)
    bce = torch.nn.BCEWithLogitsLoss()
    sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    npk = (data.IT > 0).sum(1).astype(np.int16)
    print(
        f"shape {a.shape} d{d} L{L} bs {a.bs} K {a.k} nbits {nbits} peaks {data.MZ.shape[1]} | peaks per spectrum mean {npk[data.train_idx].mean():.1f}, p50 {np.median(npk[data.train_idx]):.0f}, p90 {np.quantile(npk[data.train_idx], 0.9):.0f}",
        flush=True,
    )
    G = {
        k: torch.as_tensor(v, device=dev)
        for k, v in dict(
            mz=data.MZ,
            it=data.IT,
            M=data.M,
            ad=data.adduct.astype(np.int64),
            mode=data.mode.astype(np.int64),
            inst=data.instr.astype(np.int64),
            ce=data.ce,
        ).items()
    }
    st = torch.as_tensor(data.struct.astype(np.int64), device=dev)

    def run(
        name,
        gpu_data=False,
        bucket=False,
        fused=False,
        half_bits=False,
        compile_=False,
        tf32=False,
        channels=None,
    ):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.manual_seed(0)
        model = F.build_model(d, L, 8, nbits).to(dev)
        opt = torch.optim.AdamW(
            model.parameters(), lr=3e-4, weight_decay=0.01, fused=fused
        )
        fwd = torch.compile(model, dynamic=True) if compile_ else model
        base = data.train_idx
        if bucket:  # batches of similar peak counts, trimmed to the batch's longest spectrum
            perm = rng.permutation(base)[
                : a.bs * 64 * ((2 * a.steps) // 64 + 1)
            ]
            chunks = [
                perm[i : i + a.bs * 64] for i in range(0, len(perm), a.bs * 64)
            ]
            batches = [
                c[np.argsort(npk[c], kind="stable")][j : j + a.bs]
                for c in chunks
                for j in range(0, len(c), a.bs)
            ]
            batches = [batches[i] for i in rng.permutation(len(batches))]
        else:
            perm = rng.permutation(base)
            batches = [
                perm[i : i + a.bs] for i in range(0, a.bs * 2 * a.steps, a.bs)
            ]
        T = dict(data=0.0, neg=0.0, fwd=0.0, loss=0.0, back=0.0)
        tot = 0.0
        lens = []
        for i in range(2 * a.steps):
            idx = np.sort(batches[i])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if gpu_data:
                ii = torch.as_tensor(idx, device=dev)
                n = int(npk[idx].max()) if bucket else data.MZ.shape[1]
                n = max(8, -(-n // 8) * 8)
                x = (
                    G["mz"][ii, :n],
                    G["it"][ii, :n],
                    G["M"][ii],
                    G["ad"][ii],
                    G["mode"][ii],
                    G["inst"][ii],
                    G["ce"][ii],
                )
            else:
                x, _ = data.batch(idx, dev)
                n = data.MZ.shape[1]
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            pos = data.struct[idx].astype(np.int64)
            cand = torch.as_tensor(
                np.concatenate([pos[:, None], S.draw(pos)], 1), device=dev
            )
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            with torch.autocast(**amp):
                z = fwd(*x)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            if half_bits:
                with torch.autocast(**amp):
                    bits = (
                        ((FP[cand].unsqueeze(-1) >> sh) & 1)
                        .flatten(-2)
                        .to(torch.bfloat16)
                    )
                    sc = torch.einsum("bkn,bn->bk", bits, z)
                l = torch.nn.functional.cross_entropy(
                    sc.float(),
                    torch.zeros(len(z), dtype=torch.long, device=dev),
                ) + bce(z.float(), bits[:, 0].float())
            else:
                z = z.float()
                bits = ((FP[cand].unsqueeze(-1) >> sh) & 1).flatten(-2).float()
                sc = torch.einsum("bkn,bn->bk", bits, z)
                l = torch.nn.functional.cross_entropy(
                    sc, torch.zeros(len(z), dtype=torch.long, device=dev)
                ) + bce(z, bits[:, 0])
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            t5 = time.perf_counter()
            if i >= a.steps:
                for k, v in zip(
                    T, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)
                ):
                    T[k] += v
                tot += t5 - t0
                lens.append(n)
        r = dict(
            name=name,
            it_s=round(a.steps / tot, 2),
            ms={k: round(1000 * v / a.steps, 1) for k, v in T.items()},
            mean_len=round(float(np.mean(lens)), 1),
            peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            loss=round(l.item(), 3),
        )
        print(json.dumps(r), flush=True)
        torch.cuda.reset_peak_memory_stats()
        return r

    out = [
        run("0 now (CPU arrays, 64 peaks padded)"),
        run("1 + data on the GPU", gpu_data=True),
        run("2 + length buckets, trimmed", gpu_data=True, bucket=True),
        run("3 + fused AdamW", gpu_data=True, bucket=True, fused=True),
        run(
            "4 + bits in bf16",
            gpu_data=True,
            bucket=True,
            fused=True,
            half_bits=True,
        ),
        run(
            "5 + TF32",
            gpu_data=True,
            bucket=True,
            fused=True,
            half_bits=True,
            tf32=True,
        ),
    ]
    try:
        out.append(
            run(
                "6 + torch.compile(dynamic)",
                gpu_data=True,
                bucket=True,
                fused=True,
                half_bits=True,
                tf32=True,
                compile_=True,
            )
        )
    except Exception as e:
        print("compile failed:", repr(e)[:300])
    json.dump(
        out,
        open(f"exp/2026-11-16/bench_speed_{a.shape}_k{a.k}.json", "w"),
        indent=1,
    )


if __name__ == "__main__":
    main()
