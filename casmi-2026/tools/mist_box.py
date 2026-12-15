#!/usr/bin/env python3
"""Runs ONLY inside tools/dbox.sh (keyless, no network): MIST's released model code (read-only mount) and one pickled checkpoint ->
4096-bit probabilities for the rows that tools/mist_rr.py prep wrote (11-18, H-MIST in PLAN.md).
  python -I mist_box.py --code /kaggle/input/mist/MIST-main/src --ckpt /kaggle/input/mist/mist_msg_aug.ckpt --inp /kaggle/input/mistq --out /kaggle/working
Model construction follows src/mist/data/input_signal.py: ScaledMIST(**config['model']) with the 'ema_model' state (strict)."""

import argparse, os, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=512)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import torch
    from mist.models.scaled_mist import ScaledMIST

    ck = torch.load(
        a.ckpt, map_location="cpu", weights_only=False
    )  # a pickle: this is why the file runs in the box
    model = ScaledMIST(**ck["config"]["model"])
    model.load_state_dict(ck["ema_model"], strict=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    print(
        "MIST",
        ck["config"].get("data", {}).get("dataset_name"),
        "step",
        ck.get("step"),
        "device",
        dev,
        flush=True,
    )
    for name in ("A", "B", "C"):
        p = os.path.join(a.inp, f"{name}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        N = len(z["lengths"])
        out = np.zeros((N, 4096), np.float16)
        T = lambda v, dt: torch.as_tensor(v, dtype=dt, device=dev)
        with torch.inference_mode():
            for i in range(0, N, a.bs):
                s = slice(i, i + a.bs)
                b = dict(
                    form_vec=T(
                        z["form_vec"][s].astype(np.float32), torch.float32
                    ),
                    ion_vec=T(z["ion_vec"][s].astype(np.int64), torch.long),
                    intens=T(z["intens"][s], torch.float32),
                    types=T(z["types"][s].astype(np.int64), torch.long),
                    num_peaks=T(z["lengths"][s].astype(np.int64), torch.long),
                    instruments=T(
                        z["instruments"][s].astype(np.int64), torch.long
                    ),
                )
                pr, _ = model(b)
                out[s] = pr.float().cpu().numpy().astype(np.float16)
        assert np.isfinite(out.astype(np.float32)).all()
        np.savez(os.path.join(a.out, f"mist_out_{name}.npz"), probs=out)
        print(name, N, "rows", flush=True)


if __name__ == "__main__":
    main()
