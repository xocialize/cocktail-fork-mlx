# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""Generate golden tensors from the upstream PyTorch MRX (default_ checkpoint).

Captures every boundary intermediate so the MLX port can be parity-tested
layer-by-layer, not just end-to-end. Run inside .venv-oracle with the upstream
repo on sys.path.
"""
import sys
from pathlib import Path

import numpy as np
import torch

REF = Path(__file__).resolve().parents[1] / "refs" / "cocktail-fork-separation"
sys.path.insert(0, str(REF))

import mrx as M  # noqa: E402

CKPT = REF / "checkpoints" / "default_mrx_pre_trained_weights.pth"
OUT = Path(__file__).resolve().parents[1] / "tests" / "goldens"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    torch.manual_seed(1234)
    model = M.MRX().eval()
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))

    # Seeded stereo input: 2 channels x ~0.75s @ 44.1kHz (enough frames for 8192 window).
    n_samples = 33075
    x = torch.randn(2, n_samples, dtype=torch.float32) * 0.1

    g = {"input": x.numpy(), "n_samples": np.array(n_samples)}

    with torch.no_grad():
        # --- Stage 1: per-resolution STFT + encoder ---
        encoded, original = [], []
        for i, (wl, enc) in enumerate(zip(model._window_lengths, model._encoders)):
            spec = M._stft(x, wl, model._n_hop)          # complex [ch, freqs, frames]
            e = enc(spec)                                 # [ch*?, frames, hidden]
            original.append(spec)
            encoded.append(e)
            g[f"stft_{wl}_real"] = spec.real.numpy()
            g[f"stft_{wl}_imag"] = spec.imag.numpy()
            g[f"enc_{wl}"] = e.numpy()

        # --- Stage 2: CrossNet ---
        cross = model._cross_net(encoded)                 # [*, frames, 2*hidden]
        g["cross_net"] = cross.numpy()
        # also capture cross_1 (pre-LSTM mean) for isolating the LSTM
        cross_1 = torch.mean(torch.stack(encoded), dim=0)
        g["cross_1"] = cross_1.numpy()
        for bi, layer in enumerate(model._cross_net.lstm):
            g[f"lstm_branch_{bi}"] = layer(cross_1)[0].numpy()

        # --- Stage 3: decoders + masks + istft per source/res ---
        for si, src_dec in enumerate(model._decoders):
            multi = []
            for ri, (cspec, dec) in enumerate(zip(original, src_dec)):
                mask = dec(cross)
                g[f"mask_src{si}_res{ri}"] = mask.numpy()
                mask = mask.transpose(-1, -2).reshape(cspec.shape)
                masked = mask * cspec
                wav = M._istft(masked, model._n_hop, n_samples)
                g[f"istft_src{si}_res{ri}"] = wav.numpy()
                multi.append(wav)
            g[f"source_{si}"] = torch.sum(torch.stack(multi), dim=0).numpy()

        # --- Full forward (the real entrypoint) ---
        out = model(x)                                    # [3, ch, samples]
        g["output"] = out.numpy()

    np.savez(OUT / "mrx_goldens.npz", **g)
    print(f"Wrote {OUT/'mrx_goldens.npz'} with {len(g)} arrays")
    print("output shape:", g["output"].shape, "max", float(np.abs(g["output"]).max()))


if __name__ == "__main__":
    main()
