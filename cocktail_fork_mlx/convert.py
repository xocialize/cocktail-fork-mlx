# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""Convert upstream MRX torch checkpoints to MLX safetensors.

Linear and LSTM weight tensors are torch-layout `[out, in]` / `[4H, in]`, which
MLX consumes directly (both frameworks compute `x @ W.T`) — so this is a straight
key-rename + dtype copy. BatchNorm becomes running-stat affine params.
"""
from __future__ import annotations

import numpy as np


def torch_state_to_mlx(sd) -> dict:
    """Map a torch MRX state_dict (numpy-able tensors) to MLX param paths.

    Returns {mlx_param_path: np.ndarray}. Caller wraps in mx.array.
    """
    def npy(t):
        return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)

    out = {}
    bn = ["weight", "bias", "running_mean", "running_var"]
    for k, v in sd.items():
        if k.endswith("num_batches_tracked"):
            continue
        parts = k.split(".")
        # --- encoders: _encoders.{r}.layer.{0|1|2}.* ---
        if parts[0] == "_encoders":
            r = parts[1]
            sub = parts[3]   # layer index
            field = parts[4]
            if sub == "0":
                out[f"_encoders.{r}.bn_in.{field}"] = npy(v)
            elif sub == "1":
                out[f"_encoders.{r}.linear.weight"] = npy(v)
            elif sub == "2":
                out[f"_encoders.{r}.bn_out.{field}"] = npy(v)
        # --- decoders: _decoders.{s}.{r}.block.{0|1|3|4}.* ---
        elif parts[0] == "_decoders":
            s, r = parts[1], parts[2]
            sub = parts[4]
            field = parts[5]
            mapping = {"0": "linear0.weight", "1": "bn0", "3": "linear1.weight", "4": "bn1"}
            tgt = mapping[sub]
            if tgt.endswith(".weight"):
                out[f"_decoders.{s}.{r}.{tgt}"] = npy(v)
            else:
                out[f"_decoders.{s}.{r}.{tgt}.{field}"] = npy(v)
        # --- crossnet lstm: _cross_net.lstm.{b}.{name}_l{L}[_reverse] ---
        elif parts[0] == "_cross_net":
            b = parts[2]
            name = parts[3]            # e.g. weight_ih_l0 / bias_hh_l2_reverse
            reverse = name.endswith("_reverse")
            base = name[:-len("_reverse")] if reverse else name
            kind, _, layer = base.rsplit("_", 2)  # ("weight","ih","l0") -> need care
            # base like weight_ih_l0 -> split: ['weight','ih','l0']
            tok = base.split("_")
            param = f"{tok[0]}_{tok[1]}"          # weight_ih / weight_hh / bias_ih / bias_hh
            L = tok[2][1:]                          # 'l0' -> '0'
            direction = "bwd" if reverse else "fwd"
            out[f"_cross_net.lstm.{b}.{direction}.{L}.{param}"] = npy(v)
        else:
            raise KeyError(f"unmapped key: {k}")
    return out


def load_mrx_from_torch(model, sd):
    """Load a torch state_dict directly into an MLX MRX model (in-memory)."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    flat = [(k, mx.array(v)) for k, v in torch_state_to_mlx(sd).items()]
    model.update(tree_unflatten(flat))
    mx.eval(model.parameters())
    return model

