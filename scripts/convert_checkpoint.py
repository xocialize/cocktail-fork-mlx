# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""Convert an upstream MRX .pth checkpoint to MLX safetensors + config.json.

Usage:
    python scripts/convert_checkpoint.py \
        --ckpt refs/cocktail-fork-separation/checkpoints/default_mrx_pre_trained_weights.pth \
        --out dist/Cocktail-Fork-MRX [--dtype float32|float16|bfloat16]
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import torch

from cocktail_fork_mlx import SAMPLE_RATE, SOURCE_NAMES, __version__
from cocktail_fork_mlx.convert import torch_state_to_mlx

DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}

CONFIG = {
    "model_type": "mrx",
    "architecture": "MRX (Multi-Resolution CrossNet)",
    "n_sources": 3,
    "window_lengths": [1024, 2048, 8192],
    "n_hop": 256,
    "n_hidden": 512,
    "n_lstm_layers": 3,
    "sample_rate": SAMPLE_RATE,
    "source_names": SOURCE_NAMES,
    "upstream": "merlresearch/cocktail-fork-separation",
    "license": "MIT",
    "port_version": __version__,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dtype", default="float32", choices=list(DTYPES))
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    flat = torch_state_to_mlx(sd)
    dt = DTYPES[args.dtype]
    weights = {k: mx.array(v).astype(dt) for k, v in flat.items()}
    mx.eval(weights)  # MATERIALIZE before save (lazy tensors serialize as zeros)

    args.out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(args.out / "model.safetensors"), weights)
    (args.out / "config.json").write_text(json.dumps({**CONFIG, "dtype": args.dtype}, indent=2))
    n = sum(v.size for v in weights.values())
    print(f"Wrote {args.out} — {len(weights)} tensors, {n/1e6:.1f}M params, dtype={args.dtype}")


if __name__ == "__main__":
    main()
