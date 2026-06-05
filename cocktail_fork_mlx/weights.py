# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""Torch-free weight loading for MLX MRX.

`from_pretrained` accepts a local directory or an HF repo id, reads
`config.json` + `model.safetensors`, and returns a ready MRX. End users never
need PyTorch — only the .safetensors produced by scripts/convert_checkpoint.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

from .mrx import MRX

ENV_DIR = "COCKTAIL_FORK_MLX_WEIGHTS_DIR"


def _resolve(repo_or_dir: str) -> Path:
    env = os.environ.get(ENV_DIR)
    if env:
        return Path(env)
    p = Path(repo_or_dir).expanduser()
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo_or_dir, allow_patterns=["*.safetensors", "*.json"]))


def from_pretrained(repo_or_dir: str = "mlx-community/Cocktail-Fork-MRX") -> MRX:
    d = _resolve(repo_or_dir)
    cfg = json.loads((d / "config.json").read_text())
    model = MRX(
        n_sources=cfg.get("n_sources", 3),
        window_lengths=cfg.get("window_lengths", [1024, 2048, 8192]),
        n_hop=cfg.get("n_hop", 256),
        n_hidden=cfg.get("n_hidden", 512),
        n_lstm_layers=cfg.get("n_lstm_layers", 3),
    )
    weights = mx.load(str(d / "model.safetensors"))
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    return model
