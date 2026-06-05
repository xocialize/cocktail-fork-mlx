# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""MLX port of upstream consistency.py — optional mixture-residual postprocessing."""
from __future__ import annotations

from typing import List, Optional

import mlx.core as mx

from . import SOURCE_NAMES


def mixture_consistency(mixture, estimated_sources, source_dim, source_weights=None):
    if source_weights is None:
        n = estimated_sources.shape[source_dim]
        source_weights = [1.0 / n] * n
    w = mx.array(source_weights)
    w = w / w.sum()
    n_trailing = estimated_sources.ndim - (source_dim + 1)
    w = w.reshape(w.shape + (1,) * n_trailing)
    res = mixture - mx.sum(estimated_sources, axis=source_dim)
    return estimated_sources + w * mx.expand_dims(res, source_dim)


def dnr_consistency(mixture, estimated_sources, mode: str = "pass"):
    source_dim = 1 if mixture.ndim > 2 else 0
    if mode == "all":
        return mixture_consistency(mixture, estimated_sources, source_dim)
    if mode == "music_sfx":
        weights = [0.0 if s == "speech" else 0.5 for s in SOURCE_NAMES]
        return mixture_consistency(mixture, estimated_sources, source_dim, weights)
    return estimated_sources
