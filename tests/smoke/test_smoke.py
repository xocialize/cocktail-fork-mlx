# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""Torch-free smoke tests: shapes, config, forward runs, finite output."""
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

mx.set_default_device(mx.cpu)

from cocktail_fork_mlx import SAMPLE_RATE, SOURCE_NAMES  # noqa: E402
from cocktail_fork_mlx.mrx import MRX  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "dist" / "Cocktail-Fork-MRX"


def test_config_constants():
    assert SAMPLE_RATE == 44100
    assert SOURCE_NAMES == ["music", "speech", "sfx"]


def test_forward_shapes_random_init():
    m = MRX()
    x = mx.array(np.random.randn(2, 8192).astype("float32") * 0.01)
    out = m(x)
    mx.eval(out)
    assert out.shape == (3, 2, 8192)
    assert bool(mx.all(mx.isfinite(out)))


@pytest.mark.skipif(not DIST.exists(), reason="converted weights not present")
def test_from_pretrained_local():
    from cocktail_fork_mlx.weights import from_pretrained

    m = from_pretrained(str(DIST))
    x = mx.array(np.random.randn(1, 16384).astype("float32") * 0.05)
    out = m(x)
    mx.eval(out)
    assert out.shape == (3, 1, 16384)
    assert bool(mx.all(mx.isfinite(out)))


@pytest.mark.skipif(not DIST.exists(), reason="converted weights not present")
def test_pipeline_dict_keys():
    from cocktail_fork_mlx.separate import separate_soundtrack
    from cocktail_fork_mlx.weights import from_pretrained

    m = from_pretrained(str(DIST))
    out = separate_soundtrack(mx.array(np.random.randn(2, 44100).astype("float32") * 0.05), m, input_lufs=None)
    assert list(out.keys()) == SOURCE_NAMES
    assert out["music"].shape == (2, 44100)
