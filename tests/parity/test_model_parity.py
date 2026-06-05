# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""Phase 2 staged parity: each MRX submodule vs torch goldens. Runs on mx.cpu."""
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

mx.set_default_device(mx.cpu)

from cocktail_fork_mlx.convert import load_mrx_from_torch  # noqa: E402
from cocktail_fork_mlx.mrx import MRX  # noqa: E402
from cocktail_fork_mlx import stft as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GOLDENS = ROOT / "tests" / "goldens" / "mrx_goldens.npz"
CKPT = ROOT / "refs" / "cocktail-fork-separation" / "checkpoints" / "default_mrx_pre_trained_weights.pth"
WINDOWS = [1024, 2048, 8192]
HOP = 256


@pytest.fixture(scope="module")
def g():
    return np.load(GOLDENS)


@pytest.fixture(scope="module")
def model():
    torch = pytest.importorskip("torch")
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)
    m = MRX()
    load_mrx_from_torch(m, sd)
    return m


def _maxabs(a, b):
    return float(np.abs(np.array(a) - np.array(b)).max())


@pytest.mark.parametrize("ri,wl", list(enumerate(WINDOWS)))
def test_encoder_parity(g, model, ri, wl):
    spec = S.stft(mx.array(g["input"]), wl, HOP)
    out = model._encoders[ri](spec)
    assert _maxabs(out, g[f"enc_{wl}"]) < 1e-3


def _encoded(g, model):
    return [model._encoders[i](S.stft(mx.array(g["input"]), wl, HOP)) for i, wl in enumerate(WINDOWS)]


@pytest.mark.parametrize("bi", [0, 1, 2])
def test_lstm_branch_parity(g, model, bi):
    cross_1 = mx.array(g["cross_1"])
    out = model._cross_net.lstm[bi](cross_1)
    assert _maxabs(out, g[f"lstm_branch_{bi}"]) < 1e-3


def test_crossnet_parity(g, model):
    out = model._cross_net(_encoded(g, model))
    assert _maxabs(out, g["cross_net"]) < 1e-3


@pytest.mark.parametrize("si", [0, 1, 2])
@pytest.mark.parametrize("ri", [0, 1, 2])
def test_decoder_mask_parity(g, model, si, ri):
    cross = mx.array(g["cross_net"])
    mask = model._decoders[si][ri](cross)
    assert _maxabs(mask, g[f"mask_src{si}_res{ri}"]) < 1e-3


@pytest.mark.parametrize("si", [0, 1, 2])
def test_source_parity(g, model, si):
    assert _maxabs(_full_sources(g, model)[si], g[f"source_{si}"]) < 5e-3


_CACHE = {}


def _full_sources(g, model):
    if "out" not in _CACHE:
        _CACHE["out"] = np.array(model(mx.array(g["input"])))
    return _CACHE["out"]


def test_full_forward_parity(g, model):
    out = _full_sources(g, model)
    assert _maxabs(out, g["output"]) < 1e-2
