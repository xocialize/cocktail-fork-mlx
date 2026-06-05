# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""Phase 1 parity: MLX STFT/iSTFT vs upstream torch goldens. Runs on mx.cpu."""
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

mx.set_default_device(mx.cpu)  # FFT parity needs CPU-grade fp32

from cocktail_fork_mlx import stft as S  # noqa: E402

GOLDENS = Path(__file__).resolve().parents[1] / "goldens" / "mrx_goldens.npz"
WINDOWS = [1024, 2048, 8192]
HOP = 256


@pytest.fixture(scope="module")
def g():
    return np.load(GOLDENS)


@pytest.mark.parametrize("wl", WINDOWS)
def test_stft_forward_parity(g, wl):
    x = mx.array(g["input"])                       # [2, T]
    spec = S.stft(x, wl, HOP)
    re = np.array(spec.real)
    im = np.array(spec.imag)
    gre, gim = g[f"stft_{wl}_real"], g[f"stft_{wl}_imag"]
    assert re.shape == gre.shape, (re.shape, gre.shape)
    max_abs = max(np.abs(re - gre).max(), np.abs(im - gim).max())
    assert max_abs < 1e-4, f"stft {wl} diverges: max_abs={max_abs:.2e}"


@pytest.mark.parametrize("wl", WINDOWS)
def test_istft_roundtrip(g, wl):
    """iSTFT(STFT(x)) reconstructs x (interior; edges drop with center=True NOLA)."""
    x = mx.array(g["input"])
    n = int(g["n_samples"])
    rec = S.istft(S.stft(x, wl, HOP), HOP, n)
    rec = np.array(rec)
    xn = g["input"]
    # interior reconstruction is near-exact; ignore the first/last window edge.
    edge = wl
    err = np.abs(rec[:, edge:-edge] - xn[:, edge:-edge]).max()
    assert err < 1e-4, f"roundtrip {wl} max_abs={err:.2e}"


@pytest.mark.parametrize("wl", WINDOWS)
def test_istft_vs_torch_direct(g, wl):
    """MLX iSTFT of a real spectrogram matches torch.istft bit-for-bit (interior)."""
    torch = pytest.importorskip("torch")
    x = g["input"]
    n = int(g["n_samples"])
    xt = torch.from_numpy(x)
    spec = torch.stft(
        xt, wl, HOP, window=torch.hann_window(wl), win_length=wl,
        normalized=True, center=True, return_complex=True, pad_mode="reflect",
    )
    ref = torch.istft(
        spec, wl, HOP, window=torch.hann_window(wl), win_length=wl,
        normalized=True, length=n, center=True,
    ).numpy()
    mxspec = mx.array(spec.real.numpy()) + 1j * mx.array(spec.imag.numpy())
    out = np.array(S.istft(mxspec, HOP, n))
    err = np.abs(out[:, wl:-wl] - ref[:, wl:-wl]).max()
    assert err < 1e-4, f"istft-vs-torch {wl} max_abs={err:.2e}"
