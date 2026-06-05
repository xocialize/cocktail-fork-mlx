# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""MLX port of the torch.stft / torch.istft calls used by MRX.

Faithfully replicates upstream `mrx._stft` / `mrx._istft`:
    torch.stft(x, n_fft, hop, window=hann_window(n_fft), win_length=n_fft,
               normalized=True, center=True, return_complex=True, pad_mode="reflect")
    torch.istft(spec, n_fft, hop, window=hann_window(n_fft), win_length=n_fft,
                normalized=True, length=signal_length, center=True)

MLX provides only `mx.fft.rfft` / `mx.fft.irfft`, so framing, the periodic Hann
window, reflect padding, the `normalized` 1/sqrt(n_fft) scaling, and the
windowed overlap-add reconstruction are all done by hand here.

NOTE: FFT parity is gated on `mx.cpu` — Apple-GPU fp32 matmul/FFT is tf32-like and
will not hit the <1e-4 bar. Callers doing parity should set the default device to CPU.
"""
from __future__ import annotations

import math

import mlx.core as mx


def hann_window(n: int, dtype=mx.float32) -> mx.array:
    """Periodic Hann window, matching torch.hann_window(n, periodic=True)."""
    k = mx.arange(n, dtype=dtype)
    return 0.5 - 0.5 * mx.cos(2.0 * math.pi * k / n)


def _reflect_pad_1d(x: mx.array, pad: int) -> mx.array:
    """Reflect-pad the last axis by `pad` on each side (no edge repeat), like
    torch F.pad(mode="reflect"). x: [..., T]."""
    if pad <= 0:
        return x
    left = x[..., pad:0:-1]          # indices pad, pad-1, ..., 1
    right = x[..., -2:-pad - 2:-1]   # indices -2, -3, ..., -pad-1
    return mx.concatenate([left, x, right], axis=-1)


def _frame(x: mx.array, frame_length: int, hop: int) -> mx.array:
    """Split last axis into overlapping frames. x: [B, T] -> [B, n_frames, frame_length]."""
    n = x.shape[-1]
    n_frames = 1 + (n - frame_length) // hop
    starts = mx.arange(n_frames) * hop
    idx = starts[:, None] + mx.arange(frame_length)[None, :]   # [n_frames, frame_length]
    return x[:, idx]                                           # [B, n_frames, frame_length]


def stft(x: mx.array, n_fft: int, hop_length: int) -> mx.array:
    """Forward STFT. x: [B, T] real -> complex [B, n_freqs, n_frames].

    Matches torch.stft(normalized=True, center=True, pad_mode="reflect").
    """
    window = hann_window(n_fft, x.dtype)
    xp = _reflect_pad_1d(x, n_fft // 2)            # center=True
    frames = _frame(xp, n_fft, hop_length)          # [B, n_frames, n_fft]
    frames = frames * window                        # win_length == n_fft
    spec = mx.fft.rfft(frames, n=n_fft, axis=-1)    # [B, n_frames, n_freqs]
    spec = spec / math.sqrt(n_fft)                  # normalized=True
    return mx.swapaxes(spec, -1, -2)                # [B, n_freqs, n_frames]


def istft(spec: mx.array, hop_length: int, length: int) -> mx.array:
    """Inverse STFT. spec: complex [B, n_freqs, n_frames] -> real [B, length].

    Matches torch.istft(normalized=True, center=True, length=length). n_fft is
    inferred as 2*(n_freqs-1). Uses windowed overlap-add with window-sum
    normalization (the standard NOLA reconstruction torch performs internally).
    """
    n_freqs = spec.shape[-2]
    n_frames = spec.shape[-1]
    n_fft = 2 * (n_freqs - 1)
    window = hann_window(n_fft, mx.float32)

    spec = mx.swapaxes(spec, -1, -2)                 # [B, n_frames, n_freqs]
    spec = spec * math.sqrt(n_fft)                   # undo normalized=True
    frames = mx.fft.irfft(spec, n=n_fft, axis=-1)    # [B, n_frames, n_fft] real
    frames = frames * window                         # synthesis window

    B = frames.shape[0]
    out_len = n_fft + hop_length * (n_frames - 1)
    signal = mx.zeros((B, out_len), dtype=mx.float32)
    wsum = mx.zeros((out_len,), dtype=mx.float32)
    w_sq = window * window
    for i in range(n_frames):
        s = i * hop_length
        signal[:, s:s + n_fft] = signal[:, s:s + n_fft] + frames[:, i]
        wsum[s:s + n_fft] = wsum[s:s + n_fft] + w_sq

    # NOLA normalization (avoid div-by-zero where window-sum is ~0)
    eps = 1e-11
    signal = signal / mx.where(wsum > eps, wsum, mx.ones_like(wsum))

    # Remove center padding and trim to requested length.
    start = n_fft // 2
    return signal[:, start:start + length]
