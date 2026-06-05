# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""MLX port of MERL's MRX (Multi-Resolution CrossNet).

Isomorphic to upstream `mrx.py`: same class names (MRX, _EncoderBlock,
_DecoderBlock, _CrossNet), same forward structure. PyTorch op substitutions only.

Two surfaces have no MLX primitive and are hand-rolled:
  * STFT/iSTFT  -> cocktail_fork_mlx.stft
  * bidirectional multi-layer LSTM -> _LSTM below (MLX nn.LSTM is unidirectional/
    single-layer). The recurrence is implemented directly from torch's
    [i, f, g, o] gate packing so weight conversion is a straight copy.
"""
from __future__ import annotations

from typing import List

import mlx.core as mx
import mlx.nn as nn

from .stft import istft as _istft
from .stft import stft as _stft

BN_EPS = 1e-5  # torch.nn.BatchNorm1d default


class _BatchNorm1d(nn.Module):
    """Inference-mode BatchNorm1d: elementwise affine over the last dim using
    running statistics (no batch stats at eval)."""

    def __init__(self, num_features: int):
        super().__init__()
        self.weight = mx.ones((num_features,))
        self.bias = mx.zeros((num_features,))
        self.running_mean = mx.zeros((num_features,))
        self.running_var = mx.ones((num_features,))

    def __call__(self, x: mx.array) -> mx.array:
        return (x - self.running_mean) * mx.rsqrt(self.running_var + BN_EPS) * self.weight + self.bias


class _EncoderBlock(nn.Module):
    def __init__(self, num_inputs: int, num_hidden: int):
        super().__init__()
        self.bn_in = _BatchNorm1d(num_inputs)
        self.linear = nn.Linear(num_inputs, num_hidden, bias=False)
        self.bn_out = _BatchNorm1d(num_hidden)

    def __call__(self, x: mx.array) -> mx.array:
        # x: complex STFT [channels, n_freqs, n_frames]
        n_freqs = x.shape[-2]
        n_frames = x.shape[-1]
        enc = mx.swapaxes(x, -1, -2)            # swap time/freq -> [ch, n_frames, n_freqs]
        enc = enc.reshape(-1, n_freqs)
        enc = mx.abs(enc)                        # magnitude
        enc = self.bn_in(enc)
        enc = self.linear(enc)
        enc = self.bn_out(enc)
        enc = enc.reshape(-1, n_frames, enc.shape[-1])
        return mx.tanh(enc)


class _DecoderBlock(nn.Module):
    def __init__(self, num_outputs: int, num_hidden: int):
        super().__init__()
        self.linear0 = nn.Linear(2 * num_hidden, num_hidden, bias=False)
        self.bn0 = _BatchNorm1d(num_hidden)
        self.linear1 = nn.Linear(num_hidden, num_outputs, bias=False)
        self.bn1 = _BatchNorm1d(num_outputs)

    def __call__(self, x: mx.array) -> mx.array:
        n_frames = x.shape[-2]
        n_feats = x.shape[-1]
        x = x.reshape(-1, n_feats)
        x = nn.relu(self.bn0(self.linear0(x)))
        x = nn.relu(self.bn1(self.linear1(x)))   # mask activation
        x = x.reshape(-1, n_frames, x.shape[-1])
        return x


class _LSTMDirection(nn.Module):
    """One direction of one LSTM layer, parameterised exactly like torch:
    weight_ih [4H, in], weight_hh [4H, H], bias_ih [4H], bias_hh [4H],
    gate order [input, forget, cell, output]."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        H = hidden_size
        self.hidden_size = H
        self.weight_ih = mx.zeros((4 * H, input_size))
        self.weight_hh = mx.zeros((4 * H, H))
        self.bias_ih = mx.zeros((4 * H,))
        self.bias_hh = mx.zeros((4 * H,))

    def __call__(self, x: mx.array, reverse: bool = False) -> mx.array:
        B, T, _ = x.shape
        H = self.hidden_size
        gx = x @ self.weight_ih.T + self.bias_ih          # [B, T, 4H]
        h = mx.zeros((B, H))
        c = mx.zeros((B, H))
        steps = range(T - 1, -1, -1) if reverse else range(T)
        outs = []
        whh_t = self.weight_hh.T
        for n, t in enumerate(steps):
            g = gx[:, t] + h @ whh_t + self.bias_hh         # [B, 4H]
            i = mx.sigmoid(g[:, 0:H])
            f = mx.sigmoid(g[:, H:2 * H])
            gg = mx.tanh(g[:, 2 * H:3 * H])
            o = mx.sigmoid(g[:, 3 * H:4 * H])
            c = f * c + i * gg
            h = o * mx.tanh(c)
            outs.append(h)
            # Bound the lazy graph for long sequences (minutes-long audio -> 10k+ steps).
            if (n & 511) == 511:
                mx.eval(h, c)
        if reverse:
            outs = outs[::-1]
        return mx.stack(outs, axis=1)                      # [B, T, H]


class _BiLSTM(nn.Module):
    """Stacked bidirectional LSTM equivalent to one torch.nn.LSTM(bidirectional=True)."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.num_layers = num_layers
        self.fwd = []
        self.bwd = []
        in_dim = input_size
        for _ in range(num_layers):
            self.fwd.append(_LSTMDirection(in_dim, hidden_size))
            self.bwd.append(_LSTMDirection(in_dim, hidden_size))
            in_dim = 2 * hidden_size
        # register so nn.Module tracks params
        self.fwd = self.fwd
        self.bwd = self.bwd

    def __call__(self, x: mx.array) -> mx.array:
        for layer in range(self.num_layers):
            f = self.fwd[layer](x, reverse=False)
            b = self.bwd[layer](x, reverse=True)
            x = mx.concatenate([f, b], axis=-1)
        return x


class _CrossNet(nn.Module):
    def __init__(self, num_branches: int, num_hidden: int, num_layers: int):
        super().__init__()
        lstm_hidden_dim = num_hidden // 2
        self.lstm = [_BiLSTM(num_hidden, lstm_hidden_dim, num_layers) for _ in range(num_branches)]

    def __call__(self, inputs: List[mx.array]) -> mx.array:
        cross_1 = mx.mean(mx.stack(inputs), axis=0)
        cross_2 = mx.mean(mx.stack([layer(cross_1) for layer in self.lstm]), axis=0)
        return mx.concatenate([cross_1, cross_2], axis=-1)


class MRX(nn.Module):
    def __init__(self, n_sources=3, window_lengths=None, n_hop=256, n_hidden=512, n_lstm_layers=3):
        super().__init__()
        if window_lengths is None:
            window_lengths = [1024, 2048, 8192]
        self._window_lengths = window_lengths
        self._n_hop = n_hop
        self._n_window_fft_bins = [wl // 2 + 1 for wl in window_lengths]
        self._encoders = [_EncoderBlock(n, n_hidden) for n in self._n_window_fft_bins]
        self._cross_net = _CrossNet(n_sources, n_hidden, n_lstm_layers)
        self._decoders = [
            [_DecoderBlock(n, n_hidden) for n in self._n_window_fft_bins] for _ in range(n_sources)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        signal_length = x.shape[-1]
        input_ndim = x.ndim
        if input_ndim == 2:
            x2 = x
        else:
            raise NotImplementedError("batched input not yet wired; pass [channels, samples]")

        encoded, original = [], []
        for wl, enc in zip(self._window_lengths, self._encoders):
            spec = _stft(x2, wl, self._n_hop)
            original.append(spec)
            encoded.append(enc(spec))

        cross = self._cross_net(encoded)

        sources = []
        for src_dec in self._decoders:
            multi = []
            for cspec, dec in zip(original, src_dec):
                mask = dec(cross)
                mask = mx.swapaxes(mask, -1, -2)
                mask = mask.reshape(cspec.shape)
                masked = mask * cspec
                multi.append(_istft(masked, self._n_hop, signal_length))
            sources.append(mx.sum(mx.stack(multi), axis=0))
        return mx.stack(sources, axis=0)   # [num_sources, channels, samples]
