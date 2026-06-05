# Copyright (C) 2026 MVS Collective. SPDX-License-Identifier: MIT
"""MLX port of upstream separate.py — three-stem soundtrack separation pipeline + CLI."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from typing import Optional, Union

import mlx.core as mx
import numpy as np

from . import SAMPLE_RATE, SOURCE_NAMES
from .consistency import dnr_consistency
from .mrx import MRX
from .weights import from_pretrained


def _compute_gain(audio_np: np.ndarray, target_lufs: float) -> float:
    """Gain to reach target integrated loudness. audio_np: [channels, samples]."""
    import pyloudnorm

    meter = pyloudnorm.Meter(SAMPLE_RATE)
    loudness = meter.integrated_loudness(audio_np.T)
    return 10 ** ((target_lufs - loudness) / 20.0)


def separate_soundtrack(
    audio: mx.array,
    separation_model: Optional[MRX] = None,
    consistency_mode: str = "pass",
    input_lufs: Optional[float] = -27.0,
) -> dict:
    """Separate a [channels, samples] (44.1 kHz) mixture into music/speech/sfx.

    Returns {name: mx.array[channels, samples]}.
    """
    if separation_model is None:
        separation_model = from_pretrained()
    gain = 1.0
    if input_lufs is not None:
        gain = _compute_gain(np.array(audio), input_lufs)
        audio = audio * gain
    out = separation_model(audio)                          # [3, channels, samples]
    out = dnr_consistency(audio, out, mode=consistency_mode)
    if input_lufs is not None:
        out = out / gain
    mx.eval(out)
    return {name: out[i] for i, name in enumerate(SOURCE_NAMES)}


def separate_soundtrack_file(
    audio_filepath: Union[str, Path],
    output_directory: Union[str, Path],
    separation_model: Optional[MRX] = None,
    consistency_mode: str = "pass",
    input_lufs: Optional[float] = -27.0,
) -> None:
    import soundfile as sf

    audio, fs = sf.read(str(audio_filepath), always_2d=True)   # [samples, channels]
    audio = audio.T.astype(np.float32)                         # [channels, samples]
    if fs != SAMPLE_RATE:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(int(fs), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, int(fs) // g, axis=-1).astype(np.float32)

    out = separate_soundtrack(mx.array(audio), separation_model, consistency_mode, input_lufs)
    Path(output_directory).mkdir(parents=True, exist_ok=True)
    for name, data in out.items():
        sf.write(Path(output_directory) / f"{name}.wav", np.array(data).T, SAMPLE_RATE)


def cli_main():
    ap = ArgumentParser(description="Separate a soundtrack into music/speech/sfx (MLX).")
    ap.add_argument("--audio-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./separated_output"))
    ap.add_argument("--weights", type=str, default="mlx-community/Cocktail-Fork-MRX")
    ap.add_argument("--mixture-residual", default="pass", choices=["all", "pass", "music_sfx"])
    ap.add_argument("--input-lufs", type=float, default=-27.0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"],
                    help="cpu is faster for this LSTM-bound model (default).")
    args = ap.parse_args()
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    model = from_pretrained(args.weights)
    separate_soundtrack_file(
        args.audio_path, args.out_dir, model,
        consistency_mode=args.mixture_residual, input_lufs=args.input_lufs,
    )
    print(f"Wrote music.wav / speech.wav / sfx.wav to {args.out_dir}")


if __name__ == "__main__":
    cli_main()
