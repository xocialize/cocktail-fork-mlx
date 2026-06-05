# Cocktail-Fork / MRX → MLX — Preflight & Port Notes

**Upstream:** [merlresearch/cocktail-fork-separation](https://github.com/merlresearch/cocktail-fork-separation) · **License:** MIT (verified `LICENSE.md`, SPDX `MIT`, ©MERL 2023) · **Tier:** 2 (single-stack manual port) · **Paper:** *The Cocktail Fork Problem* (ICASSP 2022, arXiv:2110.09958).

Target checkpoint for v1 parity/golden: **`default_mrx_pre_trained_weights.pth`** (117 MB, ~29M params fp32; the checkpoint `separate.py` loads by default — SNR-loss trained). Other 3 (`paper_`, `adapted_loudness_`, `adapted_eq_`) deferred to variant publish.

## Model facts (pinned from upstream `mrx.py`)

- **Task:** 1 mixture → 3 stems. `SOURCE_NAMES = ["music", "speech", "sfx"]` (order matters — output `[3, ch, samples]` maps in this order).
- **Sample rate:** 44100 Hz, stereo. Input `[channels, samples]` or `[batch, channels, samples]`.
- **Multi-resolution STFT:** `window_lengths=[1024, 2048, 8192]`, `n_hop=256` (constant). Per-res FFT bins `[513, 1025, 4097]`.
  - `torch.stft(signal, n_fft, hop, window=hann_window(n_fft), win_length=n_fft, normalized=True, center=True, return_complex=True, pad_mode="reflect")`
  - `torch.istft(spec, n_fft, hop, window=hann_window(n_fft), win_length=n_fft, normalized=True, length=signal_length, center=True)`  (`n_fft = 2*n_freqs - 2`)
- **Encoder** `_EncoderBlock(n_bins, 512)` per resolution: operates on **magnitude** (`spec.abs()`), reshaped `[-1, n_freqs]` (channel+frame flattened → "each channel encoded independently"). `BatchNorm1d(n_bins) → Linear(n_bins→512, bias=False) → BatchNorm1d(512)` then `tanh`. Output `[*, frames, 512]`.
- **CrossNet** `_CrossNet(3, 512, 3)`: `cross_1 = mean(stack(3 encoded))`; 3 parallel **bidirectional** `LSTM(input=512, hidden=256, layers=3, dropout=0.4, batch_first=True)`; `cross_2 = mean(stack([lstm_i(cross_1)[0]]))`; return `cat([cross_1, cross_2], -1)` = 1024.
- **Decoder** `_DecoderBlock(n_bins, 512)` per source × per resolution: `Linear(1024→512, bias=False) → BatchNorm1d(512) → ReLU → Linear(512→n_bins, bias=False) → BatchNorm1d(n_bins) → ReLU`. Mask `[*, frames, n_bins]` → `transpose(-1,-2)` → reshape to complex spec → `mask * complex_spec` → iSTFT → **sum over 3 resolutions**.
- **Pipeline** (`separate.py::separate_soundtrack`): optional `pyloudnorm` LUFS gain (`input_lufs=-27.0`) applied to input, undone on output; `dnr_consistency(mode="pass")` is **identity** by default (modes `all`/`music_sfx` add mixture residual). Resample to 44.1k if needed.

## Weight layout (213 keys — see `key_inventory.txt`)

- `_encoders.{r}.layer.{0,2}.*` = BatchNorm1d (weight/bias/running_mean/running_var/num_batches_tracked); `layer.1.weight` = Linear (no bias).
- `_cross_net.lstm.{b}.{weight,bias}_{ih,hh}_l{0..2}[_reverse]` — standard torch LSTM packing, gates `[i,f,g,o]` rows (4·256=1024). 3 layers × 2 directions × 3 branches.
- `_decoders.{src}.{res}.block.{0,3}.weight` = Linear (no bias); `block.{1,4}.*` = BatchNorm1d.

## MLX porting surface (what's actually new)

1. **`torch.stft`/`torch.istft` faithful port** — MLX has only `mx.fft.rfft/irfft`. Must replicate: reflect-pad `n_fft//2` each side (center=True), Hann window, `normalized=True` (divide by `sqrt(n_fft)` fwd; istft has its own normalization + window-overlap-add + `length` trim). **Parity gate on `mx.cpu`** (MLX GPU fp32 is tf32-like — FFT needs CPU for bitwise-grade parity; Zonos lesson). → new skill lesson.
2. **Stacked bidirectional LSTM** — MLX `nn.LSTM` is unidirectional, single-layer. Build manually: per layer, forward LSTM + backward LSTM (reversed seq) → concat (512) → next layer. Map torch gate order `[i,f,g,o]`; verify against MLX `nn.LSTM` gate convention in isolation. → new skill lesson.
3. **BatchNorm1d (inference)** — pure elementwise affine via `running_mean/var/weight/bias` (no batch stats at eval). Trivial in MLX.

## Parity plan & thresholds (run on `mx.cpu`)

Goldens: `tests/goldens/mrx_goldens.npz` (seeded `torch.randn(2,33075)*0.1`, 38 boundary arrays). Stages:
1. STFT/iSTFT: per-res `max_abs < 1e-4`; round-trip iSTFT(STFT(x)) ≈ x.
2. Encoder / single LSTM branch / CrossNet / Decoder: each `< 1e-4` ideal, `< 1e-3` ok.
3. Full forward `output`: `< 1e-2`.
4. E2E acceptance (backlog bar): per-stem **SI-SDR within 0.5 dB** of PyTorch reference on a real clip + audible check.

## Results (2026-06-05)

Parity on `mx.cpu`, default_ checkpoint, all green:
- STFT fwd per-res `<1e-4`; iSTFT round-trip + vs-torch `<1e-4` (9 tests).
- Encoder ~3–7e-6 · LSTM branches ~5–7e-7 · CrossNet ~2.5e-6 · masks/sources `<5e-3`.
- **Full forward max_abs `8.94e-08`**; per-stem SI-SDR vs golden 110–138 dB.
- **Full pipeline** (LUFS gain + consistency) vs upstream `separate_soundtrack`: SI-SDR 107–139 dB, max_abs ~1e-8.
- 33 tests pass (29 parity + 4 smoke). CLI validated on a 48 kHz mix (resample path).
- Perf: CPU ~1.5× realtime, GPU ~0.83× (per-step LSTM ops are tiny → GPU kernel-launch-bound). CPU is default.

## Lessons (candidates for mlx-porting skill)

- **L-STFT:** faithful `torch.stft/istft` in MLX = reflect-pad `n_fft//2` (manual, not `mx.pad` — exclude boundary sample) + periodic Hann + fancy-index framing + `rfft`, then `/sqrt(n_fft)` for `normalized=True`. iSTFT = `*sqrt(n_fft)` → `irfft` → synthesis-window → windowed overlap-add with **window-sum (NOLA) normalization** → trim `n_fft//2` + length. Gate on `mx.cpu` (GPU fp32 FFT is tf32-like, won't hit 1e-4). First-try exact.
- **L-BiLSTM:** MLX `nn.LSTM` is unidirectional/single-layer. Implement the cell directly from torch's `weight_{ih,hh}_l{L}[_reverse]` with gate order **`[i,f,g,o]`** → conversion is a straight key-rename, zero transpose (torch & MLX both `x@W.T`; Linear `[out,in]` identical). Pre-compute the input projection `x@Wih.T+bih` outside the time loop; only the `h@Whh.T` recurrence loops. **Bound the lazy graph** with periodic `mx.eval(h,c)` every ~512 steps or long audio (10k+ steps) builds one giant graph / OOMs.
- **Functional load via state_dict keys** kept conversion a pure rename — no remap risk.

## Open / deferred

- Quantization optional (model is small; bf16 publish first). int8/int4 only after fp16 parity locked.
- `pyloudnorm` is torch-free already (numpy) — keep in pipeline; gate path is optional (`input_lufs=None` skips).
- Publish: `mlx-community/Cocktail-Fork-MRX` (bf16) + `xocialize/cocktail-fork-mlx` GitHub.
