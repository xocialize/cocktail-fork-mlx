# cocktail-fork-mlx

Apple **MLX** port of MERL's **MRX** (Multi-Resolution CrossNet) — separates a soundtrack
mixture into three stems: **music**, **speech**, and **sound effects (sfx)**. Runs natively
on Apple Silicon.

- **Upstream:** [merlresearch/cocktail-fork-separation](https://github.com/merlresearch/cocktail-fork-separation) (MIT) · *The Cocktail Fork Problem*, ICASSP 2022.
- **Weights:** [mlx-community collection](https://huggingface.co/collections/mlx-community/cocktail-fork-mrx-mlx-6a233f3f10f42cd5e654af23) — `Cocktail-Fork-MRX` (default) + `-paper` / `-adapted-loudness` / `-adapted-eq` variants.
- **License:** MIT.
- **Status:** ✅ published — numerically exact vs PyTorch (full-forward `8.94e-08`); 13 tests pass.

## Quick Start

```bash
uv venv --python 3.12 && uv pip install -e .
cocktail-fork-mlx --audio-path soundtrack.wav --out-dir ./out   # -> music.wav speech.wav sfx.wav
```

CLI flags (`cocktail_fork_mlx.separate:cli_main`):

| Flag | Default | Notes |
|---|---|---|
| `--audio-path` | *(required)* | Input mixture wav. |
| `--out-dir` | `./separated_output` | Output directory for the 3 stems. |
| `--weights` | `mlx-community/Cocktail-Fork-MRX` | HF repo or local dir; pass a variant repo to switch checkpoints. |
| `--mixture-residual` | `pass` | Residual mode: `all` / `pass` / `music_sfx`. |
| `--input-lufs` | `-27.0` | Loudness normalization target. |
| `--device` | `cpu` | `cpu` or `gpu`. |

## Layout

```
cocktail_fork_mlx/      # MLX port (isomorphic to upstream module names)
  mrx.py                #   MRX model + _stft/_istft
  separate.py           #   separate_soundtrack() pipeline + CLI (cli_main)
  consistency.py        #   dnr_consistency residual modes (pass / all / music_sfx)
  convert.py            #   torch state_dict -> MLX weight conversion
  weights.py            #   from_pretrained() HF download / local resolve
  stft.py               #   STFT/iSTFT helpers
tests/parity/           # PyTorch<->MLX numerical parity (torch = dev-only extra)
tests/smoke/            # shape / e2e smoke
tests/goldens/          # mrx_goldens.npz — boundary tensors from default checkpoint
docs/PREFLIGHT.md       # pinned architecture, weight map, parity plan
docs/key_inventory.txt  # weight-key map
refs/                   # upstream clone (gitignored) — oracle source of truth
```

## Dev

```bash
uv venv --python 3.12 .venv-oracle && source .venv-oracle/bin/activate
uv pip install -e ".[parity,dev]"
python scripts/gen_goldens.py        # regenerate goldens from upstream checkpoint
python scripts/convert_checkpoint.py --ckpt <torch.pt> --out <dir>   # convert a torch checkpoint
pytest tests/                        # parity runs on mx.cpu for FFT-grade accuracy
```

PyTorch (`torch==2.4.*` / `torchaudio==2.4.*`) is a **dev-only** parity dependency in the
`[parity]` extra — end users never need it.
