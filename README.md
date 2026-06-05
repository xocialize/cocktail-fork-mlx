# cocktail-fork-mlx

Apple **MLX** port of MERL's **MRX** (Multi-Resolution CrossNet) — separates a soundtrack
mixture into three stems: **music**, **speech**, and **sound effects (sfx)**. Runs natively
on Apple Silicon.

- **Upstream:** [merlresearch/cocktail-fork-separation](https://github.com/merlresearch/cocktail-fork-separation) (MIT) · *The Cocktail Fork Problem*, ICASSP 2022.
- **Weights:** [mlx-community collection](https://huggingface.co/collections/mlx-community/cocktail-fork-mrx-mlx-6a233f3f10f42cd5e654af23) — `Cocktail-Fork-MRX` (default) + `-paper` / `-adapted-loudness` / `-adapted-eq` variants.
- **License:** MIT.
- **Status:** ✅ published — numerically exact vs PyTorch (full-forward `8.94e-08`); 33 tests pass.

## Quick Start (planned)

```bash
pip install -e .
cocktail-fork-mlx --audio-path soundtrack.wav --out-dir ./out   # -> music.wav speech.wav sfx.wav
```

## Layout

```
cocktail_fork_mlx/      # MLX port (isomorphic to upstream module names)
  mrx.py                #   MRX model + _stft/_istft  (Phase 1-2)
  separate.py           #   separate_soundtrack() pipeline + CLI
  consistency.py        #   dnr_consistency residual modes
tests/parity/           # PyTorch<->MLX numerical parity (torch = dev-only extra)
tests/smoke/            # shape / e2e smoke
tests/goldens/          # mrx_goldens.npz — boundary tensors from default_ checkpoint
docs/PREFLIGHT.md       # pinned architecture, weight map, parity plan
refs/                   # upstream clone (gitignored) — oracle source of truth
```

## Dev

```bash
uv venv --python 3.12 .venv-oracle && source .venv-oracle/bin/activate
uv pip install -e ".[parity,dev]"
python scripts/gen_goldens.py        # regenerate goldens from upstream checkpoint
pytest tests/                        # parity runs on mx.cpu for FFT-grade accuracy
```
