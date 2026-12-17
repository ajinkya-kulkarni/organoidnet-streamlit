# OrganoIDNet Streamlit App

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://segmentorganoids.streamlit.app/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

Interactive organoid segmentation and analysis for Pancreatic Ductal Adenocarcinoma (PDAC) research.

- **Segmentation model**: CellSeg-PyTorch
- **Analysis**: Per-organoid area and brightness-based live/dead classification (not a learned viability classifier)
- **Output**: Instance masks (TIFF), per-organoid stats (CSV), per-image summaries and batch ZIP exports

## Input requirements

Use 8-bit phase-contrast microscopy images (PNG, JPEG or single-page TIFF), 256–2000 pixels on each side, up to 20 files per analysis. Higher-bit-depth images must first be converted using an appropriate calibrated intensity range. The default intensity threshold of 50 operates on original 8-bit RGB channel means, not normalized model input; it is a brightness proxy and should be validated for your acquisition conditions.

## Usage

```bash
uv sync
uv run streamlit run streamlit_app.py
```

Or deploy directly on [Streamlit Cloud](https://streamlit.io/cloud).

## Development

```bash
uv run ruff format .
uv run ruff check .
uv run mypy streamlit_app.py patch_inference.py analysis.py model.py
uv run python -m unittest discover -s tests -v
```

### CPU-only dependency follow-up

Inference already runs on CPU. To reduce Linux installation size, configure the CPU
wheel index for both torch and torchvision, then regenerate and verify the lock
and requirements export together. The existing lock is retained until this can
be done against the package indexes.

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]
torchvision = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

Add torchvision and tifffile as direct dependencies (both are currently transitive),
remove unused direct plotting dependencies, then run `uv lock`, `uv sync --locked`,
and `uv export --no-hashes --no-dev > requirements.txt`. Verify checkpoint inference
before deploying.

## Publications

- **OrganoIDNet model**: [Kulkarni et al. (2024)](https://link.springer.com/article/10.1007/s13402-024-00958-2)
- **PDAC organoid dataset**: [Kulkarni et al. (2024)](https://www.nature.com/articles/s41597-024-03631-3)
