# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
uv sync

# Run tests (fully offline: tiny synthetic data, fake sentence-transformer, local tokenizer)
uv run pytest --cov  # coverage for xfmr_rec (report in terminal)

# Lint and format (via pre-commit)
uv run ruff check --fix-only --unsafe-fixes .
uv run ruff format .

# Verify a trainer config prints cleanly
uv run train fit --print_config

# Quick smoke test (1 train/val batch, no data workers)
uv run train fit --trainer.limit_train_batches 1 --trainer.limit_val_batches 1 --data.config.num_workers 0

# Deploy (validate a saved checkpoint)
uv run deploy

# Prepare data
uv run ml_1m
```

## Architecture

The package is `xfmr_rec/`. It implements a sequential transformer recommender model
with pre-trained sentence-transformer item embeddings.

**Core components in `xfmr_rec/`:**

- `settings.py` — pydantic-settings defaults (`XFMR_REC_` env prefix)
- `ml_1m.py` — MovieLens download and Parquet conversion
- `datamodule.py` — `SeqDataset`, `SeqDataModuleConfig` and `SeqDataModule` (Lightning DataModule)
- `models.py` — `ModelConfig` (pydantic), and `RecommenderModel` (sequential transformer)
- `losses.py` — pluggable contrastive/ranking losses (BPR, CCL, SSM, DirectAU, InfoNCE+, etc.)
  controlled by `LossConfig`
- `metrics.py` — retrieval evaluation metrics
- `trainer.py` — `RecommenderLightningModule` and `LightningCLI` wrapper
- `service.py` — BentoML service scaffolding
- `deploy.py` — Checkpoint-to-service helpers and smoke tests

**Training flow:** `xfmr_rec/trainer.py` defines a `RecommenderLightningModule` and calls
`xfmr_rec.trainer.LightningCLI.main()`. The CLI is JSONArgparse-based.

**Serving flow:** `xfmr_rec/deploy.py` loads a Lightning checkpoint, reconstructs the model config,
builds a LanceDB index, and registers the model in BentoML.
`xfmr_rec/service.py` wraps it in a BentoML `Service`.

## Toolchain

- **Package manager / task runner:** `uv` (locked, `UV_LOCKED=1` in CI)
- **Linter / formatter:** `ruff` — `ALL` rules selected; `D`, `E501`, `S101`, `T201`, `COM812`, `ERA001`,
  `ISC001`, `PLC0415` ignored
- **Pre-commit hooks:** ruff, taplo (TOML), yamlfmt, markdownlint-cli2, shfmt, shellcheck, hadolint, gitleaks, uv-lock
- **Experiment tracking:** MLflow + TensorBoard (logs in `mlruns.db` and `lightning_logs/`)
- **Container:** `Dockerfile` + `compose.yaml`; image at `ghcr.io/yxtay/transformer-recommenders`
