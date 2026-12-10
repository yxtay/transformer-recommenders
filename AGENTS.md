# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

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

# Deploy (without --ckpt_path, deploys a one-batch fast_dev_run model)
uv run deploy --ckpt_path <path/to/checkpoint.ckpt>

# Prepare data
uv run ml_1m
```

## Architecture

See `README.md` for the architecture, component list and flow diagrams.
See `docs/` for configuration, evaluation and serving.
Keep the README "How It Works" diagrams in sync when changing `datamodule.py`, `models.py`, `trainer.py`, `deploy.py` or `service.py`.

## Toolchain

- **Package manager / task runner:** `uv` (locked, `UV_LOCKED=1` in CI)
- **Linter / formatter:** `ruff` — `ALL` rules selected; `D`, `E501`, `S101`, `T201`, `COM812`, `ERA001`,
  `ISC001`, `PLC0415` ignored
- **Pre-commit hooks:** ruff, taplo (TOML), yamlfmt, markdownlint-cli2, shfmt, shellcheck, hadolint, gitleaks, uv-lock
- **Experiment tracking:** MLflow + TensorBoard (logs in `mlflow.db` and `lightning_logs/`)
- **Container:** `Dockerfile` + `compose.yaml`; image at `ghcr.io/yxtay/transformer-recommenders`
