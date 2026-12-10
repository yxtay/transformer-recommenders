# Evaluation and experiment tracking

## How evaluation works

`uv run ml_1m` splits each user's events by time: the earliest 80% are `is_train`. The rest are split
between `is_val` and `is_test`, and `is_predict` marks rows used for prediction.

For each held-out user, the model encodes the history into one sequence embedding. LanceDB returns the
nearest `top_k` items, excluding the history, and `metrics.py` scores them against the held-out positives.
Metrics are always evaluated at a fixed `top_k` cutoff, and a list shorter than `top_k` is padded.

Logged as `val/...` and `test/...`: `retrieval_normalized_dcg`, `retrieval_average_precision`,
`retrieval_auroc`, `retrieval_precision`, `retrieval_recall`, `retrieval_hit_rate` and
`retrieval_reciprocal_rank`. Training also logs `loss/<Name>` and `batch/...` statistics.

`val/retrieval_normalized_dcg` is the headline metric: it picks the best checkpoint and triggers early stopping.

## Running validate, test and predict on a checkpoint

Training (`uv run train fit`) runs validation every epoch. To evaluate a saved checkpoint, use
`LightningCLI.prepare_trainer`. It rebuilds the model and data config from the checkpoint and runs one stage:

```bash
uv run python -c "
from xfmr_rec.trainer import LightningCLI
trainer = LightningCLI().prepare_trainer(
    ckpt_path='lightning_logs/xfmr_rec/<run>/checkpoints/<name>.ckpt',
    stage='validate',  # or 'test' or 'predict'
)
print(trainer.callback_metrics)
"
```

Pass `fast_dev_run=1` to run a single batch as a quick check.

`uv run train validate --ckpt_path <file>` does not work: the CLI rejects the flat hyperparameters stored
in the checkpoint (`Parsing of ckpt_path hyperparameters failed`). Use `prepare_trainer` instead.

`prepare_trainer` runs on CPU with logging and checkpointing off, so it leaves no experiment records.

## Experiment tracking

`uv run train fit` logs to two places:

- **MLflow:** the tracking store is `mlflow.db` (SQLite) in the repo root, with artifacts under `mlruns/`.
  The Lightning config is uploaded as an artifact.
- **TensorBoard:** event files under `lightning_logs/<model_name>/<run_name>/`. Checkpoints are in the
  `checkpoints/` folder of the same run.

Open the UIs from the repo root:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
uv run tensorboard --logdir lightning_logs
```

Runs are named with the start time, for example `2026-12-06T23:36:02+08:00`.
