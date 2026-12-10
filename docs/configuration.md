# Configuration

Configuration comes from two layers: environment-level defaults (`settings.py`) and the
`uv run train` command line (JSONArgparse and Lightning CLI).

## Environment defaults

`xfmr_rec/settings.py` reads variables prefixed with `XFMR_REC_`, or the same keys in a `.env` file.
They set defaults that the config classes pick up when the process starts.

| Variable | Default | Purpose |
| :- | :- | :- |
| `XFMR_REC_DATA_DIR` | `data` | Where MovieLens is downloaded and the Parquet files are written |
| `XFMR_REC_MOVIELENS_1M_URL` | GroupLens `ml-1m.zip` | Dataset download URL |
| `XFMR_REC_PRETRAINED_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Embeds item text |
| `XFMR_REC_METRIC_NAME` | `val/retrieval_normalized_dcg` | Metric monitored for checkpointing and early stopping |
| `XFMR_REC_METRIC_MODE` | `max` | `max` or `min` for the monitored metric |
| `XFMR_REC_TOP_K` | `20` | Default number of recommendations and the metrics cutoff |
| `XFMR_REC_LANCE_DB_PATH` | `lance_db` | LanceDB directory |
| `XFMR_REC_ITEMS_TABLE_NAME` / `XFMR_REC_USERS_TABLE_NAME` | `items` / `users` | LanceDB table names |
| `XFMR_REC_TRANSFORMER_PATH` | `transformer` | Sub-directory of the saved model that holds the transformer |

```bash
XFMR_REC_TOP_K=5 uv run train fit --print_config   # shows top_k: 5
```

## Command line

Print the full resolved config, which doubles as the list of every option:

```bash
uv run train fit --print_config
```

Override any option with dotted flags. Model options live under `model.config` and data options under
`data.config`:

```bash
uv run train fit \
  --trainer.max_epochs 16 \
  --model.config.train_loss NCELoss \
  --model.config.learning_rate 0.0005 \
  --data.config.batch_size 64
```

Save a config to a file with `--print_config > my.yaml`, then reuse it with `uv run train fit --config my.yaml`.

### Model options (`model.config`)

| Option | Default | Notes |
| :- | :- | :- |
| `hidden_size` | `null` | `null` takes it from the pre-trained model, so queries and item embeddings share a space |
| `num_hidden_layers` | `1` | Transformer depth |
| `num_attention_heads` | `12` | |
| `intermediate_size` | `48` | Feed-forward size |
| `max_seq_length` | `32` | History length the model sees |
| `dropout_prob` | `0.1` | Hidden and attention dropout |
| `is_decoder` | `true` | Causal attention, so each position only sees earlier items |
| `pooling_mode` | `mean` | `mean`, `max`, `cls` or `lasttoken`; builds the sequence embedding used for retrieval |
| `is_normalized` | `false` | L2-normalise embeddings |
| `train_loss` | `InfoNCELoss` | The loss that is back-propagated, see below |
| `learning_rate` / `weight_decay` | `0.001` / `0.01` | AdamW |
| `top_k` | `20` | Recommendations returned and metrics cutoff |

### Losses

`train_loss` is one of `AlignmentLoss`, `AlignmentContrastiveLoss`, `ContrastiveLoss`, `InfoNCELoss`,
`NCELoss`, `PairwiseHingeLoss` and `PairwiseLogisticLoss`. Every loss is computed and logged each step as
`loss/<Name>`, but only `train_loss` drives the optimiser. Shared loss options, also under `model.config`:

| Option | Default | Notes |
| :- | :- | :- |
| `target_position` | `first` | `first`: the positive is candidate 0. `diagonal`: positives sit on the diagonal |
| `mask_false_negatives` | `true` | Mask candidates that score at least as high as the positive |
| `num_hard_negatives` | `0` | Hard negatives mined per example |
| `scale` | `1.0` | Temperature or scaling factor |
| `margin` | `0.5` | Margin for the hinge-style losses |

### Data options (`data.config`)

| Option | Default | Notes |
| :- | :- | :- |
| `max_seq_length` | `32` | Positions sampled from each user's history per example |
| `pos_lookahead` | `0` | `0` samples the positive from any later positive; `n` restricts it to the next `n` events |
| `batch_size` | `32` | |
| `num_workers` | `1` | Use `0` for debugging and tests |
| `data_dir`, `items_parquet`, `users_parquet` | under `data/` | Paths to the processed Parquet files |

Keep `model.config.max_seq_length` and `data.config.max_seq_length` equal; they are separate options.

## Trainer defaults

`LightningCLI.main` in `trainer.py` sets these before your flags apply: `bf16-mixed` precision,
`max_epochs: 1`, `max_time: 00:04:00:00`, no sanity-check steps, and TensorBoard plus MLflow loggers.
It also adds a `ModelCheckpoint` and `EarlyStopping` that watch `XFMR_REC_METRIC_NAME`.
