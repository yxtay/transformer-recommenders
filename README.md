# transformer-recommenders

Transformer-based Recommender Models in PyTorch for MovieLens

## Overview

This repository provides a sequential transformer recommender system using item embeddings
from pre-trained sentence-transformers. It is designed for research and experimentation
on MovieLens data, with scalable data access and experiment tracking.

## Architecture & Components

- **Core package:** `xfmr_rec/`
  - `settings.py`: Env-overridable defaults (`XFMR_REC_*` env vars or `.env`).
  - `ml_1m.py`: MovieLens download, preprocessing and Parquet conversion.
  - `datamodule.py`: Sequential dataset and PyTorch Lightning DataModule.
  - `models.py`: Sequential transformer architecture.
  - `losses.py`: Custom loss functions (BPR, CCL, SSM, etc.)
  - `metrics.py`: Evaluation metrics
  - `trainer.py`: Training loop and experiment management (PyTorch Lightning)
  - `service.py`, `deploy.py`: Model serving and deployment utilities (BentoML)
- **Data:**
  - `data/`: Raw and processed MovieLens datasets (Parquet format)
  - `lance_db/`: LanceDB format for fast retrieval
- **Experiment Logs:**
  - `lightning_logs/`, `mlruns.db`: Model checkpoints and experiment tracking (MLflow)

## How It Works

### End-to-end pipeline

```mermaid
flowchart LR
    subgraph prep["1. Data prep (uv run ml_1m)"]
        ML["MovieLens 1M zip"] --> PQ["items / users / events<br/>Parquet, per-user time split<br/>is_train / is_val / is_test / is_predict"]
    end

    subgraph train["2. Training (uv run train fit)"]
        PQ --> DM["SeqDataModule"]
        DM --> CKPT["Lightning checkpoint<br/>best val NDCG"]
    end

    subgraph deploy["3. Deploy (uv run deploy)"]
        CKPT --> VAL["validate from checkpoint<br/>builds LanceDB index"]
        VAL --> BENTO["BentoML model store<br/>transformer/ + lance_db/"]
        BENTO --> SMOKE["smoke test"]
    end

    subgraph serve["4. Serve"]
        BENTO --> SVC["BentoML Service"]
        SVC --> API["recommend_with_item_id<br/>recommend_with_user_id<br/>recommend_with_query"]
    end
```

### Model and training step

Item text is embedded once by a frozen pre-trained sentence-transformer. A small
transformer, trained from scratch, reads a user's sequence of item embeddings and
learns to predict the items they interact with next.

```mermaid
flowchart TD
    TXT["Item text (title, genres)"] --> ST["Frozen sentence-transformer<br/>all-MiniLM-L6-v2"]
    ST --> EMB["Frozen item embeddings<br/>row 0 = zero vector for padding"]

    HIST["history_item_idx"] --> EMB
    EMB --> BERT["Decoder-only BERT, causal<br/>initialised from scratch<br/>fed via inputs_embeds"]
    BERT --> Q["query_embed<br/>one per history position"]

    POS["pos_item_idx<br/>sampled from later positive events"] --> EMB
    NEG["neg_item_idx<br/>random items outside history"] --> EMB
    EMB --> C["candidate_embed<br/>1 positive + in-batch negatives"]

    Q --> LOSS["Loss on query vs candidates<br/>train_loss, default InfoNCELoss"]
    C --> LOSS
    LOSS --> OPT["AdamW update<br/>transformer weights only"]
```

All losses in `losses.py` are computed and logged each step. Only `train_loss`
is back-propagated.

### Validation and retrieval

The same path is used for validation, test and prediction, and again by the
service.

```mermaid
flowchart LR
    H["User history item ids"] --> E["Look up item embeddings"]
    E --> T["Transformer<br/>+ pooling (mean by default)"]
    T --> V["Sequence embedding"]
    V --> S["LanceDB IVF-RQ cosine search<br/>history items excluded"]
    S --> R["Top-k items<br/>score = 1 - distance"]
    R --> M["Retrieval metrics vs held-out items<br/>monitor val/retrieval_normalized_dcg"]
    M --> CB["ModelCheckpoint + EarlyStopping"]
```

### Serving request flow

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Service
    participant U as UserIndex
    participant I as ItemIndex
    participant M as Model

    C->>S: recommend_with_user_id(user_id)
    S->>U: get_id(user_id)
    U-->>S: history + target item ids
    S->>I: get_ids(item_ids)
    I-->>S: item embeddings
    S->>M: embed(query)
    M-->>S: sequence embedding
    S->>I: search(embedding, exclude_ids)
    I-->>S: ItemCandidate list
    S-->>C: top-k items with scores
```

`recommend_with_item_id` skips the user lookup and uses the single item as the
sequence. `recommend_with_query` accepts item ids or precomputed item embeddings directly.

## Installation

Requirements

- Python 3.12+ (the project is developed and tested on 3.12)
- The repository uses `uv` to manage virtual environments and tasks.
  See `pyproject.toml` for pinned dependencies.

Install dependencies with uv (recommended):

```bash
# set up the environment and install pinned deps
uv sync
```

## Usage

### Data preparation

This repo ships helper scripts to download and convert MovieLens
datasets into Parquet and LanceDB formats.

```bash
# fetch, extract and convert to parquet
uv run ml_1m
```

### Training

Training is implemented with PyTorch Lightning.

```bash
# Train the model for 16 epochs
uv run train fit --trainer.max_epochs 16
```

### Deployment and serving

The repository contains utilities to run a retrieval service from a Lightning checkpoint using BentoML.

```bash
# Deploy a model checkpoint to BentoML
uv run deploy --ckpt_path <path/to/checkpoint.ckpt>
```

## Entrypoints

Task entrypoints are defined in `pyproject.toml` and wired to `uv` tasks.

- `ml_1m`: datasets download and conversion utilities
- `train`: transformer training workflow
- `deploy`: transformer deploy workflow

Run `uv run` (without args) to list available tasks, or inspect `pyproject.toml` for concrete command mappings.

## References

- [Sentence Transformers](https://www.sbert.net/)
- [PyTorch Lightning](https://www.pytorchlightning.ai/)
- [BentoML](https://www.bentoml.com/)
- [LanceDB](https://lancedb.com/)
