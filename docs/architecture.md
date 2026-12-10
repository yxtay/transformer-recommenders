# Model architecture

This page describes the model in `xfmr_rec/models.py`, how a training example is built in `datamodule.py`, and
how the losses in `losses.py` train it. For the end-to-end flow see the diagrams in the [README](../README.md).

## Idea

Each movie is represented by a fixed vector: a pre-trained sentence-transformer embeds the item's text (title and
genres) once, and those vectors are frozen. A small transformer, trained from scratch, reads a user's sequence of
these vectors and outputs a vector in the same space. Recommendation is nearest-neighbour search: the closest
item vectors to the user's vector are the recommendations.

Item vectors are not learned, so a new item can be embedded and indexed without retraining. The transformer
has not seen it in any training sequence, though.

## Components

- **Item embeddings.** `SentenceTransformer(pretrained_model_name)` encodes each item's `text` in
  `SeqDataModule.setup`. The default is `all-MiniLM-L6-v2`, which gives 384-dimensional vectors.
- **Embedding table.** `RecommenderModel.configure_embeddings` builds a frozen `torch.nn.Embedding` from those
  vectors and prepends an all-zero row at index 0 for padding. Item ids map to table rows through `id2idx`
  (row 0 is padding, items start at 1).
- **Transformer.** `init_bert` builds a `BertModel` from random weights. It is configured as a decoder
  (`is_decoder=True`), so attention is causal: a position only sees earlier items. It has no pooler.
- **Sentence-transformer wrapper.** `to_sent_transformer` wraps the BERT in a `SentenceTransformer` with a
  `Pooling` module (`pooling_mode`, default `mean`) and an optional `Normalize` module (`is_normalized`).
  The wrapper is what gets saved and served.
- **Item index.** `LanceIndex` stores the item vectors for retrieval, see [serving](serving.md).

## Sizes

With the defaults (`ModelConfig`):

- `hidden_size` is `null`, so it is read from the pre-trained model (384). It must equal the item embedding size,
  because queries are compared directly with item vectors.
- 1 layer, 12 attention heads (`hidden_size` must be divisible by the head count), feed-forward size 48,
  `max_seq_length` 32, dropout 0.1.
- About 0.64 million parameters, all in the BERT. The item table is frozen and not counted.

Because the BERT is fed `inputs_embeds`, its word-embedding table is never used (`vocab_size` is 1). Learned
position embeddings (up to `max_seq_length`) and token-type embeddings are used. The token type is the user's
rating of the item (1-5), so a 1-star and a 5-star watch of the same item look different to the model. Type 0 is
padding, so `type_vocab_size` is 6. Items without a rating (for example `recommend_with_item_id`) default to
`default_type_id` (5).

## Forward pass

```mermaid
flowchart LR
    IDX["item_idx<br/>(B, L)"] --> TBL["frozen embedding table<br/>(B, L, D)"]
    TBL --> TRUNC["keep last max_seq_length items"]
    TRUNC --> MASK["attention_mask = embedding is non-zero"]
    TRUNC --> BERT["BERT decoder<br/>causal attention"]
    MASK --> BERT
    RATE["history_type_idx (B, L)<br/>rating, 0 = padding"] -->|token_type_ids| BERT
    BERT --> TOK["token_embeddings<br/>(B, L, D)"]
    TOK --> POOL["Pooling + optional Normalize"]
    POOL --> SENT["sentence_embedding<br/>(B, D)"]
```

`RecommenderModel.forward` takes either `item_idx` or precomputed `item_embeds`, plus optional `token_type_ids`
(ratings, defaulting to `default_type_id` for every non-padding position). Padding rows are zero vectors,
so the attention mask is derived from the embeddings themselves and no separate mask has to be passed around.

Training uses `token_embeddings`, one vector per position. Retrieval uses `sentence_embedding`, the pooled
vector for the whole history. `encode(item_ids, type_idx)` produces it for a list of item ids and optional aligned
`type_idx` (ratings), and drops unknown ids together with their `type_idx`.

## Building a training example

`SeqDataset` turns one user's history into a training row:

1. **Trim.** Events after the user's last positive are dropped. Users with no positive are filtered out.
2. **Chunk.** A history longer than `max_seq_length` becomes several rows, so long histories are seen more often.
3. **Sample inputs.** Positions `0 .. n-2` are candidates for the input. If there are more than
  `max_seq_length` of them, a random subset is drawn and kept in time order. The last item is never an input.
4. **Sample positives.** For each input position, one positive is drawn at random from the later positive
  interactions. With `pos_lookahead = n` only the next `n` events are eligible. Positions with no later positive
  get index 0 and are dropped from the loss.
5. **Sample negatives.** One random item per input position, drawn from items outside the user's history.

`collate` pads the index tensors to the longest sequence in the batch with 0.

## Query and candidate embeddings

`RecommenderModel.compute_embeds` produces what the losses consume. With `B` users, sequence length `L`,
`M` valid input positions in the batch and `N` of those with a positive:

- `query_embed` `(N, D)`: the BERT output at each valid position, L2-normalised if `is_normalized`.
- `candidate_embed` `(N, 1 + M, D)`: for each query, its own positive in slot 0, followed by every negative in the
  batch. Each query sees the negatives sampled for all users, so negatives are shared in-batch.

Rows whose positive is padding are removed from both.

Memory grows with `M²`. At the defaults, a full batch has `M = 32 × 32 = 1024`, so `candidate_embed` holds about
1024 × 1025 × 384 ≈ 4 × 10⁸ values, roughly 1.6 GB in fp32. Lower `batch_size` or `max_seq_length` if this runs out
of memory.

## Negative sampling

The negatives are uniformly random items from outside the user's history, one per input position (step 5 above).
Every query is scored against all of the negatives in the batch, so each sampled negative is reused many times
without computing extra embeddings. The positives of other users are not used as negatives.

This differs from the usual in-batch scheme, where other users' positives serve as negatives. In-batch negatives
follow item popularity, which can leave the model with poor resolution on long-tail items. Mixed negative sampling
([Yang et al., 2020][mns]) combines in-batch negatives with uniform random ones to correct for that. The scheme here
uses only the uniform random part.

`num_hard_negatives` adds cheap online mining. At each step it keeps only the highest-scoring negatives for each
query, with no periodic scoring of the whole catalogue.

## Losses

Every loss in `LOSS_CLASSES` is an `EmbedLoss` subclass. The base class does the shared steps:

1. Compute logits between each query and its candidates. Most losses use a dot product. The alignment and
  contrastive losses use cosine similarity.
2. Set the target to column 0 (`target_position="first"`) or the diagonal.
3. Mask false negatives: with `mask_false_negatives`, any candidate scoring at least as high as the positive is
  ignored.
4. Optionally keep only the `num_hard_negatives` highest-scoring negatives per row.

Then each subclass reduces the logits. The references are listed at the end of this page.

- `InfoNCELoss`: softmax cross-entropy over the positive and unmasked negatives, with logits multiplied by `scale`.
  This is the default. It is the InfoNCE objective ([van den Oord et al., 2018][cpc]) used as a sampled softmax for
  recommendation ([Wu et al., 2022][sampled-softmax]). No correction is applied for non-uniform negatives, which is
  acceptable here because the negatives are sampled uniformly.
- `NCELoss`: binary cross-entropy, positive as 1 and negatives as 0.
- `PairwiseHingeLoss` and `PairwiseLogisticLoss`: penalise negatives that score above `(1 - margin)` times the
  positive score, with a ReLU or a softplus. With `margin = 0` the logistic version is the BPR loss
  ([Rendle et al., 2009][bpr]) averaged over negatives, since `softplus(neg - pos)` equals `-log sigmoid(pos - neg)`.
- `AlignmentLoss`: `1 - cosine(query, positive)`. This is the alignment term of DirectAU
  ([Wang et al., 2022][directau]), without its uniformity term.
- `ContrastiveLoss`: `ReLU(cosine - 1 + margin)` on negatives.
- `AlignmentContrastiveLoss`: the sum of the two above. This is the cosine contrastive loss (CCL) of SimpleX
  ([Mao et al., 2021][simplex]), with the negative weight fixed at 1 and the margin written as `1 - margin`.

All losses sum over the batch. `RecommenderLightningModule.compute_losses` logs each one as `loss/<Name>` and as
`loss/<Name>Mean` (divided by the number of positives), but `training_step` back-propagates the summed
`train_loss`.

## Training, validation and checkpoints

- The optimiser is AdamW over the BERT parameters only. The item table is frozen.
- Validation does not use the training loss. For each held-out user it encodes the history, searches the item
  index and scores the ranked list, see [evaluation](evaluation.md).
- The Lightning checkpoint omits `model.embeddings.weight`, which is large and derived from the item data. It is
  rebuilt from the data module when the model is configured.
- `RecommenderModel.save` writes the `SentenceTransformer` directory. `RecommenderModel.load` reads it back and
  rebuilds a `ModelConfig` from the saved BERT config, tokenizer name and pooling mode.

## Design notes

These are properties of the current design rather than bugs, but they affect results:

- **Training and retrieval use different vectors.** Training scores each position's own BERT output. Retrieval uses
  the pooled vector over all positions, which is the mean by default. `pooling_mode="lasttoken"` matches the
  training signal more closely.
- **Training and retrieval use different similarities.** Most losses use a dot product, and the LanceDB index
  searches by cosine distance. Setting `is_normalized=true` makes the two agree.
- **Inputs are a subsample.** For long histories the model sees a random, time-ordered subset of the history, not a
  contiguous window.
- **Negatives are uniform random.** They are not popularity-weighted or mined from the index, apart from the
  optional `num_hard_negatives` selection. See [negative sampling](#negative-sampling).

## References

Losses:

- Rendle et al., 2009. [BPR: Bayesian Personalized Ranking from Implicit Feedback][bpr].
- Mao et al., 2021. [SimpleX: A Simple and Strong Baseline for Collaborative Filtering][simplex]
  (cosine contrastive loss).
- Wang et al., 2022. [Towards Representation Alignment and Uniformity in Collaborative Filtering][directau]
  (DirectAU).
- Wu et al., 2022. [On the Effectiveness of Sampled Softmax Loss for Item Recommendation][sampled-softmax].
- van den Oord et al., 2018. [Representation Learning with Contrastive Predictive Coding][cpc] (InfoNCE).
- Park et al., 2023. [Toward a Better Understanding of Loss Functions for Collaborative Filtering][loss-analysis].
- Li et al., 2023. [Revisiting Recommendation Loss Functions through Contrastive Learning][infonce-plus]
  (InfoNCE+ and MINE+, not implemented here).
- Rendle, 2021. [Item Recommendation from Implicit Feedback][rendle-overview] (overview).

Negative sampling:

- Yang et al., 2020. [Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations][mns].

[bpr]: https://arxiv.org/abs/1205.2618
[simplex]: https://arxiv.org/abs/2109.12613
[directau]: https://arxiv.org/abs/2206.12811
[sampled-softmax]: https://arxiv.org/abs/2201.02327
[cpc]: https://arxiv.org/abs/1807.03748
[loss-analysis]: https://arxiv.org/abs/2308.06091
[infonce-plus]: https://arxiv.org/abs/2312.08520
[rendle-overview]: https://arxiv.org/abs/2101.08769
[mns]: https://dl.acm.org/doi/10.1145/3366424.3386195
