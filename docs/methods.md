# Methods and implementation details

The English → Spanish → Mandarin panel contains 17 method families when the three individual reference models count as one family. [The matrix](../configs/experiments/report.json) contains all evaluated cells. The [neural](../configs/methods/optimization.json) and [readout](../configs/methods/readouts.json) recipes store full-precision final settings.

## Shared sources

| Source | Mixed layers | LoRA layers | Rank / α | Learning rate | Weight decay | Epoch cap / StepLR period |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EN | 6 | 10 | 16 / 32 | 0.0001 | 0.01 | 10 / 2 |
| ES | 10 | 10 | 16 / 32 | 0.00005 | 0.001 | 10 / 2 |
| ZH only | 10 | 6 | 32 / 64 | 0.00005 | 0.001 | 7 / 3 |
| Joint | 6 | 10 | 16 / 32 | 0.0001 | 0.01 | 10 / 2 |

Each source uses batches of two. StepLR multiplies the learning rate by 0.1. Three-class models use inverse-frequency cross-entropy. The selection score is participant-level validation macro-F1 for the current language, pooled across English corpora or across all corpora for Joint. Latest ties win. Patience resets on strict improvement, with a three-epoch limit and no stopping before epoch five.

The two Mandarin-only references use unweighted binary focal loss with γ = 2, seven epochs, segment-level validation macro-F1 and no early stopping. They never initialize a continual trajectory. Differences from a three-class Mandarin arrival model include the class space, objective and selection unit.

## Whisper-DRF and audio control

[The classifier](../src/speechci/models/whisper.py) retains the historical CAF implementation. Whisper-medium weights stay frozen. PEFT adapters cover query, key, value, output and both feed-forward projections of the upper layers, including decoder cross-attention. LoRA dropout is 0.05. The legacy decoder sequence starts with the tokenizer BOS token, followed by the encoded string `CI classification ` plus matched transcript, then EOS. It is capped at 448 positions. Batches pad with EOS.

Each stream learns a softmax scalar mixture of its highest hidden layers and a tanh attention scorer for a weighted mean over positions. The legacy fusion uses two four-head attention modules with one key each. Their outputs carry projected decoder and encoder values, in that order. The softmax over a single key has unit mass before dropout. The 2,048-dimensional concatenation feeds a 128-unit GELU MLP with dropout 0.1. The audio-only model removes the decoder before adapter insertion and uses its 1,024-dimensional pooled vector directly.

Original padded positions contribute to pooling. Evaluation uses batches of two in manifest order. The original primary frozen readouts extract one training language at a time. Order-extension and drift runs extract training corpora separately. This detail can matter for the decoder because padding depends on neighboring segments. All test predictions use the full panel in its supplied order, except the binary reference.

## Neural updates

Every new language resets AdamW and its schedule. Subsequent stages use weight decay 0.01 and a two-epoch StepLR period. Each method keeps the source architecture and its own learning rate for both updates. `all` trains LoRA and the downstream stack. `lora` trains only existing adapter factors. `post` trains mixing, pooling, projections and the full MLP. The frozen backbone remains in evaluation mode. Active adapter and downstream dropout follow the selected scope.

| CLI method | Update |
| --- | --- |
| `seq` | Optimize only the current language’s weighted cross-entropy. |
| `lwf` | Add teacher-to-student KL over all three classes on current inputs, multiplied by temperature squared with T = 2. |
| `dfwf` | Add LwF and inverse-frequency squared distance between unit-normalized student and teacher fusion vectors. This adapts the binary DFWF idea to multiclass screening. |
| `ewc` | Sample one TRAIN segment per participant. Weight squared gradients of all three log probabilities by predictive probabilities. Consolidate the diagonal Fisher with decay 0.9. Penalize summed squared parameter changes weighted by the Fisher and λ/2. |
| `inflora` | Compute key/value input second moments, maintain gradient projection memory and initialize rank-30 directions outside prior subspaces. Train only output factors and a new MLP. Use the per-class maximum over all seen heads. |
| `sd_lora` | Add rank-16 query/value branches. Train current directions, shared task magnitudes and the original MLP. Carry magnitudes and record frozen norm factors so the previous update survives normalization at the boundary. |
| `e2_lora` | Convert parent deltas, estimate drift covariance on up to 64 TRAIN segments and allocate released directions by energy. Train new A factors and a head at five times the adapter rate, distilling old heads. After selection, align the heads using Gaussian features per observed language and class. Use per-class maxima. |

The three branch methods freeze the pooled representation layers and train in evaluation mode with plain cross-entropy on the current head, plus E²-LoRA distillation where applicable. The specialized loaders use logical batches of three. Their memory and heads are carried into the next stage. [Boundary logic](../src/speechci/training/boundaries.py) records the state needed to resume.

## Participant memory

After stage s, round the budget fraction times the number of **current training participants** half up. Allocate that many places by largest remainder across corpus × subgroup strata. Shuffle within each stratum using NumPy’s default generator seeded by `seed + s`. Append every eligible segment from selected participants. Never evict earlier entries. The 10% main-order memory has 22 people before Spanish and 43 before Mandarin. At 5%, 15% and 20% those counts are 11/22, 33/65 and 44/87.

- **ER and DER++.** The logical batch has three shuffled current segments and one replay segment. Wrap the current permutation at the final update. Draw uniformly through earlier stage, diagnosis, corpus, participant, recording and segment. Compute current-stage weighted CE on chunks of two and one, averaging chunk losses by chunk size. Reduce replay CE separately. DER++ adds the squared logit difference summed over all classes on the same replay row. Capture unmodified logits only at admission with the selected boundary model.
- **Smart Replay.** In batches of four, stochastically round the scheduled replay fraction, sample stored segments uniformly and apply one unweighted CE. Start at 0.2. Every 50 updates adjust using final-layer gradient norms, cosine similarity and progress. The schedule follows Chen et al., equations 17–20. The effective AdamW scaling uses 0.01 times the relative learning rate and fitted γ.
- **★-CL-VREX.** Draw up to three stored segments per earlier language. Add the population variance of language-level CE risks and the mean domain logit-matching cost to joint CE. Raise the variance multiplier from 1 to 10 after 100 updates within the stage. Recompute microbatches with restored random state to backpropagate through the cross-domain loss.

## Analytic readouts

The native paths freeze the shared source and replace the MLP. They consume TRAIN embeddings for each arriving language, then fit their own classifier even at Stage 0. Scores pass through softmax before participant averaging.

| Method | Representation and weighting | Penalty |
| --- | --- | ---: |
| `ncm` | Cosine similarity to class means from weighted sums and masses, each stage totaling one | — |
| `ridge` | Original vectors, stage-normalized moments averaged across observed stages | 0.01 |
| `ranpac` | 8,192 random ReLU features, unit segment mass | 10,000 |
| `weighted_ranpac` | 10,000 random ReLU features, hierarchical weights | 100,000 |
| `matched_ranpac` | 10,000 identical random directions, unit segment mass | 100,000 |

Draw the full 10,000-column Gaussian matrix on CPU in float32 with seed offset 1,000,003. Use its first 8,192 columns for standard RanPAC. Convert projected vectors to float64 for the sufficient statistics. With one-hot labels Y and diagonal segment weights D, accumulate `G = HᵀDH` and `C = HᵀDY`. Solve `(G + λI)W = C` spectrally for RanPAC. Ridge uses Cholesky.

Weighted RanPAC assigns unit mass within each corpus, split evenly among observed diagnoses, participants of that diagnosis, recordings of that participant and segments of that recording. The common multiplier is total segments divided by observed corpora. Delaware and ADReSSo count separately. Summing unscaled moments and multiplying at solve time implements the same rescaling without re-encoding earlier data.

The drift diagnostic reads sequential checkpoints under each scope. **Stale** keeps arrival-time TRAIN statistics and uses the current extractor for the next language and test panel. **Refreshed** replaces the statistics by re-encoding every seen TRAIN cohort under the current extractor. This expanded-access comparison cannot be interpreted as a limited-memory method.
