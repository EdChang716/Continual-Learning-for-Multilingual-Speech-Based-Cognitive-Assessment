# Evaluation and archive reuse

## Rescore existing predictions

This path uses the authorized v1 CSVs to establish participant identity and ground truth. It reads no feature files and constructs no model. Use a separate output directory from newly trained runs.

1. Generate a plan for the original seed and method. Copy the matching job key verbatim. Source dependencies appear as separate jobs.
2. Create a private CSV index. Each file path resolves relative to the index. A three-stage job needs stages 0, 1 and 2. A single-language or joint reference needs only stage 0. Include the relevant single-language jobs for comparisons against those references.
3. Run the commands below. The archive flag accepts segment predictions only. Participant-only exports lack the evidence needed to recompute the participant means.

```csv
key,stage,file
drf/EN/source-all-p0-native/s7,0,english/test_predictions.csv
drf/EN-ES-ZH/derpp-all-p10-native/s7,0,english/test_predictions.csv
drf/EN-ES-ZH/derpp-all-p10-native/s7,1,spanish_update/test_predictions.csv
drf/EN-ES-ZH/derpp-all-p10-native/s7,2,mandarin_update/test_predictions.csv
```

```bash
speechci plan --profile main --seeds 7
speechci validate-data --csv-only
speechci evaluate --index private/archive/index.csv --out private/rescored
speechci aggregate --out private/rescored
speechci report --out private/rescored
```

Use the readout’s own Stage 0 segment file for analytic trajectories. Reuse the source neural file only for methods with the same Stage 0 classifier. Legacy indices assign model identity externally. Verify the original run provenance before indexing files. The loader can check rows and probabilities, but a prediction CSV alone cannot prove which optimizer or checkpoint generated it.

### Prediction format

Each file contains exactly one row per expected test segment, with the following fields.

| Column | Rule |
| --- | --- |
| `segment_key` | Canonical key joined to the v1 test manifest. An unambiguous `segment_id` or `id` also works. |
| `HC`, `MCI`, `AD` | Class probabilities in [0, 1], summing to one within 0.00001. The Mandarin-only reference accepts HC/MCI or legacy C/MCI. |
| Optional metadata | Supplied label, dataset, subject, subgroup, recording, participant and segment identifiers must agree with v1. Numerical labels follow the actual output vocabulary. |

The loader ignores hard decisions. It rejects duplicates, missing rows, invalid probabilities and identity conflicts. Continual jobs require the full test panel at every stage, including unseen languages. EN and ES standalone references can provide their own language or full test coverage. ZH-only requires the Chou test segments. Participant tables with replaced identifiers cannot be safely mapped by row order.

## Score definitions

- **Participant prediction.** Average probabilities across all segments from all recordings of a participant. Choose the largest mean. The binary Mandarin reference uses P(MCI) ≥ 0.5. Pool Delaware and ADReSSo participants before computing English scores.
- **Test macro-F1.** Average class F1 over diagnoses present in the reference labels. Mandarin contributes HC and MCI. An AD prediction still creates a false negative for its true class. Validation uses the union of predicted and true classes instead.
- **AUC.** For each supported diagnosis with positives and negatives, compare its raw probability to a one-vs-rest target. Average over these diagnoses. Ties receive half credit. Keep all three scores on Mandarin without renormalization.
- **Final performance.** Equal-language F1 gives EN, ES and ZH one third each. Pooled F1 computes one confusion matrix over all 192 test participants.
- **Backward transfer.** For order A → B → C, compute `((F2(A) − F0(A)) + (F2(B) − F1(B))) / 2`. The subscript denotes stage. Each classifier uses its own initial score.
- **Zero-shot forward transfer.** Compute `F1(C) − F0(C)` before training on C. Only the final language has two such checkpoints.
- **Arrival.** Report the score immediately after the target’s first update, the change from the preceding checkpoint and the paired difference from its single-language reference. A positive adaptation gain can coexist with a negative zero-shot change.
- **Mandarin update.** On each previously learned language subtract pre-update AD F1 and recall from the corresponding post-update scores. Recall uses the actual AD cases. F1 also counts false positives on other participants.
- **Paired comparisons.** Subtract within seed, then average. A nominal 95% interval is the mean ± `t(0.975, n−1) × sample SD / √n`. Five seeds use four degrees of freedom. A single seed has no interval. Unmatched seed sets are reported and skipped. Intervals are left unclipped.

Scores are percentages and differences are percentage points. Language order changes the source and often the cohort and task. The historical seed selection and fixed participants limit inference.

## Outputs

| Artifact | Contents |
| --- | --- |
| `evaluation.json` | Stage-level metrics, prediction digests and each run’s paired changes |
| `aggregate.json` | Seed values, sample SD, interval bounds, mean changes, coverage and skipped comparisons |
| `report/main_performance.csv` | Single-language, Joint and primary continual results |
| `report/target_adaptation.csv`, `arrival_vs_single.csv` | Pre-update, arrival, gain, arrival AUC and comparisons with separately trained references |
| `report/ad_retention.csv`, `zero_shot_fwt.csv` | AD changes across Mandarin and forward transfer to the unseen language |
| `report/architecture_gap.csv` | Paired Whisper-DRF minus encoder-only comparisons |
| `report/replay_budget.csv`, `update_scope.csv`, `representation_update.csv` | Sensitivity analyses with separate paired tables |
| `report/weighting_control.csv` | Hierarchical minus unit weighting with matched width and penalty |
| `report/estimates.csv` | Unrounded estimates with denominators, uncertainty and comparator keys |
| `report/ad_f1.svg`, `architecture.svg` | AD retention and paired architecture differences when the relevant jobs exist |

The results page also links to split counts, planned memory sizes, stage matrices and other contrasts. The settings JSON lists study recipes. Use each run’s identity for the effective settings, especially for synthetic checks.
