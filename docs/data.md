# Data contract

Start with an authorized copy of **MCIVoice multilingual data v1 (ADReSSo)**. The course experiments used its existing 10-second-overlap splits and precomputed Whisper inputs. No download credentials, raw audio, resplitting or new transcription are needed. Work with one fully local version per directory.

## Layout

```text
data/
├── matched_transcripts/
│   ├── train_ovrlp10_matched.csv
│   ├── validation_ovrlp10_matched.csv
│   └── test_ovrlp10_matched.csv
└── features/
    └── ovrlp10/
        └── <segment_id>.pt
```

If the features are still in the supplied ZIP, inspect the paths and extract once into the same root as the CSV directory. The example assumes the archive contains the prefix `features/ovrlp10/`. The no-overwrite flag preserves existing files. Use an empty feature destination to avoid mixing releases.

```bash
export SPEECHCI_DATA_ROOT="data"
unzip -Z1 "$SPEECHCI_DATA_ROOT/features_ovrlp10.zip" | head
unzip -qn "$SPEECHCI_DATA_ROOT/features_ovrlp10.zip" -d "$SPEECHCI_DATA_ROOT"
speechci validate-data
```

Keep the archive listing local because filenames can identify recordings. The CLI uses `--data-root` first, then `SPEECHCI_DATA_ROOT`, then `data/`. Point directly to an external copy if it is already extracted.

```bash
speechci validate-data --data-root "../authorized-v1" --csv-only
speechci validate-data --data-root "../authorized-v1"
```

The first command checks manifests and identities. The second loads every eligible tensor with restricted PyTorch loading on CPU. It reports counts, feature shape and aggregate hashes. Training performs this check again. Use a trusted archive.

## CSV schema

| Field | Interpretation |
| --- | --- |
| `dataset` | Delaware, ADReSSo, Ivanova or Chou. All four occur in each split. Any Pitt row fails validation. |
| `task` | Delaware keeps only `picture_description_cookie_theft`. ADReSSo uses `cookie_theft`. Ivanova uses `sentence_reading`. Chou keeps the daddy, market and park picture descriptions. Exact values are in [v1.json](../configs/data/v1.json). |
| `subject_id` | Read as text, preserving leading zeros. Identity uses corpus and subject. Chou also requires subgroup because HC and MCI reuse numeric IDs. |
| `recording_id` | Recording within a corpus. The hierarchy assigns equal mass to a participant’s recordings. An absent column can be reconstructed only from an unambiguous terminal segment suffix and must pass the canonical digest. |
| `segment_id` | Filename stem for one tensor. The historical alias `id` is accepted. Filenames must be unique across the entire input, including case-folded collisions. |
| `label`, optional `label_id` | Binary Control/CI and 0/1. The loader uses these as consistency checks. CI alone cannot identify MCI or AD. |
| `subgroup` | Three-way truth uses Control or HC → 0, MCI → 1, AD or ADRD → 2. Aliases still have to match the chosen release manifest. |
| `matched_transcript` | The matched text for the segment. A blank becomes an empty string after the prompt. Encoder-only uses no tokenization. |

The original 20-column export can be used unchanged. The loader ignores audio paths, raw transcripts and ASR metadata. Each real feature is one finite floating-point log-Mel tensor with shape `(80, 3000)`. It is an input to Whisper, before encoder hidden states. The synthetic fixture uses the same required fields and file naming with a marked `(8, 32)` tensor profile.

## Expected inventory

| Split | CSV segments | Eligible EN / ES / ZH segments | Delaware / ADReSSo / Ivanova / Chou participants | Total participants |
| --- | ---: | ---: | ---: | ---: |
| Train | 2,553 | 456 / 364 / 340 | 94 / 124 / 213 / 51 | 482 |
| Validation | 831 | 168 / 118 / 102 | 30 / 42 / 71 / 17 | 160 |
| Test | 969 | 224 / 125 / 117 | 30 / 71 / 72 / 19 | 192 |

The only task filter removes the other Delaware tasks in memory, across all three splits. No control-segment cap applies. This leaves **834 distinct participants and 2,014 segments**. Test includes 101 English, 72 Spanish and 19 Mandarin speakers. The manifest stores each corpus as `[HC people, MCI people, AD people, eligible segments]`.

Preflight compares the original file SHA-256 and enforces a second digest over the ordered eight required fields. Equivalent CSV quoting or changes to unused paths can change the byte hash without changing the experiment. Row order matters for batching and sampling. The feature digest fingerprints the supplied tensors for run identity. It cannot certify the origin of a same-shaped tensor. Extra unreferenced files are ignored.

## Troubleshooting

- **Wrong release or content mismatch.** v1 and v2 install to identical paths. Use the intact v1 CSVs and feature package together, preserving CSV row order. Keep the old tree untouched.
- **Missing features.** Check for a duplicated directory level or an archive extracted directly into the wrong folder. The filename comes from the segment field, never an audio path.
- **Cloud placeholder.** Select a fully local authorized copy. On systems exposing dataless flags the loader stops before reading a placeholder.
- **Participant, recording or segment collision.** Restore the supplied splits. Renaming a participant or dropping overlapping rows changes the experiment.
- **Diagnosis conflict.** Check the original subgroup and binary columns. Preserve HC/MCI for Delaware and Chou, HC/AD for ADReSSo, and all three classes for Ivanova.
