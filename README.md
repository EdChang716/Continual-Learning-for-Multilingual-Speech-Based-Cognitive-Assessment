# Continual Learning for Multilingual Speech-Based Cognitive Assessment

How well does a speech classifier retain earlier languages when it learns from a Mandarin cohort with no Alzheimer’s disease cases? This repository implements the **SpeechCI course report** experiments with Whisper-DRF and an encoder-only control.

The main sequence starts with English (EN), adds Spanish (ES), then Mandarin (ZH). Each continual model can predict healthy control (HC), mild cognitive impairment (MCI), or Alzheimer’s disease (AD) throughout. We measure retention, zero-shot transfer and learning after the target language arrives separately.

**Research use.** The historical results are exploratory. Test results influenced tuning and the choice of five seeds. The code fixes those recipes, selects neural checkpoints on validation data and recomputes test scores from segment probabilities. It includes no clinical data, pretrained weights, predictions or stored results.

## Quickstart on CPU

Use Python 3.11 and [uv](https://github.com/astral-sh/uv). Run from the repository root.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e '.[test]'
python scripts/smoke.py
```

Open `private/smoke/runs/report/README.md` in your local checkout after the command finishes. The smoke test creates synthetic CSVs and log-Mel tensors, validates them, trains three single-language models and a joint model, then runs sequential fine-tuning, DER++, RanPAC and Weighted RanPAC. It uses a randomly initialized miniature Whisper with real LoRA updates. It needs no network after installation. Synthetic scores only check the pipeline.

```bash
python -m pytest -q
speechci plan --profile report --save private/plan.json
```

The test suite exercises all methods, both architectures, memory admission, leakage checks, checkpoint recovery and paired statistics. Planning reads no clinical files and starts no training.

## Reproduce the study

| Starting point | First step |
| --- | --- |
| Authorized MCIVoice data v1 | Follow the [input contract and preflight](docs/data.md). Use ADReSSo v1, even if a previous setup recommended Pitt. |
| Existing segment predictions | Use the [archive evaluation guide](docs/evaluation.md) to rescore without a model, feature files or training. |
| Training from scratch | Follow the [staged reproduction guide](docs/reproduction.md) for controls, restarts, diagnostics and report generation. |
| Interpreting a comparison | Review the [method definitions](docs/methods.md), [metric definitions](docs/evaluation.md) and [provenance and limitations](docs/provenance.md). |

The report profile uses seeds **1, 7, 123, 200, 248**. Each architecture, source language and seed has one shared Stage 0 checkpoint. A representation-based classifier fits its own Stage 0 readout before any update.

| Experiment | Coverage |
| --- | --- |
| English → Spanish → Mandarin | Single language, Joint, Seq FT, LwF, DFWF, online EWC, InfLoRA, SD-LoRA, E²-LoRA, NCM, Ridge, RanPAC, Weighted RanPAC, ER, DER++, Smart Replay, ★-CL-VREX |
| Three other orders | ES → EN → ZH, EN → ZH → ES and ES → ZH → EN with the four core methods |
| Encoder-only | Single and joint references, then the four core methods in all four orders |
| Sensitivity analyses | Replay budgets, update scopes, matched projection and penalty, reused versus recomputed statistics |

## Model

```mermaid
flowchart LR
    audio[Log-Mel segment] --> enc[Whisper encoder]
    text[Prompt and matched transcript] --> dec[Whisper decoder]
    enc --> dec
    enc --> e[Layer mix and attentive mean]
    dec --> d[Layer mix and attentive mean]
    e --> f[Projected vectors and concatenation]
    d --> f
    f --> h[MLP or analytic readout]
    h --> p[Segment probabilities]
    p --> m[Participant mean]
```

The encoder-only control sends the pooled encoder vector directly to the readout. It removes the decoder, tokenizer and fusion layers. The standalone Mandarin reference uses a binary head. An AD prediction remains an error on Mandarin in every continual run.

## Repository map

- [configs](configs) contains the data manifest, source architectures, optimization settings and experiment matrix.
- [src/speechci](src/speechci) contains the loader, model, continual methods, stage runner, evaluation and reporting.
- [tests](tests) and [scripts](scripts) exercise the synthetic workflow and check the source release.

Keep authorized inputs and all run directories private. The release allowlist excludes generated artifacts. No distribution license is granted here. See [provenance](docs/provenance.md) for implementation credits and external resources.
