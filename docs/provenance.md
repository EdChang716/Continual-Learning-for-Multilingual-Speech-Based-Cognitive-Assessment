# Provenance, validation and limits

## Scope

This repository packages the locked comparison from the course report *Continual Learning for Multilingual Speech-Based Cognitive Assessment*, by Chih-Yuan Chang. It targets the four-corpus, three-diagnosis experiment. No task identifier is given to the classifier at inference.

The five report seeds were selected retrospectively to favor Weighted RanPAC over RanPAC on final equal-language test macro-F1 in the primary order. Test scores also influenced historical configuration choices. No technical defect is assumed for excluded seeds. Intervals describe the variation across these selected runs on fixed participants. They cannot remove selection bias or quantify uncertainty from sampling new participants.

## Port history

| Component | Implementation source |
| --- | --- |
| Input contract and binary comparison | MCIVoice multilingual v1 matched-transcript release, the earlier WhisperCARE v1 loader and the Chou-only prediction audit |
| Corpus and participant identity, training and shared source | SpeechCI-Detect course implementation, including `dataset/prepare_dataframe.py`, `model/fusion.py`, `continual/trainer.py` and the deterministic CAF recipe |
| Cross-order and drift experiments | Course extension source-fit, order runner, per-corpus feature extraction and analytic-order routines |
| Audio-only comparison | Deployed encoder-only attentive-mean implementation, source and adaptation recipes, independent participant metric audit |
| Algorithm ports | SpeechCI continual modules for prediction matching, Fisher consolidation, analytic classifiers, replay, InfLoRA-DIL, SD-LoRA-DIL and E²-LoRA, plus the corresponding campaign lifecycles |
| Final settings | Finalized per-trial parameter records, method and update-scope audits, five-seed evidence index and completed E²-LoRA and budget analysis |

The implementation preserves the numerical cores of the course adapter, distillation, Fisher and Smart Replay ports. The loader, CLI, run state, analytic accumulation and report generation have been reorganized for independent local use. Private orchestration, cloud access, historical results and participant records are excluded.

## Selection history

Neural searches used a reference setting, two random draws and seven tree-structured Parzen estimator proposals. Sequential fine-tuning stayed fixed. Neural initial rates ranged from 0.000005 to 0.0003, with an upper limit of 0.001 for SD-LoRA. The final values in the executable JSON take precedence over rounded values printed in the paper.

| Method | Historical ranges or candidates |
| --- | --- |
| LwF and DFWF | Prediction weight 0.1–1, DFWF feature weight 0.1–10 |
| Online EWC | Penalty 100–10,000, decay 0.9 or 1 |
| InfLoRA and SD-LoRA | Initial subspace threshold 0.9–0.98 for InfLoRA, new rank 4, 10 or 16 for SD-LoRA |
| E²-LoRA | Prediction weight 0.1–0.5, alignment rate 0.003–0.03, threshold 0.99, 0.999 or 0.9999, head ratio 1, 5 or 20 |
| ER and DER++ | Replay CE from 1/9 to 1, DER++ logit weight from 1/9 to 1 |
| Smart Replay | Adjustment strength 0.5–2, schedule parameter 1–3 |
| ★-CL-VREX | Variance weight 1–100, logit weight 1–10, transition after 0, 100 or 300 updates |
| Ridge and both RanPAC variants | Penalties 10 raised to integer powers from −8 through 8. Standard RanPAC widths 2,048, 4,096, 8,192 and 10,000. Weighted width fixed at 10,000. |

The CLI reuses the selected values. It performs no hyperparameter search and never chooses a checkpoint or seed by test performance.

## What was checked

- A local authorized v1 copy matched all three original split digests. Preflight checked all 2,014 eligible feature tensors. The public manifest holds counts and aggregate digests only.
- For each of five seeds and four budgets, both retained participant sets and their segment sets matched the historical English and English-plus-Spanish memory boundaries.
- Independent segment rescoring matched the encoder-only reference audit across 220 files and 340 comparisons. A further 37 available Whisper-DRF files covered 14 complete alternative-order neural trajectories and 392 score comparisons. The maximum absolute discrepancy in these two checks was below 3 × 10⁻¹⁴ percentage points. The five binary Chou files reproduced the archived mean F1 and AUC. All comparisons were read-only.
- Synthetic CPU tests cover the full method matrix, participant aggregation, paired statistics, branch updates, checkpoint integrity and restarts. The small model tests software behavior. They provide no evidence about clinical accuracy.

## Limits on exact reproduction

The clinical training campaign was not rerun for this release. GPU memory use, CUDA behavior and numerical equivalence to the earlier training environment remain unverified. The public dependency versions describe a tested CPU environment. The original campaign also reported changes in some English predictions after feature re-extraction. Different batch padding, floating-point kernels, factorization order and random number consumption can affect a rerun.

The binary Chou reference was reconstructed from the historical recipe and available predictions. The original trained weights were unavailable for direct comparison. The data release supplies no comprehensive demographic table. This repository regenerates split, recording and diagnosis counts and experimental results. It does not infer missing ages or reproduce the manuscript’s demographic summaries. The model schematic is provided in the README.

## Credits

- [Whisper-medium](https://huggingface.co/openai/whisper-medium), Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*. LoRA follows Hu et al. through [PEFT](https://github.com/huggingface/peft) and [Transformers](https://github.com/huggingface/transformers).
- LwF follows Li and Hoiem. DFWF follows Ma et al., *Detecting Fake Without Forgetting*. Online EWC builds on the predictive Fisher penalty of Kirkpatrick et al. and online consolidation.
- The reference implementations recorded by the course ports are [InfLoRA](https://github.com/liyuanliang/InfLoRA) at `e08b00ed`, [SD-LoRA](https://github.com/WuYichen-97/SD-Lora-CL) at `8bacded6eb44`, and [E²-LoRA](https://github.com/kiddo127/E2-LoRA) at `b4fad496`. The method modules identify the corresponding upstream files.
- NCM follows Mensink et al. Ridge follows Hoerl and Kennard. Random projection and sufficient statistics follow McDonnell et al. and the [RanPAC implementation](https://github.com/McDonnell-Research-Lab/RanPAC) at `cf4b301`. Hierarchical weighting is the course extension.
- ER follows the experience replay baseline. The boundary-logit DER++ port adapts Buzzega et al. Smart Replay follows Chen, Yu and King, *Smart Replay* (CVPR 2026). ★-CL-VREX follows Janetzky et al., *Continual Learning of Domain-Invariant Representations* (ICML 2026), and the variance penalty of Krueger et al.
- The four research corpora are Delaware, ADReSSo, Ivanova and Chou from DementiaBank. Obtain access and follow the relevant data-use agreements independently.

No project license is assigned. External software, models and corpora retain their respective terms and notices. This package contains no third-party model checkpoint or dataset redistribution.
