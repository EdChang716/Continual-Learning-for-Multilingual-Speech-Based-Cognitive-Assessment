# Reproduction guide

Use the [quickstart](../README.md#quickstart-on-cpu) first. The code is a local runner. It does not submit jobs or transfer run artifacts. Store outputs outside the input tree, in a private location with enough space for model state, predictions and optimizer checkpoints.

## 1. Install and test

The tested environment used Python 3.11. The project declares direct versions in [pyproject.toml](../pyproject.toml). [requirements-tested.txt](../requirements-tested.txt) captures the full macOS CPU test environment. For a standard Python environment, the equivalent install is `python -m pip install -e '.[test]'`. For a CPU-only Linux install, select the CPU wheel for the pinned PyTorch version first. PyTorch device wheels can have different transitive dependencies.

To run every recipe on a single synthetic seed, including the drift diagnostic, use a separate work folder.

```bash
python scripts/smoke.py --matrix --work private/matrix
```

The individual steps below run the four core methods with their references. They reproduce the default smoke script in a new directory. The fixture command refuses to overwrite a populated directory.

```bash
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
speechci fixture --data-root private/demo/data
speechci validate-data --tiny --data-root private/demo/data
speechci plan --profile core --seeds 7 --save private/demo/plan.json
speechci train --tiny --data-root private/demo/data --out private/demo/runs --profile core --seeds 7
speechci evaluate --tiny --data-root private/demo/data --out private/demo/runs
speechci aggregate --out private/demo/runs
speechci report --out private/demo/runs
```

The miniature model uses 16-dimensional hidden states, two layers per stream, a byte tokenizer, one epoch, reduced adapter ranks and small random projections. Its initial backbone is fixed independently of the trial seed. The labels, data access rules, stage transitions, losses and evaluation code exercise the study paths. A one-seed check produces no confidence interval.

## 2. Validate an authorized v1 release

```bash
export SPEECHCI_DATA_ROOT="../authorized-v1"
speechci validate-data
speechci plan --profile report --save private/study-plan.json
```

Inspect the [expected counts](data.md). The plan records run keys and prerequisites, including the source checkpoint for each trajectory. It requires no model download. The default five seeds are the report subset. Supplying `--seeds 7 13` requests a different experiment. The report completeness check rejects partial or alternative panels.

| Profile | Runs per seed, including prerequisites | Purpose |
| --- | ---: | --- |
| `core` | 8 | Three single-language references, Joint and four primary trajectories |
| `main` | 19 | All primary Whisper-DRF methods and references |
| `orders` | 20 | Four core methods in four orders, plus references |
| `encoder` | 20 | Corresponding audio-only panel |
| `budgets` | 13 | ER, DER++ and Smart Replay at 5, 10, 15 and 20 percent |
| `scopes` | 7 | Sequential and DER++ with All, LoRA or Post updates |
| `matched` | 3 | Unit and hierarchical weights at matched projection and penalty |
| `drift` | 18 | Frozen, stale and refreshed readouts with sequential extractors |
| `report` | 77 | Union of all the above, deduplicated by run key |

`report` resolves to 385 distinct jobs. One job is either a reference model or a complete three-stage trajectory. Jobs run serially. To inspect a subset, try the following command.

```bash
speechci plan --profile orders --methods derpp ranpac --orders ES-ZH-EN --seeds 7
```

## 3. Train manually

These commands use real data and must be run only with appropriate access. The first model construction uses the pinned public Whisper-medium revision in [whisper.json](../configs/models/whisper.json). A cached snapshot and tokenizer allow offline use. If the model is absent, provision it in an approved environment before using offline mode. For an online public model download, unset `HF_HUB_OFFLINE` first. Only the public model name and revision go to the model loader.

A CUDA device is recommended for the study. Choose `--device cpu` explicitly if working on CPU. The runner uses full precision, deterministic PyTorch algorithms, math attention and fresh AdamW and StepLR state per stage. Allow substantial RAM and storage. A single 10,000 × 10,000 float64 matrix takes about 0.8 GB, and the spectral solver needs multiple matrices. E²-LoRA also has large covariance and adapter state. The full matrix repeats inference and stores multiple checkpoints. Check capacity with a single trajectory first.

```bash
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
speechci train --execute --device cuda --out private/study --profile core --seeds 7
```

The following steps build on completed work in the same output tree. Each command adds its own missing prerequisites.

```bash
speechci train --execute --device cuda --out private/study --profile main
speechci train --execute --device cuda --out private/study --profile orders
speechci train --execute --device cuda --out private/study --profile encoder
speechci train --execute --device cuda --out private/study --profile matched
speechci train --execute --device cuda --out private/study --profile budgets
speechci train --execute --device cuda --out private/study --profile scopes
```

**Diagnostic with expanded access.** The refreshed readouts require all previously seen TRAIN data. Only run the next command when that access is authorized. It also generates the stale controls. Frozen and stale methods never refresh statistics from historical inputs. Preflight and test evaluation still need their respective local files.

```bash
speechci train --execute --allow-history --device cuda --out private/study --profile drift
```

For a single invocation with the same expanded access, use the following command in place of the staged commands.

```bash
speechci train --execute --allow-history --device cuda --out private/study --profile report
```

## 4. Recompute metrics and results

```bash
speechci evaluate --out private/study
speechci aggregate --out private/study --require-report
speechci report --out private/study
```

Omit `--require-report` for a partial panel. The [evaluation guide](evaluation.md) explains output files and rescaling. The results page in `private/study/report/README.md` links to every generated table and chart. Re-run all three commands after adding jobs.

## Recovery and provenance

Run the same command again after an interruption. Do not launch two writers into one run directory. The runner verifies input, feature, code, dependency and checkpoint identities. It skips verified stages, restores the previous boundary state, then resumes after the last fully saved epoch. An interrupted epoch is repeated. Analytic jobs resume from the latest complete sufficient statistics or recompute the interrupted solve.

Each job directory follows `architecture/order/method-scope-pB-policy/sSEED/`. Here `B` is the earlier-participant budget in percent. The `native` policy denotes the standard implementation. `identity.json` records resolved settings and input hashes. Each stage contains private `test.csv`, `stage.json` and `checkpoint.pt`. The runner removes transient epoch and superseded analytic state after finishing the corresponding step. `complete.json` records the prediction and checkpoint digests. Use a new output tree if any recipe, data, device or implementation changes. Never commit this directory.
