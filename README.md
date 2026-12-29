# BDC-Merge (release)

Code for **BDC-Merge: Cross-Architecture Model Merging via Dependency Alignment**.

BDC-Merge transfers attention parameters from a source model into a target model with a different
width or depth, without any gradient update: calibration activations → feature- and layer-level
dependencies via Brownian distance correlation (BDCorr) → source-to-target transport plan → masked
fusion on the most active target neurons. The exported model keeps the target architecture and loads
with the standard Hugging Face API.

## Setup

Python 3.10 or 3.11 in an isolated environment:

```bash
python -m pip install -r requirements.txt      # torch, transformers, datasets, lm_eval==0.4.13, ...
```

Optional environment:

```bash
export HF_HOME=/path/to/resources/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"   # corpora + lm-eval datasets
export HF_ENDPOINT=https://hf-mirror.com       # mirror, if needed
```

`run_bdc_6tasks.sh` expects the checkpoints below as local directories under `$MODELS`
(default `./models`):

| directory | used as |
| --- | --- |
| `Malaysian-Llama-3.2-1B-Instruct-v0.1` | target (malay) |
| `Llama-3.2-1B-Indonesian-QLora` | target (indonesian) |
| `Llama-3.2-1B-Instruct` | target (cantonese, finance) |
| `llama3.2-typhoon2-1b-instruct` | target (thai) |
| `llama3.2_1b-medical-v1` | target (medical) |
| `Llama-3.1-8B-Instruct` | source (all but cantonese) |
| `Llama3-Chinese-8B-Instruct` | source (cantonese) |

## Run the six tasks

```bash
bash run_bdc_6tasks.sh [gpu] [scenario ...]      # default: gpu 0, all six scenarios
```

| scenario | target A | source B | corpus | N | top-k | alpha | evaluator |
| --- | --- | --- | --- | --- | --- | --- | --- |
| malay | Malaysian-Llama-3.2-1B-Instruct-v0.1 | Llama-3.1-8B-Instruct | `malay` | 2000 | 64 | 0.1 | `eval_malay.py` |
| indonesian | Llama-3.2-1B-Indonesian-QLora | Llama-3.1-8B-Instruct | `indonesian` | 2000 | 256 | 0.05 | lm-eval |
| cantonese | Llama-3.2-1B-Instruct | Llama3-Chinese-8B-Instruct | `cantonese` | 2000 | 128 | 0.1 | `eval_cantonese.py` |
| thai | llama3.2-typhoon2-1b-instruct | Llama-3.1-8B-Instruct | `fineweb_thai` | 8000 | 64 | 0.15 | lm-eval |
| finance | Llama-3.2-1B-Instruct | Llama-3.1-8B-Instruct | `finance` | 2000 | 64 | 0.1 | lm-eval |
| medical | llama3.2_1b-medical-v1 | Llama-3.1-8B-Instruct | `medical` | 2000 | 256 | 0.1 | lm-eval |

Each scenario runs three stages and is resumable (a finished stage is skipped on the next run):

1. `run_activs_and_hot.py` — activations, BDCorr dependency scores, transport plan → `hot/<tag>/`,
   selected target neurons → `neurons/<tag>/`
2. `generate_hot_residual.py --fuse_direct` — `W = (1-alpha) * W_target + alpha * W_hot`, float32
   → `fused/<tag>/`
3. evaluation → `evals/<tag>.json`, then a summary table over the scenarios that finished

Driver variables: `PY`, `MODELS`, `OUT`, `HF_ENDPOINT`, `HF_DATASETS_CACHE`, `MALAY_MMLU_JSON`,
`KEEP_FUSED=1` (keep the fused models), `GENERAL_ABILITY=1` (also score the fused model on the
general-capability tasks before it is deleted).

Disk: step 1 writes about 50 GB per scenario into `hot/` (the transport plans). It is only needed
by step 2 and can be deleted once the scenario is done.

Corpora are pulled from the Hub by `dataset_hot_texts.py` (`mesolitica/Malaysian-SFT`,
`ChavyvAkvar/indonesian-conversation-Converted`, `jed351/cantonese-wikipedia`,
`Suraponn/thai_instruction_sft`, `Josephgflowers/Finance-Instruct-500k`,
`Shekswess/medical_llama3_instruct_dataset`). Set `BDC_CALIB_DIR` to a directory holding
`<subset>.jsonl` / `<subset>.json` to run step 1 from local calibration text instead.

## Evaluation

```bash
# one-off evaluations
python evaluation/eval_malay.py     --model <dir> --out evals/malay.json --batch-size 16
python evaluation/eval_cantonese.py --model <dir> --out evals/yue.json   \
       --data-dir evaluation/data/yue_mmlu
python evaluation/eval_lmeval.py    --model <dir> --out evals/indo.json  \
       --tasks arc_id,belebele_ind_Latn,truthfulqa_id_mc1,truthfulqa_id_mc2,xcopa_id --batch-size 16

# general capability for several models at once; prints per-task accuracy, the five-task
# average and the retention against the model named "base"
bash evaluation/eval_general_ability.sh evals/general base=<dir> bdc=<dir>
```

`eval_general_ability.sh` skips models whose JSON already exists and accepts `PY`, `BATCH_SIZE`
and `LIMIT` (debug). The lm-eval datasets are cached in `HF_DATASETS_CACHE`; a first run needs
network access, later runs can add `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`.

## Layout

```
run_bdc_6tasks.sh          six-task driver (step 1 -> step 2 -> evaluation)
run_activs_and_hot.py      step 1: activations + BDCorr dependency + transport plan + top-k neurons
generate_hot_residual.py   step 2: masked fusion of the transported residual
core/                      BDCorr scores, row-softmax transport, plan assembly
data_loading/, dataset_hot_texts.py, activs_*_modules.py
evaluation/                benchmark scripts and the shipped Malay / Yue evaluation data
```
