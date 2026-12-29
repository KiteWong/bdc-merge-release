#!/usr/bin/env bash
# BDC-Merge (training-free) — reproduce the six task results.
#
#   bash run_bdc_6tasks.sh [gpu] [scenario ...]        # default: gpu 0, all six scenarios
#
# env  PY                python interpreter (default: python)
#      MODELS            model root          (default: ./models)
#      OUT               work dir for hot/ neurons/ fused/ evals/ logs/   (default: this directory)
#      HF_ENDPOINT       HF mirror           (default: https://hf-mirror.com)
#      HF_DATASETS_CACHE leave unset to use the datasets library default; the Malay / Indonesian
#                        loaders otherwise read a relative ./hf_cache
#      MALAY_MMLU_JSON   MalayMMLU_0shot.json (see evaluation/eval_malay.py)
#      KEEP_FUSED=1      keep the fused models (default: deleted after a successful evaluation)
#      BDC_DATA_SEED     seed for the corpus sample of the SFT dataset builders in dataset_hot_texts.py;
#                        this pipeline never uses them — step 1 always takes the first N samples
#      GENERAL_ABILITY=1 also score each fused model on the five general-capability tasks
#                        (Figure 7 / Table 21) before it is deleted
#
# Pipeline per scenario — the paper's own, no gradient updates:
#   step 1  run_activs_and_hot.py     activations + BDCorr plan + top-k neurons
#   step 2  generate_hot_residual.py  --fuse_direct: (1-alpha)*W_base + alpha*W_hot, float32
#   eval    MalayMMLU by-letter / Yue-MMLU (TaM official protocol) / lm-eval 0-shot
#
# Disk: step 1 writes ~50 GB per scenario into hot/ (the transport plans); it is only needed for
# step 2 and can be deleted once the scenario is done.
set -uo pipefail

GPU="${1:-0}"; shift || true
SCENARIOS=("$@")
[ ${#SCENARIOS[@]} -eq 0 ] && SCENARIOS=(malay indonesian cantonese thai finance medical)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HERE}"
MODELS="${MODELS:-$HERE/models}"
PY="${PY:-python}"
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# keep the run logs free of progress bars, elapsed times and cached-file timestamps
export TQDM_DISABLE="${TQDM_DISABLE:-1}"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
# datasets 3.x reads DATASETS_VERBOSITY, datasets 4.x reads HF_DATASETS_VERBOSITY
export DATASETS_VERBOSITY="${DATASETS_VERBOSITY:-error}"
export HF_DATASETS_VERBOSITY="${HF_DATASETS_VERBOSITY:-error}"
mkdir -p "$OUT"/{logs,evals,fused,hot,neurons}
cd "$OUT" || exit 1

INDO="arc_id,belebele_ind_Latn,truthfulqa_id_mc1,truthfulqa_id_mc2,xcopa_id"
THAI="mmlu_prox_lite_th_other,mgsm_direct_th,mgsm_native_cot_th,xcopa_th"
FIN="global_mmlu_full_en_business_ethics,global_mmlu_full_en_high_school_microeconomics,global_mmlu_full_en_professional_accounting"
MED="mmlu_anatomy,mmlu_medical_genetics,mmlu_professional_medicine"

# ---- the six per-scenario configs -------------------------------------------------------------
#        target model A / source model B / data subset / #samples / top-k / alpha / evaluator
cfg() {
  case "$1" in
    malay)      A="$MODELS/Malaysian-Llama-3.2-1B-Instruct-v0.1"; B="$MODELS/Llama-3.1-8B-Instruct";      DATA=malay;        N=2000; K=64;  ALPHA=0.1;  EV=malay;  TASKS="" ;;
    indonesian) A="$MODELS/Llama-3.2-1B-Indonesian-QLora";        B="$MODELS/Llama-3.1-8B-Instruct";      DATA=indonesian;   N=2000; K=256; ALPHA=0.05; EV=lmeval; TASKS="$INDO" ;;
    cantonese)  A="$MODELS/Llama-3.2-1B-Instruct";                B="$MODELS/Llama3-Chinese-8B-Instruct"; DATA=cantonese;    N=2000; K=128; ALPHA=0.1;  EV=can;    TASKS="" ;;
    thai)       A="$MODELS/llama3.2-typhoon2-1b-instruct";        B="$MODELS/Llama-3.1-8B-Instruct";      DATA=fineweb_thai; N=8000; K=64;  ALPHA=0.15; EV=lmeval; TASKS="$THAI" ;;
    finance)    A="$MODELS/Llama-3.2-1B-Instruct";                B="$MODELS/Llama-3.1-8B-Instruct";      DATA=finance;      N=2000; K=64;  ALPHA=0.1;  EV=lmeval; TASKS="$FIN" ;;
    medical)    A="$MODELS/llama3.2_1b-medical-v1";               B="$MODELS/Llama-3.1-8B-Instruct";      DATA=medical;      N=2000; K=256; ALPHA=0.1;  EV=lmeval; TASKS="$MED" ;;
    *) echo "[bdc] unknown scenario $1"; return 1 ;;
  esac
}

step1() {  # tag
  local tag="$1"
  [ -f "$OUT/hot/$tag/DONE" ] && { echo "[bdc] skip step1 $tag"; return 0; }
  mkdir -p "$OUT/hot/$tag" "$OUT/neurons/$tag"
  echo "[bdc] step1 $tag topk=$K data=$DATA N=$N"
  (cd "$HERE" && "$PY" run_activs_and_hot.py \
      --model-a-path "$A" --model-b-path "$B" \
      --batch-size-a 2 --batch-size-b 2 --device-a cuda:0 --device-b cuda:0 \
      --data-subset "$DATA" --data-split train --max-samples "$N" \
      --hot-chunk-cols 1024 --hot-dtype float32 \
      --alignment-mode bdc_minimal --tau-feature 1.0 --tau-layer 1.0 \
      --bdc-sample-limit 128 --bdc-channel-chunk 32 \
      --dependency-score-kind bdcorr --feature-dependency-mode score --layer-dependency-mode score \
      --topk-per-layer "$K" \
      --out-dir "$OUT/hot/$tag" --top-neuron-dir-a "$OUT/neurons/$tag") \
      > "$OUT/logs/step1_$tag.log" 2>&1 && touch "$OUT/hot/$tag/DONE" \
      || { echo "[bdc] step1 FAILED $tag (logs/step1_$tag.log)"; return 1; }
}

step2() {  # tag
  local tag="$1"
  [ -f "$OUT/evals/$tag.json" ] && { echo "[bdc] skip step2 $tag (already evaluated)"; return 0; }
  [ -f "$OUT/fused/$tag/DONE" ] && { echo "[bdc] skip step2 $tag"; return 0; }
  mkdir -p "$OUT/fused/$tag"
  echo "[bdc] step2 $tag alpha=$ALPHA"
  (cd "$HERE" && "$PY" generate_hot_residual.py \
      --modelA_id "$A" --modelB_id "$B" --hot_dir "$OUT/hot/$tag" --alpha "$ALPHA" \
      --lm_only --verbose --output_dir "$OUT/fused/$tag" \
      --attn_device cuda:0 --attn_max_mem_mb 2400 \
      --hot_neuron_dir "$OUT/neurons/$tag" --fuse_direct --load_dtype float32) \
      > "$OUT/logs/step2_$tag.log" 2>&1 && touch "$OUT/fused/$tag/DONE" \
      || { echo "[bdc] step2 FAILED $tag (logs/step2_$tag.log)"; rm -rf "$OUT/fused/$tag"; return 1; }
}

run_eval() {  # tag
  local tag="$1"
  local model="$OUT/fused/$tag" out="$OUT/evals/$tag.json"
  local log="$OUT/logs/eval_$tag.log"
  [ -f "$out" ] && { echo "[bdc] skip eval $tag"; return 0; }
  echo "[bdc] eval $tag"
  case "$EV" in
    malay)  "$PY" "$HERE/evaluation/eval_malay.py" --model "$model" --out "$out" --batch-size 16 > "$log" 2>&1 ;;
    can)    "$PY" "$HERE/evaluation/eval_cantonese.py" --model "$model" \
                --data-dir "$HERE/evaluation/data/yue_mmlu" --out "$out" > "$log" 2>&1 ;;
    lmeval) "$PY" "$HERE/evaluation/eval_lmeval.py" --model "$model" --tasks "$TASKS" \
                --out "$out" --batch-size 16 > "$log" 2>&1 ;;
  esac
  [ -f "$out" ] || { echo "[bdc] eval FAILED $tag (logs/eval_$tag.log)"; return 1; }
  if [ "${GENERAL_ABILITY:-0}" = 1 ]; then
    PY="$PY" bash "$HERE/evaluation/eval_general_ability.sh" "$OUT/evals/general" "$tag=$model" \
      || echo "[bdc] general-ability eval FAILED $tag"
  fi
  [ "${KEEP_FUSED:-0}" = 1 ] || rm -rf "$model"
}

SUMMARY="$OUT/logs/summary.tsv"
: > "$SUMMARY"
for scen in "${SCENARIOS[@]}"; do
  cfg "$scen" || continue
  TAG="bdc_${scen}_k${K}_a${ALPHA}"
  echo "===== $scen  A=$A  B=$B  data=$DATA N=$N  topk=$K alpha=$ALPHA"
  if step1 "$TAG" && step2 "$TAG" && run_eval "$TAG"; then
    printf '%s\t%s\t%s\t%s\n' "$scen" "$TAG" "$K" "$ALPHA" >> "$SUMMARY"
    echo "===== $scen done"
  else
    echo "===== $scen FAILED"
  fi
done

"$PY" - "$SUMMARY" "$OUT/evals" <<'PY'
import json, os, sys

summary, evals = sys.argv[1], sys.argv[2]
FIN = ["global_mmlu_full_en_business_ethics", "global_mmlu_full_en_high_school_microeconomics",
       "global_mmlu_full_en_professional_accounting"]
MED = ["mmlu_anatomy", "mmlu_medical_genetics", "mmlu_professional_medicine"]


def score(scen, d):
    if "average" in d:                       # malay / cantonese: macro over categories
        return d["average"]
    t = d["tasks"]
    if scen == "indonesian":                 # paper's row: ARC, Belebele, TQA (mc1+mc2)/2, XCOPA
        tq = (t["truthfulqa_id_mc1"] + t["truthfulqa_id_mc2"]) / 2
        return (t["arc_id"] + t["belebele_ind_Latn"] + tq + t["xcopa_id"]) / 4
    if scen == "thai":                       # paper's row: MMLU, MGSM, XCOPA (proportion)
        return (t["mmlu_prox_lite_th_other"] + t["mgsm_native_cot_th"] + t["xcopa_th"]) / 3 / 100
    if scen == "finance":
        return sum(t[k] for k in FIN) / 3 / 100
    if scen == "medical":
        return sum(t[k] for k in MED) / 3
    raise KeyError(scen)


def fmt(scen, v):
    return f"{v:.3f}" if scen in ("thai", "finance") else f"{v:.2f}"


rows = [l.rstrip("\n").split("\t") for l in open(summary) if l.strip()]
print(f"\n{'scenario':<11s} {'top-k':>6s} {'alpha':>6s} {'this run':>10s}")
for scen, tag, k, alpha in rows:
    p = os.path.join(evals, f"{tag}.json")
    got = score(scen, json.load(open(p))) if os.path.exists(p) else None
    print(f"{scen:<11s} {k:>6s} {alpha:>6s} "
          f"{fmt(scen, got) if got is not None else '—':>10s}")
PY
echo "BDC_6TASKS_DONE"
