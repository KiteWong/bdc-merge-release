#!/usr/bin/env bash
# General-capability evaluation (BDC-Merge Figure 7 / Table 21), same setup as TaM's
# evaluation/general_ability: lm-evaluation-harness, 0-shot, dtype=float, tasks
# winogrande, social_iqa, arc_easy, piqa, commonsense_qa.
#
#   bash evaluation/eval_general_ability.sh <out_dir> <name>=<model_path> [<name>=<model_path> ...]
#
# One JSON per model is written to <out_dir>/<name>.json by evaluation/eval_lmeval.py; models that
# already have one are skipped.  A model named "base" is used as the reference for the retention
# column (fused average / base average), which is what Figure 7 reports.
#
# env  PY          python interpreter (default: python)
#      BATCH_SIZE  lm-eval batch size (default: 8, TaM's value)
#      LIMIT       debug: score only the first N samples of each task
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python}"
BATCH_SIZE="${BATCH_SIZE:-8}"
TASKS="winogrande,social_iqa,arc_easy,piqa,commonsense_qa"

OUT_DIR="${1:?usage: eval_general_ability.sh <out_dir> <name>=<model_path> [...]}"
shift
mkdir -p "$OUT_DIR"

for spec in "$@"; do
  name="${spec%%=*}"; model="${spec#*=}"
  out="$OUT_DIR/$name.json"
  if [ -f "$out" ]; then echo "[general] skip $name (done)"; continue; fi
  if [ ! -d "$model" ]; then echo "[general] missing model $name ($model)"; continue; fi
  echo "[general] $name <- $model"
  "$PY" "$HERE/eval_lmeval.py" --model "$model" --tasks "$TASKS" --out "$out" \
      --batch-size "$BATCH_SIZE" ${LIMIT:+--limit "$LIMIT"} || echo "[general] FAILED $name"
done

"$PY" - "$OUT_DIR" "$TASKS" <<'PY'
import json, os, sys

out_dir, tasks = sys.argv[1], sys.argv[2].split(",")
rows = {}
for f in sorted(os.listdir(out_dir)):
    if f.endswith(".json"):
        rows[f[:-5]] = json.load(open(os.path.join(out_dir, f)))["tasks"]
if not rows:
    sys.exit(0)

base = rows.get("base")
base_avg = None
if base and all(base.get(t) is not None for t in tasks):
    base_avg = sum(base[t] for t in tasks) / len(tasks)

print(f"\n{'model':24s} " + " ".join(f"{t[:12]:>12s}" for t in tasks) + f" {'average':>9s} {'retention':>10s}")
for name, r in rows.items():
    vals = [r.get(t) for t in tasks]
    if any(v is None for v in vals):
        print(f"{name:24s} (incomplete)")
        continue
    avg = sum(vals) / len(vals)
    ret = "" if not base_avg else f"{100.0 * avg / base_avg:.1f}%"
    print(f"{name:24s} " + " ".join(f"{v:12.2f}" for v in vals) + f" {avg:9.2f} {ret:>10s}")
PY
