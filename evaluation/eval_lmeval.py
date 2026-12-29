#!/usr/bin/env python3
"""lm-evaluation-harness wrapper for the BDC-Merge Table 1-3 benchmarks.

Mirrors the paper script's invocation:
  lm_eval --model hf --model_args pretrained=<path>,dtype="float" --tasks <list> --batch_size <n>
(no --limit, no --num_fewshot override -> each task's own default)

Uses a private processed-dataset cache: the shared one contains dataset_info.json
files written by datasets 4.x, which datasets 3.6.0 cannot parse ("Feature type
'List' not found"). Hub blobs under $HF_HOME/hub are reused read-only.
"""
import argparse, functools, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_DATASETS_CACHE", f"{ROOT}/hf_datasets_cache")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.makedirs(os.environ["HF_DATASETS_CACHE"], exist_ok=True)

import lm_eval
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

# metric keys we accept, in priority order; anything else (sample_len, alias, *_stderr) is ignored
PREF = ["acc", "exact_match", "accuracy"]


def pick(metrics: dict):
    for p in PREF:
        cands = [k for k in metrics if k == p or k.startswith(p + ",")]
        if not cands:
            continue
        # prefer the "none" filter, else the lexicographically first filter (never the best one)
        cands.sort(key=lambda k: (0 if k.endswith(",none") else 1, k))
        return cands[0], metrics[cands[0]]
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True, help="comma separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", default="64")
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--dtype", default="float")
    ap.add_argument("--max-length", type=int, default=4096,
                    help="must exceed the largest max_gen_toks of the tasks (mmlu_prox uses 2048)")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    lm = HFLM(pretrained=args.model, dtype=args.dtype, batch_size=args.batch_size,
              max_length=args.max_length, trust_remote_code=True)
    # the request progress bars print elapsed/ETA; keep the log free of timings
    for _name in ("loglikelihood", "generate_until", "loglikelihood_rolling"):
        _bound = getattr(lm, _name)
        setattr(lm, _name, functools.partial(_bound, disable_tqdm=True))
    res = simple_evaluate(model=lm, tasks=tasks, limit=args.limit, verbosity="ERROR")

    out = {"model": args.model, "tasks": {}, "raw_keys": {}}
    for t, m in res["results"].items():
        key, val = pick(m)
        out["tasks"][t] = None if val is None else round(float(val) * 100, 2)
        out["raw_keys"][t] = {k: (round(float(v) * 100, 2) if isinstance(v, (int, float)) else v)
                              for k, v in m.items() if not k.endswith("_stderr")}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out["tasks"], indent=2))


if __name__ == "__main__":
    main()
