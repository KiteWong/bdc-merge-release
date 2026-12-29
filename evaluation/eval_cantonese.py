#!/usr/bin/env python3
"""Yue-MMLU (Cantonese CMMLU) 0-shot evaluation, matching TaM's official Cantonese protocol.

Prompt, decoding, scoring and aggregation all follow TaM's own scripts
(evaluation/generate_cmmlu_predictions.py + evaluation/cantonese/aggregate_cmmlu_results.py):
    prompt   "{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:" wrapped in the chat template, 0-shot
    decode   sample max_new_tokens=512 at temperature 0.7, no seed, batch 1
    score    the official extract_answer from evaluate_cmmlu_yue.py on the decoded text
    group    TaM's CATEGORY_MAPPING -> Humanities / Social Science / STEM / Others, hits over the
             questions of a category, macro average over the four categories

--mode logit is a faster deterministic variant (the letter is read off the next-token logits); it is
not the protocol behind the paper's Cantonese numbers.
"""
import argparse, json, os, glob, collections
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# TaM's own grouping of the 22 subjects (evaluation/cantonese/aggregate_cmmlu_results.py)
CATEGORY_MAPPING = {
    "Humanities": ["arts", "chinese_literature", "philosophy", "world_history", "world_religions"],
    "Social Science": ["economics", "education", "ethnology", "high_school_geography", "journalism",
                       "management", "marketing", "marxist_theory", "professional_psychology",
                       "security_study", "sociology"],
    "STEM": ["college_medicine", "electrical_engineering", "machine_learning"],
    "Others": ["chinese_civil_service_exam", "logical", "sports_science"],
}


def subject_category(subj):
    for cat, subs in CATEGORY_MAPPING.items():
        if subj in subs:
            return cat
    raise KeyError(f"subject not in TaM's CATEGORY_MAPPING: {subj}")


def letters_of(rec):
    """Option fields actually present, in letter order.

    One record in security_study.json has no option A (only B/C/D); the official data is kept as-is.
    """
    return [o for o in "ABCD" if o in rec]


def prompt_letters(rec):
    """TaM labels whatever options are present as A, B, C, ... in the prompt."""
    return [chr(65 + i) for i in range(len(letters_of(rec)))]


def gold_letter(rec):
    """The gold answer under the prompt's relabelling (logit mode only)."""
    return prompt_letters(rec)[letters_of(rec).index(rec["answer"])]


def build_prompt(rec):
    prompt = f"{rec['question']}\n"
    for letter, opt in zip(prompt_letters(rec), letters_of(rec)):
        prompt += f"{letter}. {rec[opt]}\n"
    return prompt + "Answer:"


def build_text(rec, tok):
    chat = [{"role": "user", "content": build_prompt(rec)}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def load_official_extractor():
    """Reuse the repo's own answer extraction so scoring matches the paper run."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate_cmmlu_yue.py")
    spec = importlib.util.spec_from_file_location("yue_official_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract_answer, mod.extract_choices_from_prompt


@torch.no_grad()
def generate_batch(model, tok, texts, max_new_tokens, do_sample, temperature):
    enc = tok(texts, return_tensors="pt", padding=True, padding_side="left")
    ids = enc["input_ids"].to("cuda")
    attn = enc["attention_mask"].to("cuda")
    out = model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                         do_sample=do_sample, temperature=temperature if do_sample else None,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    decoded = tok.batch_decode(out, skip_special_tokens=True)
    # TaM slices the answer only when the prompt string is found in the decoded text; the
    # chat-template markers are gone (skip_special_tokens), so in practice the whole text is scored.
    return [d[len(t):].strip() if t in d else d.strip() for d, t in zip(decoded, texts)]


@torch.no_grad()
def score_batch(model, tok, texts, letter_sets, device):
    enc = tok(texts, return_tensors="pt", padding=True, padding_side="left")
    ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    pos = (attn.cumsum(dim=1) - 1).clamp_min(0)
    last = model(input_ids=ids, attention_mask=attn, position_ids=pos).logits[:, -1, :].float().cpu()
    out = []
    for i, letters in enumerate(letter_sets):
        ids_l = [tok.encode(c)[-1] for c in letters]
        out.append(letters[int(torch.argmax(last[i, ids_l]).item())])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--mode", default="generate", choices=("logit", "generate"))
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--greedy", action="store_true", help="generate mode: greedy instead of sampling")
    ap.add_argument("--seed", type=int, default=None, help="generate mode: seed the sampler (TaM does not)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N items per subject")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=True).to("cuda")
    model.eval()

    extract_answer = extract_choices = None
    if args.mode == "generate":
        extract_answer, extract_choices = load_official_extractor()

    per_subject, cat_hits = {}, collections.defaultdict(lambda: [0, 0])
    n_unparsed = 0
    for path in sorted(glob.glob(os.path.join(args.data_dir, "*.json"))):
        subj = os.path.basename(path)[:-5]
        items = json.load(open(path))
        if args.limit:
            items = items[: args.limit]
        texts = [build_text(r, tok) for r in items]
        lsets = [prompt_letters(r) for r in items]
        preds = []
        if args.mode == "logit":
            for s in range(0, len(texts), args.batch_size):
                preds.extend(score_batch(model, tok, texts[s:s + args.batch_size],
                                         lsets[s:s + args.batch_size], "cuda"))
            golds = [gold_letter(r) for r in items]
        else:
            for s in range(0, len(texts), args.batch_size):
                chunk = items[s:s + args.batch_size]
                outs = generate_batch(model, tok, texts[s:s + args.batch_size],
                                      args.max_new_tokens, not args.greedy, args.temperature)
                for rec, raw in zip(chunk, outs):
                    prompt = build_prompt(rec)
                    letter = extract_answer(raw, choices=extract_choices(prompt), prompt=prompt)
                    n_unparsed += int(letter == "")
                    preds.append(letter)
            golds = [r["answer"] for r in items]
        hits = sum(int(p == g) for p, g in zip(preds, golds))
        per_subject[subj] = {"acc": round(100.0 * hits / len(items), 2), "n": len(items),
                             "category": subject_category(subj)}
        c = cat_hits[subject_category(subj)]
        c[0] += hits
        c[1] += len(items)
        print(f"[yue] {subj:32s} {per_subject[subj]['acc']:6.2f}  n={len(items)}", flush=True)

    cats = {k: round(100.0 * v[0] / v[1], 2) for k, v in cat_hits.items()}
    micro = round(100.0 * sum(v[0] for v in cat_hits.values()) / sum(v[1] for v in cat_hits.values()), 2)
    res = {"model": args.model, "n": sum(v["n"] for v in per_subject.values()),
           "per_subject": per_subject, "per_category": cats,
           "average": round(sum(cats.values()) / len(cats), 2),
           "micro": micro,
           "unparsed": n_unparsed,
           "protocol": ("Yue-MMLU 0-shot, TaM official prompt + chat template, "
                        + ("generation + official extract_answer"
                           f" (max_new_tokens={args.max_new_tokens}, "
                           f"{'greedy' if args.greedy else f'sampling T={args.temperature}'})"
                           if args.mode == "generate"
                           else "letter-logit scoring (not the paper protocol)")),
           "dtype": args.dtype}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ["per_category", "average", "micro", "n"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
