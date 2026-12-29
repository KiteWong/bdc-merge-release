#!/usr/bin/env python3
"""MalayMMLU 0-shot evaluation, replicating the official protocol.

Official reference: UMxYTL-AI-Labs/MalayMMLU src/evaluate.py --by_letter --shot 0
  prompt  = "Berikut adalah soalan aneka pilihan tentang {subject}. Sila berikan "
            "jawapan sahaja.\\n\\n" + record["prompt"]
  text    = chat_template([{user: prompt}], add_generation_prompt=True) + "\\nJawapan:"
  score   = argmax over logits of the letter tokens at the last position
            (letters = A..E truncated to the record's number of options)

Batching uses left padding with explicit position_ids; --verify checks that the
batched logits match the unbatched ones on a slice of the data.
"""
import argparse, json, os, collections
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MALAY_JSON = os.environ.get(
    "MALAY_MMLU_JSON",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "MalayMMLU_0shot.json"),
)  # override with $MALAY_MMLU_JSON if the file lives elsewhere
KEY2ID = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def build_text(rec, tok, variant="official"):
    ques = rec["prompt"]
    if variant == "official":
        p = (f"Berikut adalah soalan aneka pilihan tentang {rec['subject']}. "
             f"Sila berikan jawapan sahaja.\n\n" + ques)
        chat = [{"role": "user", "content": p}]
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) + "\nJawapan:"
    if variant == "no_prefix":          # same chat wrapper, question only
        chat = [{"role": "user", "content": ques}]
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) + "\nJawapan:"
    if variant == "no_chat":            # plain completion, instruction kept
        p = (f"Berikut adalah soalan aneka pilihan tentang {rec['subject']}. "
             f"Sila berikan jawapan sahaja.\n\n" + ques + "\nJawapan:")
        return p
    if variant == "official_else":
        # official evaluate.py takes this branch when the model path does not
        # contain "llama": "\nJawapan:" goes *inside* the user turn and nothing
        # is appended after the generation prompt.
        p = (f"Berikut adalah soalan aneka pilihan tentang {rec['subject']}. "
             f"Sila berikan jawapan sahaja.\n\n" + ques + "\nJawapan:")
        chat = [{"role": "user", "content": p}]
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    if variant == "fullprob":
        # same prompt as the by-letter branch; the option text is appended and
        # scored by mean log-probability (official default mode, no --by_letter)
        p = (f"Berikut adalah soalan aneka pilihan tentang {rec['subject']}. "
             f"Sila berikan jawapan sahaja.\n\n" + ques)
        chat = [{"role": "user", "content": p}]
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) + "\nJawapan:"
    raise ValueError(variant)


@torch.no_grad()
def score_batch(model, tok, texts, n_opts, device):
    enc = tok(texts, return_tensors="pt", padding=True, padding_side="left")
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    pos = (attn.cumsum(dim=1) - 1).clamp_min(0)
    out = model(input_ids=input_ids, attention_mask=attn, position_ids=pos)
    last = out.logits[:, -1, :].float().cpu()
    preds = []
    for i, k in enumerate(n_opts):
        letters = ["A", "B", "C", "D", "E"][:k]
        ids = [tok.encode(c)[-1] for c in letters]
        preds.append(int(torch.argmax(last[i, ids]).item()))
    return preds, last


@torch.no_grad()
def score_fullprob(model, tok, seqs, device):
    """Mean log-probability of each full sequence (official default mode).

    The official implementation runs `model(**inputs, labels=input_ids)`, gathers
    log_softmax at positions 1..n-1 and averages over *all* of them, i.e. over
    prompt+option together. Right padding keeps the real positions unaffected.
    """
    enc = tok(seqs, return_tensors="pt", padding=True, padding_side="right")
    ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    logits = model(input_ids=ids, attention_mask=attn).logits.float()
    logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
    tok_lp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    mask = attn[:, 1:].to(tok_lp.dtype)
    return ((tok_lp * mask).sum(1) / mask.sum(1)).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N records")
    ap.add_argument("--verify", type=int, default=0, help="compare batched vs bs=1 on N records")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--variant", default="official",
                    choices=("official", "official_else", "fullprob", "no_prefix", "no_chat"))
    args = ap.parse_args()

    if not os.path.exists(MALAY_JSON):
        raise SystemExit(f"MalayMMLU file not found: {MALAY_JSON}\n"
                         "point $MALAY_MMLU_JSON at MalayMMLU_0shot.json "
                         "(dataset UMxYTL-AI-Labs/MalayMMLU on the HF hub)")
    data = json.load(open(MALAY_JSON))
    if args.limit:
        data = data[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=True).to("cuda")
    model.eval()

    texts = [build_text(r, tok, args.variant) for r in data]
    n_opts = [len(r["options"]) for r in data]

    if args.verify:
        n = min(args.verify, len(data))
        p_batch, lg_batch = score_batch(model, tok, texts[:n], n_opts[:n], "cuda")
        p_single = []
        for i in range(n):
            p, _ = score_batch(model, tok, texts[i:i + 1], n_opts[i:i + 1], "cuda")
            p_single.append(p[0])
        agree = sum(int(a == b) for a, b in zip(p_batch, p_single))
        print(f"[verify] batched vs single agreement: {agree}/{n}")
        if agree != n:
            print("[verify] WARNING: batching changes predictions")

    preds, golds = [], []
    if args.variant == "fullprob":
        seqs, spans = [], []
        for r in data:
            p = build_text(r, tok, "fullprob")
            start = len(seqs)
            seqs.extend(p + o for o in r["options"])
            spans.append((start, len(seqs)))
        scores = []
        for s in range(0, len(seqs), args.batch_size):
            scores.extend(score_fullprob(model, tok, seqs[s:s + args.batch_size], "cuda").tolist())
            if (s // args.batch_size) % 200 == 0:
                print(f"[malay-fullprob] {s}/{len(seqs)}", flush=True)
        preds = [max(range(a, b), key=lambda i: scores[i]) - a for a, b in spans]
        golds = [KEY2ID[r["key"]] for r in data]
    else:
        for s in range(0, len(data), args.batch_size):
            e = min(s + args.batch_size, len(data))
            p, _ = score_batch(model, tok, texts[s:e], n_opts[s:e], "cuda")
            preds.extend(p)
            golds.extend(KEY2ID[r["key"]] for r in data[s:e])
            if (s // args.batch_size) % 50 == 0:
                done = e
                print(f"[malay] {done}/{len(data)}", flush=True)

    per_cat = collections.defaultdict(lambda: [0, 0])
    for rec, p, g in zip(data, preds, golds):
        c = per_cat[rec["category"]]
        c[0] += int(p == g)
        c[1] += 1
    cats = {k: 100.0 * v[0] / v[1] for k, v in per_cat.items()}
    res = {
        "model": args.model,
        "n": len(data),
        "per_category": {k: {"acc": round(v, 2), "n": per_cat[k][1]} for k, v in cats.items()},
        "average": round(sum(cats.values()) / len(cats), 2),
        "micro": round(100.0 * sum(int(p == g) for p, g in zip(preds, golds)) / len(data), 2),
        "protocol": ("MalayMMLU 0-shot, official full-probability mode (mean logprob of prompt+option)"
                     if args.variant == "fullprob" else
                     f"MalayMMLU by_letter 0-shot ({args.variant})"),
        "dtype": args.dtype,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
