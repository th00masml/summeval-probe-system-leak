"""What does the judge start to write at the position where the paper reads its score?

extract_activations.py records digit_mass: the share of the next-token
distribution on "1".."5" at the last prompt token. Where that share is near 0,
this script shows what holds the rest: the top next tokens for the first rows,
and a short greedy continuation for a few of them.

Same prompts, chat template and position as extract_activations.py.

    python top_tokens.py --model Qwen/Qwen3.5-27B --criteria coherence \
        --data data/model_annotations.aligned.jsonl --out out/top_tokens_qwen35.json
    python top_tokens.py --model google/gemma-3-27b-it --criteria fluency \
        --data data/model_annotations.aligned.jsonl --out out/top_tokens_gemma27b.json
"""

import argparse
import collections
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract_activations import CRITERIA, digit_token_ids, load_prompts, load_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="json file to write")
    ap.add_argument("--prompts", default=str(Path(__file__).with_name("prompts")))
    ap.add_argument("--criteria", default=",".join(CRITERIA))
    ap.add_argument("--limit", type=int, default=20, help="rows per criterion")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--generate", type=int, default=5,
                    help="rows per criterion that also get a greedy continuation")
    ap.add_argument("--new-tokens", type=int, default=24)
    args = ap.parse_args()

    criteria = args.criteria.split(",")
    prompts = load_prompts(args.prompts, criteria)
    rows = load_rows(args.data, None)[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", torch_dtype=torch.bfloat16)
    model.eval()
    device = model.get_input_embeddings().weight.device
    digit_ids = digit_token_ids(tok)
    use_chat = tok.chat_template is not None

    result = {"model": args.model, "criteria": {}}
    for crit in criteria:
        first = collections.Counter()
        items = []
        for i, r in enumerate(rows):
            p = prompts[crit].replace("{{Document}}", r["text"]).replace("{{Summary}}", r["decoded"])
            if use_chat:
                p = tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False, add_generation_prompt=True)
            enc = tok(p, return_tensors="pt", add_special_tokens=not use_chat).to(device)
            with torch.inference_mode():
                probs = torch.softmax(model(**enc).logits[0, -1].float(), dim=-1)
                top = torch.topk(probs, args.top)
                item = {
                    "id": r["id"],
                    "digit_mass": probs[digit_ids].sum().item(),
                    "top": [[tok.decode([t]), round(v, 4)]
                            for t, v in zip(top.indices.tolist(), top.values.tolist())],
                }
                if i < args.generate:
                    gen = model.generate(**enc, max_new_tokens=args.new_tokens, do_sample=False)
                    item["continuation"] = tok.decode(
                        gen[0, enc.input_ids.shape[1]:], skip_special_tokens=False)
            first[item["top"][0][0]] += 1
            items.append(item)
            line = "  ".join(f"{t!r} {v:.3f}" for t, v in item["top"])
            print(f"{crit} {i}: digits {item['digit_mass']:.4f} | {line}", flush=True)
            if "continuation" in item:
                print(f"    continues: {item['continuation']!r}", flush=True)
        result["criteria"][crit] = {"first_token_counts": dict(first), "rows": items}
        print(f"{crit}: most likely first token over {len(rows)} rows: {dict(first)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
