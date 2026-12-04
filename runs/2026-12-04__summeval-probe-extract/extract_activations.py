"""Extract judge activations and rating-token probabilities on SummEval.

GPU part of the probe-vs-fitted-output test. One forward pass per
(summary, criterion); nothing is generated. Probes, folds and bootstrap
run later on CPU from the files written here.

Per criterion, writes <out>/<criterion>.npz with
    acts   float32 (N, n_layers_saved, hidden)  residual stream, last prompt token
    probs  float32 (N, 5)  softmax over the logits of "1".."5" alone (the paper's score_probs)
    digit_mass float32 (N,) share of the full next-token distribution on those five tokens
    layers int     (n_layers_saved,)  indices into hidden_states (0 = embeddings)
and <out>/<criterion>.meta.jsonl, row i describing acts[i]:
    id, model_id (the summarization system), expert scores, expert median.
<out>/run_meta.json records model commit, library versions, file hashes
and sanity numbers (probability mass on the five digits, prompt lengths).

A criterion whose .npz already exists is skipped, so a crashed run resumes.

Input: SummEval model_annotations.aligned.jsonl. Each row needs the source
article in "text" (the SummEval pairing script adds it). If your file has
no "text", pass --articles: a jsonl of {"id": ..., "text": ...}.
The data is not in this repository. The official bucket is gone; the copy
used here is model_annotations.aligned.paired.scored.jsonl from the Hugging
Face dataset KnutJaegersberg/summeval_pairs (1,700 rows), with the 100 rows
of system M23_dynamicmix removed, which leaves the 1,600 rows of 16 systems.

Smoke test (any machine):
    python extract_activations.py --model Qwen/Qwen2.5-7B-Instruct \
        --data model_annotations.aligned.jsonl --out out/qwen7b --limit 20

Pod, 80 GB (HF_TOKEN set as a pod secret; Gemma is gated). The two judges of
2611.38282, saving the paper's raw layer (52) and the one after it:
    python extract_activations.py --model google/gemma-3-27b-it --layers 52,53 \
        --data data/model_annotations.aligned.jsonl --out out/gemma27b
    python extract_activations.py --model Qwen/Qwen3.5-27B --layers 52,53 \
        --data data/model_annotations.aligned.jsonl --out out/qwen35

Prompts are the files of github.com/rajarshihaldar/probing-summary-judges
(prompts/, commit 8717817), unchanged.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

CRITERIA = ["coherence", "consistency", "fluency", "relevance"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(data_path, articles_path):
    with open(data_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    articles = {}
    if articles_path:
        with open(articles_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    articles[r["id"]] = r["text"]
    for r in rows:
        if "text" not in r:
            if r["id"] not in articles:
                sys.exit(
                    f"Row {r['id']} has no source article. Pair the file with "
                    "CNN/DailyMail (SummEval pairing script) or pass --articles."
                )
            r["text"] = articles[r["id"]]
    return rows


def load_prompts(prompt_dir, criteria):
    """Prompt files of the paper's repository (coh.txt, con.txt, flu.txt, rel.txt).
    Stored here under full names, because git on Windows rejects 'con.txt';
    the original three-letter names are accepted too."""
    prompts = {}
    for c in criteria:
        path = Path(prompt_dir) / f"{c}.txt"
        if not path.exists():
            path = Path(prompt_dir) / f"{c[:3]}.txt"
        prompts[c] = path.read_bytes().decode("utf-8")
    return prompts


def digit_token_ids(tok):
    """First token of "1".."5", as in get_outputs.py of the paper's repository."""
    return [tok.encode(str(s), add_special_tokens=False)[0] for s in range(1, 6)]


def resolve_layers(spec, n_layers):
    """'53' is a layer index; '0.855' is a relative depth of n_layers."""
    layers = []
    for s in spec.split(","):
        v = float(s)
        layer = round(v * n_layers) if v < 1 else int(v)
        if not 0 <= layer <= n_layers:
            sys.exit(f"Layer {s} resolves to {layer}, outside 0..{n_layers}.")
        layers.append(layer)
    return layers


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--articles", help="jsonl of {id, text} if --data has no 'text'")
    ap.add_argument("--prompts", default=str(Path(__file__).with_name("prompts")),
                    help="directory with one <criterion>.txt per criterion")
    ap.add_argument("--layers", default="0.855",
                    help="comma list of hidden_states indices; <1 is relative depth. "
                         "The paper's raw 'layer 53' is index 52 (its probing.py reads layer_num - 1)")
    ap.add_argument("--criteria", default=",".join(CRITERIA))
    ap.add_argument("--batch-size", type=int, default=1,
                    help="keep 1 for real runs: in bf16, padding inside a batch moved "
                         "rating probabilities by up to 0.05 in a smoke test (1e-5 in float32)")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--limit", type=int, help="first N rows only, for a smoke test")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    criteria = args.criteria.split(",")
    prompts = load_prompts(args.prompts, criteria)

    rows = load_rows(args.data, args.articles)
    if args.limit:
        rows = rows[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"  # so position -1 is the last prompt token in every row
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs = {"device_map": "auto"}
    if args.load_4bit:
        load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()

    cfg = model.config
    n_layers = getattr(cfg, "num_hidden_layers", None) or cfg.text_config.num_hidden_layers
    layers = resolve_layers(args.layers, n_layers)
    digit_ids = digit_token_ids(tok)
    device = model.get_input_embeddings().weight.device
    use_chat = tok.chat_template is not None

    run_meta = {
        "model": args.model,
        "model_commit": getattr(cfg, "_commit_hash", None),
        "load_4bit": args.load_4bit,
        "n_layers": n_layers,
        "layers": layers,
        "chat_template": use_chat,
        "n_rows": len(rows),
        "data_sha256": sha256(args.data),
        "prompts_sha256": {c: hashlib.sha256(p.encode("utf-8")).hexdigest()
                           for c, p in prompts.items()},
        "score_token_ids": digit_ids,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "criteria": {},
    }
    meta_path = out / "run_meta.json"
    if meta_path.exists():  # resumed run: keep stats of criteria already saved
        with open(meta_path, encoding="utf-8") as f:
            run_meta["criteria"] = json.load(f)["criteria"]
    print(f"{args.model}: {n_layers} layers, saving {layers}, {len(rows)} rows")

    for crit in criteria:
        npz_path = out / f"{crit}.npz"
        if npz_path.exists():
            print(f"{crit}: exists, skipped")
            continue

        template = prompts[crit]
        texts = []
        for r in rows:
            p = template.replace("{{Document}}", r["text"]).replace("{{Summary}}", r["decoded"])
            if use_chat:
                p = tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False, add_generation_prompt=True)
            texts.append(p)

        # The chat template already carries BOS; adding it again would shift the model.
        tok_kwargs = {"add_special_tokens": not use_chat}
        lengths = [len(tok(t, **tok_kwargs).input_ids) for t in texts]
        order = sorted(range(len(texts)), key=lengths.__getitem__)

        acts = None
        probs = np.zeros((len(rows), 5), dtype=np.float32)
        mass = np.zeros(len(rows), dtype=np.float32)
        t0 = time.time()
        for start in range(0, len(order), args.batch_size):
            idx = order[start: start + args.batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt",
                      padding=True, **tok_kwargs).to(device)
            with torch.inference_mode():
                o = model(**enc, output_hidden_states=True)
            last = o.logits[:, -1, :].float()
            # Paper: softmax over the five rating logits alone.
            probs[idx] = torch.softmax(last[:, digit_ids], dim=-1).cpu().numpy()
            # Sanity only: how much of the full next-token distribution those five hold.
            mass[idx] = torch.softmax(last, dim=-1)[:, digit_ids].sum(-1).cpu().numpy()
            for j, layer in enumerate(layers):
                h = o.hidden_states[layer][:, -1, :].float().cpu().numpy()
                if acts is None:
                    acts = np.zeros((len(rows), len(layers), h.shape[-1]), dtype=np.float32)
                acts[idx, j] = h
            del o
            done = start + len(idx)
            if done % (50 * args.batch_size) < args.batch_size:
                print(f"{crit}: {done}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)

        if not np.isfinite(acts).all():
            sys.exit(f"{crit}: non-finite activations; nothing saved.")

        with open(out / f"{crit}.meta.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                scores = [a[crit] for a in r["expert_annotations"]]
                f.write(json.dumps({
                    "id": r["id"],
                    "model_id": r["model_id"],
                    "expert_scores": scores,
                    "expert_median": statistics.median(scores),
                }) + "\n")

        tmp = out / f"{crit}.tmp.npz"
        np.savez(tmp, acts=acts, probs=probs, digit_mass=mass, layers=np.array(layers))
        os.replace(tmp, npz_path)

        run_meta["criteria"][crit] = {
            "max_prompt_tokens": max(lengths),
            "mean_digit_mass": float(mass.mean()),
            "min_digit_mass": float(mass.min()),
            "seconds": round(time.time() - t0),
        }
        print(f"{crit}: saved. digit mass mean {mass.mean():.3f}, min {mass.min():.3f}")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(run_meta, f, indent=2)


if __name__ == "__main__":
    main()
