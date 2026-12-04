# Note to the authors of arXiv 2611.38282

Draft. Not sent.

---

**Subject: At the position where the decoded score is read, Qwen3.5 (and Gemma on fluency) is not about to write a digit**

Hello,

I reran part of *LLM Judges Can Encode More About Summary Quality Than Their
Scores Report* with your prompts (commit 8717817) and your extraction
procedure: one user message, chat template with `add_generation_prompt=True`,
logits of the first tokens of "1" to "5" at the last prompt position, bf16.
I would like to check one observation with you before I draw anything from it.

## What I see

For each of the 1,600 SummEval summaries I recorded how much of the full
next-token distribution sits on the five rating tokens at the position where
`score_probs` is computed.

| Judge, criterion | Mean share on "1".."5" | Minimum | What the judge writes (greedy, 20 summaries) |
|---|---|---|---|
| Gemma-3-27b-it, coherence | 0.998 | 0.659 | the digit |
| Gemma-3-27b-it, consistency | 1.000 | 0.984 | the digit |
| Gemma-3-27b-it, relevance | 0.999 | 0.951 | the digit |
| Gemma-3-27b-it, fluency | 0.049 | 0.000 | `- Fluency: 2`, then an explanation |
| Qwen3.5-27B, coherence | 0.0002 | 0.0000 | `Thinking Process:\n\n1.  **Analyze the Request:**` |
| Qwen3.5-27B, consistency | 0.0003 | 0.0000 | the same |
| Qwen3.5-27B, fluency | 0.0000 | 0.0000 | the same |
| Qwen3.5-27B, relevance | 0.0002 | 0.0000 | the same, or `The user wants me to rate` |

Gemma on fluency starts with `-` (probability 0.99 in 17 of 20 summaries) and
gives the digit three tokens later. Qwen3.5 starts with `Thinking`
(probability 0.56 to 0.96) and reasons in plain text.

If this holds in your runs, then for these five judge-criterion pairs the
decoded score and the Probs baseline are a ranking of five tail logits, not
the rating the judge would give. For Qwen3.5 the five-way softmax puts almost
all mass on "1" in my run: the decoded score on coherence has mean 1.02 and
standard deviation 0.008.

This would bear on how the probe-over-output gap is read for those pairs, and
it may explain the negative decoded alpha on fluency in your Table 3
(-0.419 for Gemma; I get -0.486 on a seed-42 split).

## What I have not checked

- My Qwen3.5 run used `USE_HUB_KERNELS=NO`, because the hub kernel failed to
  import on my machine (transformers 5.26.0, torch 2.8.0). I have not measured
  directly whether that changes the next-token distribution. The run does
  reproduce your Table 3 on a seed-42 split for coherence: raw-activation
  probe 0.679 (yours 0.679), Probs 0.508 (yours 0.521).
- The decoded score does not reproduce. You report alpha 0.590 for Qwen3.5 on
  coherence; I get -0.808, because the probability-weighted score is close to
  1 for every summary. Since Probs and the probe agree with yours, I suspect
  the decoded score for Qwen3.5 in the paper was computed differently from
  `weighted_score` in `get_outputs_qwen35.py`.
- The greedy continuations cover the first 20 summaries only. The shares in
  the table cover all 1,600.
- My data copy is `KnutJaegersberg/summeval_pairs` minus system
  `M23_dynamicmix`. Its row order relative to your file is unverified.

## Questions

1. In your `qwen35_metadata_<metric>.jsonl`, what do `score_probs` look like?
   Is the mass also concentrated on "1"?
2. How was the decoded score for Qwen3.5 in Table 3 computed? Was it the
   weighted score at the last prompt token, or a rating parsed from generated
   text?
3. For Gemma on fluency, did you look at generated text? Reading the digit
   after `- Fluency:` would give a decoded score at the position where the
   judge actually answers.

## A second result, in your favour

My original question was whether the probe gain comes from the probe reading
which summarization system wrote the text, since your split is not grouped by
system. For Gemma it does not. On coherence the gain over Probs is +0.193
(90% interval +0.138 to +0.258) in ungrouped 5-fold; it is +0.212 inside
single systems and +0.203 on systems absent from training. Giving the Probs
baseline the system identity removes about 45% of the gain on coherence and
nothing on relevance. On consistency I see no probe gain over Probs under
5-fold cross-validation.

For Qwen3.5 on coherence the picture is the same: gain +0.253 (+0.194 to
+0.318), +0.278 inside single systems, +0.251 on unseen systems. On
consistency, fluency and relevance the gain is much larger (+0.525, +0.651 and
+0.608), but there Probs carries little (alpha 0.182, -0.046 and 0.008), which
is what the table above would predict.

I can share the code and the per-item numbers.
