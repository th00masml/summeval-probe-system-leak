# Is the probe-over-output gain on SummEval carried by which summarizer wrote the text?

A control experiment for Haldar, Cho, Lee and Hockenmaier, *LLM Judges Can
Encode More About Summary Quality Than Their Scores Report*
([arXiv 2611.38282](https://arxiv.org/abs/2611.38282), code at
[rajarshihaldar/probing-summary-judges](https://github.com/rajarshihaldar/probing-summary-judges)).

**Status: code only. No result on the paper's judges yet.**

## The question

The paper fits an ordinal probe on an LLM judge's activations and finds that it
agrees with SummEval expert ratings better than the judge's own output does.
On coherence, the probe on the raw hidden state reaches Krippendorff alpha
0.679 for both judges, against 0.511 (Gemma 3) and 0.521 (Qwen 3.5) for
"Probs", the same probe class fitted on the judge's five rating probabilities
(its Tables 3 and 10). The paper reads the gap as quality the judge represents
but does not report.

Its train-test split is not grouped by summarization system, so the same 16
systems are on both sides. System identity alone predicts the expert median:
the training median rating of a summary's system reaches alpha 0.494 on
coherence, 0.382 on consistency, 0.264 on fluency and 0.116 on relevance
(computed from the raw annotations, no model involved). A probe with thousands
of inputs could read which system wrote the text. This repository tests
whether it does.

## The test

All readers are the paper's model class (all-threshold ordinal logistic
regression). Every item is scored out of fold.

| Quantity | Definition | What it removes |
|---|---|---|
| `G` | alpha(probe) - alpha(Probs), ungrouped 5-fold | nothing; the paper's effect |
| `G_sys` | alpha(probe) - alpha(Probs + one-hot of the system), ungrouped | the baseline is told the system |
| `G_within` | the same, per system, averaged over the 16 systems | system identity is constant |
| `G_LOSO` | alpha(probe) - alpha(Probs), leave-one-system-out | test systems unseen; corroborating only |
| `G_C` | alpha(probe) - alpha(Probs), leave-articles-out | placebo for grouping as such |

Uncertainty is a cluster bootstrap over the 16 systems, items resampled within
system. Decision rule, fixed before any measurement, on coherence:

- **carried by system**: `G_sys` and `G_within` both below half of `G`, and the
  90% interval of `G - G_sys` excludes 0;
- **survives**: `G_sys` and `G_within` both at least half of `G` with intervals
  excluding 0, and `G_LOSO` positive;
- **mixed**: anything else;
- **kill**: `G` not above two bootstrap standard deviations.

Calibration with a known answer: the system-identity predictor (no information
under leave-one-system-out by construction), a probe trained on shuffled
labels, and a 16-way system classifier on the activations. The script also
reruns the paper's single seed-42 split with its fixed penalty, to compare
against its tables.

## What has been checked so far

- `run_probes.py` returns the right verdict on two synthetic worlds: one where
  the activations add only a code for the system ("carried by system":
  `G` +0.148, `G_sys` -0.006, `G_within` -0.003) and one where they carry
  quality the output does not report ("survives").
- `extract_activations.py` runs on Qwen2.5-0.5B and Qwen2.5-7B.
- In bf16, padding inside a batch moved the rating probabilities by up to 0.05
  (1e-5 in float32), so extraction runs one item at a time.
- `G_within` is measured against the system-aware baseline. Ordinal alpha
  punishes a constant offset, so knowing a system's level helps even inside one
  system: against plain Probs, `G_within` was +0.07 in the synthetic world
  where the probe reads only system identity.

### An observation to follow up

With the paper's prompts and the chat template, Qwen2.5-7B-Instruct does not
answer with a digit first. Its first token is `-` with probability 1.0 and it
writes `- Coherence: 2`. The tokens "1" to "5" hold about 0.0001 of the
next-token distribution at the position where the paper reads the decoded
score and the Probs features. Seen on 20 summaries and one model that the
paper does not use. Whether Gemma-3-27b-it and Qwen3.5-27B behave the same is
not known yet; `extract_activations.py` records this as `digit_mass`.

## Running it

```sh
pip install -r runs/2026-12-04__summeval-probe-extract/requirements.txt
cd runs/2026-12-04__summeval-probe-extract

# GPU. The paper's judges need about 80 GB in bf16.
python extract_activations.py --model google/gemma-3-27b-it --layers 52,53 \
    --data data/model_annotations.aligned.jsonl --out out/gemma27b

# CPU
python run_probes.py --acts out/gemma27b
```

`--layers` takes indices into `hidden_states`. The paper's raw-activation
"layer 53" is index 52 (its `probing.py` reads `layer_num - 1`).

## Data

Not in this repository. The official SummEval bucket no longer exists. The copy
used is `model_annotations.aligned.paired.scored.jsonl` from the Hugging Face
dataset `KnutJaegersberg/summeval_pairs` (1,700 rows), with the 100 rows of
system `M23_dynamicmix` removed. The remaining 1,600 rows reproduce the share
of rating variance explained by system (eta squared 0.280, 0.317, 0.247, 0.160).
Row order relative to the authors' file is unverified, so their seed-42 split
may not be reproduced exactly.

## Prompts

`prompts/` holds the four prompt files of the paper's repository at commit
8717817, bytes unchanged. They are the authors' work; that repository carries
no licence. They are stored under full criterion names because git on Windows
rejects `con.txt`.

## Differences from the paper

- The probe penalty is chosen by inner cross-validation grouped like the outer
  split; the paper fixes it at 10. The seed-42 check uses the paper's value.
- Activations are standardised with statistics of all rows, then rotated into
  their row space (the same penalised linear fit in 1,600 dimensions).
- Ordinal regression and Krippendorff alpha are implemented here, not taken
  from `mord` and `krippendorff`. The alpha matches a brute-force computation.
- No SAE features: the paper's Table 3 puts the raw hidden state within 0.03
  of its selective SAE set on coherence and fluency.
