# Is the probe-over-output gain on SummEval carried by which summarizer wrote the text?

A control experiment for Haldar, Cho, Lee and Hockenmaier, *LLM Judges Can
Encode More About Summary Quality Than Their Scores Report*
([arXiv 2611.38282](https://arxiv.org/abs/2611.38282), code at
[rajarshihaldar/probing-summary-judges](https://github.com/rajarshihaldar/probing-summary-judges)).

**Status: Gemma-3-27b-it and Qwen3.5-27B measured on all four criteria.
Closed; no further runs planned.**

## Results so far

Gemma-3-27b-it, raw hidden state at `hidden_states` index 52, 1,600 summaries.
Intervals are 90% cluster-bootstrap intervals.

| Criterion | `G` | `G_sys` | `G - G_sys` | `G_within` | `G_LOSO` | Verdict |
|---|---|---|---|---|---|---|
| coherence | +0.193 [+0.138, +0.258] | +0.105 [+0.047, +0.177] | +0.088 [+0.021, +0.145] | +0.212 | +0.203 | survives |
| consistency | +0.014 [-0.042, +0.096] | +0.005 | +0.009 | +0.151 | -0.007 | kill: no probe gain |
| fluency | +0.222 [+0.095, +0.347] | +0.080 [-0.003, +0.312] | +0.142 [-0.150, +0.288] | +0.288 | +0.323 | mixed |
| relevance | +0.194 [+0.143, +0.263] | +0.200 [+0.152, +0.265] | -0.006 [-0.040, +0.026] | +0.277 | +0.199 | survives |

- The probe gain is not carried by system identity. On coherence and relevance
  it holds inside single systems and on systems absent from training.
- On coherence, telling the baseline the system removes about 45% of the gain
  (`G_sys` is 54% of `G`, just above the 50% threshold of the decision rule).
  On relevance it removes nothing.
- The activations do encode the system: a 16-way classifier reaches 0.33 to
  0.37 accuracy against 0.062 by chance. Probes trained on shuffled labels
  score between -0.03 and +0.04.
- The paper's seed-42 split, coherence: decoded 0.484, Probs 0.532, probe
  0.703 here; 0.500, 0.511, 0.679 in the paper.
- Consistency: under 5-fold cross-validation the probe does not beat Probs.

Qwen3.5-27B, same layer index, same 1,600 summaries.

| Criterion | `G` | `G_sys` | `G - G_sys` | `G_within` | `G_LOSO` | Verdict |
|---|---|---|---|---|---|---|
| coherence | +0.253 [+0.194, +0.318] | +0.127 [+0.075, +0.199] | +0.126 [+0.046, +0.194] | +0.278 | +0.251 | survives |
| consistency | +0.525 [+0.380, +0.645] | +0.163 [+0.060, +0.528] | +0.362 [-0.019, +0.508] | +0.315 | +0.518 | mixed |
| fluency | +0.651 [+0.412, +0.778] | +0.119 [+0.026, +0.392] | +0.532 [+0.034, +0.683] | +0.302 | +0.608 | carried by system |
| relevance | +0.608 [+0.542, +0.683] | +0.351 [+0.285, +0.452] | +0.257 [+0.126, +0.352] | +0.511 | +0.608 | survives |

- Coherence repeats the Gemma picture: the gain holds inside single systems
  and on unseen systems, and a system-aware baseline removes about half of it.
- On consistency, fluency and relevance Probs carries almost nothing for
  Qwen3.5 (alpha 0.182, -0.046, 0.008 under 5-fold), so `G` there is mostly the
  probe's own alpha. See the next section for why.
- The "carried by system" label on fluency follows the fixed rule but does not
  mean the probe reads the system: the gain on systems absent from training is
  +0.608, and the probe beats the system-aware baseline by +0.119 (interval
  excludes 0). The rule fires because one-hot system identity lifts an empty
  baseline from -0.046 to 0.486.
- The paper's seed-42 split, coherence: decoded -0.808, Probs 0.508, probe
  0.679 here; 0.590, 0.521, 0.679 in the paper. Probe and Probs reproduce; the
  decoded score does not.

Two models, one layer, one data copy whose row order is unverified.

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

### Where the paper reads the score, the judge is often not writing one

The paper takes the decoded score and the Probs features from the logits of
"1" to "5" at the last prompt token. `extract_activations.py` records
`digit_mass`, the share of the full next-token distribution on those five
tokens at that position (all 1,600 summaries). `top_tokens.py` shows the top
tokens and a greedy continuation (first 20 summaries).

| Judge, criterion | Mean `digit_mass` | What the judge writes |
|---|---|---|
| Gemma, coherence | 0.998 | the digit |
| Gemma, consistency | 1.000 | the digit |
| Gemma, relevance | 0.999 | the digit |
| Gemma, fluency | 0.049 | `- Fluency: 2`, first token `-` in 17 of 20 |
| Qwen3.5, all four | 0.0000 to 0.0003 | `Thinking Process: 1. **Analyze the Request:**` |

So for Gemma on fluency and for Qwen3.5 on every criterion, the paper's
"decoded score" and "Probs" rank five tail logits of a model that is about to
write something else. For Gemma on fluency the digit comes three tokens later;
the decoded score read at the paper's position has alpha -0.486 on the
seed-42 split (-0.419 in the paper). For Qwen3.5 the five-way softmax puts
nearly all mass on "1": the decoded score has mean 1.02 and standard deviation
0.008 on coherence.

Not checked: Qwen3.5 was run with `USE_HUB_KERNELS=NO`, because the hub kernel
failed to import on the pod; whether that changes its next-token distribution
was not measured. The paper reports decoded alpha 0.590 for Qwen3.5 on
coherence; this run gives -0.808, because the probability-weighted score is
close to 1 for every summary. Probs (0.508 against 0.521) and the probe (0.679
against 0.679) agree with the paper, so the activations and the five logits
match and the difference is in how the decoded score was obtained. That
question is put to the authors in
`runs/2026-12-04__summeval-probe-extract/note_to_authors.md`.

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
