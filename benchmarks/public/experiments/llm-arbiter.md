# A frozen local language model on the engine's unsure pairs — validation experiments

Can a small open-weights instruct model, run frozen on the CPU (no training or
fine-tuning, no hosted call: [ADR-0018](../../../docs/adrs/0018-full-matching-engine.md)),
settle the pairs the engine leaves near 0.5? **Validation and training pairs only**: no
test file was opened and no test label was read.

**Answer: on WDC Products, yes; on the other four, no.** Asked about the 600 WDC
validation pairs the engine is least sure of, Qwen3-4B-Instruct-2507 lifts nested-crossfit
validation F1 from 82.5 to 85.4, on every one of five fold seeds. On Walmart-Amazon it
lowers F1 by 0.7 to 1.6 points, on DBLP-Scholar by 0.1, on Amazon-Google by 0.3, and on
Abt-Buy it moves nothing beyond noise. It costs 5 to 10 seconds per pair on two
cores. It shipped as an option that is off by default and drops itself when it does not
pay ([What shipped](#what-shipped)).

## Protocol

- **Engine scores.** `Matcher(schema, random_state=0).fit(left, right, train, valid)`, as
  in [`run_valid.py`](../run_valid.py), then the classifier's uncalibrated scores of the
  validation pairs. The engine alone reproduces the round-4 figures: crossfit F1 89.35
  (Walmart-Amazon), 95.96 (DBLP-Scholar), 82.92 (WDC, seed 0). Training out-of-fold
  scores: the same fit five times on 4/5 of the training pairs, scoring the fifth.
- **Band.** Each validation pair's out-of-fold isotonic probability (`run_valid.py`'s
  crossfit), under fold seeds 0 to 2; pairs in `[0.02, 0.98]` under any of them were sent
  to the model, closest to 0.5 first. On WDC the first 600 of 1,019 were scored, which
  covers 596 of the 661 pairs in `[0.05, 0.95]` (seed 0); elsewhere the whole band.
- **Model output.** One forward pass over the prompt; `P(yes)` is the softmax of the
  next-token logits over the first tokens of `Yes`/`yes`/` Yes` against `No`/`no`/` No`.
  No text is generated or parsed.
- **Evaluation: nested crossfit on validation.** For each of five stratified folds of
  the validation pairs (fold seeds 0 to 4): the isotonic map is fitted on the other four
  folds; the four folds' own probabilities come from an inner crossfit within them; a
  stacker is fitted on the in-band pairs of the four folds and applied to the held-out
  fold's in-band pairs; the forced threshold is fitted on the four folds. No pair is
  labelled by anything fitted on its own label. With no stacker this reproduces
  `run_valid.py`'s `valid_crossfit` (engine row).
- **Stackers** (decided before the validation runs, all reported):
  `lrc` logistic regression on `[logit p_engine, logit clip(p_llm, 0.0025)]` (shipped);
  `lr` the same unclipped; `replace` the model's answer in place of the engine's in the
  band; `lr1` logistic regression on the engine's logit alone, the control showing the
  machinery itself neither helps nor hurts; `lrtrain` the `lrc` stacker fitted once on
  120 **training** band pairs (engine out-of-fold scores) and applied to validation.
- **Prompt and model selection on training pairs.** Prompts and models were compared
  on 120 training band pairs of Walmart-Amazon before any validation run of the
  variant (table 1), by the cross-validated average precision of `lrc` on those pairs.

Run record: [`llm-arbiter-valid-run.json`](llm-arbiter-valid-run.json) (every evaluation's
output, the training-pair selection lines, and per-run timing). The harness scripts were
scratch tooling and are not committed; the shipped prompt, serialization and stacker in
`joinless/engine/arbiter.py` are the ones measured.

## Models

| model | file | licence | size | SHA-256 |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 (shipped) | `unsloth/Qwen3-4B-Instruct-2507-GGUF`, `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | Apache-2.0 | 2,497,281,120 B | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |
| Phi-4-mini-instruct | `unsloth/Phi-4-mini-instruct-GGUF`, `Phi-4-mini-instruct-Q4_K_M.gguf` | MIT | 2,491,874,272 B | `88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a` |
| Qwen3-8B (thinking off by an empty `<think>` block) | `Qwen/Qwen3-8B-GGUF`, `Qwen3-8B-Q4_K_M.gguf` | Apache-2.0 | 5,027,783,488 B | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |

Runtime: llama-cpp-python 0.3.38 (MIT), its prebuilt CPU wheel, `n_threads = 2`,
context 4,096. Weights were downloaded to a scratch directory and are not committed.

## 1. Choosing prompt and model on training pairs (Walmart-Amazon)

120 training band pairs (18 matches), engine out-of-fold scores. "stacked AP" is the
5-fold cross-validated average precision of `lrc` on those pairs; the engine's own
logit alone reads 0.710 on the same folds.

| variant | s / pair | AUC model alone | AUC engine | stacked AP | log-loss (engine 0.200) |
|---|---|---|---|---|---|
| Qwen3-4B, strict prompt, zero-shot | 7.1 | 0.864 | 0.961 | 0.698 | 0.207 |
| Qwen3-4B, neutral prompt, zero-shot | 8.5 | 0.840 | 0.961 | 0.710 | 0.206 |
| **Qwen3-4B, neutral prompt, 6 training examples** | 6.7 | 0.908 | 0.961 | **0.735** | 0.202 |
| Phi-4-mini, neutral prompt, zero-shot | 4.6 | 0.804 | 0.961 | 0.707 | 0.207 |
| Qwen3-8B, strict prompt, zero-shot (107 pairs) | 9.9 | 0.924 | 0.961 | 0.682 (engine 0.737) | 0.204 (engine 0.189) |

The strict prompt says two records match only if model, version, capacity and size are
the same; the neutral one (shipped, `joinless.engine.arbiter.SYSTEM`) says sources word
the same entity differently and lists the same differences as reasons for "No". The six
examples are three matches and three non-matches drawn at random (seed 0) from the
training band. Reading the strict prompt's mistakes on Walmart-Amazon: it says "No"
whenever two listings disagree on a category or carry a seller's prefix
(`new-51644c`), "Yes" to colour variants. None of the variants adds to the engine on
these training pairs, and on Walmart-Amazon the engine's AUC in its own band (0.96) is
above every model's; the few-shot Qwen3-4B was carried forward because it was the
least bad, and because its examples cost nothing per pair once cached.

On WDC Products, the same check on 120 training band pairs (77 matches) reads the
other way: model AUC 0.947 against the engine's 0.848, stacked AP 0.891 to 0.957,
log-loss 0.456 to 0.424.

## 2. Validation, all five benchmarks

Qwen3-4B, neutral prompt, six training examples. Nested-crossfit validation F1, mean of
fold seeds 0 to 4 (per seed in brackets), band `[0.05, 0.95]`; AP is the validation
average precision of the stacked probabilities, pooled over folds.

| benchmark | pairs asked (band in a fold set) | AUC in asked set, engine / model | engine alone | **+ model (`lrc`)** | `lr` | `replace` | `lrtrain` | control `lr1` |
|---|---|---|---|---|---|---|---|---|
| Abt-Buy | 111 (61), 14 matches | 0.746 / 0.719 | 95.52 [94.84 96.00 94.55 96.24 95.98] | 95.58 [96.08 95.80 94.61 95.31 96.08] | 95.48 | 96.33 | — | 95.47 |
| Amazon-Google | 250 of 429 (250; 144 more in the band unasked), 98 matches | 0.678 / 0.628 | 78.96 [79.02 78.94 79.03 79.10 78.69], AP 0.874 | 78.65 [79.33 78.10 77.78 78.39 79.67], AP 0.876 | 78.78 | 74.49 | — | 78.96 |
| Walmart-Amazon | 273 (151), 49 matches | 0.808 / 0.758 | 89.41 [89.64 89.35 89.35 89.35 89.35], AP 0.934 | 87.84 [87.19 88.42 88.66 86.40 88.53], AP 0.938 | 87.82 | 84.01 | 87.07 | 89.41 |
| DBLP-Scholar | 399 (367), 173 matches | 0.869 / 0.671 | 95.90 [95.96 95.86 95.61 96.09 95.96], AP 0.9917 | 95.79 [95.85 95.95 95.42 95.95 95.78], AP 0.9919 | 95.79 | 93.31 | — | 95.90 |
| **WDC Products** | 600 (596), 290 matches | 0.824 / 0.771 | 82.52 [82.97 82.02 82.62 82.26 82.76], AP 0.898 | **85.41 [85.61 85.39 85.23 85.39 85.45], AP 0.911** | 84.75 | 78.87 | 83.76 | 82.52 |

Other bands, same runs: WDC `[0.1, 0.9]` (532 pairs a fold set) 85.34 and
`[0.02, 0.98]` 85.41; Walmart-Amazon 87.53 and 86.94; DBLP-Scholar 95.73 and 95.77.
Zero-shot with the strict prompt on Walmart-Amazon (the first run): `lrc` 88.76, `lr`
87.86, `replace` 85.65, `lrtrain` 89.47 (its fitted weight on the model's logit is
0.012, i.e. the training-fitted stacker learned to ignore the model).

What the table says:

- **WDC Products gains 2.9 points, on every fold seed** (by 2.6 to 3.4), and AP rises
  0.898 to 0.911. The model alone is worse than the engine on these pairs (AUC 0.771
  against 0.824; replacing the engine's answer loses 3.7 points), so the gain is the two
  being wrong on different pairs: the engine, through its entity classifier, confuses
  siblings it has seen; the model reads capacities, sizes and model numbers in titles it
  has never seen. Fitted on training band pairs instead (`lrtrain`), the stacker still
  gains 1.2 points: WDC training pairs are a different regime (their offers recur within
  train, so the engine is surer there and only 145 training pairs fall in the band, 62%
  of them matches).
- **Walmart-Amazon loses**: the engine is better than the model in its own band, and
  the model's confident mistakes (category disagreements, seller prefixes, colour
  variants) move pairs across the threshold. The control `lr1` is exactly the engine,
  so the loss is the model's, not the stacker's.
- **DBLP-Scholar loses 0.1** (inside the seed spread): Google Scholar's broken records
  defeat the model (AUC 0.67 in the band).
- **Abt-Buy**: 14 matches in the band; nothing to read. **Amazon-Google** (first 250 of
  its 429 band pairs, unasked ones keep the engine's answer): 0.3 lower, inside the seed
  spread; the model is weaker than the engine on these software titles (AUC 0.63).

**Average precision misleads here.** On Walmart-Amazon, `lrc` raises validation AP
(0.934 to 0.938) while F1 falls 1.6 points: the engine's isotonic calibration has steps
on which many pairs tie, and any tie-breaker, however weak, raises AP while it can move
the pairs either side of the threshold the wrong way. The engine's own rule for keeping
its label-memory blocks is AP-based; the arbiter's could not be (below).

## 3. Qwen3-8B on WDC Products

Zero-shot, strict prompt, on the 150 WDC validation pairs closest to 0.5 (stopped there
for CPU time; the other band pairs keep the engine's answer), against the shipped 4B
configuration's answers on the same 150 pairs:

| model | s / pair | AUC on the 150, engine 0.634 | engine alone | + model (`lrc`) | `replace` |
|---|---|---|---|---|---|
| Qwen3-8B, zero-shot | 14.0 | 0.742 | 82.52 | 84.02 [84.26 83.79 84.03 83.83 84.20] | 82.34 |
| Qwen3-4B, six examples (shipped) | 10.7 | 0.716 | 82.52 | 84.00 [84.20 83.70 84.17 83.77 84.17] | 83.45 |

The model twice the size adds nothing on top for 1.3 times the time per pair, so the 4B
stays.

## What shipped

`joinless/engine/arbiter.py` and a `Matcher` option, off by default:

```python
from joinless.engine import Matcher
from joinless.engine.arbiter import LlamaJudge

judge = LlamaJudge(
    "/path/to/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    noun="product",
    shots=[(left_record, right_record, True), ...],
)
matcher = Matcher(schema, judge=judge).fit(left, right, train, valid)
matcher.arbiter_win  # share of bootstrap resamples on which it won; None if not tried
matcher.arbiter  # None unless kept
```

- `LlamaJudge` imports `llama_cpp` only when first asked, and refuses, naming the
  reason, when the runtime is not installed, the file is missing, or its SHA-256 is not
  the pinned one. `scripts/fetch_arbiter_model.py` downloads the file to
  `$JOINLESS_MODEL_CACHE_DIR` (or `~/.cache/joinless/models`), verifies it, and deletes
  it on a mismatch. The runtime is not a declared extra: `pip install llama-cpp-python`.
- `fit` asks the judge about the validation pairs whose out-of-fold calibrated
  probability is in `arbiter_band` (default `[0.05, 0.95]`), fits `lrc`, and **keeps it
  only if its forced labels, with thresholds fitted out of fold, reach a higher F1 than
  the engine's on at least 95% of 200 paired bootstrap resamples**; the whole-table
  thresholds are then refitted on the stacked out-of-fold probabilities. The first
  version used the AP rule of the label blocks and kept the arbiter on Walmart-Amazon
  (win share 0.995) where it costs 1.6 points; with the F1 rule it is dropped there.
- At scoring time only whole-table pairs inside the band reach the judge. Short lists
  keep the short-list classifier's answer (the stacker was fitted on whole-table
  probabilities).
- A saved matcher keeps the judge's settings but not the loaded model; it is loaded and
  verified again when next asked.

The shipped rule, end to end (`Matcher(judge=...)` fitted as in `run_valid.py`, seed 0,
judge answers read from the runs above; pairs the matcher's own calibration put in the
band that the runs had not scored answered 0.5):

| benchmark | pairs asked at fit | not in the runs | win share | kept |
|---|---|---|---|---|
| Walmart-Amazon | 172 | 0 | 0.43 | no |
| DBLP-Scholar | 359 | 0 | 0.045 | no |
| WDC Products | 661 | 61 | 1.0 | yes |

Tests: `tests/test_engine_arbiter.py`, against a stand-in for `llama_cpp` that returns
logits through a raw C pointer and computes them from its whole key-value cache, so
wrong cache reuse gives wrong answers; 100% line and branch coverage of the package.

Not measured: an end-to-end `run_valid.py` row with the arbiter (the crossfit there
reads the classifier's uncalibrated scores, which the arbiter does not change), and any
test-split figure. The WDC gain is a validation figure, and the engine read 0.8 lower on
test than on validation last round (82.2 against 81.4).

## Cost

Seconds per pair, Qwen3-4B Q4_K_M, two llama.cpp threads, on a 4-vCPU machine shared
with another agent's jobs (so upper bounds), prompt cached between pairs so each pair
pays only its own ~100–190 tokens:

| benchmark | s / pair (mean) | new tokens / pair | per 1,000 pairs: wall time on 2 cores / CPU time |
|---|---|---|---|
| Walmart-Amazon | 6.5 | 125 | 1.8 h / 3.6 core-hours |
| DBLP-Scholar | 5.2 | 104 | 1.4 h / 2.9 core-hours |
| WDC Products | 10.1 | 188 | 2.8 h / 5.6 core-hours |

Zero-shot runs read 5.4 s per pair on Walmart-Amazon; Phi-4-mini 4.6 s, Qwen3-8B 9.9 s.

**1M pairs on one 4-core machine** (two 2-thread processes): every pair at WDC's 10 s is
5.0M seconds, **58 days**. Only the band is sent: on WDC validation 661 of 4,500 pairs
(14.7%), so 1M scored pairs send about 147,000, **8.6 days**; on Walmart-Amazon's band
share (151 of 2,049, 7.4%) at 6.5 s, 2.8 days. Pairs from blocking are mostly easy
non-matches, so their band share is likely lower than on the benchmarks' labelled
pairs; not measured. Fitting pays the same once for the
validation band (661 WDC pairs: about 1.9 hours on two cores).

## Machine

Intel Xeon @ 2.30 GHz, 4 vCPU shared with another agent's jobs (2 used by the model, 1 by
engine fits), 15 GB RAM (the 4B model holds 4.9 GB resident), Linux 6.18, Python
3.13.18, llama-cpp-python 0.3.38, scikit-learn 1.10.0, numpy 2.5.5;
`OMP_NUM_THREADS=1` for scikit-learn.
