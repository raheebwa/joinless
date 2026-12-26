# Published entity-matching results: the targets to beat

Compiled 2026-12-26 from primary sources (arXiv full text, PVLDB PDFs, authors' repositories).
All numbers are F1 on the **match class** (in %), copied from the cited table. A number is marked
**unverified** when only a secondary source was available.

The abbreviations used below:

- **Full** means the complete standard test split (sizes in the next section).
- **Subset** means a down-sampled test set, so the number cannot be compared with Full numbers.
- **Hosted LLM** means the method calls a commercial API (OpenAI, Anthropic, Google) at match time.
- **Local LM** means open weights run on our own hardware. A GPU is needed unless the row says otherwise.

## 1. What counts as like-for-like

A result is comparable to ours only if every one of these holds:

1. **Same test pairs, all of them.** The standard DeepMatcher/Magellan test splits
   (https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md) are:
   - Abt-Buy: 1,916 pairs, 206 of them matches.
   - Amazon-Google: 2,293 pairs, 234 matches.
   - Walmart-Amazon: 2,049 pairs, 193 matches.
   - DBLP-Scholar: 5,742 pairs, 1,070 matches.

   Each WDC Products variant has a 4,500-pair test set with 500 matches. A variant is named by three
   things: its corner-case share (80/50/20%), its share of unseen entities (0/50/100%), and its
   training size:
   - small: 2,500 pairs;
   - medium: 6,000 pairs;
   - large: 19,835 pairs.

   Several LLM papers (Peeters et al., EDBT 2025) cut every test set to about 1,250 pairs. Their
   numbers are listed separately as "subset" and **must not be used as the target**.
2. **Same training budget.** Only the official train and validation splits may be used, or no labels
   at all for a zero-shot claim. Watch for these violations:
   - **Transductive pre-training on the test tables' records.** Sudowoodo pre-trains on all records of
     tables A and B, test records included.
   - **Instruction-tuning on the benchmark's own training set, then calling the result "zero-shot".**
     Jellyfish does this for DBLP-Scholar and Amazon-Google.
   - **Labels produced by a hosted LLM.** The decision-model rules and demonstrations, and the
     LLM-labelled Ditto, both use them.
3. **Model and threshold chosen on validation, never on test.** The best-epoch-on-test and
   "best prompt on test" numbers are upper bounds.
4. **Same attributes.** Steiner et al. 2025 use only the title for the product sets, so their
   Amazon-Google and Walmart-Amazon numbers are lower than all-attribute runs.
5. **Report the mean over at least 3 seeds or runs, with a confidence interval.** Differences under
   about 1 F1 point on the 2k-pair DeepMatcher tests are mostly noise. The decision-models paper uses a
   paired bootstrap; we should do the same.
6. **Contamination.** All five benchmarks are years old and probably appear in LLM training data.
   Frontier-LLM zero-shot numbers on them may be inflated. This is why the brief also requires fresh
   pairs collected after the engine is frozen.
7. **Our own constraint is no hosted model at match time.** The fair "same rules" targets are
   therefore the best **local** results. The overall best, usually a hosted frontier LLM, is the
   stretch target.

## 2. Abt-Buy (DeepMatcher split, test 1,916 pairs / 206 matches)

| System | F1 | Test | Training data | Compute | Source |
|---|---|---|---|---|---|
| Sudowoodo (fully supervised) | **98.3** | Full | Train+valid, plus contrastive pre-training on all table records, test included | Local LM (RoBERTa-base), GPU | [arXiv 2207.04122 v-latest, Appendix F, Table XVIII](https://arxiv.org/pdf/2207.04122). Outlier: only in the arXiv appendix, never reproduced, and transductive. |
| PPLX Decider v1.2 + rules + 10 demonstrations | 97.64 | Full | 2,000 dev pairs labelled by GPT-6.1 Sol; rules derived by GPT-6 Astra | Local 27B LM (H100) at match time, hosted LLM for labels and rules | [arXiv 2610.34626 v2, Table X](https://arxiv.org/html/2610.34626v2) |
| Gemini 4 Argon, zero-shot | 97.00 | Full | None | Hosted LLM | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| PPLX + frontier ensemble cascade | 96.82 | Full | None | Local 27B + hosted, about 13% of pairs deferred | [2610.34626, Table VII](https://arxiv.org/html/2610.34626v2) |
| GPT-6.1 Sol, zero-shot | 96.49 | Full | None | Hosted | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| Claude Opus 5.5, zero-shot | 95.42 | Full | None | Hosted | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| **Qwen3-8B cross-encoder (LoRA fine-tuned)** | **94.9 ± 0.4** | Full | Official train (capped at 8k) | Local 8B, GPU | [arXiv 2607.24688 v1, Table 4](https://arxiv.org/pdf/2607.24688v1). Cited as best trained matcher in 2610.34626 Table X. |
| R-SupCon (frozen encoder) + augmentation | 94.29 | Full | Train+valid, with source-aware contrastive pre-training | Local RoBERTa-base, GPU | [arXiv 2202.02098, Table 3](https://arxiv.org/pdf/2202.02098) |
| gpt-4o-mini fine-tuned on Abt-Buy | 94.09 | Full (title only) | Abt-Buy train | Hosted fine-tuned | [arXiv 2409.08185 v2, Table II](https://arxiv.org/html/2409.08185v2) |
| PPLX Decider v1.2, zero-shot | 93.81 | Full | None | Local 27B | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| GPT-4, few-shot | 92.77 | Full (Jellyfish lists 1,946 test instances) | 3 demonstrations | Hosted | [arXiv 2312.01678 v6, Table 4](https://arxiv.org/html/2312.01678v6) |
| Qwen3-8B generative (fine-tuned) | 92.05 ± 0.31 | Full | Official train | Local 8B | [arXiv 2606.28823 v2, Table 6](https://arxiv.org/html/2606.28823v2) |
| RoBERTa-base fine-tuned | 91.05 | Full | Train | Local, GPU | [JointBERT PVLDB 14(10), Table 3](http://vldb.org/pvldb/vol14/p1913-peeters.pdf) |
| HierGAT | 89.8 | Full | Train | Local LM, GPU | **Unverified.** SIGMOD 2022 paper is paywalled; the number comes from leaderboard mirrors. |
| Jellyfish-13B (benchmark unseen in its tuning) | 89.58 | Full* | 3-shot | Local 13B | [2312.01678, Table 4](https://arxiv.org/html/2312.01678v6) |
| Ditto (RoBERTa, DK+SU+DA) | 89.33 | Full | Train (best validation epoch) | Local, GPU | [arXiv 2004.00584 v3, Table 5](https://arxiv.org/pdf/2004.00584) |
| Ditto re-run (2026) | 88.34 ± 1.54 | Full | Train | Local | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) |
| AnyMatch (GPT-2 124M, zero-shot transfer) | 86.05 | Full? (not stated clearly) | Other benchmarks only | Local, small | [arXiv 2409.04073, Table 2](https://arxiv.org/pdf/2409.04073) |
| JointBERT | 83.44 | Full | Train | Local | [JointBERT Table 3](http://vldb.org/pvldb/vol14/p1913-peeters.pdf) |
| DeepMatcher (best reported) | 62.8 | Full | Train | Local | [Ditto Table 5](https://arxiv.org/pdf/2004.00584) |
| ZeroER (unsupervised) | 52.0 / 54.13 | Full | None | CPU | Secondary: [Sudowoodo Table VI](https://arxiv.org/pdf/2207.04122) and [AnyMatch Table 2](https://arxiv.org/pdf/2409.04073) |
| XGBoost over similarity features | 45.54 ± 0.53 | Full | Train | CPU, classical | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) |
| Magellan (random forest) | 43.6 | Full | Train | CPU, classical | DeepMatcher SIGMOD'18, as reported in [Ditto Table 10](https://arxiv.org/pdf/2004.00584) and [JointBERT Table 3](http://vldb.org/pvldb/vol14/p1913-peeters.pdf) |
| *Subset:* GPT-4, zero-shot, best prompt | 95.78 | Subset, 1,206 pairs (206 matches) | None | Hosted | [arXiv 2310.11244 v4, Tables 2 and 4](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4o, 10-shot random | 95.55 | Subset, 1,206 | Demonstrations from train | Hosted | [2310.11244 v4, Table 5](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4o-mini fine-tuned on W-A, applied to A-B | 94.94 | Subset, 1,206 | W-A train | Hosted fine-tuned | [2310.11244 v4, Table 7](https://arxiv.org/html/2310.11244v4) |

*Jellyfish's Table 3 gives 1,946 Abt-Buy test instances, against the standard 1,916.

**Best on the full test, any method:** 98.3 (Sudowoodo), an unreproduced and transductive outlier.
The best credible result is 97.64 (PPLX with LLM-made rules and demonstrations) or 97.00 (Argon,
hosted, zero-shot).
**Best local method trained only on the official split:** 94.9 (Qwen3-8B cross-encoder), or 94.29
with a 125M-parameter model (R-SupCon).
**Best on any subset:** 95.78 (GPT-4, zero-shot, 1,206 pairs).

## 3. Amazon-Google (DeepMatcher split, test 2,293 pairs / 234 matches)

| System | F1 | Test | Training data | Compute | Source |
|---|---|---|---|---|---|
| Sudowoodo (fully supervised, with redundancy regularisation) | **94.5** (92.9 without it) | Full | Train+valid, with transductive pre-training | Local RoBERTa | [2207.04122, Table XVIII](https://arxiv.org/pdf/2207.04122). Outlier, as for Abt-Buy. |
| Jellyfish-7B | 81.69 | Full | A-G **training data used in its instruction tuning**, zero-shot prompt | Local 7B | [2312.01678 v6, Table 4](https://arxiv.org/html/2312.01678v6) |
| Qwen3-8B generative (LoRA) | 80.6 ± 1.6 | Full | Official train | Local 8B | [2607.24688, Table 4](https://arxiv.org/pdf/2607.24688v1) |
| gpt-4o-mini fine-tuned on A-G | 80.25 | Full (title only) | A-G train | Hosted fine-tuned | [2409.08185 v2, Table II](https://arxiv.org/html/2409.08185v2) |
| R-SupCon (frozen) | 79.28 | Full | Train+valid with contrastive pre-training | Local RoBERTa-base | [2202.02098, Table 3](https://arxiv.org/pdf/2202.02098) |
| Qwen3-0.6B cross-encoder | 79.1 ± 1.3 | Full | Official train | Local 0.6B, small enough to try on CPU | [2607.24688, Table 4](https://arxiv.org/pdf/2607.24688v1) |
| HierGAT | 76.4 | Full | Train | Local | **Unverified** (secondary mirror) |
| Ditto | 75.58 | Full | Train | Local | [Ditto Table 5](https://arxiv.org/pdf/2004.00584) |
| RoBERTa-base | 74.10 | Full | Train | Local | Ditto paper, as cited in [R-SupCon Table 3](https://arxiv.org/pdf/2202.02098) |
| GPT-4, zero-shot | 74.21 | Full | None | Hosted | [2312.01678, Table 4](https://arxiv.org/html/2312.01678v6) |
| gpt-4o, zero-shot | 63.45 | Full (title only) | None | Hosted | [2409.08185, Table II](https://arxiv.org/html/2409.08185v2) |
| AnyMatch | 55.08 | ? | Other benchmarks | Local small | [2409.04073, Table 2](https://arxiv.org/pdf/2409.04073) |
| Magellan (RF) | 49.1 | Full | Train | CPU | DeepMatcher, via [Ditto Table 10](https://arxiv.org/pdf/2004.00584) |
| ZeroER | 48.0 / 45.79 | Full | None | CPU | Secondary (Sudowoodo / AnyMatch tables) |
| *Subset:* GPT-4o-mini fine-tuned on A-G | 87.11 | Subset, 1,234 pairs (234 matches) | A-G train | Hosted fine-tuned | [2310.11244 v4, Table 7](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4, 10-shot related | 85.21 | Subset, 1,234 | Demonstrations | Hosted | [2310.11244 v4, Table 5](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4, zero-shot | 76.38 | Subset, 1,234 | None | Hosted | [2310.11244 v4, Table 4](https://arxiv.org/html/2310.11244v4) |

No 2026 frontier-LLM or decision-model number exists on the full Amazon-Google test. The
decision-model paper (2610.34626) leaves this benchmark out.

**Best on the full test, any method:** 94.5 (Sudowoodo, outlier). The best credible result is 81.69
(Jellyfish-7B, which saw A-G training data). The next is 80.6 (Qwen3-8B fine-tuned, local).
**Best local method trained only on the official split:** 80.6.
**Best on any subset:** 87.11 (fine-tuned gpt-4o-mini, 1,234 pairs).

## 4. Walmart-Amazon (DeepMatcher structured split, test 2,049 pairs / 193 matches)

| System | F1 | Test | Training data | Compute | Source |
|---|---|---|---|---|---|
| Sudowoodo (fully supervised, without redundancy regularisation) | **95.7** | Full | Transductive pre-training + train | Local | [2207.04122, Table XVIII](https://arxiv.org/pdf/2207.04122). Outlier. |
| Claude Opus 5.5, zero-shot | 94.23 | Full | None | Hosted | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| PPLX + Sol cascade | 93.96 | Full | None | Local 27B + hosted | [2610.34626, Table VII](https://arxiv.org/html/2610.34626v2) |
| GPT-6.1 Sol, zero-shot | 93.72 | Full | None | Hosted | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| Gemini 4 Argon, zero-shot | 92.82 | Full | None | Hosted | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| **Qwen3-4B cross-encoder** | **91.6 ± 0.4** | Full | Official train | Local 4B, GPU | [2607.24688, Table 4](https://arxiv.org/pdf/2607.24688v1). Cited as best trained matcher in 2610.34626 Table X. |
| PPLX Decider v1.2, zero-shot | 90.47 | Full | None | Local 27B | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| Qwen3-8B generative (fine-tuned) | 90.33 ± 0.13 | Full | Official train | Local 8B | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) |
| GPT-4, few-shot | 90.27 | Full | 3 demonstrations | Hosted | [2312.01678, Table 4](https://arxiv.org/html/2312.01678v6) |
| Jellyfish-13B (unseen for it) | 89.42 | Full | 3-shot | Local 13B | [2312.01678, Table 4](https://arxiv.org/html/2312.01678v6) |
| GPT-3 175B (Narayan et al.) | 87.0 | Full | Few-shot | Hosted | As cited in [2312.01678, Table 4](https://arxiv.org/html/2312.01678v6) |
| Ditto | 86.76 | Full | Train | Local | [Ditto Table 5](https://arxiv.org/pdf/2004.00584) |
| gpt-4o-mini fine-tuned on W-A | 78.85 | Full (title only) | W-A train | Hosted fine-tuned | [2409.08185, Table II](https://arxiv.org/html/2409.08185v2) |
| Magellan (RF) | 71.9 | Full | Train | CPU | DeepMatcher, via [Ditto Table 10](https://arxiv.org/pdf/2004.00584) |
| AnyMatch | 61.51 | ? | Other benchmarks | Local small | [2409.04073](https://arxiv.org/pdf/2409.04073) |
| XGBoost over similarity features | 61.13 ± 3.08 | Full | Train | CPU | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) |
| ZeroER | 51.0 / 43.12 | Full | None | CPU | Secondary |
| *Subset:* GPT-4o-mini fine-tuned on W-A | 92.99 | Subset, 1,193 pairs (193 matches) | W-A train | Hosted fine-tuned | [2310.11244 v4, Table 7](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4, 10-shot related | 91.24 | Subset, 1,193 | Demonstrations | Hosted | [2310.11244 v4, Table 5](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4, zero-shot | 89.67 | Subset, 1,193 | None | Hosted | [2310.11244 v4, Table 4](https://arxiv.org/html/2310.11244v4) |

Unicorn (SIGMOD 2023) reports Walmart-Amazon and DBLP-Scholar, but its paper is paywalled
(ACM 403), so those numbers are **unverified**.

**Best on the full test, any method:** 95.7 (Sudowoodo, outlier). The best credible result is 94.23
(Claude Opus 5.5, hosted, zero-shot).
**Best local method trained only on the official split:** 91.6 (Qwen3-4B cross-encoder).
**Best on any subset:** 92.99 (fine-tuned gpt-4o-mini, 1,193 pairs).

## 5. DBLP-Scholar (DeepMatcher structured split, test 5,742 pairs / 1,070 matches)

| System | F1 | Test | Training data | Compute | Source |
|---|---|---|---|---|---|
| Sudowoodo (fully supervised) | **98.9** | Full | Transductive pre-training + train | Local | [2207.04122, Table XVIII](https://arxiv.org/pdf/2207.04122). Outlier. |
| Jellyfish-13B | 98.51 | Full | **D-S training data in its instruction tuning** | Local 13B | [2312.01678 v6, Table 4](https://arxiv.org/html/2312.01678v6). 2610.34626 Table X uses it as the best trained matcher. |
| gpt-4o-mini fine-tuned on D-S | 96.22 | Full | D-S train | Hosted fine-tuned | [2409.08185, Table II](https://arxiv.org/html/2409.08185v2) |
| Ditto re-run (2026) | 95.64 ± 0.26 | Full | Train | Local | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) |
| Ditto (original; listed as "DBLP-Google") | 95.6 | Full | Train | Local | [Ditto Table 5](https://arxiv.org/pdf/2004.00584) |
| Qwen3-0.6B generative | 95.5 ± 0.6 | Full | Train capped at 8k | Local 0.6B | [2607.24688, Table 4](https://arxiv.org/pdf/2607.24688v1) |
| RoBERTa-base | 95.29 | Full | Train | Local | [JointBERT Table 3](http://vldb.org/pvldb/vol14/p1913-peeters.pdf) |
| Gemini 4 Argon, zero-shot | 94.13 | Full | None | Hosted | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| JointBERT | 93.99 | Full | Train | Local | [JointBERT Table 3](http://vldb.org/pvldb/vol14/p1913-peeters.pdf) |
| PPLX + ensemble cascade | 93.79 | Full | None | Local + hosted | [2610.34626, Table VII](https://arxiv.org/html/2610.34626v2) |
| PPLX Decider v1.2, zero-shot | 92.57 | Full | None | Local 27B | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| Magellan (RF) | 92.3 | Full | Train | CPU, classical | DeepMatcher, via [Ditto Table 10](https://arxiv.org/pdf/2004.00584) |
| AnyMatch | 90.59 | ? | Other benchmarks | Local small | [2409.04073](https://arxiv.org/pdf/2409.04073) |
| ZeroER | 86.0 / 85.15 | Full | None | CPU | Secondary |
| XGBoost over similarity features | 55.01 ± 2.60 | Full | Train | CPU | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) (far below Magellan's 92.3; features differ) |
| *Subset:* GPT-4o-mini fine-tuned on D-S | 93.95 | Subset, 1,250 pairs (250 matches) | D-S train | Hosted fine-tuned | [2310.11244 v4, Table 7](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4, 10-shot handpicked | 91.81 | Subset, 1,250 | Demonstrations | Hosted | [2310.11244 v4, Table 5](https://arxiv.org/html/2310.11244v4) |

**Best on the full test, any method:** 98.9 (Sudowoodo, outlier). Next is 98.51 (Jellyfish-13B,
which was tuned on D-S training data; it is local and trained, so it is a legitimate supervised
target, though no one else gets above about 96.2).
**Best local method trained only on the official split:** 98.51 (Jellyfish-13B) if it is accepted.
Otherwise 95.5 to 95.6 (Qwen3-0.6B, Ditto).
**Best on any subset:** 93.95.

Hosted frontier LLMs are *worse* than trained matchers on this benchmark (94.1 against 95.6 to 98.5).

## 6. WDC Products (80% corner cases; test 4,500 pairs / 500 matches per variant)

### 6a. The benchmark paper's own table (arXiv 2301.09521 v2, Table 3, 80% corner-case rows)

Source: https://arxiv.org/html/2301.09521v2. This is the EDBT 2024 version. Seen / half-seen / unseen
means 0% / 50% / 100% of test products are absent from training.

| Dev size | Unseen | Word-Cooc | Magellan | RoBERTa | Ditto | HierGAT | R-SupCon |
|---|---|---|---|---|---|---|---|
| Small (2,500) | seen | 43.73 | 31.15 | 65.45 | 58.33 | 59.65 | **77.48** |
| Small | half-seen | 40.07 | 33.75 | **66.68** | 58.97 | 61.54 | 64.25 |
| Small | unseen | 27.46 | 33.34 | **64.50** | 57.16 | 60.63 | 51.91 |
| Medium (6,000) | seen | 52.66 | 30.55 | 72.18 | 74.07 | 71.40 | **79.99** |
| Medium | half-seen | 44.06 | 35.00 | 72.05 | **72.78** | 67.64 | 67.21 |
| Medium | unseen | 30.57 | 33.47 | **70.13** | 69.49 | 67.45 | 53.10 |
| Large (19,835) | seen | 56.67 | 31.96 | 78.15 | 79.46 | 75.42 | **82.15** |
| Large | half-seen | 50.24 | 36.42 | **75.52** | 68.81 | 73.20 | 67.27 |
| Large | unseen | 30.26 | 34.95 | 69.75 | 67.94 | 68.53 | 53.31 |

### 6b. Later results on the full 4,500-pair test

| System | F1 | Variant | Training data | Compute | Source |
|---|---|---|---|---|---|
| GPT-6.1 Sol, zero-shot | **91.58** | 80% corner cases, 100% unseen | None | Hosted | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| PPLX + Sol cascade | 91.58 | same | None | Local 27B + hosted | [2610.34626, Table VII](https://arxiv.org/html/2610.34626v2) |
| Gemini 4 Argon / Claude Opus 5.5, zero-shot | 90.59 / 90.38 | same | None | Hosted | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| PPLX Decider + rules + demonstrations | 87.73 | same | 2,000 pairs labelled by a hosted LLM | Local 27B + hosted labels | [2610.34626, Table X](https://arxiv.org/html/2610.34626v2) |
| gpt-4o fine-tuned on WDC small | 87.10 | 80% corner cases; unseen share **not stated** | WDC small train | Hosted fine-tuned | [2409.08185 v2, Table III](https://arxiv.org/html/2409.08185v2) |
| **PPLX Decider v1.2, zero-shot** | **87.01** | 80% corner cases, 100% unseen | None | **Local 27B, open weights** | [2610.34626, Table II](https://arxiv.org/html/2610.34626v2) |
| gpt-4o-mini fine-tuned with structured explanations | 84.38 | 80% corner cases, unseen not stated | WDC small | Hosted fine-tuned | [2409.08185, Table III](https://arxiv.org/html/2409.08185v2) |
| **Qwen3-8B generative (LoRA)** | **83.9 ± 1.3** | 80% corner cases, entity-disjoint (unseen), medium train | WDC medium | Local 8B | [2607.24688, Table 4](https://arxiv.org/pdf/2607.24688v1). Best trained matcher in 2610.34626 Table X. |
| Qwen3-8B cross-encoder | 83.2 ± 0.5 | same | WDC medium | Local 8B | [2607.24688, Table 4](https://arxiv.org/pdf/2607.24688v1) |
| Qwen3-8B generative | 73.53 ± 2.84 | 80% corner cases, 100% unseen | WDC large | Local 8B | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) |
| Ditto | 71.23 ± 0.83 | 80% corner cases, 100% unseen | WDC large | Local | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) |
| XGBoost over similarity features | 36.61 | same | WDC large | CPU | [2606.28823, Table 6](https://arxiv.org/html/2606.28823v2) |
| *Subset:* GPT-4o, 10-shot related | 91.74 | 1,248 pairs (259 matches) drawn from the small split; unseen share not stated | Demonstrations | Hosted | [2310.11244 v4, Table 5](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4, zero-shot | 89.61 | same 1,248 | None | Hosted | [2310.11244 v4, Table 4](https://arxiv.org/html/2310.11244v4) |
| *Subset:* GPT-4o-mini fine-tuned on WDC small | 88.89 | same 1,248 | WDC small | Hosted fine-tuned | [2310.11244 v4, Table 7](https://arxiv.org/html/2310.11244v4) |

**Best on the full test, any method, for the hardest variant (80% corner cases, unseen):** 91.58
(GPT-6.1 Sol, hosted).
**Best local, no labels:** 87.01 (PPLX, 27B open weights).
**Best local, trained only on the official split:** 83.9 (Qwen3-8B, medium training size).
**Best result for the seen variant (benchmark paper):** 82.15 (R-SupCon, large).
**Best on any subset:** 91.74.

The WDC Products download page states no licence
(https://webdatacommons.org/largescaleproductcorpus/wdc-products/).

## 7. Systems from the brief and what was found

- **Ditto** (VLDB 2021), **R-SupCon** (WWW'22 Companion), **JointBERT** (PVLDB 2021), **Sudowoodo**
  (ICDE 2023, arXiv appendix), **Jellyfish** (EMNLP 2024), **AnyMatch** (arXiv 2409.04073),
  **MatchGPT** (Peeters et al., EDBT 2025, arXiv 2310.11244 v4) and the **Mannheim fine-tuning paper**
  (arXiv 2409.08185, DAIS@ICDE 2025): all verified, as tabulated above.
- **2026 follow-ups**, all verified:
  - Steiner & Bizer, LLM-labelled training data (arXiv 2606.28823).
  - Zhang et al., "Beyond Scale and Generation" (arXiv 2607.24688).
  - Steiner et al., "Entity Matching using Decision Models" (arXiv 2610.34626, v2 of 20 Nov 2026).

  2610.34626 contains its own "best published F1" table (Table X), which agrees with the targets
  here. It omits Amazon-Google and does not count Sudowoodo's appendix numbers.
- **HierGAT** (SIGMOD 2022): only the WDC numbers are verified, from 2301.09521. The DeepMatcher
  numbers come from secondary sources (Abt-Buy 89.8, Amazon-Google 76.4) and are **unverified**.
  Walmart-Amazon and DBLP-Scholar were not found.
- **Unicorn** (SIGMOD 2023): its repository lists em-wa and em-ds. The paper is paywalled, so its
  numbers are **unverified**.
- **Rotom** (SIGMOD 2021) and **PromptEM** (VLDB 2022): only low-resource results are reported, for
  example Rotom with 500 or 750 labels: Abt-Buy 80.1, Amazon-Google 57.8, DBLP-Scholar 90.3,
  Walmart-Amazon 68.5, as given in Sudowoodo Table V. They are not relevant as top targets.
- **ComEM** (COLING 2025) and **BatchER** (arXiv 2312.03987) use different settings (selection among
  candidates, batch prompting) and sampled tests, so they are not like-for-like.
- **Classical baselines** on full tests:
  - Magellan RF (from the DeepMatcher paper): A-B 43.6, A-G 49.1, W-A 71.9, D-S 92.3.
  - XGBoost over similarity features (2606.28823): A-B 45.5, W-A 61.1, D-S 55.0, WDC unseen 36.6.
  - ZeroER (unsupervised, from secondary tables): A-B 52 to 54, A-G 46 to 48, W-A 43 to 51, D-S 85 to 86.
  - Magellan and Word-Cooc on WDC are in 6a.

## 8. Sanctions and company-name matching

### OpenSanctions Pairs (arXiv 2603.11051 v3, 14 Dec 2026; NeurIPS Datasets & Benchmarks 2026)

Source: https://arxiv.org/html/2603.11051v3

- **Size:**
  - 755,540 labelled pairs over about 1.0M entity records, from 293 sources in 45 jurisdictions.
  - The split is 76.9% positive and 23.1% negative after blocking.
  - 66.4% of pairs are analyst-judged. The other 33.6% are "auto-merge" relational pairs, which are
    100% positive by construction.
- **Access terms:**
  - Licence: **CC BY-NC 4.0**, matching the upstream OpenSanctions terms.
  - Hosting: gated on Hugging Face (`sanctions-er-anon/opensanctions_pairs`). The gate terms forbid
    re-identification by linking the data with external data.
  - Code: https://github.com/chansmi/OSINT_entity_resolution
  - Commercial use is not allowed without a licence from OpenSanctions (https://www.opensanctions.org/licensing/).
  - One author founded OpenSanctions, which sells commercial licences.
- **Protocol:**
  - The test is one frozen, label-stratified split of 3,000 analyst-judged pairs (seed 42), about 65%
    positive.
  - A constant "match" prediction already scores F1 78.8.
  - Stress splits exist: entity-disjoint, source-disjoint and temporal (pairs first seen after 2025).
- **Scores on the 3,000-pair split (Table 3):**

  | Method | F1 [95% CI] | Precision | Recall |
  |---|---|---|---|
  | GPT-5.2 Pro | **98.05** [97.6, 98.5] | 97.08 | 99.03 |
  | Claude Sonnet 4.5 | 97.83 | | |
  | Claude Opus 4.5 | 97.75 | | |
  | GPT-4o | 97.51 | | |
  | DeepSeek-R1-Distill-Qwen-14B (local) | 94.27 | | |
  | GPT-5 Nano | 89.57 | | |
  | nomenklatura RegressionV1 | **85.80** [84.8, 86.9] | 75.16 | 99.95 |
  | Llama-3.1-8B (local) | 76.53 | | |

  - Statistically, Sonnet 4.5 and Opus 4.5 cannot be told apart from GPT-5.2 Pro.
  - The "rule-based" baseline, nomenklatura RegressionV1, is in fact a logistic regression over 18
    hand-built features, threshold-tuned to 0.15. It reaches 99.95% recall with a 21.5%
    false-positive rate.
- **Stress splits (Table 4):**

  | Split | GPT-4o | RegressionV1 | Llama-3.1-8B |
  |---|---|---|---|
  | Entity-disjoint | 93.35 | 81.99 | 81.20 |
  | Temporal | 94.78 | 91.14 | 84.81 |

  - Cross-script pairs: Llama-3.1-8B falls to 59.4 while GPT-4o stays at 96.5.

  The entity-disjoint split is the honest target. Beating 93.4 there is the "frontier-level" bar,
  and beating 82 to 86 beats the production baseline.

### Can any sanctions or company-name matching data be used commercially for free?

No labelled sanctions pair benchmark with a commercial-use licence was found. The usable building
blocks are below. The labels in these must be derived ourselves, for example from aliases or shared
identifiers.

| Resource | Contents | Licence | Notes |
|---|---|---|---|
| OpenSanctions data / OpenSanctions Pairs | Sanctions, PEP and entity records; labelled pairs | CC BY-NC 4.0 | Commercial use needs a paid licence. |
| GLEIF LEI Golden Copy | Millions of legal entities with legal, other and transliterated names, plus parent relationships | CC0 (GLEIF LEI Data Terms of Use) | The LEI is a gold key: join it with Wikidata P1278 (CC0) or other registries to build company-name pairs. GLEIF trademark rules apply. |
| Wikidata | Organisation and person labels and aliases in many languages; LEI and other identifiers | CC0 | Positives from aliases and shared IDs; hard negatives from similar names with different IDs. |
| ParaNames 1.0 (Sälevä & Lignos, LREC-COLING 2024) | About 140M names for 16.8M Wikidata entities (PER/LOC/ORG) in 400+ languages | CC BY 4.0 | Good for cross-script and transliteration name pairs (https://github.com/bltlab/paranames). |
| US OFAC SDN list | Sanctioned parties with aliases (AKAs) | US-government work, so public domain | Aliases give positive name pairs; not a labelled benchmark. |
| UK Sanctions List (FCDO; OFSI list closed 28 Jan 2026) and EU consolidated list | Sanctioned parties with aliases | UK: presumably Open Government Licence v3 (unconfirmed). EU: Commission reuse policy (unconfirmed). | Check the terms before use. |
| LinkOrgs (Libgober & Jerzak 2024) | Millions of organisation-name positive and negative pairs derived from LinkedIn | MIT on Hugging Face (`cjerzak/LinkOrgs`) | Provenance risk: derived from LinkedIn data, so get a legal review before commercial use. |

No primary source was found that gives the DeepMatcher benchmark licences (Abt-Buy, Amazon-Google,
Walmart-Amazon, DBLP-Scholar) or the WDC Products licence. Treat them as research benchmarks:
evaluate on them, and get a legal check before shipping a model trained on them.
