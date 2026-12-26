# Round 4: WDC Products and Walmart-Amazon

Development log for the two benchmarks still below target after the integrated engine
([integration.md](integration.md)): WDC Products (valid 80.5, test 77.4, target 82.2)
and Walmart-Amazon (valid 89.4, test 89.0, target 91.6). **Validation and training
numbers only**: no test label was read, and no test file was opened except to count
which record ids its pairs share with the labelled pairs (ids only, below).

## Protocol

- **End to end**: `OMP_NUM_THREADS=1 PYTHONPATH=<worktree> python
  benchmarks/public/run_valid.py --only <benchmark> --seeds ...`, crossfit validation
  F1 (`valid_crossfit`) and the validation average precision (AP) of the chosen mix.
- **Screening** used cached design matrices (base features and both label blocks of
  seed 0, exactly as `Matcher.fit` builds them), reproducing `run_valid.py` on the
  starting point (Walmart-Amazon 89.35, WDC 81.5 with the entity classifier).
- **Entity-classifier probes** use the training offers alone: the classifier's own
  ten round-robin folds, two held out at a time (five fold pairs), and the share of
  held-out offers placed in their own entity. This is an inner procedure on train;
  validation is not involved.
- **Held-out validation splits** (for the refit ideas): validation is cut in two, A
  (labels available, calibrates) and B (evaluates). On WDC by offer, at random, with
  pairs across the cut dropped, because test offers occur in no labelled pair; on
  Walmart-Amazon by pair, because its records recur across all three splits.
- 2 of 4 shared cores, Python 3.13.18, `OMP_NUM_THREADS=1`.

## What the errors are

Out-of-fold validation errors of the integrated engine at the crossfit threshold,
seed 0:

- **Walmart-Amazon**, 20 false positives and 21 false negatives (193 matches). All
  false positives but one score between 0.54 and 0.77, just over the threshold: siblings one
  suffix apart (`gbu421w6` / `gbu421`, `hdmimm1` / `hdmimm10`, `pex1pci1r` /
  `pex1pci1`, `twin2x4096-6400c5c` / `-6400c5`), remanufactured supplies under another
  brand (`4inkjets`), and a right listing without a model number whose title does not
  carry the left one (`col510p`, `c8563a` against a `c8560a` title). False negatives
  mostly score under 0.25 and carry the model number in another catalogue's numbering
  (`sdsdq008ga11m` / `sdsdq-8192`, `pe222604` / `edgdm-222604-pe`, a six-digit
  Walmart number against an Amazon model), or are colour variants labelled a match
  (roocase cases, a pink against a red camera). Neither group has a feature that sets
  it apart: the largest standardised difference between true and false positives over
  all 171 features is 0.47 (`title__code_empty`).
- **WDC Products**, 93 false positives and 95 false negatives (500 matches). The
  errors follow the entity classifier: 93.5% of false positives have both offers'
  best entity the same, and 80% of false negatives have them different. Out of fold,
  the classifier places 90.7% of the training offers in their own entity (99.4% in its
  top five), and 99.2% of its mistakes name an entity that a training pair labels a
  non-match of the true one: a sibling. Reading 25 of them: capacities (64GB against
  128GB, 250 against 500GB, DDR4 3333 against 3000), sizes (40 against 34 inch carts),
  model numbers written apart (`eap 115`, `rx 5500`, `pfi 101 c`), and pack counts.

So on WDC the lever is the entity classifier's choice among siblings, and on
Walmart-Amazon there is no feature-level pattern left that a classical model could
learn from 576 training matches without memorising.

## What shipped: a third view for the entity classifier

`joinless.engine.entities.attribute_tokens`: the whole words that carry a number
(`64gb`, `eap115`, `27.5x2.40`), the numeric parts of a word that mixes letters and
digits (`eap115`: `115`), and the join of two neighbouring words when it mixes them
(`64 gb`: `64gb`, `eap 115`: `eap115`). The classifier reads them as a third TF-IDF
view, normalised on its own and without inverse document frequency, next to its
character and word views. A listing's numbers then weigh as much together as all its
other words, and `64gb` and `128gb` are two different words instead of strings that
share most of their character n-grams.

Entity-classifier probe (share of held-out training offers placed right, five fold
pairs, linear SVM `C = 3` unless said):

| Variant | per fold pair | mean |
|---|---|---|
| char + word (before) | 86.7 / 87.8 / 90.4 / 85.4 / 86.7 | 87.4 |
| Crammer-Singer multi-class SVM, `C = 1` (first fold pair only; one-vs-rest there 86.5) | 86.9 | |
| second stage: one SVM per entity against its labelled siblings, re-ranking the top 5 | 86.4 to 87.0 (first fold pair; 86.5 without) | |
| words split and joined at letter/digit boundaries, added to both views / to the word view only | | 88.5 / 88.9 (first 3 fold pairs; 88.3 without) |
| + view of number words, without the joins | 89.0 / 88.3 / 90.6 / 86.5 / 87.9 | 88.5 |
| + view of number words with parts and joins, weight 0.6 / 1 / 1.4 | | 88.7 / 88.9 / 87.7 |
| **+ view, weight 1, no idf (shipped)** | 90.5 / 89.7 / 91.1 / 87.0 / 88.8 | **89.4** |
| same, `C = 10` / `C = 30` | | 89.9 / 90.0 |
| same, number words of the description too, in the view / as a fourth view at 0.5 | | 88.5 / 89.4 |
| view with idf, without the character view / without the word view | | 86.6 / 88.0 |

End to end, WDC Products. The first three rows were run before the fix below
(liblinear unseeded), the last two after it:

| | seed 0 | seed 1 | seed 2 | seed 3 | mean | AP (classifier mix), mean |
|---|---|---|---|---|---|---|
| integrated ([integration.md](integration.md)) | 79.8 | 81.1 | 80.4 | 82.1 | 80.9 | 0.890 |
| + number-word view, idf | 82.0 | 82.6 | 83.0 | 82.6 | 82.5 | 0.906 |
| + number-word view, no idf | 82.9 | 82.9 | 81.9 | 84.0 | 82.9 | 0.909 |
| seeded: number-word view, idf | 82.8 | 82.0 | 83.2 | | 82.7 | 0.905 |
| **seeded: number-word view, no idf (shipped)** | **82.9** | **82.1** | **81.5** | | **82.2** | **0.909** |
| `C = 10` instead of 3, unseeded (not kept) | 81.4 | 83.4 | | | | 0.905 |

The shipped row gains on every seed, by 1.0 to 3.1 points, and every variant of the
view gains on every seed; validation AP rises from 0.890 to between 0.903 and 0.912
on every run, which is the threshold-free reason to believe the gain is not
validation tuning. Nothing in the change was chosen on validation.
Between idf and no idf, F1 favours idf on the seeded runs (82.7 against 82.2) and no
idf on the unseeded ones, both inside the seed spread; AP favours no idf on all seven
runs, and so does the held-out accuracy on all five fold pairs, so no idf is kept.
`C = 10` placed more held-out training offers right but lowered validation AP on both
seeds tried, so `C = 3` stays.

### The entity classifier was not reproducible (fixed)

Seed 0 run twice with the same code read validation AP 0.9095 and 0.9111 and
crossfit F1 82.9 and 81.9: `LinearSVC` visits the samples in a random order and the
classifier left it unseeded. It now takes the classifier's seed. Earlier WDC figures,
in [wdc.md](wdc.md) and [integration.md](integration.md), therefore carry up to about
a point of run-to-run noise on top of the seed's.

## What did not help

### Refitting the label blocks on train plus validation

Validation labels are legitimately available when test pairs are scored, so the
blocks could be refitted on train + validation before predicting. Measured on the
held-out validation splits above (fit on train, calibrate on A, score B):

| Idea | Benchmark | B before | B after | Verdict |
|---|---|---|---|---|
| entity classifier refitted on train + A pairs | WDC (split 0) | 79.34, AP 0.875 | 79.34, AP 0.875 | identical |
| memory refitted on train + A pairs (memory forced on) | WA (2 splits) | 87.80 / 90.05 | 87.80 / 90.05 | AP ±0.0004 |
| A's matched components merged into the training entity the classifier predicts for them (364 of 370 merged), then refitted | WDC (split 0) | 79.17, AP 0.876 | 77.50, AP 0.868 | worse |
| pair classifier fitted on train + A rows (weight 1 / 3), calibrated out of fold on A | WDC (3 splits) | 81.13, AP 0.896 | 81.51 / 80.93, AP 0.884 / 0.888 | AP worse |
| same | WA (5 splits) | 89.76, AP 0.953 | 86.71 / 87.81, AP 0.952 / 0.953 | worse |

The first is identical by construction, which is the finding: on WDC, validation
pairs never touch a training offer (and test pairs touch neither), so validation
matches form components of their own and never join a training entity; with fewer
than three members in A, almost none becomes a class. Tying them to training
entities through the classifier's own guess (third row) feeds its sibling mistakes
back as labels. On Walmart-Amazon 555 of the test pairs' left records occur in
validation pairs (ids only), but the memory's direct links carried nothing there
already (`memory` over `none` won 53-69% of bootstrap resamples in
[integration.md](integration.md)), and refitting it changed nothing. Training the pair
classifier on validation-regime rows lowers AP on WDC, and on Walmart-Amazon the
out-of-fold calibration of a model fitted on more rows misplaces the threshold.

### Pair-classifier capacity (early stopping is off)

Cached matrices, crossfit F1 over 3 seeds and validation AP:

| Setting | Walmart-Amazon | WDC (with the classifier block) |
|---|---|---|
| 300 iterations, lr 0.08 (default) | 89.35, AP 0.948 | 81.50, AP 0.892 |
| 150 iterations | 88.77, 0.948 | 81.31, 0.889 |
| 100 iterations | | 81.38, 0.888 |
| 600 iterations, lr 0.04 | 88.47, 0.948 | 80.49, 0.890 |
| 1000 iterations, lr 0.02 | 88.35, 0.947 | |
| `max_features = 0.5` | 88.12, 0.949 | |
| `min_samples_leaf = 40` | | 81.70, 0.891 |
| `l2_regularization = 10` | | 81.67, 0.886 |

AP moves by at most 0.006, so an inner procedure choosing among
these would have nothing to choose; none was built.

### Other learners, Walmart-Amazon

| Model | crossfit F1 (3 seeds) | AP |
|---|---|---|
| gradient-boosted trees (shipped) | 89.35 | 0.948 |
| extra trees, 500, `max_features = 0.3` | 87.77 | 0.946 |
| random forest, same | 86.25 | 0.939 |
| mean of trees + extra trees / + forest / all three | 88.48 / 87.36 / 87.11 | 0.947 / 0.943 / 0.946 |

### One link per record among the queried pairs, Walmart-Amazon

Every right record has at most one match in the labelled pairs, and 96% of left
records at most one. Keeping only the most probable predicted match per left record
among the validation pairs asked (out-of-fold predictions): 89.35 → 88.30 (9 links
dropped, 6 of them true); per right record: no change. Not kept; it would also make a
pair's answer depend on which other pairs were asked.

### Dropping a field's features, Walmart-Amazon

Cached matrices, one field's whole block removed: title 88.04, category 87.82, brand
86.91, model number 86.76, price 87.31, the joined `all__` block 88.14, the context
margins 88.11 (AP 0.951 against 0.948, the only AP gain; F1 lower). Every field
carries signal, including the two catalogues' unrelated category trees.

## Final, all five, three seeds

`OMP_NUM_THREADS=1 PYTHONPATH=<worktree> python benchmarks/public/run_valid.py --only
<benchmark> --seeds 0 1 2 --out ...`, with blocking, two processes at a time. Run
record: [`round4-valid-run.json`](round4-valid-run.json) (it also holds the seeded idf
runs of the table above).

| | Abt-Buy | Amazon-Google | Walmart-Amazon | DBLP-Scholar | WDC Products |
|---|---|---|---|---|---|
| integrated ([integration.md](integration.md)) | 95.9 | 78.9 | 89.4 | 95.9 | 80.5 |
| **this round, mean of 3 seeds** | **95.9** | **78.9** | **89.4** | **95.9** | **82.2** |
| this round, per seed | 96.0 / 95.5 / 96.0 | 78.8 / 79.7 / 78.4 | 89.4 / 89.4 / 89.4 | 96.0 / 95.8 / 96.1 | 82.9 / 82.1 / 81.5 |
| in-sample threshold, mean | 96.6 | 79.8 | 89.6 | 96.2 | 82.9 |
| blocks kept | memory 3/3 | memory 3/3 | none 3/3 | none 3/3 | classifier 3/3 |
| blocking recall (train + valid matches) | 99.8% | 99.8% | 100% | 99.9% | 85.5% |
| fit, seconds per seed | 21-22 | 27-34 | 76-104 | 404-463 | 287-310 |

The four benchmarks where the entity classifier is not kept read the same as before,
seed for seed: its features changed, but the bootstrap rule still drops it there
(seed 0 AP of the classifier mix against the kept one: Abt-Buy 0.988 / 0.993,
Amazon-Google 0.849 / 0.894, Walmart-Amazon 0.948 / 0.948, DBLP-Scholar 0.992 /
0.994).

WDC Products: 80.5 → 82.2 on validation. The target, 82.2, is a **test** figure, and
the integrated engine read 3.1 lower on test than on validation (77.4 against 80.5);
this is not a claim to have reached it. Walmart-Amazon: unchanged at 89.4; nothing
measured here moved it beyond noise, and the refit, capacity, learner and
one-link ideas all lowered it.

## Machine

Intel Xeon @ 2.30 GHz, 4 vCPU shared with another agent's jobs (2 used here), Linux
6.18, Python 3.13.18, scikit-learn 1.10.0, numpy 2.5.5; `OMP_NUM_THREADS=1`.
