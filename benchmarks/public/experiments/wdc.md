# WDC Products (80% corner cases, seen, large): what was tried, and what it did

Development log for raising WDC Products, continuing [`products.md`](products.md) and
[`encoders.md`](encoders.md) (not repeated here). **Validation numbers only**: no
test file was opened, no test label read. Training is `train.jsonl` (= `train_large`),
validation `valid.jsonl` (= `valid_large`).

## Protocol

As in `products.md`: classifier fitted on all training pairs, isotonic calibration and
threshold on validation, reported as the 5-fold cross-fitted validation F1
(`valid_crossfit`), mean of seeds 0, 1, 2. Ideas were screened with a scratch harness
that caches the engine's feature matrices (base features and the cross-fitted memory)
and adds a candidate block; it reproduces `run_valid.py` exactly on the starting point
(70.8 [70.6, 72.1, 69.7]). Seed noise on WDC is about ±1.5.

## What the data look like

Read from the training pairs alone (ids only, no test file):

- the left and right tables are one table: 4,826 of 4,832 ids carry the same record
  on both sides;
- the 19,835 training pairs cover 2,841 offers that form exactly **500 entities**
  (connected components of the matches), none smaller than 3 offers, median 6;
- the 1,000 validation offers never occur in training (as "seen" promises: new
  offers of known products);
- `train_medium` and `train_small` are not subsets of `train_large`: they add 2,914
  and 1,466 pairs, **all negatives between offers already in `train_large`**, whose
  products are already known to differ (they are different components). They add no
  information for a matcher that reads components, and were not used.
  `valid_medium` / `valid_small` reuse validation offers and were not used either.

So the benchmark is, in effect: which of 500 known products is each new offer?

## Results (crossfit valid F1, mean of 3 seeds)

| Step | WDC | per seed | valid AP |
|---|---|---|---|
| Start (base features + memory) | 70.8 | 70.6 / 72.1 / 69.7 | 0.791 |
| entity classifier block alone (no base features) | 75.9 | 75.7 / 75.8 / 76.2 | 0.844 |
| base + memory + entity classifier | 78.9 | 79.4 / 79.2 / 78.2 | 0.882 |
| **base + entity classifier** (no memory) | **80.3** | 80.2 / 80.5 / 80.2 | 0.888 |
| base + classifier + memory resemblance only | 80.7 | 80.0 / 80.7 / 81.5 | 0.888 |
| base + classifier + memory direct links only | 80.2 | 80.5 / 80.1 / 80.1 | 0.883 |

### The entity classifier (shipped: `joinless/engine/entities.py`)

One linear SVM per known entity (one-vs-rest, `C = 3`), over character 2-5-grams and
word 1-2-grams of the identity fields (title and brand here). Out-of-fold decisions
(10 folds dealt round-robin within each entity) describe every labelled offer, so a
training pair never sees a model fitted on its own offers; new offers meet the model
fitted on all of them. Pair features: probability of the same entity under a softmax
of the decision values, same best entity, each side's decision for the other's best
entity, margins, overlap, correlation of the two decision profiles, rank.

Why it works where the nearest-neighbour memory did not: the memory asks "which
labelled offer does this resemble?", and a DDR4-3600 kit resembles DDR4-3200 offers
almost as much as its own. The classifier is trained on both entities at once and
learns that the speed is what separates them.

Variants screened in the harness (base + classifier, no memory):

| Variant | WDC |
|---|---|
| `C = 0.3 / 1 / 3 / 10 / 30` (5 folds, title only, in-sample best-threshold F1 of the classifier alone) | 74.0 / 75.7 / 76.9 / 77.1 / 76.9 |
| title + brand, title + brand + description (classifier alone, `C = 3`) | 76.6 / 72.6 |
| 5 folds, `C = 3` | 80.3 |
| 5 folds, `C = 1` / `C = 10` | 80.3 / 80.5 |
| **10 folds** | 81.1 |
| word unigrams only | 80.8 |
| char 3-5-grams instead of 2-5 | 79.8 |
| out-of-fold decisions averaged over 3 fold seeds | 79.6 |
| + multilingual lexicon (below) | 80.7 (AP 0.889 → 0.894) |
| + profile correlation and rank features | 80.7 (AP 0.896) |
| + two more classifiers, char-only and word-only | 80.8 |

Descriptions hurt (they are long, generic and often missing) and the fit is several
times slower with them. Everything else is within noise of 80-81; the shipped
configuration is 10 folds, `C = 3`, title + brand, lexicon on, profile and rank on.

### Multilingual lexicon (shipped: `joinless/engine/lexicon.py`)

A small table, applied only to the classifier's text: capacities in octets
(`6 To` → `6TB`, `500 Go` → `500GB`, only after a number), inch marks and words
(`27"`, `Zoll`, `pouces`), and about 130 product words and colours in French, German,
Spanish, Portuguese, Italian and Romanian (`disque dur` → `hard drive`, `Festplatte`,
`carte graphique`, `Tinte` → `ink`, `schwarz` → `black`). +0.3 F1, +0.005 AP: inside
noise, kept because it is cheap, general and moves AP the right way.

### Typed attributes: not kept

Capacity, frequency, length, inch, wattage, mAh, ml, mass, pack count (`2-pack`,
`twin pack`, `pack de 2`, `stück`), rpm and volt/VA were extracted from titles and
compared per attribute (conflict / agree / one side only), 17 columns. On top of the
classifier: 80.2 against 80.7 without. The classifier already reads those tokens,
and conflicts are rare (capacity is present in 32% of training pairs, every other
family under 11%).

### Memory together with the classifier

The memory's direct-link features describe a regime that never occurs on WDC
validation (no validation offer was labelled), and its resemblance features say less
than the classifier. Both together scored 78.9, the classifier alone 80.3,
resemblance alone with the classifier 80.7 — within noise of each other. The matcher
therefore chooses among none / memory / classifier / both by validation average
precision rather than hard-wiring one (`Matcher.selection`).

### Classifier variance

`HistGradientBoostingClassifier` turns early stopping on above 10,000 rows and holds
out a random 10%, which is most of the seed-to-seed spread. Averaging the scores of
5 seeds of the pair classifier on one feature matrix: 81.5 / 81.0 / 81.4 against
80.4 / 79.9 / 81.8 for single seeds; `lr 0.04, 600 iterations`: 82.0 / 80.8 / 81.8.

Early stopping is now off (`early_stopping=False`): it only ever applied to WDC and
DBLP-Scholar, the two benchmarks with over 10,000 training pairs, and it helped
neither (harness: WDC 79.9 → 81.7, DBLP-Scholar base 95.6 → 96.2, with memory
95.7 → 95.8). Seed-bagging the pair classifier was therefore not shipped: the
variance it removed was the early-stopping holdout.

### Size of the classifier

The first version fitted vocabularies on both whole tables. One weight per entity and
per n-gram is a dense matrix: on DBLP-Scholar (674 learnable entities) the process
grew past 10 GB and was killed. Vocabularies now come from the training records only
(an n-gram no training record has would get no weight), capped at 50,000 per view,
and the weights are stored in float32. Peak resident memory of the whole
`run_valid.py` run on DBLP-Scholar and WDC: 3.0 GB; WDC F1 unchanged in the harness
(80.0 against 79.9).

## End to end (shipped code, `run_valid.py --seeds 0 1 2 --no-blocking`)

Run with `PYTHONPATH` set to this worktree (the shared venv installs the main
checkout); Python 3.13, 4 shared cores, `OMP_NUM_THREADS=1`.

| | WDC | DBLP-Scholar |
|---|---|---|
| before (`products.md`) | 70.8 [70.6, 72.1, 69.7] | 95.6 [95.6, 95.4, 95.8] |
| **now, crossfit, mean of 3 seeds** | **81.1** [80.3, 81.3, 81.7] | **95.8** [95.8, 95.6, 96.0] |
| in-sample threshold, mean | 82.0 | 96.1 |
| blocks chosen (by valid AP) | classifier 3/3, memory 1/3 | memory 3/3, classifier 0/3 |
| fit time per seed | 146-179 s | 266-321 s |

A first end-to-end WDC run with early stopping still on read 79.5 / 80.0 / 79.9.

All five, same code (run record: [`wdc-valid-run.json`](wdc-valid-run.json)):

| | Abt-Buy | Amazon-Google | Walmart-Amazon | DBLP-Scholar | WDC |
|---|---|---|---|---|---|
| before | 95.9 | 78.9 | 88.0 | 95.6 | 70.8 |
| **now** | **95.9** [95.8, 95.8, 96.3] | **78.9** [80.5, 76.9, 79.3] | **88.4** [87.8, 88.8, 88.7] | **95.8** [95.8, 95.6, 96.0] | **81.1** [80.3, 81.3, 81.7] |
| classifier chosen | 0/3 | 0/3 | 1/3 | 0/3 | 3/3 |

No regression: the classifier is usable on all five (each has a few entities with
three or more labelled records) but validation AP keeps it only on WDC and, at a tie,
one Walmart-Amazon seed. The cost elsewhere is the extra fits for the selection (two
to four pair classifiers instead of two).

What is left on WDC, read from validation errors: sibling products that the labels
themselves do not separate consistently (Instax 10 against 20 sheets labelled a
match; ATH-M50x black against white both ways), offers whose title carries only a
series name ("Kingston Hyperx Fury Black Series"), and code variants one prefix
apart (`S050189` against `C13S050189`). The target, R-SupCon 82.2, is a **test**
figure; validation and test F1 differ (the previous engine read 70.8 on valid and
65.9 on test), so this is not a claim to have reached it.

Not tried, and worth trying next: refitting the entity classifier on train **and**
validation offers before predicting test (validation positives tie new offers to
known products through the classifier), and a per-entity "variant signature" check of
the codes every member of the predicted entity shares.
